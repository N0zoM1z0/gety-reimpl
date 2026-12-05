//! `gy` — the gety-reimpl command line.
//!
//! The command tree follows the reference's `gety` client (same commands,
//! options and `--json` output), talking to a running host over its CLI
//! socket. Additions: `serve` runs a headless host, `stop` stops it,
//! `mcp-proxy` bridges stdio MCP clients to the host's HTTP MCP endpoint,
//! `dev` holds developer commands that work on files directly.
//!
//! ```text
//! gy search <query> [-n N] [--offset N] [--no-semantic-search] [-c NAME]... [-e EXT]...
//!           [--match-scope title,content,semantic] [--sort-by default|update_time]
//!           [--sort-order ascending|descending] [--update-time-from ISO] [--update-time-to ISO]
//!           [--folder PATH]... [-w WORKSPACE]
//! gy doc <connector_id> <doc_id> [--page-start N] [--page-end N]   |  gy doc reindex <connector_id> <doc_id>
//! gy connector list|show <id>|add <path> [--name N]|remove|enable|disable|poll [--wait]|restart|rebuild <id>
//! gy connector install <dir> | --github owner/repo [--version v] | --npm pkg[@version]
//!           [--config JSON|FILE|-] [--set key=value]... [--yes] [--dry-run]
//! gy connector configure <id> [--config …] [--set key=value]... [--schedule manual|interval|daily [--every 5m] [--at HH:MM]]
//! gy connector outdated | update <id> [--version v] [--yes] [--dry-run] | versions <id>
//! gy status | gy index pause|resume|boost
//! gy api|mcp list|add <name>|remove <name>
//! gy config list|get <key>|set <key> <value>
//! gy workspace list|add <name> [-c NAME]... [--folder PATH]... [-e EXT]...|remove <name>
//! gy serve [--api-port N] [--lan] | gy stop | gy mcp-proxy [--url URL] [--key KEY]
//! global: --json, --host npipe://name|unix:///path (env GY_HOST)
//! ```

mod connector;
mod dev;
mod proxy;

use gy_host::Paths;
use serde_json::{Value, json};

struct Args {
    pos: Vec<String>,
    opts: Vec<(String, String)>,
    flags: Vec<String>,
}

const VALUE_OPTS: &[&str] = &[
    "-n", "--limit", "--offset", "-c", "--connector", "-e", "--ext", "--match-scope", "--sort-by", "--sort-order",
    "--update-time-from", "--update-time-to", "--folder", "-w", "--workspace", "--page-start", "--page-end", "--name",
    "--host", "--api-port", "--url", "--key", "-o", "--kind", "--github", "--npm", "--version", "--config", "--set",
    "--schedule", "--every", "--at", "--for",
];

impl Args {
    fn parse(raw: &[String]) -> Args {
        let mut a = Args { pos: Vec::new(), opts: Vec::new(), flags: Vec::new() };
        let mut i = 0;
        while i < raw.len() {
            let x = &raw[i];
            if let Some((k, v)) = x.split_once('=').filter(|(k, _)| k.starts_with("--")) {
                a.opts.push((k.to_string(), v.to_string()));
            } else if VALUE_OPTS.contains(&x.as_str()) && i + 1 < raw.len() {
                a.opts.push((x.clone(), raw[i + 1].clone()));
                i += 1;
            } else if x.starts_with('-') && x.len() > 1 && x.parse::<f64>().is_err() {
                a.flags.push(x.clone());
            } else {
                a.pos.push(x.clone());
            }
            i += 1;
        }
        a
    }

    fn opt(&self, names: &[&str]) -> Option<String> {
        self.opts.iter().rev().find(|(k, _)| names.contains(&k.as_str())).map(|(_, v)| v.clone())
    }

    fn all(&self, names: &[&str]) -> Vec<String> {
        self.opts.iter().filter(|(k, _)| names.contains(&k.as_str())).flat_map(|(_, v)| v.split(',').map(|s| s.trim().to_string())).collect()
    }

    fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }

    fn num(&self, names: &[&str]) -> Option<u64> {
        self.opt(names).and_then(|v| v.parse().ok())
    }
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let code = match run(&raw) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("gy: {e}");
            1
        }
    };
    std::process::exit(code);
}

/// Endpoint of the host to talk to.
fn endpoint(a: &Args) -> String {
    if let Some(h) = a.opt(&["--host"]).or_else(|| std::env::var("GY_HOST").ok()) {
        return h;
    }
    let paths = Paths::default_location();
    std::fs::read(paths.host_record())
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| v["endpoint"].as_str().map(str::to_string))
        .unwrap_or_else(|| paths.endpoint())
}

fn call(a: &Args, method: &str, params: Value) -> Result<Value, Box<dyn std::error::Error>> {
    let ep = endpoint(a);
    gy_host::ipc::call(&ep, &json!({"method": method, "params": params}))
        .map_err(|e| format!("cannot reach the gety-reimpl host at {ep} ({e}); start it with `gy serve` or the desktop app").into())
}

/// Print a response; returns the exit code (0, or 1 on an error response).
fn print(a: &Args, resp: &Value, human: impl Fn(&Value)) -> i32 {
    if resp["ok"] != Value::Bool(true) {
        if a.flag("--json") {
            println!("{}", serde_json::to_string_pretty(resp).unwrap_or_default());
        } else {
            eprintln!("error ({}): {}", resp["error"]["kind"].as_str().unwrap_or("?"), resp["error"]["message"].as_str().unwrap_or(""));
        }
        return 1;
    }
    if a.flag("--json") {
        println!("{}", serde_json::to_string_pretty(&resp["result"]).unwrap_or_default());
    } else {
        human(&resp["result"]);
    }
    0
}

fn run(raw: &[String]) -> Result<i32, Box<dyn std::error::Error>> {
    // Global options may come before the command: move them after it.
    let mut globals = Vec::new();
    let mut rest = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--json" if rest.is_empty() => globals.push(raw[i].clone()),
            "--host" if rest.is_empty() && i + 1 < raw.len() => {
                globals.push(raw[i].clone());
                globals.push(raw[i + 1].clone());
                i += 1;
            }
            _ => rest.push(raw[i].clone()),
        }
        i += 1;
    }
    let mut raw = rest;
    if !raw.is_empty() {
        raw.splice(1..1, globals);
    }
    let raw = &raw[..];
    let Some(cmd) = raw.first().map(String::as_str) else {
        println!("{}", USAGE);
        return Ok(2);
    };
    if cmd == "dev" {
        dev::run(&raw[1..])?;
        return Ok(0);
    }
    let a = Args::parse(&raw[1..]);
    let sub = a.pos.first().map(String::as_str).unwrap_or("");
    let arg = |i: usize| a.pos.get(i).cloned().unwrap_or_default();
    let code = match cmd {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            0
        }
        "-V" | "--version" => {
            println!("gy {}", env!("CARGO_PKG_VERSION"));
            0
        }
        "search" => {
            let params = json!({
                "query": a.pos.join(" "),
                "limit": a.num(&["-n", "--limit"]).unwrap_or(10),
                "offset": a.num(&["--offset"]).unwrap_or(0),
                "semantic": !a.flag("--no-semantic-search"),
                "connectors": a.all(&["-c", "--connector"]),
                "extensions": a.all(&["-e", "--ext"]),
                "match_scope": a.all(&["--match-scope"]),
                "sort_by": a.opt(&["--sort-by"]),
                "sort_order": a.opt(&["--sort-order"]),
                "update_time_from": a.opt(&["--update-time-from"]),
                "update_time_to": a.opt(&["--update-time-to"]),
                "folders": a.all(&["--folder"]),
                "workspace": a.opt(&["-w", "--workspace"]),
            });
            let r = call(&a, "search", params)?;
            print(&a, &r, |res| {
                println!("{} results", res["total_count"]);
                for x in res["results"].as_array().into_iter().flatten() {
                    println!("\n{}  ({:.3})", x["title"]["text"].as_str().unwrap_or(""), x["match_score"].as_f64().unwrap_or(0.0));
                    println!("  {}", x["meta_info"]["doc_link"]["data"].as_str().unwrap_or(""));
                    for s in x["snippets"].as_array().into_iter().flatten() {
                        println!("  … {}", s["highlighted_text"]["text"].as_str().unwrap_or("").replace('\n', " "));
                    }
                }
            })
        }
        "doc" if sub == "reindex" => {
            let r = call(&a, "doc.reindex", json!({"connector_id": arg(1), "doc_id": arg(2)}))?;
            print(&a, &r, |_| println!("accepted"))
        }
        "doc" => {
            let r = call(&a, "doc.get", json!({"connector_id": arg(0), "doc_id": arg(1), "page_start": a.num(&["--page-start"]), "page_end": a.num(&["--page-end"])}))?;
            print(&a, &r, |d| {
                println!("{}\n{}\n", d["title"].as_str().unwrap_or(""), d["path"].as_str().unwrap_or(""));
                println!("{}", d["content"].as_str().unwrap_or(""));
            })
        }
        "connector" if matches!(sub, "install" | "configure" | "outdated" | "update" | "versions") => connector::run(&a, sub)?,
        "connector" => {
            let (method, params) = match sub {
                "list" => ("connector.list", json!({})),
                "show" => ("connector.show", json!({"id": arg(1)})),
                "add" => ("connector.add", json!({"path": arg(1), "name": a.opt(&["--name"])})),
                "poll" => ("connector.poll", json!({"id": arg(1), "wait": a.flag("--wait")})),
                "remove" | "enable" | "disable" | "restart" | "rebuild" => (match sub {
                    "remove" => "connector.remove",
                    "enable" => "connector.enable",
                    "disable" => "connector.disable",
                    "restart" => "connector.restart",
                    _ => "connector.rebuild",
                }, json!({"id": arg(1)})),
                _ => return Err("usage: gy connector list|show|add|install|configure|remove|enable|disable|poll|restart|rebuild|outdated|update|versions".into()),
            };
            let r = call(&a, method, params)?;
            print(&a, &r, |v| match v.as_array() {
                Some(list) => {
                    for c in list {
                        let place = match c["path"].as_str().filter(|p| !p.is_empty()) {
                            Some(p) => p.to_string(),
                            None => format!("{} {}", c["type"].as_str().unwrap_or(""), c["version"].as_str().unwrap_or("")),
                        };
                        println!("{:<12} {:<20} {:>7} docs  {}", c["id"].as_str().unwrap_or(""), c["name"].as_str().unwrap_or(""), c["documents"], place);
                    }
                }
                None => println!("{}", serde_json::to_string_pretty(v).unwrap_or_default()),
            })
        }
        "status" => {
            let r = call(&a, "status", json!({}))?;
            print(&a, &r, |s| {
                let i = &s["indexing"];
                println!("host     {} {} (pid {})", s["host"]["kind"].as_str().unwrap_or(""), s["host"]["version"].as_str().unwrap_or(""), s["host"]["pid"]);
                println!("data     {}", s["host"]["data_dir"].as_str().unwrap_or(""));
                println!("api      {}", s["host"]["api"].as_str().unwrap_or(""));
                println!("indexed  {} documents, {} pending, {} awaiting OCR, {} failed", i["files"], i["pending_extract"], i["awaiting_deep"], i["failed"]);
                println!("semantic {} done, {} pending", i["semantic_done"], i["semantic_pending"]);
                let state = match (i["paused"] == true, i["paused_until"].as_str(), i["boosting"] == true) {
                    (true, Some(until), _) => format!("AI indexing paused until {until}"),
                    (true, None, _) => "AI indexing paused until resumed".to_string(),
                    (false, _, true) => "boosting (full speed until done)".to_string(),
                    _ if i["complete"] == true => "complete".to_string(),
                    _ => "indexing".to_string(),
                };
                println!("state    {state}");
                for e in s["errors"].as_array().into_iter().flatten() {
                    println!("error    {}: {}", e["key"].as_str().unwrap_or(""), e["message"].as_str().unwrap_or(""));
                }
            })
        }
        "index" => {
            let method = match sub {
                "pause" => "index.pause",
                "resume" => "index.resume",
                "boost" => "index.boost",
                _ => return Err("usage: gy index pause|resume|boost".into()),
            };
            let params = match sub {
                "pause" => json!({"for": a.opt(&["--for"])}),
                "boost" => json!({"stop": a.flag("--stop")}),
                _ => json!({}),
            };
            let r = call(&a, method, params)?;
            print(&a, &r, |v| println!("{v}"))
        }
        "mcp" if matches!(sub, "connect" | "disconnect" | "clients") => mcp_clients(&a, sub, &arg(1))?,
        "api" | "mcp" => {
            let method = format!("{cmd}.{}", if sub.is_empty() { "list" } else { sub });
            let r = call(&a, &method, json!({"name": arg(1)}))?;
            print(&a, &r, |v| {
                if let Some(k) = v["key"].as_str() {
                    println!("key (shown once): {k}\nendpoint: {}", v["endpoint"].as_str().unwrap_or(""));
                    if !v["mcp_servers_config"].is_null() {
                        println!("{}", serde_json::to_string_pretty(&v["mcp_servers_config"]).unwrap_or_default());
                    }
                } else if let Some(keys) = v["keys"].as_array() {
                    println!("endpoint: {}", v["endpoint"].as_str().unwrap_or(""));
                    for k in keys {
                        println!("{:<20} {}…  created {}", k["name"].as_str().unwrap_or(""), k["hint"].as_str().unwrap_or(""), k["created_at"].as_str().unwrap_or(""));
                    }
                } else {
                    println!("{v}");
                }
            })
        }
        "config" => {
            let (method, params) = match sub {
                "list" | "" => ("config.list", json!({})),
                "get" => ("config.get", json!({"key": arg(1)})),
                "set" => ("config.set", json!({"key": arg(1), "value": arg(2)})),
                _ => return Err("usage: gy config list|get <key>|set <key> <value>".into()),
            };
            let r = call(&a, method, params)?;
            print(&a, &r, |v| match v.as_array() {
                Some(list) => {
                    for e in list {
                        println!("{} = {}", e["key"].as_str().unwrap_or(""), e["value"]);
                    }
                }
                None => println!("{} = {}", v["key"].as_str().unwrap_or(""), v["value"]),
            })
        }
        "workspace" => {
            let (method, params) = match sub {
                "list" | "" => ("workspace.list", json!({})),
                "add" => ("workspace.add", json!({
                    "id": arg(1).to_lowercase().replace(' ', "-"), "name": arg(1),
                    "connectors": a.all(&["-c", "--connector"]), "folders": a.all(&["--folder"]), "file_extensions": a.all(&["-e", "--ext"]),
                    "updated_from": a.opt(&["--update-time-from"]), "updated_to": a.opt(&["--update-time-to"])})),
                "remove" => ("workspace.remove", json!({"name": arg(1)})),
                _ => return Err("usage: gy workspace list|add|remove".into()),
            };
            let r = call(&a, method, params)?;
            print(&a, &r, |v| match v.as_array() {
                Some(list) => {
                    for w in list {
                        println!("{:<20} sources {} folders {} extensions {}", w["name"].as_str().unwrap_or(""), w["connectors"], w["folders"], w["file_extensions"]);
                    }
                }
                None => println!("{v}"),
            })
        }
        "serve" => {
            let engine = gy_runtime::start(Paths::default_location(), a.num(&["--api-port"]).map(|p| p as u16), a.flag("--lan"))?;
            gy_runtime::run_until_stopped(&engine);
            0
        }
        "stop" => {
            let r = call(&a, "host.shutdown", json!({}))?;
            print(&a, &r, |_| println!("stopping"))
        }
        "mcp-proxy" => proxy::run(a.opt(&["--url"]), a.opt(&["--key"]).or_else(|| std::env::var("GY_MCP_KEY").ok()))?,
        "data" => match sub {
            "" | "where" => {
                let p = Paths::default_location();
                print(&a, &json!({"ok": true, "result": {"data_dir": p.data}}), |v| println!("{}", v["data_dir"].as_str().unwrap_or("")))
            }
            "move" => {
                let to = Some(arg(1)).filter(|t| !t.is_empty()).ok_or("usage: gy data move <folder>")?;
                if call(&a, "status", json!({})).is_ok() {
                    return Err("the host is running; stop it first (`gy stop`, or quit the desktop app)".into());
                }
                let moved = Paths::default_location().move_data(std::path::Path::new(&to))?;
                print(&a, &json!({"ok": true, "result": {"data_dir": moved.data}}), |v| println!("data folder moved to {}", v["data_dir"].as_str().unwrap_or("")))
            }
            _ => return Err("usage: gy data where|move <folder>".into()),
        },
        "assets" => {
            let file = Some(arg(1)).filter(|f| !f.is_empty()).ok_or("usage: gy assets export|import <file.tar.gz>")?;
            let paths = Paths::default_location();
            match sub {
                "export" => {
                    let (n, bytes) = gy_runtime::assets::export(&paths, std::path::Path::new(&file))?;
                    print(&a, &json!({"ok": true, "result": {"file": file, "files": n, "bytes": bytes}}), |v| {
                        println!("packed {} files ({:.1} MB) into {}", v["files"], bytes as f64 / 1e6, v["file"].as_str().unwrap_or(""))
                    })
                }
                "import" => {
                    let n = gy_runtime::assets::import(&paths, std::path::Path::new(&file))?;
                    print(&a, &json!({"ok": true, "result": {"files": n}}), |v| println!("installed {} files into {}", v["files"], paths.data.display()))
                }
                _ => return Err("usage: gy assets export|import <file.tar.gz>".into()),
            }
        }
        other => return Err(format!("unknown command `{other}` (see `gy --help`)").into()),
    };
    Ok(code)
}

/// `gy mcp clients|connect <client>|disconnect <client>`: register the
/// MCP server with AI applications (`gy-integrate`).
fn mcp_clients(a: &Args, sub: &str, name: &str) -> Result<i32, Box<dyn std::error::Error>> {
    use gy_integrate::{Client, Dirs, Outcome};
    let dirs = Dirs::from_env();
    if sub == "clients" {
        let list: Vec<Value> = Client::ALL
            .iter()
            .map(|&c| json!({"id": c.id(), "name": c.label(), "status": gy_integrate::status(c, &dirs).describe(), "config": c.config_path(&dirs)}))
            .collect();
        return Ok(print(a, &json!({"ok": true, "result": list}), |v| {
            for c in v.as_array().into_iter().flatten() {
                println!("{:<14} {:<20} {}", c["id"].as_str().unwrap_or(""), c["name"].as_str().unwrap_or(""), c["status"].as_str().unwrap_or(""));
            }
        }));
    }
    let ids: Vec<&str> = Client::ALL.iter().map(|c| c.id()).collect();
    let client = Client::from_id(name).ok_or_else(|| format!("usage: gy mcp {sub} <client> ({})", ids.join(", ")))?;
    if sub == "disconnect" {
        let removed = gy_integrate::disconnect(client, &dirs)?;
        if removed {
            // The client's own key goes with it (when the host is running).
            let _ = call(a, "mcp.remove", json!({"name": client.id()}));
        }
        return Ok(print(a, &json!({"ok": true, "result": {"client": client.id(), "removed": removed}}), |v| {
            println!("{}: {}", client.label(), if v["removed"] == true { "disconnected" } else { "was not connected" })
        }));
    }
    if gy_integrate::status(client, &dirs) == gy_integrate::Status::AppMissing {
        let at = client.config_path(&dirs).and_then(|p| p.parent().map(|d| d.display().to_string())).unwrap_or_default();
        return Err(format!("{} is not installed ({at} does not exist)", client.label()).into());
    }
    // A key of its own for the client (replacing an older one), written
    // into its configuration.
    let (key, endpoint) = match a.opt(&["--key"]) {
        Some(k) => (k, call(a, "status", json!({}))?["result"]["host"]["api"].as_str().unwrap_or_default().to_string()),
        None => {
            let _ = call(a, "mcp.remove", json!({"name": client.id()}));
            let r = call(a, "mcp.add", json!({"name": client.id()}))?;
            if r["ok"] != Value::Bool(true) {
                return Ok(print(a, &r, |_| {}));
            }
            (r["result"]["key"].as_str().unwrap_or_default().to_string(), r["result"]["endpoint"].as_str().unwrap_or_default().to_string())
        }
    };
    let server = gy_integrate::Server {
        gy_exe: std::env::current_exe()?,
        mcp_url: gy_integrate::mcp_url(&endpoint),
        key,
        gy_home: std::env::var("GY_HOME").ok(),
    };
    let outcome = gy_integrate::connect(client, &dirs, &server)?;
    let result = match &outcome {
        Outcome::Written(p) => json!({"client": client.id(), "config": p}),
        Outcome::OpenLink(l) => json!({"client": client.id(), "link": l}),
    };
    Ok(print(a, &json!({"ok": true, "result": result}), |_| match &outcome {
        Outcome::Written(p) => println!("{} connected ({}); restart it to load the server", client.label(), p.display()),
        Outcome::OpenLink(l) => println!("open this link to add the server to {}:\n{l}", client.label()),
    }))
}

const USAGE: &str = "gy — gety-reimpl command line

Usage: gy [--json] [--host URL] <command>

Commands:
  search     Search documents across sources
  doc        Fetch a document (or `doc reindex`)
  connector  Manage sources: list, show, add, install, configure, remove, enable, disable,
             poll, restart, rebuild, outdated, update, versions
  status     Show the running host and its indexing progress
  index      Pause, resume or speed up background indexing
  api        Manage REST API keys
  mcp        Manage MCP keys; `mcp clients`, `mcp connect <client>`, `mcp disconnect <client>`
             register the MCP server with AI apps (Claude Desktop, Codex, Cursor, VS Code, …)
  config     Read and change settings
  workspace  Manage saved searches
  serve      Run the host without the desktop app
  stop       Stop the running host
  mcp-proxy  Bridge a stdio MCP client to the host
  data       Show (`data where`) or move (`data move <folder>`, host stopped) the data folder
  assets     Export or import downloaded models and runtimes for offline machines
  dev        Developer commands (index, title, batch-title, stats)";
