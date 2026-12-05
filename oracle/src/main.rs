//! `gy-oracle`: runs the installed reference Gety as a differential oracle.
//!
//! The reference host is started on an invisible desktop (see `host.rs`)
//! with `GETY_APP_DATA_DIR` pointing at a private work directory, so the
//! user's profile, index and screen are never touched. It is then driven
//! through the reference's own command-line client (`Gety.exe search …
//! --json --host npipe://…`).
//!
//! ```text
//! gy-oracle run   --corpus <dir> --queries <file> [-n N] [--semantic on|off|both] [--match-scope S] [--work <dir>]
//! gy-oracle serve [--work <dir>] [--for <seconds>]      # keep a host up for manual CLI use
//! gy-oracle index --corpus <dir> [--work <dir>]        # full text only (AI indexing paused), then the on-disk size
//! gy-oracle bench --corpus <dir> --queries <file> [--work <dir>] [--rounds N]  # index as above, then REST latency
//! gy-oracle http-bench --endpoint URL --key KEY --queries <file> [...]          # REST latency of any host (httpbench.rs)
//! ```
//!
//! `index` pauses AI indexing (semantic and OCR) before adding the corpus,
//! waits until every file is extracted and prints the size of every file
//! of the profile's data directory (`size <bytes> <relative path>`): the
//! reference's full-text index without embeddings, for size comparisons.
//! It runs no search.

#[cfg(windows)]
mod host;
mod httpbench;

/// `http-bench` runs anywhere; everything else drives the Windows reference.
fn http_bench_main(args: &[String]) -> ! {
    match httpbench::parse(args).and_then(|o| httpbench::run(&o)) {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            std::process::exit(0);
        }
        Err(e) => {
            eprintln!("gy-oracle: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(not(windows))]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("http-bench") {
        http_bench_main(&args[1..]);
    }
    eprintln!("gy-oracle drives the Windows reference build; run gy-oracle.exe on Windows (or from WSL2).");
    std::process::exit(2);
}

#[cfg(windows)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("http-bench") {
        http_bench_main(&args[1..]);
    }
    if let Err(e) = win::main() {
        eprintln!("gy-oracle: {e}");
        std::process::exit(1);
    }
}

#[cfg(windows)]
mod win {
    use crate::host::HiddenHost;
    use serde_json::{Value, json};
    use std::io::{self, BufRead, Write};
    use std::os::windows::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const DEFAULT_GETY: &str = r"D:\Installed Software\Gety\Gety.exe";

    /// Settings written into a fresh oracle profile: no first-launch wizard,
    /// no onboarding, start silently, no telemetry, OCR off (the corpus has
    /// no images and the reference OCR is not part of the comparison).
    const SEED_SETTINGS: &str = r#"{
  "version": 12,
  "general": {
    "hotkey": "",
    "language": "en-US",
    "is_first_launch": false,
    "wizard_step": null,
    "show_privacy_onboarding": false,
    "silent_startup": true,
    "hide_dock_icon_on_close": false,
    "thread_priority": "Normal",
    "prefer_battery_saver_enabled": false,
    "data_sharing_control": "always_allow",
    "search_result_title_click_action": "show_preview",
    "api_lan_access_enabled": false,
    "telemetry_enabled": false,
    "acceleration": { "providers": { "cuda": { "enabled": false }, "npu": { "enabled": false } } },
    "ocr": { "enabled": false, "engines": {} },
    "indexing_pause": null
  },
  "network": { "proxy": { "mode": "auto" } },
  "auth": { "token": null },
  "fs_index_settings": {
    "builtin_filter": { "hidden_files": true, "system_files": true, "temp_files": true },
    "filename_glob_patterns": [],
    "path_glob_patterns": [],
    "exclude_exts": [],
    "exclude_exts_groups": [],
    "exclude_folders": []
  },
  "file_type_policies": {},
  "credentials": [],
  "release_channel": null
}
"#;

    struct Opts {
        cmd: String,
        gety: PathBuf,
        work: PathBuf,
        models_from: Option<PathBuf>,
        corpus: Option<PathBuf>,
        queries: Option<PathBuf>,
        limit: usize,
        semantic: Vec<bool>,
        /// Extra arguments for every `search` call (e.g. `--match-scope title`).
        extra: Vec<String>,
        timeout: Duration,
        serve_for: Option<Duration>,
        rounds: usize,
        warmup: usize,
        max_requests: usize,
        sample: Option<String>,
    }

    fn usage() -> io::Error {
        io::Error::other(
            "usage: gy-oracle run --corpus <dir> --queries <file> [-n N] [--semantic on|off|both] [--match-scope S] \
             [--work <dir>] [--gety <Gety.exe>] [--models-from <dir>] [--timeout <s>]\n       \
             gy-oracle serve [--work <dir>] [--for <seconds>]\n       \
             gy-oracle index --corpus <dir> [--work <dir>] [--timeout <s>]\n       \
             gy-oracle bench --corpus <dir> --queries <file> [--work <dir>] [--warmup N] [--rounds N] [--max-requests N] [--sample FILE] [--timeout <s>]\n       \
             gy-oracle http-bench --endpoint URL --key KEY --queries <file> [--warmup N] [--rounds N] [--limit N] [--max-requests N]",
        )
    }

    fn parse() -> io::Result<Opts> {
        let mut args = std::env::args().skip(1);
        let cmd = args.next().ok_or_else(usage)?;
        let temp = std::env::var("TEMP").unwrap_or_else(|_| r"C:\Windows\Temp".into());
        let appdata = std::env::var("APPDATA").ok();
        let mut o = Opts {
            cmd,
            gety: std::env::var("GETY_EXE").map(PathBuf::from).unwrap_or_else(|_| DEFAULT_GETY.into()),
            work: Path::new(&temp).join("gy-oracle"),
            models_from: appdata.map(|a| Path::new(&a).join(r"ai.gety\data\models")),
            corpus: None,
            queries: None,
            limit: 50,
            semantic: vec![false, true],
            extra: Vec::new(),
            timeout: Duration::from_secs(1800),
            serve_for: None,
            rounds: 2,
            warmup: 1,
            max_requests: 95,
            sample: None,
        };
        let next = |name: &str, it: &mut dyn Iterator<Item = String>| {
            it.next().ok_or_else(|| io::Error::other(format!("{name} needs a value")))
        };
        while let Some(a) = args.next() {
            match a.as_str() {
                "--gety" => o.gety = next(&a, &mut args)?.into(),
                "--work" => o.work = next(&a, &mut args)?.into(),
                "--models-from" => o.models_from = Some(next(&a, &mut args)?.into()),
                "--corpus" => o.corpus = Some(next(&a, &mut args)?.into()),
                "--queries" => o.queries = Some(next(&a, &mut args)?.into()),
                "-n" | "--limit" => o.limit = next(&a, &mut args)?.parse().map_err(|_| usage())?,
                "--semantic" => {
                    o.semantic = match next(&a, &mut args)?.as_str() {
                        "on" => vec![true],
                        "off" => vec![false],
                        "both" => vec![false, true],
                        _ => return Err(usage()),
                    }
                }
                "--match-scope" => {
                    o.extra.push("--match-scope".into());
                    o.extra.push(next(&a, &mut args)?);
                }
                "--timeout" => o.timeout = Duration::from_secs(next(&a, &mut args)?.parse().map_err(|_| usage())?),
                "--for" => o.serve_for = Some(Duration::from_secs(next(&a, &mut args)?.parse().map_err(|_| usage())?)),
                "--rounds" => o.rounds = next(&a, &mut args)?.parse().map_err(|_| usage())?,
                "--warmup" => o.warmup = next(&a, &mut args)?.parse().map_err(|_| usage())?,
                "--max-requests" => o.max_requests = next(&a, &mut args)?.parse().map_err(|_| usage())?,
                "--sample" => o.sample = Some(next(&a, &mut args)?),
                _ => return Err(usage()),
            }
        }
        Ok(o)
    }

    pub fn main() -> io::Result<()> {
        let o = parse()?;
        match o.cmd.as_str() {
            "run" | "serve" | "index" | "bench" => {}
            _ => return Err(usage()),
        }
        if (matches!(o.cmd.as_str(), "run" | "bench") && (o.corpus.is_none() || o.queries.is_none())) || (o.cmd == "index" && o.corpus.is_none()) {
            return Err(usage());
        }
        refuse_if_reference_running()?;
        let data = prepare(&o)?;
        let desktop = format!("gy-oracle-{}", std::process::id());
        let data_s = data.display().to_string();
        let host = HiddenHost::launch(&o.gety, &["--autostart"], &[("GETY_APP_DATA_DIR", &data_s)], &desktop)?;
        eprintln!("gy-oracle: reference host pid {} on desktop {desktop}", host.pid);
        let cli = Cli { gety: o.gety.clone(), data: data_s, endpoint: wait_endpoint(&o, &host)? };
        eprintln!("gy-oracle: endpoint {}", cli.endpoint);
        wait_status(&cli, &host, Duration::from_secs(120))?;

        if o.cmd == "serve" {
            println!("endpoint={}", cli.endpoint);
            println!("data={}", cli.data);
            io::stdout().flush()?;
            match o.serve_for {
                Some(d) => std::thread::sleep(d),
                None => {
                    let mut line = String::new();
                    io::stdin().lock().read_line(&mut line)?;
                }
            }
            return Ok(());
        }

        let corpus = o.corpus.as_ref().unwrap();
        if o.cmd == "index" || o.cmd == "bench" {
            cli.json(&["index", "pause"])?;
            let t = Instant::now();
            ensure_connector(&cli, corpus)?;
            wait_extracted(&cli, &host, o.timeout)?;
            eprintln!("gy-oracle: full text indexed in {:.1} s (AI indexing paused)", t.elapsed().as_secs_f64());
            if o.cmd == "index" {
                println!("status={}", cli.json(&["status"])?);
                report_sizes(&data, &data)?;
                return Ok(());
            }
            let name = format!("gy-oracle-bench-{}", std::process::id());
            let added = cli.json(&["api", "add", &name])?;
            eprintln!("gy-oracle: api add answered {}", redact_key(&added));
            // The reference answers {api_key, credential, endpoint: {rest_url, …}}.
            let body = added.get("result").unwrap_or(&added);
            let key = ["api_key", "key"].iter().find_map(|k| body.get(*k)).and_then(Value::as_str).map(String::from);
            let key = key.ok_or_else(|| io::Error::other("api add returned no key"))?;
            let endpoint = match &body["endpoint"] {
                Value::String(s) => s.clone(),
                e => e["rest_url"].as_str().unwrap_or("http://127.0.0.1:31226/api/v1").to_string(),
            };
            let bench = crate::httpbench::Opts {
                endpoint,
                key,
                queries: crate::httpbench::read_queries(&o.queries.as_ref().unwrap().to_string_lossy())?,
                warmup: o.warmup,
                rounds: o.rounds,
                limit: 20,
                max_requests: o.max_requests,
                sample: o.sample.clone(),
            };
            let v = crate::httpbench::run(&bench)?;
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            // With a sample: the other routes and errors next to it.
            if let Some(sample) = &o.sample {
                let first: Value = std::fs::read(sample).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
                let r = &first["data"]["results"][0];
                let doc = r["connector_id"].as_str().zip(r["doc_id"].as_str()).map(|(c, d)| format!("{c}/docs/{d}"));
                let p = crate::httpbench::probe(&bench.endpoint, &bench.key, doc.as_deref())?;
                std::fs::write(format!("{sample}.probe.json"), serde_json::to_string_pretty(&p).unwrap_or_default())?;
            }
            return Ok(());
        }
        ensure_connector(&cli, corpus)?;
        // Index at full speed; the reference refuses on battery power, which
        // only makes the run slower.
        if let Err(e) = cli.json(&["index", "boost"]) {
            eprintln!("gy-oracle: boost not available: {e}");
        }
        wait_indexed(&cli, &host, o.timeout)?;
        run_queries(&cli, &o)?;
        Ok(())
    }

    /// The reference allows one desktop instance; starting a second one would
    /// hand our arguments to the user's running app (and could show its window).
    fn refuse_if_reference_running() -> io::Result<()> {
        let out = Command::new("tasklist")
            .args(["/FI", "IMAGENAME eq Gety.exe", "/NH", "/FO", "CSV"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()?;
        if String::from_utf8_lossy(&out.stdout).contains("\"Gety.exe\"") {
            return Err(io::Error::other(
                "the reference Gety is running; quit it first (the oracle never touches a running instance)",
            ));
        }
        Ok(())
    }

    /// Creates the private profile: `<work>\data` with seeded settings and a
    /// copy of the user's embedding model (so the host never downloads it).
    fn prepare(o: &Opts) -> io::Result<PathBuf> {
        let data = o.work.join("data");
        std::fs::create_dir_all(data.join("config"))?;
        let settings = data.join(r"config\gety_settings.json");
        if !settings.exists() {
            std::fs::write(&settings, SEED_SETTINGS)?;
        }
        // An index-only run never embeds: no model needed.
        if let Some(from) = o.models_from.as_ref().filter(|_| o.cmd != "index") {
            let src = from.join(r"gety-ai\gety-embed-v0");
            let dst = data.join(r"models\gety-ai\gety-embed-v0");
            if src.is_dir() && !dst.exists() {
                eprintln!("gy-oracle: copying the embedding model into the oracle profile");
                copy_tree(&src, &dst)?;
            }
        }
        // `GETY_APP_DATA_DIR` must name an existing directory: the reference
        // falls back to the user's profile otherwise.
        data.canonicalize()?;
        Ok(data)
    }

    fn copy_tree(src: &Path, dst: &Path) -> io::Result<()> {
        std::fs::create_dir_all(dst)?;
        for e in std::fs::read_dir(src)? {
            let e = e?;
            let name = e.file_name();
            // `*.mapped` folders are derived by the host at load time.
            if name.to_string_lossy().ends_with(".mapped") {
                continue;
            }
            let (s, d) = (e.path(), dst.join(&name));
            if e.file_type()?.is_dir() {
                copy_tree(&s, &d)?;
            } else {
                std::fs::copy(&s, &d)?;
            }
        }
        Ok(())
    }

    /// Finds the host record our process wrote (`run\host.json`, next to the
    /// data directory or in the default base directory) and returns its CLI
    /// endpoint.
    fn wait_endpoint(o: &Opts, host: &HiddenHost) -> io::Result<String> {
        let mut candidates = vec![o.work.join(r"run\host.json"), o.work.join(r"data\run\host.json")];
        if let Ok(a) = std::env::var("APPDATA") {
            candidates.push(Path::new(&a).join(r"ai.gety\run\host.json"));
        }
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(120) {
            if let Some(code) = host.exit_code() {
                return Err(io::Error::other(format!("reference host exited with code {code} during startup")));
            }
            for c in &candidates {
                let Ok(text) = std::fs::read_to_string(c) else { continue };
                let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
                if v["pid"].as_u64() == Some(host.pid as u64) {
                    if let Some(ep) = v["endpoint"].as_str() {
                        eprintln!("gy-oracle: host record {}", c.display());
                        return Ok(ep.to_string());
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        Err(io::Error::other("timed out waiting for the reference host record"))
    }

    struct Cli {
        gety: PathBuf,
        data: String,
        endpoint: String,
    }

    impl Cli {
        /// Runs one reference CLI command with `--json` and parses its output.
        fn json(&self, args: &[&str]) -> io::Result<Value> {
            let out = Command::new(&self.gety)
                .args(args)
                .args(["--json", "--host", &self.endpoint])
                .env("GETY_APP_DATA_DIR", &self.data)
                .stdin(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .output()?;
            if !out.status.success() {
                return Err(io::Error::other(format!(
                    "`gety {}` failed ({}): {}",
                    args.join(" "),
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                )));
            }
            serde_json::from_slice(&out.stdout).map_err(|e| {
                io::Error::other(format!("`gety {}` printed invalid JSON: {e}", args.join(" ")))
            })
        }
    }

    fn wait_status(cli: &Cli, host: &HiddenHost, limit: Duration) -> io::Result<Value> {
        let start = Instant::now();
        loop {
            if let Some(code) = host.exit_code() {
                return Err(io::Error::other(format!("reference host exited with code {code}")));
            }
            match cli.json(&["status"]) {
                Ok(v) => return Ok(v),
                Err(e) if start.elapsed() > limit => return Err(e),
                Err(_) => std::thread::sleep(Duration::from_millis(500)),
            }
        }
    }

    fn ensure_connector(cli: &Cli, corpus: &Path) -> io::Result<()> {
        let want = corpus.display().to_string().trim_end_matches('\\').to_lowercase();
        let list = cli.json(&["connector", "list"])?;
        let text = list.to_string().to_lowercase().replace("\\\\", "\\");
        if text.contains(&want) {
            eprintln!("gy-oracle: corpus connector already present");
            return Ok(());
        }
        let added = cli.json(&["connector", "add", &corpus.display().to_string(), "--name", "oracle-corpus"])?;
        eprintln!("gy-oracle: added connector {added}");
        Ok(())
    }

    /// Waits until scanning, extraction and semantic indexing are done.
    fn wait_indexed(cli: &Cli, host: &HiddenHost, limit: Duration) -> io::Result<()> {
        let start = Instant::now();
        let mut last = String::new();
        // Give the host a moment to register the new connector's work.
        std::thread::sleep(Duration::from_secs(3));
        loop {
            let st = wait_status(cli, host, Duration::from_secs(30))?;
            let ix = &st["indexing"];
            let summary = format!(
                "files={} pending_extract={} semantic_done={} semantic_pending={} complete={}",
                ix["files"], ix["pending_extract"], ix["semantic_done"], ix["semantic_pending"], ix["complete"]
            );
            if summary != last {
                eprintln!("gy-oracle: {summary}");
                last = summary;
            }
            let done = ix["pending_extract"].as_u64() == Some(0)
                && ix["semantic_pending"].as_u64() == Some(0)
                && ix["files"].as_u64().unwrap_or(0) > 0;
            if done || ix["complete"].as_bool() == Some(true) {
                return Ok(());
            }
            if start.elapsed() > limit {
                return Err(io::Error::other("timed out waiting for indexing to finish"));
            }
            std::thread::sleep(Duration::from_secs(2));
        }
    }

    /// Waits until every file is scanned and extracted (AI indexing paused):
    /// nothing pending and the file count unchanged for three polls.
    fn wait_extracted(cli: &Cli, host: &HiddenHost, limit: Duration) -> io::Result<()> {
        let start = Instant::now();
        std::thread::sleep(Duration::from_secs(3));
        let (mut last, mut stable) = (String::new(), 0);
        loop {
            let st = wait_status(cli, host, Duration::from_secs(30))?;
            let ix = &st["indexing"];
            let summary = format!("files={} pending_extract={} paused={}", ix["files"], ix["pending_extract"], ix["paused"]);
            if summary == last && ix["pending_extract"].as_u64() == Some(0) && ix["files"].as_u64().unwrap_or(0) > 0 {
                stable += 1;
                if stable >= 3 {
                    return Ok(());
                }
            } else {
                stable = 0;
            }
            if summary != last {
                eprintln!("gy-oracle: {summary}");
                last = summary;
            }
            if start.elapsed() > limit {
                return Err(io::Error::other("timed out waiting for extraction to finish"));
            }
            std::thread::sleep(Duration::from_secs(2));
        }
    }

    /// A CLI answer with any `key` value masked (for logs).
    fn redact_key(v: &Value) -> String {
        let mut v = v.clone();
        for k in ["key", "api_key"] {
            if let Some(x) = v.get_mut(k) {
                *x = json!("…");
            }
            if let Some(x) = v.get_mut("result").and_then(|r| r.get_mut(k)) {
                *x = json!("…");
            }
        }
        v.to_string()
    }

    /// `size <bytes> <path relative to root>` for every file below `dir`.
    fn report_sizes(root: &Path, dir: &Path) -> io::Result<()> {
        for e in std::fs::read_dir(dir)? {
            let e = e?;
            let p = e.path();
            if e.file_type()?.is_dir() {
                report_sizes(root, &p)?;
            } else {
                println!("size {} {}", e.metadata()?.len(), p.strip_prefix(root).unwrap_or(&p).display());
            }
        }
        Ok(())
    }

    /// One JSON line per (query, semantic mode) on stdout.
    fn run_queries(cli: &Cli, o: &Opts) -> io::Result<()> {
        let text = std::fs::read_to_string(o.queries.as_ref().unwrap())?;
        let n = o.limit.to_string();
        let mut out = io::stdout().lock();
        for q in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            for &semantic in &o.semantic {
                let mut args = vec!["search", q, "-n", &n];
                if !semantic {
                    args.push("--no-semantic-search");
                }
                args.extend(o.extra.iter().map(String::as_str));
                let line = match cli.json(&args) {
                    Ok(v) => json!({ "query": q, "semantic": semantic, "response": v }),
                    Err(e) => json!({ "query": q, "semantic": semantic, "error": e.to_string() }),
                };
                writeln!(out, "{line}")?;
            }
        }
        Ok(())
    }
}
