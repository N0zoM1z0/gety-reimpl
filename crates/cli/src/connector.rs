//! `gy connector install|configure|outdated|update|versions` — custom
//! (Deno) connectors, served by the host's connector service.
//!
//! Installs and version switches show a preview (permissions, settings
//! to fill in, resyncs) on stderr first and ask for confirmation on a
//! terminal; elsewhere `--yes` is required. `--dry-run` stops after the
//! preview.

use super::{Args, call, print};
use serde_json::{Map, Value, json};
use std::io::{BufRead, IsTerminal, Read, Write};

type Res = Result<i32, Box<dyn std::error::Error>>;

pub fn run(a: &Args, sub: &str) -> Res {
    match sub {
        "install" => install(a),
        "configure" => configure(a),
        "outdated" => outdated(a),
        "update" => update(a),
        "versions" => versions(a),
        _ => Err(format!("unknown connector command {sub}").into()),
    }
}

/// `--config <json|file|->` and `--set key=json` (a bare word is a string).
fn settings(a: &Args) -> Result<(Value, Value), Box<dyn std::error::Error>> {
    let config = match a.opt(&["--config"]) {
        None => Value::Null,
        Some(c) => {
            let text = if c.trim_start().starts_with('{') {
                c
            } else if c == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s)?;
                s
            } else {
                std::fs::read_to_string(&c).map_err(|e| format!("cannot read {c}: {e}"))?
            };
            let v: Value = serde_json::from_str(&text).map_err(|e| format!("--config is not valid JSON: {e}"))?;
            if !v.is_object() {
                return Err("--config must be a JSON object".into());
            }
            v
        }
    };
    let mut set = Map::new();
    for (k, v) in a.opts.iter().filter(|(k, _)| k == "--set") {
        let (key, val) = v.split_once('=').ok_or_else(|| format!("{k} {v}: expected key=value"))?;
        let key = key.trim();
        if set.contains_key(key) {
            return Err(format!("--set {key} is given twice").into());
        }
        let val = serde_json::from_str(val).unwrap_or_else(|_| Value::String(val.to_string()));
        set.insert(key.to_string(), val);
    }
    Ok((config, if set.is_empty() { Value::Null } else { Value::Object(set) }))
}

fn confirm(a: &Args, question: &str, high_risk: bool) -> Result<bool, Box<dyn std::error::Error>> {
    if a.flag("--yes") {
        return Ok(true);
    }
    if a.opt(&["--config"]).as_deref() == Some("-") || !std::io::stdin().is_terminal() {
        return Err("not asking without a terminal: review with --dry-run, then pass --yes".into());
    }
    let ask = |q: &str| -> std::io::Result<bool> {
        eprint!("{q} [y/N] ");
        std::io::stderr().flush()?;
        let mut line = String::new();
        std::io::stdin().lock().read_line(&mut line)?;
        Ok(matches!(line.trim(), "y" | "Y" | "yes" | "Yes"))
    };
    if !ask(question)? {
        return Ok(false);
    }
    if high_risk && !ask("This connector is high-risk (see above). Really grant these permissions?")? {
        return Ok(false);
    }
    Ok(true)
}

fn entries(list: &Value) -> String {
    list.as_array()
        .into_iter()
        .flatten()
        .map(|e| match e["kind"].as_str() {
            Some("config_field") => format!(
                "<{}> ({} = {})",
                e["field_title"].as_str().unwrap_or(""),
                e["field_id"].as_str().unwrap_or(""),
                e["value"].as_str().unwrap_or("not set")
            ),
            Some(_) => {
                let v = e["value"].as_str().unwrap_or("").to_string();
                match e["os"].as_array() {
                    Some(os) => format!("{v} (on {})", os.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ")),
                    None => v,
                }
            }
            None => e.as_str().unwrap_or("").to_string(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Print a permission report; returns whether it is high-risk.
fn show_permissions(p: &Value) -> bool {
    if p["mode"] == "unrestricted" {
        eprintln!("Permissions: FULL ACCESS — no sandbox; it can do anything you can");
        return true;
    }
    eprintln!("Permissions: sandbox ({})", p["tier"].as_str().unwrap_or("?").replace('_', " "));
    for k in ["net", "read", "env", "run"] {
        let s = entries(&p[k]);
        if !s.is_empty() {
            eprintln!("  {k:<5} {s}");
        }
    }
    eprintln!("  (always: its own data folder, a temporary folder per sync, basic system information)");
    let reasons: Vec<&str> = p["high_risk_reasons"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    if !reasons.is_empty() {
        eprintln!("High risk: {}", reasons.join(", ").replace("runs_programs", "runs programs outside the sandbox").replace("any_host", "may contact any host").replace("home_read", "reads your whole home folder"));
    }
    !reasons.is_empty()
}

fn origin_text(o: &Value) -> String {
    match o["type"].as_str() {
        Some("local_folder") => format!("local folder {} (linked)", o["path"].as_str().unwrap_or("")),
        Some("github") => format!("GitHub {} {}", o["repo"].as_str().unwrap_or(""), o["tag"].as_str().unwrap_or("")),
        Some("npm") => format!("npm {}", o["package"].as_str().unwrap_or("")),
        _ => o.to_string(),
    }
}

fn install(a: &Args) -> Res {
    let mut params = json!({});
    if let Some(g) = a.opt(&["--github"]) {
        params["github"] = json!(g);
    } else if let Some(n) = a.opt(&["--npm"]) {
        params["npm"] = json!(n);
    } else {
        let dir = a.pos.get(1).ok_or("usage: gy connector install <dir> | --github owner/repo [--version v] | --npm pkg[@version]")?;
        let p = std::path::Path::new(dir);
        let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir()?.join(p) };
        params["path"] = json!(abs);
    }
    if let Some(v) = a.opt(&["--version"]) {
        params["version"] = json!(v);
    }
    let (config, set) = settings(a)?;
    params["config"] = config;
    params["set"] = set;
    params["dry_run"] = json!(true);
    let r = call(a, "connector.install", params.clone())?;
    if r["ok"] != Value::Bool(true) || a.flag("--dry-run") {
        if r["ok"] == Value::Bool(true) && !a.flag("--json") {
            show_install_preview(&r["result"]);
        }
        return Ok(print(a, &r, |_| {}));
    }
    let p = &r["result"];
    let high = show_install_preview(p);
    if p["already_installed"] == true {
        eprintln!("error: {} is already installed; use `gy connector update {}`", p["id"].as_str().unwrap_or(""), p["id"].as_str().unwrap_or(""));
        return Ok(1);
    }
    if !confirm(a, &format!("Install {} {}?", p["name"].as_str().unwrap_or(""), p["version"].as_str().unwrap_or("")), high)? {
        eprintln!("cancelled");
        return Ok(1);
    }
    params["dry_run"] = json!(false);
    params["expect_id"] = p["id"].clone();
    params["expect_version"] = p["version"].clone();
    let r = call(a, "connector.install", params)?;
    Ok(print(a, &r, |d| {
        println!("installed {} {} as {} — first sync scheduled; see `gy connector show {}`", d["name"].as_str().unwrap_or(""), d["version"].as_str().unwrap_or(""), d["id"].as_str().unwrap_or(""), d["id"].as_str().unwrap_or(""));
    }))
}

fn show_install_preview(p: &Value) -> bool {
    eprintln!("{} ({}) {} — from {}", p["name"].as_str().unwrap_or(""), p["id"].as_str().unwrap_or(""), p["version"].as_str().unwrap_or(""), origin_text(&p["origin"]));
    if let Some(d) = p["description"].as_str() {
        eprintln!("  {d}");
    }
    if p["compatible"] == false {
        eprintln!("Needs Gety {} or newer", p["min_gety_app_version"].as_str().unwrap_or("?"));
    }
    if let Some(d) = p["deprecated"].as_str() {
        eprintln!("Deprecated: {d}");
    }
    let high = show_permissions(&p["permissions"]);
    let missing: Vec<&str> = p["needs_input"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    if !missing.is_empty() {
        eprintln!("Settings to fill in (--set, --config): {}", missing.join(", "));
    }
    eprintln!("Update schedule: {}", schedule_text(&p["default_update_schedule"]));
    high
}

fn schedule_text(s: &Value) -> String {
    match s["strategy"].as_str() {
        Some("manual") => "manual".into(),
        Some("interval") => format!("every {} s", s["interval_seconds"]),
        Some("daily") => format!("daily at {}", s["time"].as_str().unwrap_or("?")),
        _ => "default".into(),
    }
}

fn parse_duration(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mul) = match s.char_indices().last()? {
        (i, 's') => (&s[..i], 1),
        (i, 'm') => (&s[..i], 60),
        (i, 'h') => (&s[..i], 3600),
        (i, 'd') => (&s[..i], 86_400),
        _ => (s, 1),
    };
    num.trim().parse::<u64>().ok().map(|n| n * mul)
}

fn configure(a: &Args) -> Res {
    let id = a.pos.get(1).ok_or("usage: gy connector configure <id> [--config JSON|FILE|-] [--set key=value]... [--schedule manual|interval|daily [--every 5m] [--at HH:MM]]")?;
    let (config, set) = settings(a)?;
    let mut params = json!({"id": id, "config": config, "set": set});
    if let Some(s) = a.opt(&["--schedule"]) {
        params["schedule"] = match s.as_str() {
            "manual" => json!({"strategy": "manual"}),
            "interval" => {
                let every = a.opt(&["--every"]).ok_or("--schedule interval needs --every (e.g. 30m)")?;
                let secs = parse_duration(&every).ok_or_else(|| format!("--every {every}: expected a duration such as 60s, 5m or 1h"))?;
                if secs < 60 {
                    return Err("--every: the minimum is 60s".into());
                }
                json!({"strategy": "interval", "interval_seconds": secs})
            }
            "daily" => json!({"strategy": "daily", "time": a.opt(&["--at"]).ok_or("--schedule daily needs --at HH:MM")?}),
            "default" => json!("default"),
            other => return Err(format!("--schedule {other}: expected manual, interval or daily").into()),
        };
    }
    let r = call(a, "connector.configure", params)?;
    Ok(print(a, &r, |d| {
        println!("{} configured; schedule: {}", d["id"].as_str().unwrap_or(""), schedule_text(&d["update_schedule"]));
        if let Some(p) = d["problem"].as_str() {
            println!("note: {p}");
        }
    }))
}

fn outdated(a: &Args) -> Res {
    let r = call(a, "connector.outdated", json!({}))?;
    Ok(print(a, &r, |v| {
        let ups = v["updates"].as_array().cloned().unwrap_or_default();
        if ups.is_empty() {
            println!("all custom connectors are up to date");
        }
        for u in ups {
            println!("{:<24} {:>10} -> {:<10} {}", u["id"].as_str().unwrap_or(""), u["current"].as_str().unwrap_or(""), u["available"].as_str().unwrap_or(""), origin_text(&u["origin"]));
        }
        for f in v["failures"].as_array().into_iter().flatten() {
            eprintln!("{}: {}", f["id"].as_str().unwrap_or(""), f["message"].as_str().unwrap_or(""));
        }
    }))
}

fn versions(a: &Args) -> Res {
    let id = a.pos.get(1).ok_or("usage: gy connector versions <id>")?;
    let r = call(a, "connector.versions", json!({"id": id}))?;
    Ok(print(a, &r, |v| {
        for x in v["versions"].as_array().into_iter().flatten() {
            let mut notes = Vec::new();
            if x["current"] == true {
                notes.push("installed".to_string());
            }
            if x["update"] == true {
                notes.push("update".to_string());
            }
            if x["compatible"] == false {
                notes.push("needs a newer Gety".to_string());
            }
            if let Some(d) = x["deprecated"].as_str() {
                notes.push(format!("deprecated: {d}"));
            }
            println!("{:<16} {}", x["version"].as_str().unwrap_or(""), notes.join("; "));
        }
    }))
}

fn update(a: &Args) -> Res {
    let id = a.pos.get(1).ok_or("usage: gy connector update <id> [--version v] [--set key=value]... [--yes] [--dry-run]")?;
    let (config, set) = settings(a)?;
    let mut params = json!({"id": id, "config": config, "set": set, "dry_run": true});
    if let Some(v) = a.opt(&["--version"]) {
        params["version"] = json!(v);
    }
    let r = call(a, "connector.update", params.clone())?;
    if r["ok"] != Value::Bool(true) {
        return Ok(print(a, &r, |_| {}));
    }
    let res = &r["result"];
    if res["status"] == "current" {
        return Ok(print(a, &r, |v| println!("{} is current ({})", id, v["version"].as_str().or(v["preview"]["current_version"].as_str()).unwrap_or(""))));
    }
    let p = &res["preview"];
    eprintln!("{id}: {} -> {}", p["current_version"].as_str().unwrap_or(""), p["target_version"].as_str().unwrap_or(""));
    if p["compatible"] == false {
        eprintln!("This version needs a newer Gety");
    }
    if let Some(d) = p["deprecated"].as_str() {
        eprintln!("Deprecated: {d}");
    }
    let resync: Vec<&str> = p["resync"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    if !resync.is_empty() {
        eprintln!("Documents are deleted and synced again ({})", resync.join(", ").replace('_', " "));
    }
    let added = &p["added_permissions"];
    let mut high = false;
    if added["mode_changed"] == true {
        eprintln!("New permissions: FULL ACCESS — the new version runs without a sandbox");
        high = true;
    }
    for k in ["net", "read", "env", "run"] {
        let s = entries(&added[k]);
        if !s.is_empty() {
            eprintln!("New permission {k}: {s}");
            high |= k == "run";
        }
    }
    for (k, label) in [("dropped_fields", "Settings removed"), ("reset_fields", "Settings reset to defaults"), ("needs_input", "Settings to fill in (--set, --config)")] {
        let v: Vec<&str> = p[k].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        if !v.is_empty() {
            eprintln!("{label}: {}", v.join(", "));
        }
    }
    if a.flag("--dry-run") {
        return Ok(print(a, &r, |_| {}));
    }
    if !confirm(a, "Switch versions?", high)? {
        eprintln!("cancelled");
        return Ok(1);
    }
    params["dry_run"] = json!(false);
    params["version"] = p["target_version"].clone();
    let r = call(a, "connector.update", params)?;
    Ok(print(a, &r, |v| {
        println!("{} switched {} -> {}{}", id, v["from"].as_str().unwrap_or(""), v["to"].as_str().unwrap_or(""), if v["resynced"] == true { " (syncing from scratch)" } else { "" });
    }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn durations() {
        assert_eq!(super::parse_duration("60s"), Some(60));
        assert_eq!(super::parse_duration("5m"), Some(300));
        assert_eq!(super::parse_duration("1h"), Some(3600));
        assert_eq!(super::parse_duration("90"), Some(90));
        assert_eq!(super::parse_duration("x"), None);
    }
}
