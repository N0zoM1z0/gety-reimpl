//! `gy` — developer tool for gety-reimpl components.
//!
//! ```text
//! gy index <folder>... -o <catalog.gycat>       walk folders into a catalog snapshot
//! gy title <catalog> <query> [-n N]             title search, human-readable
//! gy batch-title <catalog> <queries.txt> [-n N] title search, one JSON line per query
//! gy stats <catalog>                            row counts and memory
//! ```

use gy_catalog::{Catalog, Filter, FilterSettings};
use gy_search::{Scope, title};
use serde_json::json;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    if let Err(e) = run() {
        eprintln!("gy: {e}");
        std::process::exit(1);
    }
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8)
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn positional(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
        } else if a == "-o" || a == "-n" {
            skip = true;
        } else if !a.starts_with("--") {
            out.push(a.clone());
        }
    }
    out
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().cloned() else {
        return Err("usage: gy index|title|batch-title|stats …".into());
    };
    let rest = &args[1..];
    let limit: usize = arg_value(rest, "-n").map(|v| v.parse()).transpose()?.unwrap_or(50);
    match cmd.as_str() {
        "index" => {
            let out = PathBuf::from(arg_value(rest, "-o").ok_or("index needs -o <catalog>")?);
            let mut cat = Catalog::new();
            let filter = Filter::new(FilterSettings::default());
            for folder in positional(rest) {
                let t = Instant::now();
                let (_, stats) = gy_fs::scan(&mut cat, std::path::Path::new(&folder), &filter)?;
                eprintln!("{folder}: {stats:?} in {:.1?}", t.elapsed());
            }
            cat.shrink_to_fit();
            cat.save(&out)?;
            eprintln!("{} rows, {} KiB in memory", cat.len(), cat.memory_bytes() / 1024);
        }
        "title" => {
            let pos = positional(rest);
            let [catalog, query] = &pos[..] else { return Err("usage: gy title <catalog> <query>".into()) };
            let cat = Catalog::load(std::path::Path::new(catalog))?;
            let t = Instant::now();
            let hits = title::search(&cat, query, &Scope::all(), threads());
            let elapsed = t.elapsed();
            for h in hits.iter().take(limit) {
                println!("{:>7}  {}", h.score, cat.path(h.id));
            }
            eprintln!("{} matches in {elapsed:.2?}", hits.len());
        }
        "batch-title" => {
            let pos = positional(rest);
            let [catalog, queries] = &pos[..] else { return Err("usage: gy batch-title <catalog> <queries>".into()) };
            let cat = Catalog::load(std::path::Path::new(catalog))?;
            let text = std::fs::read_to_string(queries)?;
            let mut out = std::io::stdout().lock();
            for q in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
                let hits = title::search(&cat, q, &Scope::all(), threads());
                let results: Vec<_> = hits
                    .iter()
                    .take(limit)
                    .map(|h| json!({"title": cat.name(h.id), "path": cat.path(h.id), "score": h.score}))
                    .collect();
                writeln!(out, "{}", json!({"query": q, "total": hits.len(), "results": results}))?;
            }
        }
        "stats" => {
            let pos = positional(rest);
            let cat = Catalog::load(std::path::Path::new(pos.first().ok_or("usage: gy stats <catalog>")?))?;
            let docs = cat.doc_ids().count();
            println!("rows {}  documents {}  memory {} KiB", cat.len(), docs, cat.memory_bytes() / 1024);
        }
        other => return Err(format!("unknown command {other}").into()),
    }
    Ok(())
}
