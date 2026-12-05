//! `gy dev …` — developer commands working on files directly (no host).
//!
//! ```text
//! gy dev index <folder>... -o <catalog.gycat>       walk folders into a catalog snapshot
//! gy dev title <catalog> <query> [-n N]             title search, human-readable
//! gy dev batch-title <catalog> <queries.txt> [-n N] title search, one JSON line per query
//! gy dev stats <catalog>                            row counts and memory
//! gy dev resync <catalog> [--scan]                  time a re-sync of every directory with the disk
//!                                                   (--scan: children found by scanning the table)
//! gy dev ntfs-check <X:> [--compare DIR] [--journal-test] [--show]
//!                                                   live check of an NTFS volume (Windows, elevated)
//! ```

use gy_catalog::{Catalog, Filter, FilterSettings};
use gy_search::{Scope, title};
use serde_json::json;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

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

pub fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let Some(cmd) = args.first().cloned() else {
        return Err("usage: gy dev index|title|batch-title|stats …".into());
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
            // The host keeps the best 1000.
            let t = Instant::now();
            let top = title::search_top(&cat, query, &Scope::all(), threads(), 1000);
            let top_elapsed = t.elapsed();
            assert!(top.iter().zip(&hits).all(|(a, b)| a == b), "top-k differs from the full ranking");
            eprintln!("{} matches in {elapsed:.2?} (best {} in {top_elapsed:.2?})", hits.len(), top.len());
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
        "resync" => {
            let pos = positional(rest);
            let mut cat = Catalog::load(std::path::Path::new(pos.first().ok_or("usage: gy dev resync <catalog> [--scan]")?))?;
            let scan = rest.iter().any(|a| a == "--scan");
            let filter = Filter::new(FilterSettings::default());
            let t = Instant::now();
            let dirs: Vec<(gy_catalog::EntryId, PathBuf)> = cat.live_ids().filter(|&d| cat.is_dir(d)).map(|d| (d, PathBuf::from(cat.path(d)))).collect();
            let mut index = cat.child_index();
            let mut changes = 0;
            for (d, p) in &dirs {
                if !cat.is_live(*d) || std::path::Path::new(&cat.path(*d)) != p {
                    continue;
                }
                let root = cat.root_of(*d);
                let f = filter.for_root(cat.name(root));
                changes += if scan {
                    gy_fs::sync_dir(&mut cat, *d, p, &f).len()
                } else {
                    let existing: Vec<_> = index.children(*d).iter().copied().filter(|&c| cat.parent(c) == *d && cat.is_live(c)).collect();
                    let n = gy_fs::sync_dir_with(&mut cat, *d, p, &f, existing).len();
                    index.set_epoch(cat.tree_epoch());
                    n
                };
            }
            eprintln!("{} directories, {} rows, {changes} changes in {:.1?}", dirs.len(), cat.len(), t.elapsed());
        }
        "stats" => {
            let pos = positional(rest);
            let cat = Catalog::load(std::path::Path::new(pos.first().ok_or("usage: gy stats <catalog>")?))?;
            let docs = cat.doc_ids().count();
            println!("rows {}  documents {}  memory {} KiB", cat.len(), docs, cat.memory_bytes() / 1024);
        }
        "ntfs-check" => {
            let letter = positional(rest).first().and_then(|v| v.chars().next()).ok_or("usage: gy dev ntfs-check <X:> [--compare DIR] [--journal-test] [--show]")?;
            #[cfg(windows)]
            {
                let report = ntfs_check::run(letter.to_ascii_uppercase(), arg_value(rest, "--compare"), rest.iter().any(|a| a == "--journal-test"), rest.iter().any(|a| a == "--show"))?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            #[cfg(not(windows))]
            {
                let _ = letter;
                return Err("ntfs-check reads an NTFS volume on Windows".into());
            }
        }
        other => return Err(format!("unknown command {other}").into()),
    }
    Ok(())
}

/// `gy dev ntfs-check`: indexes a live NTFS volume from its MFT with the
/// host's code (`gy-ntfs` `VolumeBuilder`), compares the result with a
/// directory walk of one folder, and optionally follows the USN journal
/// through a scripted series of changes in a scratch folder. Read-only
/// except that scratch folder (created and removed in the temp directory,
/// which must be on the volume). Paths are reported only with `--show`.
#[cfg(windows)]
mod ntfs_check {
    use gy_catalog::{Catalog, EntryId};
    use gy_ntfs::mft::MftReader;
    use gy_ntfs::volume::{ApplyStats, VolumeBuilder, VolumeIndex};
    use serde_json::{Value, json};
    use std::collections::HashMap;
    use std::path::Path;
    use std::time::Instant;

    pub fn run(letter: char, compare: Option<String>, journal_test: bool, show: bool) -> Result<Value, Box<dyn std::error::Error>> {
        let t = Instant::now();
        let (file, access) = match gy_ntfs::win::open_volume_direct(letter) {
            Ok(f) => (f, "direct (elevated)"),
            Err(e) => match gy_ntfs::win::broker_open_volume(letter) {
                Ok(f) => (f, "gy-service broker"),
                Err(b) => return Err(format!("cannot open volume {letter}: directly: {e}; through the broker: {b}").into()),
            },
        };
        eprintln!("volume {letter}: opened ({access})");
        let journal = gy_ntfs::win::query_journal(&file)?;
        let mut reader = MftReader::open(&file)?;
        let records = reader.record_count();
        let mut cat = Catalog::new();
        let t_mft = Instant::now();
        let mut b = VolumeBuilder::new(&mut cat, &format!("{letter}:"));
        let summary = reader.for_each(|e| b.add(e))?;
        let mut vi = b.finish();
        vi.journal_id = journal.journal_id;
        vi.next_usn = journal.next_usn;
        let mft_ms = t_mft.elapsed().as_secs_f64() * 1e3;
        let ids: Vec<EntryId> = cat.live_ids().collect();
        let dirs = ids.iter().filter(|&&i| cat.is_dir(i)).count();
        eprintln!("volume {letter}: {} entries ({dirs} folders) from {records} MFT records in {mft_ms:.0} ms", ids.len());
        let mut report = json!({
            "volume": format!("{letter}:"),
            "access": access,
            "journal": {"id": format!("{:#x}", journal.journal_id), "first_usn": journal.first_usn, "next_usn": journal.next_usn},
            "mft": {
                "records": records,
                "scan": format!("{summary:?}"),
                "entries": ids.len(),
                "folders": dirs,
                "files": ids.len() - dirs,
                "documents": cat.doc_ids().count(),
                "build_ms": mft_ms.round(),
                "catalog_kib": cat.memory_bytes() / 1024,
            },
        });
        let compare = compare.unwrap_or_else(|| format!("{letter}:\\Program Files"));
        if Path::new(&compare).is_dir() {
            report["compare"] = compare_walk(&cat, &compare, show);
        } else {
            report["compare"] = json!({"skipped": "no such folder"});
        }
        if journal_test {
            report["journal_test"] = journal_test_run(letter, &file, &mut cat, &mut vi, show);
        }
        report["total_ms"] = json!((t.elapsed().as_secs_f64() * 1e3).round());
        Ok(report)
    }

    /// Every folder and indexed file (a type the catalog keeps) below
    /// `root` by a directory walk (reparse points not followed, unreadable
    /// folders skipped), against the rows the MFT gave for the same paths.
    /// Size differences are counted by kind (no size in the MFT; NTFS
    /// compressed, sparse or reparse-point files, e.g. WOF-compressed).
    fn compare_walk(cat: &Catalog, root: &str, show: bool) -> Value {
        let t = Instant::now();
        let Some(root_id) = cat.find_path(root) else { return json!({"error": "the folder is not in the MFT index"}) };
        let mut from_mft: HashMap<String, (bool, u64, u32)> = HashMap::new();
        for id in cat.live_ids().filter(|&i| i != root_id && cat.is_within(i, root_id)) {
            from_mft.insert(cat.path(id).to_lowercase(), (cat.is_dir(id), cat.size(id), cat.attrs(id).0));
        }
        let (mut walked, mut unreadable, mut other_types) = (0usize, 0usize, 0usize);
        let (mut matched, mut missing, mut size_diff, mut kind_diff) = (0usize, 0usize, 0usize, 0usize);
        let mut missing_links = 0usize;
        let mut size_kinds: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
        let mut examples: Vec<String> = Vec::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut stack = vec![std::path::PathBuf::from(root)];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                unreadable += 1;
                continue;
            };
            for e in rd.flatten() {
                let Ok(ft) = e.file_type() else { continue };
                if ft.is_symlink() {
                    continue; // junctions and symbolic links: not followed
                }
                let p = e.path();
                if !ft.is_dir() && !cat.wants_file(&e.file_name().to_string_lossy()) {
                    other_types += 1;
                    continue;
                }
                walked += 1;
                let key = p.to_string_lossy().to_lowercase();
                let size = if ft.is_dir() { 0 } else { e.metadata().map(|m| m.len()).unwrap_or(0) };
                match from_mft.get(&key) {
                    None => {
                        missing += 1;
                        let links = if ft.is_dir() { None } else { gy_ntfs::win::link_count(&p) };
                        if links.is_some_and(|n| n > 1) {
                            missing_links += 1;
                        }
                        if show && examples.len() < 20 {
                            examples.push(format!("missing in the MFT index ({} links): {}", links.map_or("?".into(), |n| n.to_string()), p.display()));
                        }
                    }
                    Some(&(d, _, _)) if d != ft.is_dir() => kind_diff += 1,
                    Some(&(false, s, attrs)) if s != size => {
                        size_diff += 1;
                        let kind = if s == 0 {
                            "no size in the MFT"
                        } else if attrs & 0x400 != 0 {
                            "reparse point"
                        } else if attrs & 0x800 != 0 {
                            "NTFS compressed"
                        } else if attrs & 0x200 != 0 {
                            "sparse"
                        } else {
                            "other"
                        };
                        *size_kinds.entry(kind).or_default() += 1;
                        if show && examples.len() < 20 {
                            examples.push(format!("size {s} in the MFT, {size} on disk ({kind}, attributes {attrs:#x}): {}", p.display()));
                        }
                    }
                    Some(_) => matched += 1,
                }
                seen.insert(key);
                if ft.is_dir() {
                    stack.push(p);
                }
            }
        }
        let extra = from_mft.keys().filter(|k| !seen.contains(*k)).count();
        let mut v = json!({
            "folder": if show { root.to_string() } else { "(hidden; --show)".into() },
            "walked": walked,
            "other_file_types": other_types,
            "unreadable_folders": unreadable,
            "matched": matched,
            "missing_in_mft": missing,
            "missing_hard_links": missing_links,
            "size_differs": size_diff,
            "size_differs_by_kind": size_kinds,
            "kind_differs": kind_diff,
            "only_in_mft": extra,
            "ms": (t.elapsed().as_secs_f64() * 1e3).round(),
        });
        if show {
            v["examples"] = json!(examples);
        }
        v
    }

    /// Scripted changes in a scratch folder, each followed by reading the
    /// journal and applying it as the host does; checks the index after
    /// every step.
    fn journal_test_run(letter: char, file: &std::fs::File, cat: &mut Catalog, vi: &mut VolumeIndex, show: bool) -> Value {
        let temp = std::env::temp_dir();
        if !temp.to_string_lossy().to_ascii_uppercase().starts_with(&format!("{letter}:")) {
            return json!({"skipped": format!("the temp folder is not on {letter}:")});
        }
        let dir = temp.join(format!("gy-ntfs-check-{}", std::process::id()));
        let path = |p: &Path| p.to_string_lossy().to_string();
        let mut steps = Vec::new();
        let mut stats = ApplyStats::default();
        let mut buf = vec![0u8; 256 << 10];
        let mut drain = |cat: &mut Catalog, vi: &mut VolumeIndex, stats: &mut ApplyStats| -> usize {
            let mut n = 0;
            // The journal is written asynchronously: read until it is quiet.
            for _ in 0..20 {
                let Ok((next, recs)) = gy_ntfs::win::read_journal(file, vi.journal_id, vi.next_usn, false, &mut buf) else { break };
                if recs.is_empty() {
                    if n > 0 {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    continue;
                }
                for r in &recs {
                    let _ = vi.apply(cat, r, stats);
                }
                n += recs.len();
                vi.next_usn = vi.next_usn.max(next);
            }
            n
        };
        // Catch up with everything written since the MFT was read.
        let backlog = drain(cat, vi, &mut stats);
        let a = dir.join("probe.txt");
        let b = dir.join("probe renamed.txt");
        let sub = dir.join("sub");
        let c = sub.join("probe renamed.txt");
        let mut step = |name: &str, op: &dyn Fn() -> std::io::Result<()>, check: &dyn Fn(&Catalog) -> bool, cat: &mut Catalog, vi: &mut VolumeIndex| {
            let t = Instant::now();
            let res = op();
            let n = drain(cat, vi, &mut stats);
            let ok = res.is_ok() && check(cat);
            steps.push(json!({"step": name, "ok": ok, "records": n, "ms": (t.elapsed().as_secs_f64() * 1e3).round(), "error": res.err().map(|e| e.to_string())}));
        };
        let exists = |p: &Path| {
            let p = path(p);
            move |cat: &Catalog| cat.find_path(&p).is_some_and(|i| cat.is_live(i))
        };
        let gone = |p: &Path| {
            let p = path(p);
            move |cat: &Catalog| cat.find_path(&p).is_none_or(|i| !cat.is_live(i))
        };
        let (d1, a1) = (dir.clone(), a.clone());
        step("create folder and file", &move || std::fs::create_dir(&d1).and_then(|_| std::fs::write(&a1, b"budget probe")), &exists(&a), cat, vi);
        let (a2, b2) = (a.clone(), b.clone());
        let (ea, eb) = (gone(&a), exists(&b));
        step("rename", &move || std::fs::rename(&a2, &b2), &move |c| ea(c) && eb(c), cat, vi);
        let (s3, b3, c3) = (sub.clone(), b.clone(), c.clone());
        let (eb3, ec3) = (gone(&b), exists(&c));
        step("move into a new subfolder", &move || std::fs::create_dir(&s3).and_then(|_| std::fs::rename(&b3, &c3)), &move |c| eb3(c) && ec3(c), cat, vi);
        let c4 = c.clone();
        step("modify", &move || std::fs::write(&c4, b"budget probe, longer now"), &exists(&c), cat, vi);
        let c5 = c.clone();
        step("delete file", &move || std::fs::remove_file(&c5), &gone(&c), cat, vi);
        let d6 = dir.clone();
        step("delete folders", &move || std::fs::remove_dir_all(&d6), &gone(&dir), cat, vi);
        let _ = std::fs::remove_dir_all(&dir);
        let ok = steps.iter().all(|s| s["ok"] == true);
        json!({
            "scratch": if show { path(&dir) } else { "(hidden; --show)".into() },
            "backlog_records": backlog,
            "steps": steps,
            "applied": {"created": stats.created, "deleted": stats.deleted, "renamed": stats.renamed, "updated": stats.updated},
            "ok": ok,
        })
    }
}
