//! Parity with the reference's content ranking on the oracle corpus.
//!
//! Reads `ref-docs.json` (the documents the reference indexed) and
//! `ref-paths.jsonl` (per recorded query, the reference's content-path
//! ranking recovered from its fused scores) from `$GY_ORACLE_DIR`, default
//! `build/oracle` of the main checkout. Skipped when the files are absent
//! (they are not committed).

mod common;

use common::{Json, TempDir};
use gy_fts::{Format, Index};
use gy_text::Query;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;

fn oracle_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("GY_ORACLE_DIR") {
        return d.into();
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().unwrap_or(root);
    // Agent worktrees live in <repo>/.claude/worktrees/<name>; the recorded
    // files stay in the main checkout.
    let s = root.to_string_lossy().to_string();
    match s.find("/.claude/worktrees/") {
        Some(i) => PathBuf::from(&s[..i]).join("build/oracle"),
        None => root.join("build/oracle"),
    }
}

struct Doc {
    iid: u64,
    id: String,
    content: String,
    format: Format,
}

fn load_docs(dir: &std::path::Path) -> Option<Vec<Doc>> {
    let text = std::fs::read_to_string(dir.join("ref-docs.json")).ok()?;
    let v = Json::parse(&text);
    Some(
        v.arr()
            .iter()
            .map(|d| Doc {
                iid: d.get("iid").unwrap().num() as u64,
                id: d.get("id").unwrap().str().to_string(),
                content: d.get("content").unwrap().str().to_string(),
                format: if d.get("format").unwrap().str() == "markdown" { Format::Markdown } else { Format::Plain },
            })
            .collect(),
    )
}

/// Brute-force BM25 straight from the definition (cross-checks the index).
fn brute_force(docs: &[Doc], q: &Query) -> Vec<(u64, f64)> {
    let terms = q.terms();
    let toks: Vec<Vec<String>> = docs.iter().map(|d| gy_text::tokens(&d.content).into_iter().map(|t| t.text).collect()).collect();
    let n = docs.len() as f64;
    let avgdl = toks.iter().map(|t| t.len()).sum::<usize>() as f64 / n;
    let tf = |t: &gy_text::QueryTerm, doc: &[String]| {
        doc.iter().filter(|x| if t.prefix { x.starts_with(t.text.as_str()) } else { **x == t.text }).count() as f64
    };
    let idfs: Vec<f64> = terms
        .iter()
        .map(|t| {
            let hit = toks.iter().filter(|d| tf(t, d) > 0.0).count() as f64;
            let idf = ((n - hit + 0.5) / (hit + 0.5)).ln();
            if idf <= 0.0 { 1e-6 } else { idf }
        })
        .collect();
    let mut out = Vec::new();
    for (d, doc) in docs.iter().zip(&toks) {
        if !q.words.iter().any(|w| w.iter().all(|t| tf(t, doc) > 0.0)) {
            continue;
        }
        let dl = doc.len() as f64;
        let mut score = 0.0;
        for (t, idf) in terms.iter().zip(&idfs) {
            let f = tf(t, doc);
            score += idf * ((f * (1.2 + 1.0)) / (f + 1.2 * (1.0 - 0.75 + 0.75 * dl / avgdl)));
        }
        out.push((d.iid, score));
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out
}

#[test]
fn content_ranking_matches_the_reference() {
    let dir = oracle_dir();
    let Some(docs) = load_docs(&dir) else {
        eprintln!("skipped: no oracle files in {} (set GY_ORACLE_DIR)", dir.display());
        return;
    };
    let paths = std::fs::read_to_string(dir.join("ref-paths.jsonl")).expect("ref-paths.jsonl");
    let id_of: HashMap<u64, &str> = docs.iter().map(|d| (d.iid, d.id.as_str())).collect();

    // Index in two commits (two segments) and reopen: statistics are global.
    let tmp = TempDir::new("parity");
    {
        let idx = Index::open(tmp.path()).unwrap();
        for (i, d) in docs.iter().enumerate() {
            idx.upsert(d.iid, &d.content, d.format).unwrap();
            if i == docs.len() / 2 {
                idx.commit().unwrap();
            }
        }
        idx.commit().unwrap();
    }
    let idx = Index::open(tmp.path()).unwrap();
    assert_eq!(idx.stats().docs, docs.len() as u64);
    assert_eq!(idx.stats().segments, 2);

    let (mut lexical, mut sets_equal) = (0, 0);
    let (mut single, mut single_equal) = (0, 0);
    // Non-empty lexical lists, as counted in docs/reverse-engineering/04-search.md.
    let (mut lists, mut lists_equal, mut multi, mut multi_equal) = (0, 0, 0, 0);
    let mut lexical_lists: HashMap<String, Vec<String>> = HashMap::new();
    let mut semantic_runs_same = (0, 0);
    let mut mismatches = Vec::new();
    for line in paths.lines().filter(|l| !l.trim().is_empty()) {
        let r = Json::parse(line);
        let query = r.get("query").unwrap().str();
        let semantic = r.get("semantic").unwrap().bool();
        if !(r.get("solved").unwrap().bool() && r.get("complete").unwrap().bool()) {
            continue;
        }
        let reference: Vec<&str> = r.get("content").unwrap().arr().iter().map(Json::str).collect();
        let q = Query::parse(query);
        let (hits, total) = idx.search(&q, &|_| true, 0);
        assert_eq!(total, hits.len());
        let ours: Vec<&str> = hits.iter().map(|h| id_of[&h.key]).collect();

        // The index agrees with the definition, score for score.
        let brute = brute_force(&docs, &q);
        assert_eq!(brute.len(), hits.len(), "{query}");
        for (b, h) in brute.iter().zip(&hits) {
            assert_eq!(b.0, h.key, "{query}");
            assert!((b.1 - h.score).abs() < 1e-9, "{query}: {} vs {}", b.1, h.score);
        }
        // Top-k agrees with the full ranking.
        let (top, total3) = idx.search(&q, &|_| true, 3);
        assert_eq!(total3, total);
        assert_eq!(top, hits.iter().take(3).cloned().collect::<Vec<_>>());

        if q.terms().len() == 1 {
            single += 1;
            if ours == reference {
                single_equal += 1;
            } else {
                mismatches.push(format!("single-term order differs: {query:?} (semantic {semantic})"));
            }
        }
        if semantic {
            // The content path does not depend on semantic search.
            if let Some(l) = lexical_lists.get(query) {
                semantic_runs_same.1 += 1;
                semantic_runs_same.0 += (l.iter().map(String::as_str).collect::<Vec<_>>() == reference) as usize;
            }
            continue;
        }
        lexical_lists.insert(query.to_string(), reference.iter().map(|s| s.to_string()).collect());
        lexical += 1;
        let a: BTreeSet<&str> = ours.iter().copied().collect();
        let b: BTreeSet<&str> = reference.iter().copied().collect();
        if a == b {
            sets_equal += 1;
        } else {
            mismatches.push(format!("matching set differs: {query:?}"));
        }
        if reference.is_empty() {
            continue;
        }
        lists += 1;
        lists_equal += (ours == reference) as usize;
        if q.terms().len() > 1 {
            multi += 1;
            multi_equal += (ours == reference) as usize;
            if ours != reference && std::env::var_os("GY_PARITY_VERBOSE").is_some() {
                let score: HashMap<&str, f64> = hits.iter().map(|h| (id_of[&h.key], h.score)).collect();
                let iid: HashMap<&str, u64> = docs.iter().map(|d| (d.id.as_str(), d.iid)).collect();
                eprintln!("{query:?}: reference order with our scores (our rank)");
                for (i, id) in reference.iter().enumerate() {
                    let our_rank = ours.iter().position(|x| x == id).unwrap();
                    let mark = if our_rank == i { "" } else { "  <--" };
                    eprintln!("  {i:2} iid {:4} {:.6} ({our_rank}){mark}", iid[id], score[id]);
                }
            }
        }
    }
    eprintln!("lexical queries with the reference's matching set: {sets_equal}/{lexical}");
    eprintln!("single-term lists in the reference's order (both runs, empty included): {single_equal}/{single}");
    eprintln!(
        "non-empty lexical lists in the reference's order: {lists_equal}/{lists} (single-term {}/{}, multi-term {multi_equal}/{multi})",
        lists_equal - multi_equal,
        lists - multi
    );
    eprintln!("semantic runs with the same content list as the lexical run: {}/{}", semantic_runs_same.0, semantic_runs_same.1);
    for m in &mismatches {
        eprintln!("  {m}");
    }
    assert_eq!(lexical, 41);
    assert_eq!(sets_equal, lexical);
    assert_eq!(single_equal, single);
    assert!(lists_equal >= 25, "only {lists_equal}/{lists} lists in the reference's order");
}
