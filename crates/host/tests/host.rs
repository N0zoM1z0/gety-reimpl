//! End to end: a folder source with a stub extractor and a naive in-memory
//! content index, searched through the dispatcher and MCP.

use gy_host::plug::{ContentIndex, Extracted, Extractor, Snippet};
use gy_host::{Engine, Parts, Paths};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

struct TextExtractor;
impl Extractor for TextExtractor {
    fn extract(&self, path: &Path, _ty: gy_catalog::FileType) -> Result<Extracted, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        Ok(Extracted { markdown: path.extension().is_some_and(|e| e == "md"), text, pages: Vec::new() })
    }
}

#[derive(Default)]
struct MemIndex(Mutex<HashMap<u64, (String, bool)>>);
impl ContentIndex for MemIndex {
    fn upsert(&self, key: u64, text: &str, md: bool) -> std::io::Result<()> {
        self.0.lock().unwrap().insert(key, (text.to_string(), md));
        Ok(())
    }
    fn delete(&self, key: u64) -> std::io::Result<()> {
        self.0.lock().unwrap().remove(&key);
        Ok(())
    }
    fn commit(&self) -> std::io::Result<()> {
        Ok(())
    }
    fn search(&self, q: &gy_text::Query, filter: &dyn Fn(u64) -> bool, _limit: usize) -> (Vec<(u64, f64)>, usize) {
        let docs = self.0.lock().unwrap();
        let mut hits: Vec<(u64, f64)> = docs
            .iter()
            .filter(|(k, _)| filter(**k))
            .filter_map(|(k, (t, _))| {
                let toks: Vec<String> = gy_text::tokens(t).into_iter().map(|x| x.text).collect();
                let m = |qt: &gy_text::QueryTerm| toks.iter().filter(|x| if qt.prefix { x.starts_with(&qt.text) } else { **x == qt.text }).count();
                let score: usize = q.words.iter().filter(|w| w.iter().all(|t| m(t) > 0)).map(|w| w.iter().map(m).sum::<usize>()).sum();
                (score > 0).then_some((*k, score as f64))
            })
            .collect();
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        let n = hits.len();
        (hits, n)
    }
    fn snippets(&self, key: u64, _q: &gy_text::Query, _max: usize) -> Vec<Snippet> {
        self.0.lock().unwrap().get(&key).map(|(t, _)| vec![Snippet { text: t.chars().take(40).collect(), ..Default::default() }]).unwrap_or_default()
    }
    fn content(&self, key: u64) -> Option<(String, bool)> {
        self.0.lock().unwrap().get(&key).cloned()
    }
    fn contains(&self, key: u64) -> bool {
        self.0.lock().unwrap().contains_key(&key)
    }
}

fn setup(tag: &str) -> (Arc<Engine>, std::path::PathBuf, std::path::PathBuf) {
    let base = std::env::temp_dir().join(format!("gy-host-{tag}-{}", std::process::id()));
    let docs = base.join("docs");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(docs.join("sub")).unwrap();
    std::fs::write(docs.join("galaxy notes.md"), "# Galaxy\nThe galaxy has a quarterly budget.").unwrap();
    std::fs::write(docs.join("sub/budget.txt"), "Quarterly budget report for the observatory.").unwrap();
    std::fs::write(docs.join("main.rs"), "fn main() {}").unwrap();
    let parts = Parts { extractor: Some(Arc::new(TextExtractor)), content: Some(Arc::new(MemIndex::default())), semantic: None };
    let e = Engine::open(Paths::at(base.join("profile")), parts).unwrap();
    e.start_workers(2);
    (e, base, docs)
}

#[test]
fn index_search_rpc_and_mcp() {
    let (e, base, docs) = setup("e2e");
    let r = e.dispatch(&json!({"method": "connector.add", "params": {"path": docs.to_string_lossy(), "name": "Docs"}}));
    assert_eq!(r["ok"], true, "{r}");
    assert!(e.wait_idle(Duration::from_secs(10)));
    let st = e.dispatch(&json!({"method": "status"}));
    assert_eq!(st["result"]["indexing"]["files"], 2, "{st}");

    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget", "semantic": false}}));
    let res = &r["result"]["results"];
    assert_eq!(r["result"]["total_count"], 2, "{r}");
    assert_eq!(res[0]["title"]["text"], "budget.txt"); // title + content beats content only
    assert_eq!(res[0]["matched_strategies"], 3);
    assert!(res[0]["match_score"].as_f64().unwrap() > 2.0); // 2/rank_title + 1/rank_content
    assert_eq!(res[0]["connector_id"], "folder_1");

    // Scopes.
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget", "extensions": ["md"]}}));
    assert_eq!(r["result"]["total_count"], 1);
    let sub = docs.join("sub").to_string_lossy().into_owned();
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget", "folders": [sub]}}));
    assert_eq!(r["result"]["total_count"], 1);
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget", "connectors": ["nope"]}}));
    assert_eq!(r["result"]["total_count"], 0);

    // Document by id.
    let doc_id = res[0]["doc_id"].as_str().unwrap().to_string();
    let r = e.dispatch(&json!({"method": "doc.get", "params": {"connector_id": "folder_1", "doc_id": doc_id}}));
    assert!(r["result"]["content"].as_str().unwrap().contains("observatory"), "{r}");

    // Live change: a new file shows up through the watcher.
    std::fs::write(docs.join("sub/new budget plan.txt"), "budget").unwrap();
    let mut found = false;
    for _ in 0..100 {
        std::thread::sleep(Duration::from_millis(100));
        let r = e.dispatch(&json!({"method": "search", "params": {"query": "plan"}}));
        if r["result"]["total_count"] == 1 {
            found = true;
            break;
        }
    }
    assert!(found, "watcher did not pick up the new file");

    // MCP.
    let init = gy_host::mcp::handle(&e, &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})).unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "gety");
    let list = gy_host::mcp::handle(&e, &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})).unwrap();
    assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 4);
    let call = gy_host::mcp::handle(&e, &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "Search", "arguments": {"query": "observatory"}}})).unwrap();
    let text: Value = serde_json::from_str(call["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(text["total_count"], 1, "{text}");
    assert!(gy_host::mcp::handle(&e, &json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).is_none());

    // Settings and keys.
    assert_eq!(e.dispatch(&json!({"method": "config.set", "params": {"key": "general.ocr.enabled", "value": "false"}}))["ok"], true);
    let k = e.dispatch(&json!({"method": "mcp.add", "params": {"name": "cursor"}}));
    assert!(k["result"]["key"].as_str().unwrap().starts_with("gy_mcp_"));

    // Remove the source: everything goes.
    assert_eq!(e.dispatch(&json!({"method": "connector.remove", "params": {"id": "folder_1"}}))["result"]["removed"], true);
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget"}}));
    assert_eq!(r["result"]["total_count"], 0);
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn restart_keeps_the_index() {
    let (e, base, docs) = setup("restart");
    e.add_source(&docs.to_string_lossy(), None).unwrap();
    assert!(e.wait_idle(Duration::from_secs(10)));
    e.stop();
    drop(e);
    // Reopen with a fresh (empty) content index: documents are re-extracted.
    let parts = Parts { extractor: Some(Arc::new(TextExtractor)), content: Some(Arc::new(MemIndex::default())), semantic: None };
    let e = Engine::open(Paths::at(base.join("profile")), parts).unwrap();
    e.start_workers(1);
    assert!(e.wait_idle(Duration::from_secs(10)));
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "observatory"}}));
    assert_eq!(r["result"]["total_count"], 1, "{r}");
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn custom_connector_documents() {
    let (e, base, _docs) = setup("custom");
    e.add_custom_source("acme-notes", "Acme Notes", json!({"package": "local"})).unwrap();
    e.custom_apply("acme-notes", vec![
        gy_host::CustomOp::Upsert(gy_host::CustomDoc {
            id: "n1".into(), title: "Quarterly planning".into(), doc_type: "acme:note".into(), updated_at: "2026-11-30T10:00:00Z".into(),
            content: Some("Budget for the galaxy observatory".into()), markdown: false, url: Some("https://acme.example/n1".into()), metadata: Value::Null,
        }),
        gy_host::CustomOp::Upsert(gy_host::CustomDoc {
            id: "n2".into(), title: "Other".into(), doc_type: "acme:note".into(), updated_at: String::new(),
            content: Some("nothing".into()), markdown: false, url: None, metadata: Value::Null,
        }),
    ]).unwrap();
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "galaxy"}}));
    assert_eq!(r["result"]["total_count"], 1, "{r}");
    let hit = &r["result"]["results"][0];
    assert_eq!(hit["connector_id"], "acme-notes");
    assert_eq!(hit["doc_id"], "n1");
    assert_eq!(hit["meta_info"]["doc_link"]["data"], "https://acme.example/n1");
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "quarterly", "connectors": ["Acme Notes"]}}));
    assert_eq!(r["result"]["results"][0]["matched_strategies"], 1, "{r}");
    let r = e.dispatch(&json!({"method": "doc.get", "params": {"connector_id": "acme-notes", "doc_id": "n1"}}));
    assert_eq!(r["result"]["content"], "Budget for the galaxy observatory");
    e.custom_apply("acme-notes", vec![gy_host::CustomOp::Delete("n1".into())]).unwrap();
    assert_eq!(e.dispatch(&json!({"method": "search", "params": {"query": "galaxy"}}))["result"]["total_count"], 0);
    assert_eq!(e.custom_count("acme-notes"), 1);
    e.stop();
    drop(e);
    // Persisted across restarts.
    let parts = Parts { extractor: Some(Arc::new(TextExtractor)), content: Some(Arc::new(MemIndex::default())), semantic: None };
    let e = Engine::open(Paths::at(base.join("profile")), parts).unwrap();
    assert_eq!(e.custom_count("acme-notes"), 1);
    assert_eq!(e.dispatch(&json!({"method": "connector.remove", "params": {"id": "acme-notes"}}))["result"]["removed"], true);
    assert_eq!(e.custom_count("acme-notes"), 0);
    let _ = std::fs::remove_dir_all(base);
}

/// Fast pass: nothing for images; deep pass: "recognised" text.
struct OcrExtractor;
impl Extractor for OcrExtractor {
    fn extract(&self, path: &Path, ty: gy_catalog::FileType) -> Result<Extracted, String> {
        if ty == gy_catalog::FileType::Image {
            return Ok(Extracted::default());
        }
        TextExtractor.extract(path, ty)
    }
    fn has_deep(&self, ty: gy_catalog::FileType, ocr: bool) -> bool {
        ocr && ty == gy_catalog::FileType::Image
    }
    fn extract_deep(&self, _path: &Path, _ty: gy_catalog::FileType) -> Result<Extracted, String> {
        Ok(Extracted { text: "a nebula over the harbour".into(), ..Default::default() })
    }
}

#[test]
fn deep_pass_waits_for_resume_and_adds_text() {
    let base = std::env::temp_dir().join(format!("gy-host-deep-{}", std::process::id()));
    let docs = base.join("docs");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&docs).unwrap();
    std::fs::write(docs.join("photo.png"), b"not really a png").unwrap();
    std::fs::write(docs.join("notes.txt"), "plain notes").unwrap();
    let parts = Parts { extractor: Some(Arc::new(OcrExtractor)), content: Some(Arc::new(MemIndex::default())), semantic: None };
    let e = Engine::open(Paths::at(base.join("profile")), parts).unwrap();
    e.start_workers(1);
    e.dispatch(&json!({"method": "index.pause"}));
    e.add_source(&docs.to_string_lossy(), None).unwrap();
    assert!(e.wait_idle(Duration::from_secs(10)));
    let st = e.dispatch(&json!({"method": "status"}));
    assert_eq!(st["result"]["indexing"]["awaiting_deep"], 1, "{st}");
    assert_eq!(st["result"]["indexing"]["complete"], false);
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "nebula", "semantic": false}}));
    assert_eq!(r["result"]["total_count"], 0, "{r}");

    e.dispatch(&json!({"method": "index.resume"}));
    assert!(e.wait_idle(Duration::from_secs(10)));
    let st = e.dispatch(&json!({"method": "status"}));
    assert_eq!(st["result"]["indexing"]["awaiting_deep"], 0, "{st}");
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "nebula", "semantic": false}}));
    assert_eq!(r["result"]["total_count"], 1, "{r}");
    assert_eq!(r["result"]["results"][0]["title"]["text"], "photo.png");

    // Switching OCR off leaves finished documents alone and stops queueing.
    e.dispatch(&json!({"method": "config.set", "params": {"key": "general.ocr.enabled", "value": "false"}}));
    std::fs::write(docs.join("second.png"), b"x").unwrap();
    e.resync_source(&e.sources()[0]);
    assert!(e.wait_idle(Duration::from_secs(10)));
    let st = e.dispatch(&json!({"method": "status"}));
    assert_eq!(st["result"]["indexing"]["awaiting_deep"], 0, "{st}");
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "nebula", "semantic": false}}));
    assert_eq!(r["result"]["total_count"], 1, "{r}");
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}
