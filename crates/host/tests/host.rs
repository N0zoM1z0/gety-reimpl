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
    fn search(&self, q: &gy_text::Query, filter: &(dyn Fn(u64) -> bool + Sync), _limit: usize) -> (Vec<(u64, f64)>, usize) {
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
    assert!(k["result"]["api_key"].as_str().unwrap().starts_with("gy_mcp_"));
    assert_eq!(k["result"]["credential"]["client_type"], "mcp");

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

/// Fast pass: nothing for images; deep pass: "recognised" text. Text
/// files have a deep pass too, wanted only when they mention it, which
/// adds nothing.
struct OcrExtractor;
impl Extractor for OcrExtractor {
    fn extract(&self, path: &Path, ty: gy_catalog::FileType) -> Result<Extracted, String> {
        if ty == gy_catalog::FileType::Image {
            return Ok(Extracted::default());
        }
        TextExtractor.extract(path, ty)
    }
    fn has_deep(&self, ty: gy_catalog::FileType, ocr: bool) -> bool {
        ocr && matches!(ty, gy_catalog::FileType::Image | gy_catalog::FileType::Text)
    }
    fn wants_deep(&self, ty: gy_catalog::FileType, fast: &Extracted) -> bool {
        ty != gy_catalog::FileType::Text || fast.text.contains("deep")
    }
    fn extract_deep(&self, _path: &Path, ty: gy_catalog::FileType) -> Result<Option<Extracted>, String> {
        Ok((ty == gy_catalog::FileType::Image).then(|| Extracted { text: "a nebula over the harbour".into(), ..Default::default() }))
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
    std::fs::write(docs.join("layered.txt"), "a deep layer").unwrap();
    let parts = Parts { extractor: Some(Arc::new(OcrExtractor)), content: Some(Arc::new(MemIndex::default())), semantic: None };
    let e = Engine::open(Paths::at(base.join("profile")), parts).unwrap();
    e.start_workers(1);
    e.dispatch(&json!({"method": "index.pause"}));
    e.add_source(&docs.to_string_lossy(), None).unwrap();
    assert!(e.wait_idle(Duration::from_secs(10)));
    // notes.txt needs no deep pass; the photo and layered.txt wait for it.
    let st = e.dispatch(&json!({"method": "status"}));
    assert_eq!(st["result"]["indexing"]["awaiting_deep"], 2, "{st}");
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
    // A deep pass that adds nothing keeps the fast text.
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "layer", "semantic": false, "match_scope": ["content"]}}));
    assert_eq!(r["result"]["total_count"], 1, "{r}");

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

#[test]
fn timed_pause_survives_restart_and_facets_count_matches() {
    let (e, base, docs) = setup("pause");
    e.add_source(&docs.to_string_lossy(), None).unwrap();
    assert!(e.wait_idle(Duration::from_secs(10)));

    let r = e.dispatch(&json!({"method": "index.pause", "params": {"for": "fortnight"}}));
    assert_eq!(r["error"]["kind"], "request_validation_failed", "{r}");
    let r = e.dispatch(&json!({"method": "index.pause", "params": {"for": "1h"}}));
    assert_eq!(r["result"]["paused"], true, "{r}");
    let st = e.dispatch(&json!({"method": "status"}));
    assert_eq!(st["result"]["indexing"]["paused"], true);
    assert!(st["result"]["indexing"]["paused_until"].as_str().is_some_and(|s| s.len() >= 20), "{st}");

    // Facets over every match, not just the page.
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget", "limit": 1, "facets": true}}));
    let f = &r["result"]["facets"];
    assert_eq!(r["result"]["results"].as_array().unwrap().len(), 1);
    assert_eq!(f["connectors"][0]["count"], 2, "{f}");
    let exts: Vec<&str> = f["extensions"].as_array().unwrap().iter().map(|x| x["value"].as_str().unwrap()).collect();
    assert_eq!(exts, ["md", "txt"], "{f}");
    assert_eq!(f["update_time"][0], json!({"value": "past_day", "count": 2}));
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget"}}));
    assert!(r["result"].get("facets").is_none());

    e.stop();
    drop(e);
    let parts = Parts { extractor: Some(Arc::new(TextExtractor)), content: Some(Arc::new(MemIndex::default())), semantic: None };
    let e = Engine::open(Paths::at(base.join("profile")), parts).unwrap();
    let st = e.dispatch(&json!({"method": "status"}));
    assert_eq!(st["result"]["indexing"]["paused"], true, "{st}");
    e.dispatch(&json!({"method": "index.resume"}));
    let st = e.dispatch(&json!({"method": "status"}));
    assert_eq!(st["result"]["indexing"]["paused"], false);
    assert!(st["result"]["indexing"]["paused_until"].is_null());
    let r = e.dispatch(&json!({"method": "index.boost", "params": {"stop": true}}));
    assert_eq!(r["result"]["boosting"], false);
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}

/// One HTTP/1.1 request on a fresh connection; returns (status, body).
fn http(addr: std::net::SocketAddr, req: &str) -> (u16, Value) {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).unwrap();
    let text = String::from_utf8_lossy(&buf);
    let status = text[9..12].parse().unwrap();
    let body = text.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    (status, serde_json::from_str(body).unwrap_or(Value::Null))
}

#[test]
fn rest_workspaces_reindex_rebuild_and_time_filters() {
    let (e, base, docs) = setup("rest");
    e.add_source(&docs.to_string_lossy(), None).unwrap();
    assert!(e.wait_idle(Duration::from_secs(10)));
    let addr = gy_host::http::serve(e.clone(), 0, false).unwrap();
    let key = e.dispatch(&json!({"method": "api.add", "params": {"name": "t"}}))["result"]["api_key"].as_str().unwrap().to_string();

    // REST: a key is required; search and status work with one.
    let (st, body) = http(addr, "GET /api/v1/search?query=budget HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    assert_eq!((st, &body["ok"], &body["error"], &body["data"]), (401, &json!(false), &json!("UNAUTHORIZED"), &Value::Null), "{body}");
    let (st, body) = http(addr, &format!("GET /api/v1/search?query=budget&ext=txt HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"));
    assert_eq!(st, 200, "{body}");
    assert_eq!((&body["ok"], &body["error"], &body["data"]["total"]), (&json!(true), &Value::Null, &json!(1)), "{body}");
    assert_eq!(body["data"]["results"][0]["title"]["text"], "budget.txt");
    // The reference's POST body (SearchQuery field names), its errors.
    let post = |b: &str| http(addr, &format!("POST /api/v1/search HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()));
    let (st, body) = post(r#"{"query": "budget", "limit": 5, "semantic_search": false, "file_extensions": ["txt"], "connector_names_filter": null, "max_snippets": 1}"#);
    assert_eq!((st, &body["data"]["total"], &body["data"]["semantic_status"]), (200, &json!(1), &json!("not_requested")), "{body}");
    assert_eq!(body["data"]["results"][0]["snippets"].as_array().map(Vec::len), Some(1), "{body}");
    let (st, body) = post(r#"{"query": "budget", "limit": "many"}"#);
    assert_eq!((st, &body["error"]), (400, &json!("REQUEST_VALIDATION_FAILED")), "{body}");
    // A document, the connectors.
    let hit = &post(r#"{"query": "budget"}"#).1["data"]["results"][0];
    let (c, d) = (hit["connector_id"].as_str().unwrap().to_string(), hit["doc_id"].as_str().unwrap().to_string());
    let (st, body) = http(addr, &format!("GET /api/v1/connectors/{c}/docs/{d} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"));
    assert_eq!(st, 200, "{body}");
    assert_eq!((&body["data"]["doc_id"], &body["data"]["doc"]["id"], &body["data"]["doc"]["link"]["type"]), (&json!(d), &json!(d), &json!("file")), "{body}");
    assert!(body["data"]["doc"]["content"].as_str().is_some_and(|t| t.contains("budget")) && body["data"]["doc"]["parent_id"].is_string(), "{body}");
    let (st, body) = http(addr, &format!("GET /api/v1/connectors/{c}/docs/0 HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"));
    assert_eq!((st, &body["error"]), (404, &json!("RESOURCE_NOT_FOUND")), "{body}");
    let (st, body) = http(addr, &format!("GET /api/v1/connectors HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"));
    let first = &body["data"][0];
    assert_eq!((st, &first["connectorTypeKey"], &first["searchableDocCount"]), (200, &json!("folder"), &json!(2)), "{body}");
    assert!(first["totalDocCount"].as_u64() >= Some(3) && first["status"]["state"].is_string(), "{body}");
    let (st, body) = http(addr, &format!("GET /api/v1/status HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"));
    assert_eq!((st, body["data"]["indexing"]["files"].as_u64()), (200, Some(2)), "{body}");

    // Workspaces scope a search by name.
    let sub = docs.join("sub").to_string_lossy().into_owned();
    let r = e.dispatch(&json!({"method": "workspace.add", "params": {"id": "w1", "name": "Sub only", "folders": [sub]}}));
    assert_eq!(r["ok"], true, "{r}");
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget", "workspace": "Sub only"}}));
    assert_eq!(r["result"]["total_count"], 1, "{r}");
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget", "workspace": "nope"}}));
    assert_eq!(r["ok"], false, "{r}");

    // Update-time filters: everything was written just now.
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget", "update_time_to": "2001-01-01"}}));
    assert_eq!(r["result"]["total_count"], 0, "{r}");
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget", "update_time_from": "2001-01-01"}}));
    assert_eq!(r["result"]["total_count"], 2, "{r}");

    // Re-extraction of one document picks up its new text; a rebuild
    // re-reads the whole source.
    let hit = e.dispatch(&json!({"method": "search", "params": {"query": "observatory"}}));
    let doc_id = hit["result"]["results"][0]["doc_id"].as_str().unwrap().to_string();
    std::fs::write(docs.join("sub/budget.txt"), "Quarterly budget for the planetarium.").unwrap();
    let r = e.dispatch(&json!({"method": "doc.reindex", "params": {"connector_id": "folder_1", "doc_id": doc_id}}));
    assert_eq!(r["result"]["accepted"], true, "{r}");
    let mut seen = false;
    for _ in 0..100 {
        std::thread::sleep(Duration::from_millis(50));
        if e.dispatch(&json!({"method": "search", "params": {"query": "planetarium"}}))["result"]["total_count"] == 1 {
            seen = true;
            break;
        }
    }
    assert!(seen, "reindex did not pick up the new text");
    let r = e.dispatch(&json!({"method": "connector.rebuild", "params": {"id": "folder_1"}}));
    assert_eq!(r["result"]["accepted"], true, "{r}");
    assert!(e.wait_idle(Duration::from_secs(10)));
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "budget"}}));
    assert_eq!(r["result"]["total_count"], 2, "{r}");
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}

/// Answers with a fixed consent and records what it was asked.
struct Gate(gy_host::plug::Consent, Mutex<Vec<(String, String)>>);
impl gy_host::plug::SharingGate for Gate {
    fn ask(&self, client: &str, what: &str) -> gy_host::plug::Consent {
        self.1.lock().unwrap().push((client.to_string(), what.to_string()));
        self.0
    }
}

#[test]
fn data_sharing_asks_when_configured() {
    use gy_host::plug::Consent;
    let (e, base, docs) = setup("sharing");
    e.add_source(&docs.to_string_lossy(), None).unwrap();
    assert!(e.wait_idle(Duration::from_secs(10)));
    let addr = gy_host::http::serve(e.clone(), 0, false).unwrap();
    let key = e.dispatch(&json!({"method": "api.add", "params": {"name": "notes-bot"}}))["result"]["api_key"].as_str().unwrap().to_string();
    let search = |q: &str| http(addr, &format!("GET /api/v1/search?query={q} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"));
    let mcp_search = || {
        let r = gy_host::mcp::handle_as(&e, &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "Search", "arguments": {"query": "budget"}}}), "cursor").unwrap();
        (r["result"]["isError"] == true, r["result"]["content"][0]["text"].as_str().unwrap_or("").to_string())
    };

    // Default: always allow, nobody is asked.
    assert_eq!(search("budget").0, 200);
    e.dispatch(&json!({"method": "config.set", "params": {"key": "general.data_sharing_control", "value": "ask_every_time"}}));

    // Nobody to ask: refused with a hint.
    let (st, body) = search("budget");
    assert_eq!((st, body["error"].as_str()), (403, Some("DATA_SHARING_UNAVAILABLE")), "{body}");
    let (is_err, text) = mcp_search();
    assert!(is_err && text.contains("data_sharing_unavailable"), "{text}");
    // Non-data routes stay open.
    let (st, _) = http(addr, &format!("GET /api/v1/status HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"));
    assert_eq!(st, 200);

    let deny = Arc::new(Gate(Consent::Deny, Mutex::new(Vec::new())));
    e.set_sharing_gate(Some(deny.clone()));
    let (st, body) = search("budget");
    assert_eq!((st, body["error"].as_str()), (403, Some("DATA_SHARING_DECLINED")), "{body}");
    assert_eq!(deny.1.lock().unwrap()[0], ("notes-bot".to_string(), "search results for \"budget\"".to_string()));

    let allow = Arc::new(Gate(Consent::Allow, Mutex::new(Vec::new())));
    e.set_sharing_gate(Some(allow.clone()));
    let (st, body) = search("budget");
    assert_eq!((st, body["data"]["total"].as_u64()), (200, Some(2)), "{body}");
    assert!(!mcp_search().0);
    assert_eq!(allow.1.lock().unwrap().last().unwrap().0, "cursor");

    e.set_sharing_gate(Some(Arc::new(Gate(Consent::Cancel, Mutex::new(Vec::new())))));
    assert_eq!(search("budget").1["error"], "DATA_SHARING_CANCELLED");
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn folder_schedules() {
    use gy_host::engine::FolderSchedule as S;
    assert_eq!(S::parse(&json!({"strategy": "manual"})), Ok(S::Manual));
    assert_eq!(S::parse(&json!({"strategy": "interval", "interval_seconds": 5})), Ok(S::Interval(60)));
    assert_eq!(S::parse(&json!({"interval": 600})), Ok(S::Interval(600)));
    assert_eq!(S::parse(&json!({"strategy": "daily", "time": "09:30"})), Ok(S::Daily(9 * 3600 + 1800)));
    assert!(S::parse(&json!({"strategy": "daily", "time": "25:00"})).is_err());
    assert!(S::parse(&json!({})).is_err());
    // Interval: due once the time has passed.
    assert!(!S::Interval(60).due(1000, 1059, 0) && S::Interval(60).due(1000, 1060, 0));
    // Daily at 09:00 UTC+1 (08:00 UTC): day 0 08:00 UTC is t = 28 800.
    let d = S::Daily(9 * 3600);
    assert!(!d.due(0, 28_799, 3600) && d.due(0, 28_800, 3600) && !d.due(28_800, 30_000, 3600));
    assert!(!S::Manual.due(0, i64::MAX / 2, 0));

    // A manually scheduled folder is not watched; a poll catches up.
    let (e, base, docs) = setup("sched");
    e.add_source(&docs.to_string_lossy(), None).unwrap();
    assert!(e.wait_idle(Duration::from_secs(10)));
    let r = e.dispatch(&json!({"method": "connector.configure", "params": {"id": "folder_1", "schedule": {"strategy": "manual"}}}));
    assert_eq!(r["result"]["update_strategy"], "scheduled", "{r}");
    let r = e.dispatch(&json!({"method": "connector.configure", "params": {"id": "folder_1", "config": {"x": 1}}}));
    assert_eq!(r["error"]["kind"], "request_validation_failed", "{r}");
    std::fs::write(docs.join("unwatched note.txt"), "zeppelin").unwrap();
    std::thread::sleep(Duration::from_millis(1500));
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "zeppelin"}}));
    assert_eq!(r["result"]["total_count"], 0, "{r}");
    e.dispatch(&json!({"method": "connector.poll", "params": {"id": "folder_1"}}));
    assert!(e.wait_idle(Duration::from_secs(10)));
    let r = e.dispatch(&json!({"method": "search", "params": {"query": "zeppelin"}}));
    assert_eq!(r["result"]["total_count"], 1, "{r}");
    // Back to watching.
    let r = e.dispatch(&json!({"method": "connector.configure", "params": {"id": "folder_1", "schedule": "default"}}));
    assert_eq!(r["result"]["update_strategy"], "automatic", "{r}");
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}
