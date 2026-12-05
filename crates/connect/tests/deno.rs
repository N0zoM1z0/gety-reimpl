//! End to end with the real Deno: the sample connector under
//! `tools/connectors/sample` installed into a temporary host, polled,
//! searched, continued from its state, denied by the sandbox, cancelled,
//! killed and timed out.
//!
//! Deno (the pinned release) is downloaded once into `re-cache/deno-bin/`
//! (or taken from `GY_DENO`); without network access the tests are skipped.

mod common;

use gy_connect::{Connectors, Options};
use gy_host::Engine;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

const ID: &str = "gy-sample-notes";

fn deno_root() -> Option<PathBuf> {
    let root = common::repo().join("re-cache/deno-bin");
    match gy_connect::deno::ensure_deno(&root, &gy_net::Client::new(), &mut |_| {}) {
        Ok(_) => Some(root),
        Err(e) => {
            eprintln!("skipping: Deno {} is not available ({e})", gy_connect::deno::DENO_VERSION);
            None
        }
    }
}

fn setup(tag: &str, root: PathBuf, idle: Duration, grace: Duration) -> (PathBuf, Arc<Engine>, Arc<Connectors>) {
    let base = common::temp(tag);
    let e = common::engine(&base);
    let opts = Options { deno_root: Some(root), idle_timeout: idle, cancel_grace: grace, ..Default::default() };
    let c = gy_connect::attach(&e, opts);
    (base, e, c)
}

fn call(e: &Engine, method: &str, params: Value) -> Value {
    let r = e.dispatch(&json!({"method": method, "params": params}));
    assert_eq!(r["ok"], true, "{method}: {r}");
    r["result"].clone()
}

fn record(e: &Engine) -> Value {
    e.sources().into_iter().find(|s| s.id == ID).map(|s| s.extra).unwrap_or(Value::Null)
}

fn install(e: &Engine, config: Value) {
    let r = call(e, "connector.install", json!({"path": common::sample_dir(), "config": config}));
    assert_eq!(r["id"], ID, "{r}");
}

#[test]
fn sample_connector_polls_searches_and_continues() {
    let Some(root) = deno_root() else { return };
    let (base, e, c) = setup("e2e", root, Duration::from_secs(120), Duration::from_secs(5));

    // Preview: sandboxed, no grants, nothing to fill in.
    let p = call(&e, "connector.install", json!({"path": common::sample_dir(), "dry_run": true}));
    assert_eq!(p["permissions"]["mode"], "sandbox", "{p}");
    assert_eq!(p["permissions"]["tier"], "offline");
    assert_eq!(p["needs_input"], json!([]));
    assert_eq!(p["origin"]["type"], "local_folder");
    assert_eq!(p["default_update_schedule"], json!({"strategy": "manual"}));
    assert!(e.sources().is_empty(), "a dry run installs nothing");

    install(&e, json!({"topic": "nebula"}));
    assert_eq!(record(&e)["origin"]["path"], common::sample_dir().to_string_lossy().as_ref());

    // First poll: two batches, three upserts and a delete, state committed.
    let r = call(&e, "connector.poll", json!({"id": ID, "wait": true}));
    assert_eq!(r["status"], "done", "{r}");
    assert_eq!((r["upserts"].as_u64(), r["deletes"].as_u64(), &r["state_committed"]), (Some(3), Some(1), &json!(true)));
    assert_eq!(e.custom_count(ID), 2);
    assert_eq!(record(&e)["last_state"], json!({"round": 1}));
    let data = base.join("profile/data/connectors").join(ID).join("data");
    assert_eq!(std::fs::read_to_string(data.join("last-round.txt")).unwrap(), "1");

    let s = call(&e, "search", json!({"query": "nebula", "semantic": false}));
    assert_eq!(s["total_count"], 2, "{s}");
    let hit = &s["results"][0];
    assert_eq!(hit["connector_id"], ID);
    assert_eq!(hit["doc_type"], "sample:note");
    assert!(hit["meta_info"]["doc_link"]["data"].as_str().unwrap().starts_with("https://notes.example/1/"), "{hit}");
    let d = call(&e, "doc.get", json!({"connector_id": ID, "doc_id": "r1-b"}));
    assert!(d["content"].as_str().unwrap().contains("nebula observatory report, round 1"), "{d}");
    assert_eq!(d["content_format"], "markdown");
    let gone = e.dispatch(&json!({"method": "doc.get", "params": {"connector_id": ID, "doc_id": "r1-a"}}));
    assert_eq!(gone["ok"], false, "deleted in the second batch");

    // Second poll continues from the stored state.
    let r = c.poll_blocking(ID);
    assert_eq!(r.status, "done", "{r:?}");
    assert_eq!(e.custom_count(ID), 4);
    assert_eq!(record(&e)["last_state"], json!({"round": 2}));
    call(&e, "doc.get", json!({"connector_id": ID, "doc_id": "r2-c"}));

    let log = std::fs::read_to_string(base.join("profile/logs/connectors").join(format!("{ID}.log"))).unwrap();
    assert!(log.contains("sample poll round 1 about nebula") && log.contains("sample poll round 2 about nebula"), "{log}");

    let show = call(&e, "connector.show", json!({"id": ID}));
    assert_eq!((show["status"].as_str(), show["documents"].as_u64(), &show["has_state"]), (Some("idle"), Some(4), &json!(true)), "{show}");
    assert_eq!(show["last_poll"]["status"], "done");
    let list = call(&e, "connector.list", json!({}));
    assert_eq!(list[0]["documents"], 4, "{list}");

    // The sandbox denies what the manifest does not grant; the state stays.
    call(&e, "connector.configure", json!({"id": ID, "set": {"probe": "read_home"}}));
    let r = c.poll_blocking(ID);
    assert_eq!(r.status, "failed");
    let msg = r.error.unwrap();
    assert!(msg.starts_with("permission denied: read access to") && msg.ends_with("is not granted by the connector's manifest"), "{msg}");
    assert_eq!(record(&e)["last_state"], json!({"round": 2}));
    assert_eq!(record(&e)["failures"], 1);

    // Schedules and settings are validated.
    let bad = e.dispatch(&json!({"method": "connector.configure", "params": {"id": ID, "set": {"probe": "nope"}}}));
    assert_eq!(bad["ok"], false);
    let sched = call(&e, "connector.configure", json!({"id": ID, "schedule": {"strategy": "interval", "interval_seconds": 30}}));
    assert_eq!(sched["update_schedule"], json!({"strategy": "interval", "interval_seconds": 60}));

    // Removing drops the documents and the connector's folders.
    assert_eq!(call(&e, "connector.remove", json!({"id": ID}))["removed"], true);
    assert_eq!(e.custom_count(ID), 0);
    assert!(!base.join("profile/data/connectors").join(ID).join("data").exists());
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn cancel_and_kill() {
    let Some(root) = deno_root() else { return };
    let (base, e, c) = setup("cancel", root, Duration::from_secs(120), Duration::from_secs(1));
    install(&e, json!({"delay_ms": 60_000}));

    // Cooperative: stdin EOF aborts the connector's signal during its pause.
    let bg = {
        let c = c.clone();
        std::thread::spawn(move || c.poll_blocking(ID))
    };
    let t = Instant::now();
    while e.custom_count(ID) < 2 {
        assert!(t.elapsed() < Duration::from_secs(60), "the first batch never arrived");
        std::thread::sleep(Duration::from_millis(20));
    }
    let cancelled_at = Instant::now();
    c.cancel(ID);
    let r = bg.join().unwrap();
    assert_eq!(r.status, "cancelled", "{r:?}");
    assert!(cancelled_at.elapsed() < Duration::from_secs(4), "took {:?}", cancelled_at.elapsed());
    assert_eq!(record(&e)["last_state"], Value::Null, "a cancelled poll commits no state");
    assert_eq!(record(&e)["last_poll"]["status"], "cancelled");
    let log = std::fs::read_to_string(base.join("profile/logs/connectors").join(format!("{ID}.log"))).unwrap();
    assert!(log.contains("sample poll cancelled"), "{log}");

    // A connector that never yields to the event loop is killed after the grace.
    call(&e, "connector.configure", json!({"id": ID, "set": {"probe": "spin", "delay_ms": 0}}));
    call(&e, "connector.rebuild", json!({"id": ID}));
    assert_eq!(e.custom_count(ID), 0);
    let bg = {
        let c = c.clone();
        std::thread::spawn(move || c.poll_blocking(ID))
    };
    let t = Instant::now();
    while e.custom_count(ID) < 2 {
        assert!(t.elapsed() < Duration::from_secs(60), "the first batch never arrived");
        std::thread::sleep(Duration::from_millis(20));
    }
    std::thread::sleep(Duration::from_millis(300));
    let cancelled_at = Instant::now();
    c.cancel(ID);
    let r = bg.join().unwrap();
    assert_eq!(r.status, "cancelled");
    let took = cancelled_at.elapsed();
    assert!(took >= Duration::from_millis(900) && took < Duration::from_secs(5), "took {took:?}");
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn hung_poll_times_out() {
    let Some(root) = deno_root() else { return };
    let (base, e, c) = setup("idle", root, Duration::from_secs(3), Duration::from_secs(1));
    install(&e, json!({"probe": "spin"}));
    let t = Instant::now();
    let r = c.poll_blocking(ID);
    assert_eq!(r.status, "failed", "{r:?}");
    assert!(r.error.as_deref().unwrap().contains("cancelled as hung"), "{r:?}");
    assert!(t.elapsed() < Duration::from_secs(30));
    assert_eq!(record(&e)["last_state"], Value::Null);
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}
