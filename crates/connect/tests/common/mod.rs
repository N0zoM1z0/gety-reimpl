//! Helpers shared by the integration tests: a host over a temporary
//! profile with a stub extractor and a naive in-memory content index.

#![allow(dead_code)]

use gy_host::plug::{ContentIndex, Extracted, Extractor, Snippet};
use gy_host::{Engine, Parts, Paths};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub struct NoExtractor;
impl Extractor for NoExtractor {
    fn extract(&self, _path: &Path, _ty: gy_catalog::FileType) -> Result<Extracted, String> {
        Err("not used".into())
    }
}

#[derive(Default)]
pub struct MemIndex(Mutex<HashMap<u64, (String, bool)>>);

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

/// A fresh temporary directory.
pub fn temp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gy-connect-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A host over `<base>/profile`.
pub fn engine(base: &Path) -> Arc<Engine> {
    let parts = Parts { extractor: Some(Arc::new(NoExtractor)), content: Some(Arc::new(MemIndex::default())), semantic: None };
    let e = Engine::open(Paths::at(base.join("profile")), parts).unwrap();
    e.start_workers(1);
    e
}

/// The repository root.
pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

/// The sample connector shipped under `tools/connectors/sample`.
pub fn sample_dir() -> PathBuf {
    repo().join("tools/connectors/sample")
}
