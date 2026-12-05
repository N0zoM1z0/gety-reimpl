//! Documents of custom (non file-system) sources.
//!
//! A custom connector delivers documents with its own string ids, titles,
//! optional content, a `doc_type` such as `notion:page`, an update time and
//! a link. They are kept per connector in memory and persisted as JSON
//! lines (`data/connectors/<id>/docs.jsonl`, rewritten atomically); their
//! content goes into the same full-text and semantic indexes as files,
//! under keys with [`CUSTOM_BIT`] set, and their titles are matched by the
//! same keyword scorer as file names.

use crate::engine::Engine;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::RwLock;

/// Index keys of custom documents have this bit set (file documents use
/// their catalog row id).
pub const CUSTOM_BIT: u64 = 1 << 62;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomDoc {
    pub id: String,
    pub title: String,
    #[serde(default = "other")]
    pub doc_type: String,
    /// RFC 3339; the ingestion time when absent.
    #[serde(default)]
    pub updated_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default)]
    pub markdown: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub metadata: serde_json::Value,
}

fn other() -> String {
    "other".into()
}

/// One operation of a connector batch.
#[derive(Clone, Debug, PartialEq)]
pub enum CustomOp {
    Upsert(CustomDoc),
    Delete(String),
}

#[derive(Clone, Debug)]
pub(crate) struct Stored {
    pub key: u64,
    pub doc: CustomDoc,
    /// FILETIME of `updated_at`.
    pub mtime: u64,
}

#[derive(Default)]
pub(crate) struct CustomStore {
    /// connector id → doc id → stored doc
    pub by_connector: HashMap<String, HashMap<String, Stored>>,
    pub by_key: HashMap<u64, (String, String)>,
    pub next: u64,
}

impl CustomStore {
    fn dir(base: &std::path::Path, connector: &str) -> PathBuf {
        base.join("connectors").join(connector)
    }

    pub fn load(data: &std::path::Path, connectors: &[String]) -> CustomStore {
        let mut s = CustomStore { next: 1, ..Default::default() };
        for c in connectors {
            let Ok(text) = std::fs::read_to_string(Self::dir(data, c).join("docs.jsonl")) else { continue };
            for line in text.lines() {
                if let Ok(doc) = serde_json::from_str::<CustomDoc>(line) {
                    s.insert(c, doc);
                }
            }
        }
        s
    }

    fn insert(&mut self, connector: &str, doc: CustomDoc) -> u64 {
        let mtime = parse_time(&doc.updated_at);
        let map = self.by_connector.entry(connector.to_string()).or_default();
        let key = match map.get(&doc.id) {
            Some(old) => old.key,
            None => {
                let k = CUSTOM_BIT | self.next;
                self.next += 1;
                k
            }
        };
        self.by_key.insert(key, (connector.to_string(), doc.id.clone()));
        map.insert(doc.id.clone(), Stored { key, doc, mtime });
        key
    }

    fn save(&self, data: &std::path::Path, connector: &str) -> std::io::Result<()> {
        let mut out = String::new();
        if let Some(m) = self.by_connector.get(connector) {
            for s in m.values() {
                // Content lives in the full-text index; keep the record small.
                let mut d = s.doc.clone();
                d.content = None;
                out.push_str(&serde_json::to_string(&d).map_err(std::io::Error::other)?);
                out.push('\n');
            }
        }
        crate::paths::write_atomic(&Self::dir(data, connector).join("docs.jsonl"), out.as_bytes())
    }
}

fn parse_time(s: &str) -> u64 {
    gy_core::time::parse_iso8601(s, 0, false).unwrap_or_else(gy_core::time::now_filetime)
}

pub(crate) type Store = RwLock<CustomStore>;

impl Engine {
    /// Apply a batch of a custom connector: upserts replace documents (and
    /// their content), deletes remove them. Durable once this returns.
    pub fn custom_apply(&self, connector: &str, ops: Vec<CustomOp>) -> std::io::Result<()> {
        let mut store = self.custom.write().unwrap();
        for op in ops {
            match op {
                CustomOp::Upsert(mut doc) => {
                    if doc.updated_at.is_empty() {
                        doc.updated_at = crate::now_rfc3339();
                    }
                    // The host keeps at most 10 MB of each document's content.
                    if let Some(c) = &mut doc.content
                        && c.len() > 10 << 20
                    {
                        let mut end = 10 << 20;
                        while !c.is_char_boundary(end) {
                            end -= 1;
                        }
                        c.truncate(end);
                    }
                    let content = doc.content.clone();
                    let (title, markdown) = (doc.title.clone(), doc.markdown);
                    let key = store.insert(connector, doc);
                    match (&self.content, &content) {
                        (Some(ci), Some(text)) => ci.upsert(key, text, markdown)?,
                        (Some(ci), None) => ci.delete(key)?,
                        _ => {}
                    }
                    if let Some(sem) = &self.semantic {
                        sem.index(key, &title, content.as_deref().unwrap_or(""), true);
                    }
                }
                CustomOp::Delete(id) => {
                    let removed = store.by_connector.get_mut(connector).and_then(|m| m.remove(&id));
                    if let Some(s) = removed {
                        store.by_key.remove(&s.key);
                        if let Some(ci) = &self.content {
                            ci.delete(s.key)?;
                        }
                        if let Some(sem) = &self.semantic {
                            sem.delete(s.key);
                        }
                    }
                }
            }
        }
        store.save(&self.paths.data, connector)?;
        drop(store);
        if let Some(ci) = &self.content {
            ci.commit()?;
        }
        self.bump();
        Ok(())
    }

    /// Drop every document of a custom connector.
    pub fn custom_clear(&self, connector: &str) -> std::io::Result<()> {
        let ids: Vec<String> = self.custom.read().unwrap().by_connector.get(connector).map(|m| m.keys().cloned().collect()).unwrap_or_default();
        self.custom_apply(connector, ids.into_iter().map(CustomOp::Delete).collect())
    }

    pub fn custom_count(&self, connector: &str) -> usize {
        self.custom.read().unwrap().by_connector.get(connector).map(|m| m.len()).unwrap_or(0)
    }

    /// Title matches among custom documents: `(key, keyword score)`.
    pub(crate) fn custom_titles(&self, query: &str, connectors: &[String], exts: &[String], updated: Option<(u64, u64)>) -> Vec<(u64, i32, u64)> {
        let m = gy_matcher::Matcher::new(query, gy_matcher::MatcherKind::Keyword);
        if m.is_empty() {
            return Vec::new();
        }
        let store = self.custom.read().unwrap();
        let mut out = Vec::new();
        for (c, docs) in &store.by_connector {
            if !connectors.is_empty() && !connectors.contains(c) {
                continue;
            }
            for s in docs.values() {
                if !exts.is_empty() && !exts.iter().any(|e| s.doc.doc_type.eq_ignore_ascii_case(&format!("file:{e}"))) {
                    continue;
                }
                if let Some((f, t)) = updated
                    && (s.mtime < f || s.mtime > t)
                {
                    continue;
                }
                if let Some(score) = m.score(&s.doc.title) {
                    out.push((s.key, score, s.mtime));
                }
            }
        }
        out
    }

    /// Stored record of a custom key: (connector id, document, mtime).
    pub(crate) fn custom_doc(&self, key: u64) -> Option<(String, CustomDoc, u64)> {
        let store = self.custom.read().unwrap();
        let (c, id) = store.by_key.get(&key)?;
        let s = store.by_connector.get(c)?.get(id)?;
        Some((c.clone(), s.doc.clone(), s.mtime))
    }

    pub(crate) fn custom_key(&self, connector: &str, doc_id: &str) -> Option<u64> {
        self.custom.read().unwrap().by_connector.get(connector)?.get(doc_id).map(|s| s.key)
    }

    pub(crate) fn custom_admits(&self, key: u64, connectors: &[String], exts: &[String], updated: Option<(u64, u64)>) -> bool {
        let store = self.custom.read().unwrap();
        let Some((c, id)) = store.by_key.get(&key) else { return false };
        if !connectors.is_empty() && !connectors.contains(c) {
            return false;
        }
        let Some(s) = store.by_connector.get(c).and_then(|m| m.get(id)) else { return false };
        if !exts.is_empty() && !exts.iter().any(|e| s.doc.doc_type.eq_ignore_ascii_case(&format!("file:{e}"))) {
            return false;
        }
        updated.is_none_or(|(f, t)| s.mtime >= f && s.mtime <= t)
    }
}
