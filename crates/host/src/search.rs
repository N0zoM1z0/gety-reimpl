//! The search service: runs the title, content and semantic paths over the
//! request's scope, fuses them and renders the reference's response
//! shape (`gety search --json`, REST `/api/v1/search`, MCP `Search`).

use crate::engine::Engine;
use gy_catalog::{Catalog, EntryId};
use gy_search::{Scope, fuse, title};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// Candidates kept per path before fusion.
const PATH_LIMIT: usize = 1000;
/// Documents the semantic path returns at most (the reference uses 30).
const SEMANTIC_K: usize = 30;
/// "Recently updated" tag window.
const RECENT_SECS: u64 = 7 * 24 * 3600;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct SearchParams {
    pub query: String,
    pub limit: Option<usize>,
    pub offset: usize,
    /// `false` disables the semantic path (`--no-semantic-search`).
    pub semantic: Option<bool>,
    /// Connector names or ids.
    pub connectors: Vec<String>,
    pub extensions: Vec<String>,
    /// Any of `title`, `content`, `semantic` (empty = all).
    pub match_scope: Vec<String>,
    /// `default` or `update_time`.
    pub sort_by: Option<String>,
    /// `ascending` or `descending` (default).
    pub sort_order: Option<String>,
    pub update_time_from: Option<String>,
    pub update_time_to: Option<String>,
    pub folders: Vec<String>,
    pub workspace: Option<String>,
}

/// Which custom-connector documents a request may return.
struct CustomScope {
    include: bool,
    /// Allowed custom connector ids (empty = all).
    connectors: Vec<String>,
}

#[derive(Debug)]
pub struct SearchError {
    pub kind: &'static str,
    pub message: String,
}

impl Engine {
    /// Build the scope of a request (workspace sections joined with the
    /// request's own filters).
    fn scope_for(&self, p: &SearchParams, cat: &Catalog) -> Result<(Scope, CustomScope), SearchError> {
        let mut connectors = p.connectors.clone();
        let mut folders = p.folders.clone();
        let mut exts = p.extensions.clone();
        let (mut from, mut to) = (p.update_time_from.clone(), p.update_time_to.clone());
        if let Some(name) = &p.workspace {
            let w = self
                .workspaces()
                .into_iter()
                .find(|w| w.name.eq_ignore_ascii_case(name))
                .ok_or(SearchError { kind: "workspace_not_found", message: format!("no workspace named {name:?}") })?;
            connectors.extend(w.connectors);
            folders.extend(w.folders);
            exts.extend(w.file_extensions);
            if w.updated_from.is_some() || w.updated_to.is_some() {
                (from, to) = (w.updated_from, w.updated_to);
            }
        }
        let mut scope = Scope::default();
        let mut custom = CustomScope { include: folders.iter().all(|f| f.is_empty()), connectors: Vec::new() };
        let sources = self.sources();
        let mut requested = false;
        for c in connectors.iter().flat_map(|c| c.split(',')).map(str::trim).filter(|c| !c.is_empty()) {
            requested = true;
            let Some(s) = sources.iter().find(|s| s.id == c || s.name.eq_ignore_ascii_case(c)) else {
                continue;
            };
            if s.kind == "custom" {
                custom.connectors.push(s.id.clone());
                continue;
            }
            if let Some(r) = gy_fs::find_root(cat, Path::new(&s.path)) {
                scope.roots.push(r);
            }
        }
        if requested && scope.roots.is_empty() {
            scope.empty = true;
        }
        if requested && custom.connectors.is_empty() {
            custom.include = false;
        }
        scope.extensions = exts.iter().flat_map(|e| e.split(',')).map(|e| e.trim().trim_start_matches('.').to_lowercase()).filter(|e| !e.is_empty()).collect();
        let mut any_folder = false;
        for f in folders.iter().filter(|f| !f.is_empty()) {
            any_folder = true;
            if let Some(id) = cat.find_path(f) {
                scope.folders.push(id);
            }
        }
        if any_folder && scope.folders.is_empty() {
            scope.empty = true;
        }
        let off = crate::local_offset_secs(crate::now_unix());
        let parse = |s: &Option<String>, end: bool| -> Result<Option<u64>, SearchError> {
            match s {
                None => Ok(None),
                Some(t) => gy_core::time::parse_iso8601(t, off, end)
                    .map(Some)
                    .ok_or(SearchError { kind: "request_validation_failed", message: format!("not an ISO 8601 date: {t}") }),
            }
        };
        let (f, t) = (parse(&from, false)?, parse(&to, true)?);
        if f.is_some() || t.is_some() {
            scope.updated = Some((f.unwrap_or(0), t.unwrap_or(u64::MAX)));
        }
        Ok((scope, custom))
    }

    pub fn search(&self, p: &SearchParams) -> Result<Value, SearchError> {
        let limit = p.limit.unwrap_or(10).min(1000);
        let scopes: Vec<String> = p.match_scope.iter().flat_map(|s| s.split(',')).map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect();
        let want = |s: &str| scopes.is_empty() || scopes.iter().any(|x| x == s);
        let semantic_requested = p.semantic.unwrap_or(true) && want("semantic") && self.settings.bool("general.semantic.enabled");
        let q = gy_text::Query::parse(&p.query);

        let cat = self.catalog.read().unwrap();
        let (scope, cscope) = self.scope_for(p, &cat)?;
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let titles: Vec<u64> = if want("title") {
            let mut hits: Vec<(u64, i32, u64)> =
                title::search(&cat, &p.query, &scope, threads).into_iter().take(PATH_LIMIT).map(|h| (h.id as u64, h.score, cat.mtime(h.id))).collect();
            if cscope.include {
                hits.extend(self.custom_titles(&p.query, &cscope.connectors, &scope.extensions, scope.updated));
                hits.sort_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)));
            }
            hits.into_iter().take(PATH_LIMIT).map(|h| h.0).collect()
        } else {
            Vec::new()
        };
        let admits = |k: u64| {
            if k & crate::custom::CUSTOM_BIT != 0 {
                return cscope.include && self.custom_admits(k, &cscope.connectors, &scope.extensions, scope.updated);
            }
            let id = k as EntryId;
            (id as usize) < cat.slots() && cat.is_doc(id) && (scope.is_unrestricted() || scope.admits(&cat, id))
        };
        let contents: Vec<u64> = match (&self.content, want("content") && !q.is_empty()) {
            (Some(c), true) => c.search(&q, &admits, PATH_LIMIT).0.into_iter().map(|(k, _)| k).collect(),
            _ => Vec::new(),
        };
        let (semantics, semantic_status) = match &self.semantic {
            Some(s) if semantic_requested && !p.query.trim().is_empty() => {
                if s.ready() {
                    (s.search(&p.query, &admits, SEMANTIC_K).into_iter().map(|(k, _)| k).collect(), "included")
                } else {
                    (Vec::new(), "not_ready")
                }
            }
            Some(_) if semantic_requested => (Vec::new(), "included"),
            _ if !semantic_requested => (Vec::new(), "not_requested"),
            _ => (Vec::new(), "unavailable"),
        };
        let mut fused = fuse(&titles, &contents, &semantics);
        let mtime_of = |k: u64| if k & crate::custom::CUSTOM_BIT != 0 { self.custom_doc(k).map(|d| d.2).unwrap_or(0) } else { cat.mtime(k as EntryId) };
        match (p.sort_by.as_deref(), p.sort_order.as_deref()) {
            (Some("update_time"), Some("ascending")) => fused.sort_by_key(|f| mtime_of(f.key)),
            (Some("update_time"), _) => fused.sort_by_key(|f| std::cmp::Reverse(mtime_of(f.key))),
            (_, Some("ascending")) => fused.reverse(),
            _ => {}
        }
        let total = fused.len();
        let now_ft = gy_core::time::now_filetime();
        let results: Vec<Value> = fused
            .iter()
            .skip(p.offset)
            .take(limit)
            .map(|f| {
                if f.key & crate::custom::CUSTOM_BIT != 0 {
                    return self.render_custom_hit(f.key, &p.query, &q, f.score, f.strategies.0, now_ft);
                }
                self.render_hit(&cat, f.key as EntryId, &p.query, &q, f.score, f.strategies.0, now_ft)
            })
            .collect();
        let summary = crate::keys::hex_of(&crate::keys::sha256(format!("{}{}", p.query, crate::now_rfc3339()).as_bytes()));
        Ok(json!({
            "summary_id": format!("{}-{}-{}-{}-{}", &summary[0..8], &summary[8..12], &summary[12..16], &summary[16..20], &summary[20..32]),
            "total_count": total,
            "offset": p.offset,
            "length": results.len(),
            "semantic_status": semantic_status,
            "results": results,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_hit(&self, cat: &Catalog, id: EntryId, raw: &str, q: &gy_text::Query, score: f64, strategies: u32, now_ft: u64) -> Value {
        let name = cat.name(id);
        let hl: Vec<Value> = title::highlights(name, raw)
            .into_iter()
            .map(|r| json!({"utf16_range": {"start": gy_text::utf16_len(&name[..r.start]), "end": gy_text::utf16_len(&name[..r.end])}}))
            .collect();
        let snippets: Vec<Value> = match &self.content {
            Some(c) if !q.is_empty() => c
                .snippets(id as u64, q, 2)
                .into_iter()
                .map(|s| {
                    json!({
                        "highlighted_text": {"text": s.text, "highlights": s.highlights.iter().map(|h| json!({"utf16_range": {"start": h.start, "end": h.end}})).collect::<Vec<_>>()},
                        "utf16_chars_offset": s.utf16_offset,
                        "utf16_chars_len": s.utf16_len,
                    })
                })
                .collect(),
            _ => Vec::new(),
        };
        let markdown = self.content.as_ref().and_then(|c| c.content(id as u64)).map(|(_, md)| md).unwrap_or(false);
        let source = self.source_of(id);
        let mtime = cat.mtime(id);
        let tags = if now_ft.saturating_sub(mtime) < RECENT_SECS * 10_000_000 { json!([{"type": "recently_updated"}]) } else { Value::Null };
        json!({
            "connector_id": source.as_ref().map(|s| s.id.clone()).unwrap_or_default(),
            "connector_type_key": source.as_ref().map(|s| s.kind.clone()).unwrap_or_else(|| "folder".into()),
            "doc_id": cat.file_ref(id).to_string(),
            "doc_type": cat.doc_type(id),
            "content_format": if markdown { "markdown" } else { "plaintext" },
            "title": {"text": name, "highlights": hl},
            "update_time": gy_core::time::filetime_to_rfc3339(mtime, crate::local_offset_secs(gy_core::time::filetime_to_unix(mtime) as i64)),
            "snippets": snippets,
            "matched_strategies": strategies,
            "match_score": score as f32 as f64,
            "meta_info": {"doc_link": {"type": "file", "data": cat.path(id)}, "tags": tags},
        })
    }

    fn render_custom_hit(&self, key: u64, raw: &str, q: &gy_text::Query, score: f64, strategies: u32, now_ft: u64) -> Value {
        let Some((connector, doc, mtime)) = self.custom_doc(key) else { return Value::Null };
        let hl: Vec<Value> = title::highlights(&doc.title, raw)
            .into_iter()
            .map(|r| json!({"utf16_range": {"start": gy_text::utf16_len(&doc.title[..r.start]), "end": gy_text::utf16_len(&doc.title[..r.end])}}))
            .collect();
        let snippets: Vec<Value> = match &self.content {
            Some(c) if !q.is_empty() => c
                .snippets(key, q, 2)
                .into_iter()
                .map(|s| {
                    json!({
                        "highlighted_text": {"text": s.text, "highlights": s.highlights.iter().map(|h| json!({"utf16_range": {"start": h.start, "end": h.end}})).collect::<Vec<_>>()},
                        "utf16_chars_offset": s.utf16_offset,
                        "utf16_chars_len": s.utf16_len,
                    })
                })
                .collect(),
            _ => Vec::new(),
        };
        let tags = if now_ft.saturating_sub(mtime) < RECENT_SECS * 10_000_000 { json!([{"type": "recently_updated"}]) } else { Value::Null };
        let link = match &doc.url {
            Some(u) => json!({"type": "url", "data": u}),
            None => Value::Null,
        };
        json!({
            "connector_id": connector,
            "connector_type_key": "custom",
            "doc_id": doc.id,
            "doc_type": doc.doc_type,
            "content_format": if doc.markdown { "markdown" } else { "plaintext" },
            "title": {"text": doc.title, "highlights": hl},
            "update_time": gy_core::time::filetime_to_rfc3339(mtime, crate::local_offset_secs(gy_core::time::filetime_to_unix(mtime) as i64)),
            "snippets": snippets,
            "matched_strategies": strategies,
            "match_score": score as f32 as f64,
            "meta_info": {"doc_link": link, "tags": tags},
        })
    }

    /// Resolve `(connector_id, doc_id)` to a catalog row.
    pub fn find_doc(&self, connector: &str, doc: &str) -> Option<EntryId> {
        let s = self.sources().into_iter().find(|s| s.id == connector || s.name.eq_ignore_ascii_case(connector))?;
        let fref: gy_core::FileRef = doc.parse().ok()?;
        let cat = self.catalog.read().unwrap();
        let root = gy_fs::find_root(&cat, Path::new(&s.path))?;
        cat.find_ref(root, fref)
    }

    /// Full document for `doc` / `GetDoc`: content (optionally a page range
    /// or a character offset window) and metadata.
    pub fn get_doc(&self, connector: &str, doc: &str, page_start: Option<usize>, page_end: Option<usize>, offset: Option<usize>) -> Result<Value, SearchError> {
        if let Some(src) = self.sources().into_iter().find(|s| (s.id == connector || s.name.eq_ignore_ascii_case(connector)) && s.kind == "custom") {
            let key = self.custom_key(&src.id, doc).ok_or(SearchError { kind: "resource_not_found", message: format!("no document {doc} in {connector}") })?;
            let (_, d, mtime) = self.custom_doc(key).ok_or(SearchError { kind: "resource_not_found", message: "gone".into() })?;
            let (text, md) = self.content.as_ref().and_then(|c| c.content(key)).unwrap_or_default();
            let body: String = match offset {
                Some(o) => text.chars().skip(o).collect(),
                None => text,
            };
            return Ok(json!({
                "connector_id": src.id, "doc_id": d.id, "title": d.title, "doc_type": d.doc_type,
                "content_format": if md { "markdown" } else { "plaintext" },
                "update_time": gy_core::time::filetime_to_rfc3339(mtime, crate::local_offset_secs(gy_core::time::filetime_to_unix(mtime) as i64)),
                "url": d.url, "metadata": d.metadata, "content": body,
            }));
        }
        let id = self.find_doc(connector, doc).ok_or(SearchError { kind: "resource_not_found", message: format!("no document {doc} in {connector}") })?;
        let cat = self.catalog.read().unwrap();
        let (text, md) = self.content.as_ref().and_then(|c| c.content(id as u64)).unwrap_or_default();
        if page_start.is_some() || page_end.is_some() {
            return Err(SearchError { kind: "unsupported_page_retrieval", message: "this document has no pages".into() });
        }
        let body: String = match offset {
            Some(o) => text.chars().skip(o).collect(),
            None => text,
        };
        let mtime = cat.mtime(id);
        Ok(json!({
            "connector_id": connector,
            "doc_id": doc,
            "title": cat.name(id),
            "doc_type": cat.doc_type(id),
            "content_format": if md { "markdown" } else { "plaintext" },
            "update_time": gy_core::time::filetime_to_rfc3339(mtime, crate::local_offset_secs(gy_core::time::filetime_to_unix(mtime) as i64)),
            "size": cat.size(id),
            "path": cat.path(id),
            "extraction_status": cat.state(id).as_str(),
            "content": body,
        }))
    }
}
