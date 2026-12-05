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

/// Search parameters: the CLI's names, and (as aliases) the field names of
/// the reference's REST `SearchQuery` body (`semantic_search`,
/// `connector_names_filter`, `file_extensions`, `match_scopes`,
/// `update_time_filter`, `max_snippets`). `null` reads as absent.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct SearchParams {
    pub query: String,
    pub limit: Option<usize>,
    pub offset: usize,
    /// `false` disables the semantic path (`--no-semantic-search`).
    #[serde(alias = "semantic_search")]
    pub semantic: Option<bool>,
    /// Connector names or ids.
    #[serde(alias = "connector_names_filter", deserialize_with = "nullable")]
    pub connectors: Vec<String>,
    #[serde(alias = "file_extensions", deserialize_with = "nullable")]
    pub extensions: Vec<String>,
    /// Any of `title`, `content`, `semantic` (empty = all).
    #[serde(alias = "match_scopes", deserialize_with = "nullable")]
    pub match_scope: Vec<String>,
    /// `default` or `update_time`.
    pub sort_by: Option<String>,
    /// `ascending` or `descending` (default).
    pub sort_order: Option<String>,
    pub update_time_from: Option<String>,
    pub update_time_to: Option<String>,
    /// The REST body's time range, `{from, to}` (also `start`/`end`; ISO
    /// 8601 dates or times): fills `update_time_from`/`_to` when they are
    /// unset. The reference's exact shape is not confirmed.
    pub update_time_filter: Option<Value>,
    #[serde(deserialize_with = "nullable")]
    pub folders: Vec<String>,
    pub workspace: Option<String>,
    /// Snippets per result (default 2, at most 10).
    pub max_snippets: Option<usize>,
    /// Add `facets` (counts per connector, extension and update time) over
    /// all matches.
    pub facets: bool,
}

/// A list that may be `null` (an absent `Option<Vec>` of the reference).
fn nullable<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    Ok(Option::<Vec<String>>::deserialize(d)?.unwrap_or_default())
}

impl SearchParams {
    /// `update_time_from`/`_to`, or the ends of `update_time_filter`.
    fn time_range(&self) -> (Option<String>, Option<String>) {
        let end = |keys: &[&str]| self.update_time_filter.as_ref().and_then(|f| keys.iter().find_map(|k| f.get(*k)?.as_str().map(String::from)));
        (self.update_time_from.clone().or_else(|| end(&["from", "start"])), self.update_time_to.clone().or_else(|| end(&["to", "end"])))
    }
}

/// Per-stage timings of a search, logged when `GY_TRACE` is set.
struct Trace(Option<(std::time::Instant, Vec<(&'static str, std::time::Duration)>)>);

impl Trace {
    fn new() -> Trace {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        Trace((*ON.get_or_init(|| std::env::var_os("GY_TRACE").is_some())).then(|| (std::time::Instant::now(), Vec::new())))
    }
    fn mark(&mut self, stage: &'static str) {
        if let Some((t, v)) = &mut self.0 {
            v.push((stage, t.elapsed()));
        }
    }
    fn finish(&self, query: &str) {
        if let Some((_, v)) = &self.0 {
            let mut last = std::time::Duration::ZERO;
            let parts: Vec<String> = v
                .iter()
                .map(|(s, d)| {
                    let x = format!("{s} {:.2}", (*d - last).as_secs_f64() * 1e3);
                    last = *d;
                    x
                })
                .collect();
            crate::engine::log(&format!("search {query:?}: {} ms", parts.join(", ")));
        }
    }
}

/// One result's ranking data and snippets, ready to render.
struct Hit {
    score: f64,
    strategies: u32,
    snippets: Vec<crate::plug::Snippet>,
    markdown: bool,
    /// Page count of a paged document (0: not paged).
    pages: u32,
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
        let (mut from, mut to) = p.time_range();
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
        let mut trace = Trace::new();
        // The query embedding (a model run) goes on its own thread before
        // the catalog lock is taken, alongside the title and content
        // searches; only the vector scan needs the catalog (its filter).
        let embedding = match &self.semantic {
            Some(s) if semantic_requested && !p.query.trim().is_empty() && s.ready() => {
                let (s, query) = (s.clone(), p.query.clone());
                std::thread::Builder::new().name("gy-query-embed".into()).spawn(move || s.embed_query(&query)).ok()
            }
            _ => None,
        };

        let cat = self.catalog.read().unwrap();
        let (scope, cscope) = self.scope_for(p, &cat)?;
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let titles: Vec<u64> = if want("title") {
            let mut hits: Vec<(u64, i32, u64)> =
                title::search_top(&cat, &p.query, &scope, threads, PATH_LIMIT).into_iter().map(|h| (h.id as u64, h.score, cat.mtime(h.id))).collect();
            if cscope.include {
                hits.extend(self.custom_titles(&p.query, &cscope.connectors, &scope.extensions, scope.updated));
                hits.sort_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)));
            }
            hits.into_iter().take(PATH_LIMIT).map(|h| h.0).collect()
        } else {
            Vec::new()
        };
        trace.mark("title");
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
        trace.mark("content");
        let (semantics, semantic_status) = match &self.semantic {
            Some(s) if semantic_requested && !p.query.trim().is_empty() => {
                if s.ready() {
                    let hits = match embedding.and_then(|h| h.join().ok()).flatten() {
                        Some(v) => s.search_vector(&v, &admits, SEMANTIC_K),
                        None => s.search(&p.query, &admits, SEMANTIC_K),
                    };
                    (hits.into_iter().map(|(k, _)| k).collect(), "included")
                } else {
                    (Vec::new(), "not_ready")
                }
            }
            Some(_) if semantic_requested => (Vec::new(), "included"),
            _ if !semantic_requested => (Vec::new(), "not_requested"),
            _ => (Vec::new(), "unavailable"),
        };
        trace.mark("semantic");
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
        let page: Vec<&gy_search::Fused<u64>> = fused.iter().skip(p.offset).take(limit).collect();
        // Snippets of the whole page in one pass (each stored block read once).
        let file_keys: Vec<u64> = page.iter().map(|f| f.key).filter(|k| k & crate::custom::CUSTOM_BIT == 0).collect();
        let mut snips: std::collections::HashMap<u64, (Vec<crate::plug::Snippet>, bool, u32)> = match &self.content {
            Some(c) if !q.is_empty() => {
                let n = p.max_snippets.unwrap_or(2).min(10);
                file_keys.iter().copied().zip(c.snippets_many(&file_keys, &q, n)).filter_map(|(k, r)| r.map(|r| (k, r))).collect()
            }
            Some(c) => file_keys.iter().copied().zip(c.snippets_many(&file_keys, &q, 0)).filter_map(|(k, r)| r.map(|(_, md, n)| (k, (Vec::new(), md, n)))).collect(),
            None => Default::default(),
        };
        let results: Vec<Value> = page
            .iter()
            .map(|f| {
                if f.key & crate::custom::CUSTOM_BIT != 0 {
                    return self.render_custom_hit(f.key, &p.query, &q, f.score, f.strategies.0, now_ft);
                }
                let (s, md, pages) = snips.remove(&f.key).unwrap_or_default();
                self.render_hit(&cat, f.key as EntryId, &p.query, Hit { score: f.score, strategies: f.strategies.0, snippets: s, markdown: md, pages }, now_ft)
            })
            .collect();
        trace.mark("render");
        let facets = p.facets.then(|| self.facets(&cat, &fused, now_ft));
        trace.finish(&p.query);
        self.searched();
        let summary = crate::keys::hex_of(&crate::keys::sha256(format!("{}{}", p.query, crate::now_rfc3339()).as_bytes()));
        let mut out = json!({
            "summary_id": format!("{}-{}-{}-{}-{}", &summary[0..8], &summary[8..12], &summary[12..16], &summary[16..20], &summary[20..32]),
            "total_count": total,
            "offset": p.offset,
            "length": results.len(),
            "semantic_status": semantic_status,
            "results": results,
        });
        if let Some(f) = facets {
            out["facets"] = f;
        }
        Ok(out)
    }

    /// Match counts per connector, file extension and update-time bucket.
    fn facets(&self, cat: &Catalog, fused: &[gy_search::Fused<u64>], now_ft: u64) -> Value {
        use std::collections::BTreeMap;
        let mut connectors: BTreeMap<String, u64> = BTreeMap::new();
        let mut exts: BTreeMap<String, u64> = BTreeMap::new();
        let mut time: BTreeMap<&'static str, u64> = BTreeMap::new();
        const DAY: u64 = 24 * 3600 * 10_000_000;
        let mut roots: std::collections::HashMap<EntryId, String> = std::collections::HashMap::new();
        for f in fused {
            let (connector, ext, mtime) = if f.key & crate::custom::CUSTOM_BIT != 0 {
                let Some((c, doc, mtime)) = self.custom_doc(f.key) else { continue };
                (c, doc.doc_type.strip_prefix("file:").map(str::to_string), mtime)
            } else {
                let id = f.key as EntryId;
                let root = cat.root_of(id);
                let c = roots.entry(root).or_insert_with(|| self.source_in(cat, id).map(|s| s.id).unwrap_or_default()).clone();
                let name = cat.name(id);
                let ext = name.rsplit_once('.').map(|(_, e)| e.to_lowercase()).filter(|e| !e.is_empty() && !cat.is_dir(id));
                (c, ext, cat.mtime(id))
            };
            *connectors.entry(connector).or_default() += 1;
            if let Some(e) = ext {
                *exts.entry(e).or_default() += 1;
            }
            let age = now_ft.saturating_sub(mtime);
            let bucket = match age {
                a if a < DAY => "past_day",
                a if a < 7 * DAY => "past_week",
                a if a < 30 * DAY => "past_month",
                a if a < 365 * DAY => "past_year",
                _ => "older",
            };
            *time.entry(bucket).or_default() += 1;
        }
        let list = |m: BTreeMap<String, u64>| -> Vec<Value> {
            let mut v: Vec<(String, u64)> = m.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            v.into_iter().map(|(k, n)| json!({"value": k, "count": n})).collect()
        };
        let order = ["past_day", "past_week", "past_month", "past_year", "older"];
        json!({
            "connectors": list(connectors),
            "extensions": list(exts),
            "update_time": order.iter().filter_map(|b| time.get(b).map(|n| json!({"value": b, "count": n}))).collect::<Vec<_>>(),
        })
    }

    fn render_hit(&self, cat: &Catalog, id: EntryId, raw: &str, hit: Hit, now_ft: u64) -> Value {
        let Hit { score, strategies, snippets, markdown, pages } = hit;
        let name = cat.name(id);
        let hl: Vec<Value> = title::highlights(name, raw)
            .into_iter()
            .map(|r| json!({"utf16_range": {"start": gy_text::utf16_len(&name[..r.start]), "end": gy_text::utf16_len(&name[..r.end])}}))
            .collect();
        let snippets: Vec<Value> = match &self.content {
            Some(_) => snippets
                .into_iter()
                .map(|s| {
                    let mut v = json!({
                        "highlighted_text": {"text": s.text, "highlights": s.highlights.iter().map(|h| json!({"utf16_range": {"start": h.start, "end": h.end}})).collect::<Vec<_>>()},
                        "utf16_chars_offset": s.utf16_offset,
                        "utf16_chars_len": s.utf16_len,
                    });
                    if let Some(n) = s.page {
                        v["page_num"] = json!(n);
                    }
                    v
                })
                .collect(),
            _ => Vec::new(),
        };
        let source = self.source_in(cat, id);
        let mtime = cat.mtime(id);
        let tags = if now_ft.saturating_sub(mtime) < RECENT_SECS * 10_000_000 { json!([{"type": "recently_updated"}]) } else { Value::Null };
        let mut v = json!({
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
        });
        // Paged documents (the reference: PDFs) carry their page count.
        if pages > 0 {
            v["total_pages"] = json!(pages);
        }
        v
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
        // Read the text before taking the catalog lock (it may decompress
        // megabytes).
        let (text, md, pages) = self.content.as_ref().and_then(|c| c.content_paged(id as u64)).unwrap_or_default();
        let (text, page_context) = if page_start.is_some() || page_end.is_some() {
            let (scope, ctx) = page_range(&text, &pages, page_start, page_end)?;
            (scope.to_string(), Some(ctx))
        } else {
            (text, None)
        };
        let body: String = match offset {
            Some(o) => text.chars().skip(o).collect(),
            None => text,
        };
        let cat = self.catalog.read().unwrap();
        let mtime = cat.mtime(id);
        let mut v = json!({
            "connector_id": connector,
            "doc_id": doc,
            "title": cat.name(id),
            "doc_type": cat.doc_type(id),
            "content_format": if md { "markdown" } else { "plaintext" },
            "update_time": gy_core::time::filetime_to_rfc3339(mtime, crate::local_offset_secs(gy_core::time::filetime_to_unix(mtime) as i64)),
            "size": cat.size(id),
            "path": cat.path(id),
            "parent_id": cat.file_ref(cat.parent(id)).to_string(),
            "extraction_status": cat.state(id).as_str(),
            "content": body,
        });
        if let Some(ctx) = page_context {
            v["page_context"] = ctx;
        }
        Ok(v)
    }
}

/// Pages `start..=end` (1-based) of a text whose pages start at `pages`,
/// and the reference's `page_context`. A missing start is page 1, a
/// missing end the last page; an end past the last page is clamped to it.
fn page_range<'a>(text: &'a str, pages: &[u32], start: Option<usize>, end: Option<usize>) -> Result<(&'a str, Value), SearchError> {
    let invalid = |m: String| SearchError { kind: "request_validation_failed", message: m };
    if pages.is_empty() {
        return Err(SearchError { kind: "unsupported_page_retrieval", message: "document does not support page-based content retrieval".into() });
    }
    let total = pages.len();
    let (s, e) = (start.unwrap_or(1), end.unwrap_or(total.max(start.unwrap_or(1))));
    if s < 1 || e < 1 {
        return Err(invalid("page_start and page_end must be greater than or equal to 1".into()));
    }
    if e < s {
        return Err(invalid("page_end must be greater than or equal to page_start".into()));
    }
    if s > total {
        return Err(SearchError { kind: "page_out_of_range", message: format!("requested pages {s}-{e} are out of range for this document (total pages: {total})") });
    }
    let actual_end = e.min(total);
    let at = |i: usize| -> usize {
        let b = pages.get(i).map_or(text.len(), |&p| (p as usize).min(text.len()));
        (0..=b).rev().find(|&x| text.is_char_boundary(x)).unwrap_or(0)
    };
    let (a, b) = (at(s - 1), at(actual_end));
    let ctx = json!({
        "requestedStart": start, "requestedEnd": end, "actualStart": s, "actualEnd": actual_end,
        "clamped": actual_end != e, "totalPages": total,
    });
    Ok((&text[a..b.max(a)], ctx))
}

#[cfg(test)]
mod tests {
    use super::page_range;
    use serde_json::json;

    #[test]
    fn page_ranges_follow_the_reference() {
        let text = "one\n\ntwo\n\nthree";
        let pages = [0, 5, 10];
        let get = |s, e| page_range(text, &pages, s, e).map(|(t, c)| (t.to_string(), c)).map_err(|e| e.kind);
        assert_eq!(get(Some(2), Some(2)).unwrap().0, "two\n\n");
        assert_eq!(get(Some(2), None).unwrap().0, "two\n\nthree");
        assert_eq!(get(None, Some(1)).unwrap().0, "one\n\n");
        // An end past the last page is clamped.
        let (t, ctx) = get(Some(3), Some(9)).unwrap();
        assert_eq!(t, "three");
        assert_eq!(ctx, json!({"requestedStart": 3, "requestedEnd": 9, "actualStart": 3, "actualEnd": 3, "clamped": true, "totalPages": 3}));
        assert_eq!(get(Some(4), Some(5)).unwrap_err(), "page_out_of_range");
        assert_eq!(get(Some(0), Some(1)).unwrap_err(), "request_validation_failed");
        assert_eq!(get(Some(2), Some(1)).unwrap_err(), "request_validation_failed");
        assert_eq!(page_range(text, &[], Some(1), None).unwrap_err().kind, "unsupported_page_retrieval");
    }
}
