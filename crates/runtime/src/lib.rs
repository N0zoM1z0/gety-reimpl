//! Assembling a host from the engine crates.
//!
//! [`parts`] picks the extraction, full-text and semantic engines this
//! build has; [`start`] opens a profile and brings up every front door
//! (workers, watchers, CLI socket, REST/MCP server, host record). Both the
//! desktop app and `gy serve` go through here. Custom (Deno) connectors
//! are attached with their scheduler (`gy-connect`).

use gy_host::plug::{ContentIndex, Extracted, Extractor, Snippet};
use gy_host::{Engine, Parts, Paths};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Text extraction through `gy-extract`.
struct FileExtractor {
    opts: gy_extract::Options,
}

impl Extractor for FileExtractor {
    fn extract(&self, path: &Path, ty: gy_catalog::FileType) -> Result<Extracted, String> {
        if ty == gy_catalog::FileType::Image {
            // Images have no text until OCR runs; they stay searchable by name.
            return Ok(Extracted::default());
        }
        let ex = gy_extract::extract_file(path, &self.opts).map_err(|e| e.to_string())?;
        Ok(Extracted {
            markdown: ex.format == gy_extract::ContentFormat::Markdown,
            pages: ex.pages.iter().map(|p| p.range.clone()).collect(),
            text: ex.text,
        })
    }
}

/// Candidates re-ranked with the proximity bonus.
const PROXIMITY_RERANK: usize = 200;
const PROXIMITY_WEIGHT: f64 = 0.38;

/// The full-text index (`gy-fts`) behind the host's content trait.
struct Fts(gy_fts::Index);

impl ContentIndex for Fts {
    fn upsert(&self, key: u64, text: &str, markdown: bool) -> std::io::Result<()> {
        self.0.upsert(key, text, if markdown { gy_fts::Format::Markdown } else { gy_fts::Format::Plain })
    }
    fn delete(&self, key: u64) -> std::io::Result<()> {
        self.0.delete(key)
    }
    fn commit(&self) -> std::io::Result<()> {
        self.0.commit()
    }
    fn search(&self, q: &gy_text::Query, filter: &dyn Fn(u64) -> bool, limit: usize) -> (Vec<(u64, f64)>, usize) {
        let (hits, total) = self.0.search(q, filter, limit);
        let mut hits: Vec<(u64, f64)> = hits.into_iter().map(|h| (h.key, h.score)).collect();
        // Proximity bonus measured on the reference: documents where m ≥ 2
        // query terms occur close together gain 0.38·(m−1)/gap over their
        // BM25 (a probe with equal-length documents reproduces every
        // two-term ordering with it). Positions are not indexed, so only
        // the best BM25 candidates are re-tokenised and re-ranked.
        if q.terms().len() >= 2 {
            for h in hits.iter_mut().take(PROXIMITY_RERANK) {
                if let Some((text, _)) = self.0.content(h.0)
                    && let (m, Some(gap)) = gy_text::min_interval(&text, q)
                    && gap > 0
                {
                    h.1 += PROXIMITY_WEIGHT * (m - 1) as f64 / gap as f64;
                }
            }
            hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        }
        (hits, total)
    }
    fn snippets(&self, key: u64, q: &gy_text::Query, max: usize) -> Vec<Snippet> {
        self.0
            .snippets(key, q, max)
            .into_iter()
            .map(|s| Snippet { text: s.text, utf16_offset: s.utf16_offset, utf16_len: s.utf16_len, highlights: s.highlights })
            .collect()
    }
    fn content(&self, key: u64) -> Option<(String, bool)> {
        self.0.content(key).map(|(t, f)| (t, matches!(f, gy_fts::Format::Markdown)))
    }
    fn contains(&self, key: u64) -> bool {
        self.0.contains(key)
    }
    fn maintain(&self) -> std::io::Result<()> {
        self.0.maintain()
    }
    fn stats(&self) -> serde_json::Value {
        let s = self.0.stats();
        serde_json::json!({"docs": s.docs, "tokens": s.tokens, "segments": s.segments, "disk_bytes": s.disk_bytes, "memory_bytes": s.memory_bytes})
    }
}

/// Where a PDFium library may be: `GY_PDFIUM`, next to the executable, or
/// in the profile's runtime folder.
fn pdfium_path(paths: &Paths) -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("GY_PDFIUM") {
        return Some(p.into());
    }
    let dir = paths.data.join("runtime").join("pdfium");
    dir.is_dir().then_some(dir)
}

/// The engines available in this build.
pub fn parts(paths: &Paths) -> std::io::Result<Parts> {
    let opts = gy_extract::Options { pdfium: pdfium_path(paths), ..Default::default() };
    let content: Arc<dyn ContentIndex> = Arc::new(Fts(gy_fts::Index::open(&paths.fts())?));
    Ok(Parts { extractor: Some(Arc::new(FileExtractor { opts })), content: Some(content), semantic: None })
}

/// Open the default profile and run every front door until `gy stop`.
pub fn start(paths: Paths, api_port: Option<u16>, lan: bool) -> std::io::Result<Arc<Engine>> {
    let parts = parts(&paths)?;
    let engine = Engine::open(paths, parts)?;
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).clamp(1, 4);
    engine.start_workers(workers);
    gy_connect::start(&engine, gy_connect::Options::default());
    let endpoint = engine.paths.endpoint();
    gy_host::ipc::serve(engine.clone(), &endpoint)?;
    let port = api_port.unwrap_or_else(|| engine.settings.get("general.api_port").and_then(|v| v.as_u64()).unwrap_or(31226) as u16);
    let lan = lan || engine.settings.bool("general.api_lan_access_enabled");
    let addr = gy_host::http::serve(engine.clone(), port, lan)?;
    let api = format!("http://127.0.0.1:{}/api/v1", addr.port());
    *engine.api_url.lock().unwrap() = Some(api.clone());
    gy_host::ipc::write_host_record(&engine, &endpoint, &api)?;
    // Watchers last: setting them up walks the folders (inotify needs a
    // watch per directory), the front doors must not wait for that.
    let e = engine.clone();
    std::thread::Builder::new().name("gy-watch-setup".into()).spawn(move || e.start_watchers())?;
    gy_host::engine::log(&format!("host ready: cli {endpoint}, api {api}, data {}", engine.paths.data.display()));
    Ok(engine)
}

/// Block until a `host.shutdown` request (or `request_stop`), then save
/// and remove the host record.
pub fn run_until_stopped(engine: &Arc<Engine>) {
    while !engine.stopping.load(Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    engine.stop();
    let _ = std::fs::remove_file(engine.paths.host_record());
}
