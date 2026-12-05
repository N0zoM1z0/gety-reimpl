//! Assembling a host from the engine crates.
//!
//! [`parts`] picks the extraction, full-text and semantic engines this
//! build has; [`start`] opens a profile and brings up every front door
//! (workers, watchers, CLI socket, REST/MCP server, host record). Both the
//! desktop app and `gy serve` go through here. Custom (Deno) connectors
//! are attached with their scheduler (`gy-connect`).
//!
//! * [`models`] — pinned embedding and OCR models, downloaded on first use;
//! * [`pdfium`] — the pinned PDFium build, fetched for the first PDF;
//! * [`ocr`] — the deep pass for images and scanned PDF pages;
//! * [`power`] — battery detection for the compute governor;
//! * [`assets`] — offline packages of models and runtimes.

pub mod assets;
pub mod models;
pub mod ocr;
pub mod pdfium;
pub mod power;

use gy_host::plug::{ContentIndex, Extracted, Extractor, SemanticIndex, Snippet};
use gy_host::{Engine, Parts, Paths};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Text extraction through `gy-extract`.
struct FileExtractor {
    opts: gy_extract::Options,
    /// Where PDFium is installed on demand (`None` when `GY_PDFIUM` names it).
    pdfium_dir: Option<PathBuf>,
    /// Last install attempt; also serialises concurrent attempts.
    pdfium_tried: std::sync::Mutex<Option<std::time::Instant>>,
    ocr: ocr::OcrEngine,
}

impl FileExtractor {
    /// Install PDFium if it is missing (blocking; other PDF extractions wait
    /// for the same attempt). A failed attempt is retried after ten minutes.
    fn ensure_pdfium(&self) {
        let Some(dir) = &self.pdfium_dir else { return };
        let present = || pdfium::library_in(dir).is_file() || dir.join(pdfium_flat_name()).is_file();
        if present() {
            return;
        }
        let mut last = self.pdfium_tried.lock().unwrap_or_else(|e| e.into_inner());
        if present() || last.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(600)) {
            return;
        }
        *last = Some(std::time::Instant::now());
        if let Err(e) = pdfium::install(dir) {
            gy_host::engine::log(&format!("PDFium is not available: {e}"));
        }
    }
}

fn pdfium_flat_name() -> &'static str {
    match std::env::consts::OS {
        "windows" => "pdfium.dll",
        "macos" => "libpdfium.dylib",
        _ => "libpdfium.so",
    }
}

impl Extractor for FileExtractor {
    /// Images are recognised, and PDFs checked for scanned pages, in the
    /// deep pass when OCR is on for their type.
    fn has_deep(&self, ty: gy_catalog::FileType, ocr: bool) -> bool {
        ocr && matches!(ty, gy_catalog::FileType::Image | gy_catalog::FileType::Pdf)
    }

    fn wants_deep(&self, ty: gy_catalog::FileType, fast: &Extracted) -> bool {
        match ty {
            gy_catalog::FileType::Pdf => ocr::has_textless_page(fast, self.opts.max_bytes),
            _ => true,
        }
    }

    fn extract_deep(&self, path: &Path, ty: gy_catalog::FileType) -> Result<Option<Extracted>, String> {
        match ty {
            gy_catalog::FileType::Image => Ok(Some(Extracted { text: self.ocr.image_text(path)?, ..Extracted::default() })),
            gy_catalog::FileType::Pdf => {
                self.ensure_pdfium();
                self.ocr.pdf_text(path, &self.opts, || self.extract(path, ty))
            }
            _ => self.extract(path, ty).map(Some),
        }
    }

    fn extract(&self, path: &Path, ty: gy_catalog::FileType) -> Result<Extracted, String> {
        if ty == gy_catalog::FileType::Image {
            // Images have no text until OCR runs; they stay searchable by name.
            return Ok(Extracted::default());
        }
        if ty == gy_catalog::FileType::Pdf {
            self.ensure_pdfium();
        }
        let ex = gy_extract::extract_file(path, &self.opts).map_err(|e| e.to_string())?;
        Ok(Extracted {
            markdown: ex.format == gy_extract::ContentFormat::Markdown,
            pages: ex.pages.iter().map(|p| p.range.clone()).collect(),
            text: ex.text,
        })
    }
}

/// Snippet of a document matched by its title only: its first UTF-16
/// units (the reference's leads hold 162).
const LEAD_UNITS: usize = 162;

/// Candidates re-ranked with the proximity bonus.
const PROXIMITY_RERANK: usize = 200;
/// Text of each candidate scanned for the proximity bonus (bytes): enough
/// for any ordinary document, a bounded cost for books.
const PROXIMITY_PREFIX: usize = 32 * 1024;
const PROXIMITY_WEIGHT: f64 = 0.38;
/// Threads reading candidates' text for the proximity re-rank.
const RERANK_THREADS: usize = 4;

/// The full-text index (`gy-fts`) behind the host's content trait.
struct Fts(gy_fts::Index);

fn snippet(s: gy_fts::Snippet) -> Snippet {
    Snippet { text: s.text, utf16_offset: s.utf16_offset, utf16_len: s.utf16_len, highlights: s.highlights, page: s.page }
}

impl ContentIndex for Fts {
    fn upsert(&self, key: u64, text: &str, markdown: bool) -> std::io::Result<()> {
        self.upsert_paged(key, text, markdown, &[])
    }
    fn upsert_paged(&self, key: u64, text: &str, markdown: bool, pages: &[u32]) -> std::io::Result<()> {
        self.0.upsert_paged(key, text, if markdown { gy_fts::Format::Markdown } else { gy_fts::Format::Plain }, pages)
    }
    fn delete(&self, key: u64) -> std::io::Result<()> {
        self.0.delete(key)
    }
    fn commit(&self) -> std::io::Result<()> {
        self.0.commit()
    }
    fn search(&self, q: &gy_text::Query, filter: &(dyn Fn(u64) -> bool + Sync), limit: usize) -> (Vec<(u64, f64)>, usize) {
        let (hits, total) = self.0.search(q, filter, limit);
        let multi: Vec<bool> = hits.iter().map(|h| h.terms >= 2).collect();
        let mut hits: Vec<(u64, f64)> = hits.into_iter().map(|h| (h.key, h.score)).collect();
        // Proximity bonus measured on the reference: documents where m ≥ 2
        // query terms occur close together gain 0.38·(m−1)/gap over their
        // BM25 (a probe with equal-length documents reproduces every
        // two-term ordering with it). Positions are not indexed, so only
        // the best BM25 candidates are re-tokenised and re-ranked, each
        // over its first PROXIMITY_PREFIX bytes.
        if q.terms().len() >= 2 {
            // Only documents holding two or more of the terms can gain.
            let n = hits.len().min(PROXIMITY_RERANK);
            let slots: Vec<usize> = (0..n).filter(|&i| multi[i]).collect();
            let keys: Vec<u64> = slots.iter().map(|&i| hits[i].0).collect();
            let bonus = self.0.map_content_prefixes(&keys, RERANK_THREADS, PROXIMITY_PREFIX, &|text, _, _| match gy_text::min_interval(text, q) {
                (m, Some(gap)) if gap > 0 => PROXIMITY_WEIGHT * (m - 1) as f64 / gap as f64,
                _ => 0.0,
            });
            for (i, b) in slots.into_iter().zip(bonus) {
                hits[i].1 += b.unwrap_or(0.0);
            }
            hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        }
        (hits, total)
    }
    fn snippets(&self, key: u64, q: &gy_text::Query, max: usize) -> Vec<Snippet> {
        self.0
            .snippets(key, q, max)
            .into_iter()
            .map(snippet)
            .collect()
    }
    fn snippets_many(&self, keys: &[u64], q: &gy_text::Query, max: usize) -> Vec<Option<(Vec<Snippet>, bool, u32)>> {
        self.0
            .snippets_many_or_lead(keys, q, max, RERANK_THREADS, LEAD_UNITS)
            .into_iter()
            .map(|r| r.map(|(snips, f, pages)| (snips.into_iter().map(snippet).collect(), matches!(f, gy_fts::Format::Markdown), pages)))
            .collect()
    }
    fn content(&self, key: u64) -> Option<(String, bool)> {
        self.0.content(key).map(|(t, f)| (t, matches!(f, gy_fts::Format::Markdown)))
    }
    fn content_paged(&self, key: u64) -> Option<(String, bool, Vec<u32>)> {
        self.0.content_paged(key).map(|(t, f, p)| (t, matches!(f, gy_fts::Format::Markdown), p))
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

/// Where PDFium is: (library or folder handed to gy-extract, folder to
/// install into).
/// `GY_PDFIUM` wins; otherwise `<data>/runtime/pdfium`, holding either the
/// library itself or an unpacked pdfium-binaries package.
fn pdfium_location(paths: &Paths) -> (Option<PathBuf>, Option<PathBuf>) {
    if let Some(p) = std::env::var_os("GY_PDFIUM") {
        return (Some(p.into()), None);
    }
    let dir = paths.data.join("runtime").join("pdfium");
    let lib = if dir.join(pdfium_flat_name()).is_file() { dir.clone() } else { pdfium::library_in(&dir) };
    (Some(lib), Some(dir))
}

/// Extraction options naming the PDFium this host uses, for PDF viewers;
/// `None` while PDFium is not installed (the first PDF indexed fetches it).
pub fn pdf_options(paths: &Paths) -> Option<gy_extract::Options> {
    let lib = pdfium_location(paths).0?;
    let lib = if lib.is_dir() { lib.join(pdfium_flat_name()) } else { lib };
    lib.is_file().then(|| gy_extract::Options { pdfium: Some(lib), ..gy_extract::Options::default() })
}

/// A sentence encoder on `gy-infer`: runs the ONNX graph and mean-pools
/// `last_hidden_state` unless the graph already outputs a pooled
/// `sentence_embedding` (sentence-transformers exports).
struct OnnxEncoder {
    model: gy_infer::Model,
    dim: usize,
    pooled: bool,
    token_types: bool,
}

impl OnnxEncoder {
    fn load(path: &Path, dim: usize) -> Result<OnnxEncoder, String> {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).clamp(1, 4);
        let model = gy_infer::Model::load_with(path, gy_infer::Options { threads, ..Default::default() }).map_err(|e| format!("{}: {e}", path.display()))?;
        let pooled = model.outputs().iter().any(|o| o.name == "sentence_embedding");
        let token_types = model.inputs().iter().any(|i| i.name == "token_type_ids");
        Ok(OnnxEncoder { model, dim, pooled, token_types })
    }
}

impl gy_semantic::Encoder for OnnxEncoder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, b: &gy_embed::Batch) -> Result<Vec<Vec<f32>>, String> {
        let shape = vec![b.batch, b.seq_len];
        let mut inputs = vec![
            ("input_ids", gy_infer::Tensor::I64 { shape: shape.clone(), data: b.input_ids.clone() }),
            ("attention_mask", gy_infer::Tensor::I64 { shape: shape.clone(), data: b.attention_mask.clone() }),
        ];
        if self.token_types {
            inputs.push(("token_type_ids", gy_infer::Tensor::I64 { shape, data: vec![0; b.batch * b.seq_len] }));
        }
        let out = self.model.run(&inputs).map_err(|e| e.to_string())?;
        let want = if self.pooled { "sentence_embedding" } else { "last_hidden_state" };
        let t = out.into_iter().find(|(n, _)| n == want).map(|(_, t)| t).ok_or_else(|| format!("the model has no {want} output"))?;
        let gy_infer::Tensor::F32 { data, .. } = t else { return Err(format!("{want} is not f32")) };
        if self.pooled {
            Ok(data.chunks(self.dim).map(<[f32]>::to_vec).collect())
        } else {
            Ok(gy_embed::mean_pool_batch(&data, &b.attention_mask, b.batch, b.seq_len, self.dim))
        }
    }
}

/// The embedding model: `general.semantic.model_dir` (a folder with
/// `tokenizer.json` and an ONNX graph, e.g. the reference's installed
/// gety-embed-v0 read in place) or the default multilingual-e5-small,
/// downloaded on first use. Returns (identity, tokenizer, graph, dim).
fn model_files(paths: &Paths, settings: &gy_host::settings::Settings) -> (String, PathBuf, PathBuf, usize) {
    let dir = settings.str("general.semantic.model_dir");
    if !dir.is_empty() {
        let d = PathBuf::from(&dir);
        let graph = ["onnx/model_uint8.onnx", "onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"]
            .iter()
            .map(|p| d.join(p))
            .find(|p| p.is_file())
            .unwrap_or_else(|| d.join("onnx/model.onnx"));
        let dim = std::fs::read(d.join("config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| v["hidden_size"].as_u64())
            .unwrap_or(384) as usize;
        return (format!("dir:{}", graph.display()), d.join("tokenizer.json"), graph, dim);
    }
    let d = paths.models().join(models::E5_SMALL.dir);
    ("multilingual-e5-small@761b726".into(), d.join("tokenizer.json"), d.join("onnx/model_quantized.onnx"), 384)
}

/// Open the vector store for `identity`; a store built with another model
/// or store format is discarded (its vectors are not comparable).
fn open_semantic(paths: &Paths, identity: &str, dim: usize, loader: gy_semantic::Loader) -> std::io::Result<Arc<gy_semantic::Semantic>> {
    let dir = paths.vectors();
    let marker = dir.join("model.txt");
    let identity = format!("{identity}\nstore v{}", gy_vector::VERSION);
    if std::fs::read_to_string(&marker).ok().as_deref() != Some(identity.as_str()) && dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    std::fs::write(&marker, &identity)?;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).clamp(1, 8);
    gy_semantic::Semantic::start(&dir, dim, loader, threads)
}

/// The engines available in this build.
pub fn parts(paths: &Paths) -> std::io::Result<Parts> {
    let (pdfium, pdfium_dir) = pdfium_location(paths);
    let opts = gy_extract::Options { pdfium, ..Default::default() };
    let content: Arc<dyn ContentIndex> = Arc::new(Fts(gy_fts::Index::open(&paths.fts())?));
    let settings = gy_host::settings::Settings::open(&paths.settings());
    let semantic: Option<Arc<dyn SemanticIndex>> = if settings.bool("general.semantic.enabled") {
        let (identity, tok, graph, dim) = model_files(paths, &settings);
        let custom = !settings.str("general.semantic.model_dir").is_empty();
        let models_dir = paths.models();
        let downloading = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let loader: gy_semantic::Loader = Box::new(move || {
            if !custom && !models::present(&models_dir, &models::E5_SMALL) {
                // Fetch the default model in the background; until then the
                // semantic path reports "not ready".
                if !downloading.swap(true, Ordering::SeqCst) {
                    let (m, flag) = (models_dir.clone(), downloading.clone());
                    std::thread::spawn(move || {
                        if let Err(e) = models::ensure(&m, &models::E5_SMALL) {
                            gy_host::engine::log(&format!("embedding model download failed: {e}"));
                        }
                        flag.store(false, Ordering::SeqCst);
                    });
                }
                return Err("the embedding model is being downloaded".into());
            }
            let tokenizer = gy_embed::Tokenizer::from_file(&tok).map_err(|e| format!("{}: {e}", tok.display()))?;
            let encoder = OnnxEncoder::load(&graph, dim)?;
            Ok((tokenizer, Arc::new(encoder) as Arc<dyn gy_semantic::Encoder>))
        });
        Some(open_semantic(paths, &identity, dim, loader)? as Arc<dyn SemanticIndex>)
    } else {
        None
    };
    let extractor = FileExtractor { opts, pdfium_dir, pdfium_tried: std::sync::Mutex::new(None), ocr: ocr::OcrEngine::new(paths.models()) };
    Ok(Parts { extractor: Some(Arc::new(extractor)), content: Some(content), semantic })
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
    start_governor(&engine);
    // Watchers last: setting them up walks the folders (inotify needs a
    // watch per directory), the front doors must not wait for that.
    let e = engine.clone();
    std::thread::Builder::new().name("gy-watch-setup".into()).spawn(move || e.start_watchers())?;
    gy_host::engine::log(&format!("host ready: cli {endpoint}, api {api}, data {}", engine.paths.data.display()));
    Ok(engine)
}

/// The compute governor: AI work (OCR and embeddings) is held on battery
/// power when the user prefers saving it, and while indexing is paused;
/// `boost` (AC power only) lifts the pacing until indexing is complete.
fn start_governor(engine: &Arc<Engine>) {
    let weak = Arc::downgrade(engine);
    std::thread::Builder::new()
        .name("gy-governor".into())
        .spawn(move || {
            loop {
                let Some(e) = weak.upgrade() else { return };
                if e.stopping.load(Ordering::SeqCst) {
                    return;
                }
                let battery = power::on_battery();
                let mut boosting = e.boosting.load(Ordering::SeqCst);
                let sem_pending = e.semantic.as_ref().map_or(0, |s| s.progress().pending);
                let done = e.pending() == 0 && e.pending_deep() == 0 && sem_pending == 0;
                if boosting && (battery || done) {
                    e.boosting.store(false, Ordering::SeqCst);
                    boosting = false;
                }
                let saver = battery && e.settings.bool("general.prefer_battery_saver_enabled");
                e.ai_held.store(saver && !boosting, Ordering::SeqCst);
                if let Some(sem) = &e.semantic {
                    sem.pause(e.ai_paused());
                    sem.set_boost(boosting);
                }
                drop(e);
                std::thread::sleep(std::time::Duration::from_secs(5));
            }
        })
        .ok();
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
