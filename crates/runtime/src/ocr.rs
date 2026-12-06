//! OCR for the deep extraction pass: the text of images, and of PDF pages
//! without a text layer (scans), with `gy-ocr` and the pinned PP-OCRv5
//! models (downloaded on first use).
//!
//! Recognition runs on the calling thread only — the host's deep worker,
//! at background priority — so OCR never competes with foreground work.
//! The models load on first use and are released after five idle minutes.

use crate::models;
use gy_host::plug::Extracted;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// Release the models after this long without use.
const IDLE_UNLOAD: Duration = Duration::from_secs(300);
/// A failed model download or load is retried after this long.
const RETRY: Duration = Duration::from_secs(600);
/// Largest image file read for OCR.
const MAX_IMAGE_BYTES: u64 = 256 << 20;
/// PDF pages with fewer non-blank characters than this count as scanned.
const SCANNED_PAGE_CHARS: usize = 16;
/// Scanned pages recognised per document at most.
const MAX_SCANNED_PAGES: usize = 300;
/// Rendering of scanned pages.
const PAGE_DPI: f32 = 150.0;
const PAGE_MAX_SIDE: u32 = 2400;

struct Loaded {
    ocr: Arc<gy_ocr::Ocr>,
    last_use: Instant,
}

#[derive(Default)]
struct State {
    loaded: Option<Loaded>,
    failed_at: Option<Instant>,
}

pub struct OcrEngine {
    models: PathBuf,
    state: Arc<Mutex<State>>,
}

impl OcrEngine {
    pub fn new(models: PathBuf) -> OcrEngine {
        OcrEngine { models, state: Arc::new(Mutex::new(State::default())) }
    }

    /// The loaded recogniser, downloading and loading the models if needed.
    fn get(&self) -> Result<Arc<gy_ocr::Ocr>, String> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = &mut st.loaded {
            l.last_use = Instant::now();
            return Ok(l.ocr.clone());
        }
        if st.failed_at.is_some_and(|t| t.elapsed() < RETRY) {
            return Err("the OCR models are not available yet".into());
        }
        let load = || -> Result<gy_ocr::Ocr, String> {
            let det = models::ensure(&self.models, &models::OCR_DET)?;
            let rec = models::ensure(&self.models, &models::OCR_REC)?;
            gy_ocr::Ocr::load(&det.join("inference.onnx"), &rec.join("inference.onnx"), &rec.join("inference.yml"), 1).map_err(|e| e.to_string())
        };
        match load() {
            Ok(ocr) => {
                let ocr = Arc::new(ocr);
                st.loaded = Some(Loaded { ocr: ocr.clone(), last_use: Instant::now() });
                st.failed_at = None;
                drop(st);
                spawn_reaper(Arc::downgrade(&self.state));
                Ok(ocr)
            }
            Err(e) => {
                st.failed_at = Some(Instant::now());
                gy_host::engine::log(&format!("OCR unavailable: {e}"));
                Err(e)
            }
        }
    }

    /// Recognised text of the image at `path`.
    pub fn image_text(&self, path: &Path) -> Result<String, String> {
        let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
        if len > MAX_IMAGE_BYTES {
            return Err(format!("image larger than {} MiB", MAX_IMAGE_BYTES >> 20));
        }
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let img = gy_ocr::decode_image(&bytes).map_err(|e| e.to_string())?;
        drop(bytes);
        let ocr = self.get()?;
        let lines = ocr.recognize(&img).map_err(|e| e.to_string())?;
        Ok(gy_ocr::text_of(&lines))
    }

    /// The PDF's text-layer extraction (`fast`, run only when needed) with
    /// the pages that have no text layer replaced by their recognised text;
    /// `None` when every page has one (nothing to add).
    pub fn pdf_text(&self, path: &Path, opts: &gy_extract::Options, fast: impl FnOnce() -> Result<Extracted, String>) -> Result<Option<Extracted>, String> {
        let pages = gy_extract::textless_pages(path, opts, SCANNED_PAGE_CHARS, MAX_SCANNED_PAGES).map_err(|e| e.to_string())?;
        if pages.is_empty() {
            return Ok(None);
        }
        let fast = fast()?;
        let ocr = self.get()?;
        let mut recognised = std::collections::HashMap::new();
        for p in pages {
            let page = gy_extract::render_page(path, opts, p, PAGE_DPI, PAGE_MAX_SIDE).map_err(|e| e.to_string())?;
            let img = gy_ocr::Image::from_rgb(page.width, page.height, page.rgb).map_err(|e| e.to_string())?;
            let text = gy_ocr::text_of(&ocr.recognize(&img).map_err(|e| e.to_string())?);
            recognised.insert(p as usize, text);
        }
        Ok(Some(splice_pages(&fast, &recognised)))
    }
}

/// Whether a PDF's fast extraction may have a page without a text layer
/// (fewer than `SCANNED_PAGE_CHARS` (16) non-blank characters): pages are
/// joined by separators, so a page's range holds just its own text. A text
/// at the size cap may have lost pages: assume so.
pub fn has_textless_page(fast: &Extracted, max_bytes: usize) -> bool {
    if fast.pages.is_empty() || fast.text.len() + 4096 >= max_bytes {
        return true;
    }
    fast.pages.iter().any(|r| fast.text.get(r.clone()).is_none_or(|t| t.chars().filter(|c| !c.is_whitespace()).take(SCANNED_PAGE_CHARS).count() < SCANNED_PAGE_CHARS))
}

/// Rebuild a page-structured text, replacing the pages (1-based) in
/// `with`; pages are joined by blank lines as gy-extract joins them.
fn splice_pages(fast: &Extracted, with: &std::collections::HashMap<usize, String>) -> Extracted {
    let mut out = Extracted { markdown: fast.markdown, ..Extracted::default() };
    for (i, range) in fast.pages.iter().enumerate() {
        let original = fast.text.get(range.clone()).unwrap_or("");
        let page = match with.get(&(i + 1)) {
            Some(t) if original.trim().is_empty() || t.trim().chars().count() > original.trim().chars().count() => t.trim(),
            _ => original,
        };
        if !page.is_empty() && !out.text.is_empty() {
            out.text.push_str("\n\n");
        }
        let start = out.text.len();
        out.text.push_str(page);
        out.pages.push(start..out.text.len());
    }
    out
}

/// Release the models once they have been idle for [`IDLE_UNLOAD`].
fn spawn_reaper(state: Weak<Mutex<State>>) {
    std::thread::Builder::new()
        .name("gy-ocr-reaper".into())
        .spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(10));
                let Some(state) = state.upgrade() else { return };
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                match &st.loaded {
                    None => return,
                    Some(l) if l.last_use.elapsed() >= IDLE_UNLOAD => {
                        st.loaded = None;
                        drop(st);
                        gy_host::engine::trim_heap();
                        return;
                    }
                    Some(_) => {}
                }
            }
        })
        .ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn textless_pages_are_seen_in_the_fast_text() {
        let full = Extracted { text: "A first page with text.\n\nA second page with text.".into(), markdown: false, pages: vec![0..23, 25..49] };
        assert!(!has_textless_page(&full, 1 << 20));
        // At the size cap pages may be missing.
        assert!(has_textless_page(&full, 64));
        let scanned = Extracted { pages: vec![0..23, 25..25, 25..49], ..full.clone() };
        assert!(has_textless_page(&scanned, 1 << 20));
        let short = Extracted { text: "A first page with text.\n\n- 2 -".into(), markdown: false, pages: vec![0..23, 25..30] };
        assert!(has_textless_page(&short, 1 << 20));
        assert!(has_textless_page(&Extracted::default(), 1 << 20));
    }

    #[test]
    fn scanned_pages_are_spliced_in() {
        // gy-extract joins non-empty pages with one blank line; page 2 is empty.
        let fast = Extracted { text: "Page one text\n\nPage three".into(), markdown: false, pages: vec![0..13, 15..15, 15..25] };
        let mut with = std::collections::HashMap::new();
        with.insert(2, "  scanned words  ".to_string());
        let out = splice_pages(&fast, &with);
        assert_eq!(out.text, "Page one text\n\nscanned words\n\nPage three");
        assert_eq!(&out.text[out.pages[1].clone()], "scanned words");
        assert_eq!(&out.text[out.pages[2].clone()], "Page three");
        // A page with a real text layer keeps it unless OCR found more.
        with.insert(1, "Pa".into());
        assert_eq!(&splice_pages(&fast, &with).text[..13], "Page one text");
    }
}
