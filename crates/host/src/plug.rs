//! The engines the host drives, as traits: text extraction, the full-text
//! index and the semantic index. The application wires the real crates in
//! (`gy-extract`, `gy-fts`, `gy-embed`/`gy-vector`); tests use small
//! in-memory versions. Keeping them behind traits lets the host run with a
//! subset (no semantic index on a machine without the model, say).

use gy_catalog::FileType;
use std::path::Path;

/// Extracted text of a document.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Extracted {
    pub text: String,
    pub markdown: bool,
    /// Byte ranges of pages (PDF pages, slides), in order.
    pub pages: Vec<std::ops::Range<usize>>,
}

impl Extracted {
    /// Byte offsets where the pages start (empty: not paged).
    pub fn page_starts(&self) -> Vec<u32> {
        self.pages.iter().map(|p| p.start.min(u32::MAX as usize) as u32).collect()
    }
}

pub trait Extractor: Send + Sync {
    /// Extract `path` of type `ty` (the fast pass). `Err` marks the
    /// document failed.
    fn extract(&self, path: &Path, ty: FileType) -> Result<Extracted, String>;
    /// Whether documents of `ty` get a deep pass (OCR) after the fast one;
    /// `ocr` says whether recognition is switched on for the type.
    fn has_deep(&self, ty: FileType, ocr: bool) -> bool {
        let _ = (ty, ocr);
        false
    }
    /// Whether the fast pass's result `fast` leaves work for the deep pass
    /// (a PDF whose every page has a text layer does not); asked only when
    /// [`has_deep`](Self::has_deep) is true.
    fn wants_deep(&self, ty: FileType, fast: &Extracted) -> bool {
        let _ = (ty, fast);
        true
    }
    /// The deep pass: the document's whole text, recognised text included;
    /// `None` when it adds nothing to the fast pass's text (the index and
    /// vectors are then left as they are). Runs on a low-priority worker
    /// that pauses with AI indexing.
    fn extract_deep(&self, path: &Path, ty: FileType) -> Result<Option<Extracted>, String> {
        self.extract(path, ty).map(Some)
    }
}

/// A snippet as the reference reports it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snippet {
    pub text: String,
    pub utf16_offset: usize,
    pub utf16_len: usize,
    /// UTF-16 ranges relative to `text`.
    pub highlights: Vec<std::ops::Range<usize>>,
    /// The 1-based page of the first highlight, for paged documents.
    pub page: Option<u32>,
}

pub trait ContentIndex: Send + Sync {
    fn upsert(&self, key: u64, text: &str, markdown: bool) -> std::io::Result<()>;
    /// [`upsert`](Self::upsert) with the byte offsets where the document's
    /// pages start (empty: not paged).
    fn upsert_paged(&self, key: u64, text: &str, markdown: bool, pages: &[u32]) -> std::io::Result<()> {
        let _ = pages;
        self.upsert(key, text, markdown)
    }
    fn delete(&self, key: u64) -> std::io::Result<()>;
    fn commit(&self) -> std::io::Result<()>;
    /// Ranked matches (best first, at most `limit`, 0 = all) and the total count.
    fn search(&self, q: &gy_text::Query, filter: &(dyn Fn(u64) -> bool + Sync), limit: usize) -> (Vec<(u64, f64)>, usize);
    fn snippets(&self, key: u64, q: &gy_text::Query, max: usize) -> Vec<Snippet>;
    /// Snippets, the Markdown flag and the page count (0: not paged) of
    /// several documents (a page of results); `None` for documents without
    /// stored text. A document with no matching window (matched by its
    /// title) may get the start of its text as a snippet without
    /// highlights, as the reference shows.
    fn snippets_many(&self, keys: &[u64], q: &gy_text::Query, max: usize) -> Vec<Option<(Vec<Snippet>, bool, u32)>> {
        keys.iter().map(|&k| self.content(k).map(|(_, md)| (self.snippets(k, q, max), md, 0))).collect()
    }
    /// Stored text and whether it is Markdown.
    fn content(&self, key: u64) -> Option<(String, bool)>;
    /// Stored text, whether it is Markdown, and the page starts.
    fn content_paged(&self, key: u64) -> Option<(String, bool, Vec<u32>)> {
        self.content(key).map(|(t, md)| (t, md, Vec::new()))
    }
    fn contains(&self, key: u64) -> bool;
    fn maintain(&self) -> std::io::Result<()> {
        Ok(())
    }
    fn stats(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
}

/// Progress of the semantic index.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SemanticProgress {
    pub done: u64,
    pub pending: u64,
}

/// Reads a document's stored text by key (the content index).
pub type TextSource = std::sync::Arc<dyn Fn(u64) -> Option<String> + Send + Sync>;

pub trait SemanticIndex: Send + Sync {
    /// Queue a document's text for chunking and embedding (replacing any
    /// previous version). `full` is false for types whose policy embeds
    /// only a summary chunk.
    fn index(&self, key: u64, title: &str, text: &str, full: bool);
    /// Where queued documents' text can be read back when their turn
    /// comes. With one, the queue holds no text (the host passes the text
    /// it just stored in the content index, under the same key).
    fn set_text_source(&self, source: TextSource) {
        let _ = source;
    }
    /// Whether [`set_text_source`](Self::set_text_source) took a source:
    /// `index` then needs no text.
    fn reads_text(&self) -> bool {
        false
    }
    fn delete(&self, key: u64);
    /// Best documents for a query: `(key, similarity)`, best first.
    fn search(&self, query: &str, filter: &(dyn Fn(u64) -> bool + Sync), k: usize) -> Vec<(u64, f32)>;
    /// The query's vector, when the index can split [`search`](Self::search)
    /// into embedding (run before the host takes its catalog lock) and
    /// [`search_vector`](Self::search_vector).
    fn embed_query(&self, query: &str) -> Option<Vec<f32>> {
        let _ = query;
        None
    }
    fn search_vector(&self, vector: &[f32], filter: &(dyn Fn(u64) -> bool + Sync), k: usize) -> Vec<(u64, f32)> {
        let _ = (vector, filter, k);
        Vec::new()
    }
    fn progress(&self) -> SemanticProgress;
    /// Whether vectors for `key` are stored or queued.
    fn contains(&self, key: u64) -> bool {
        let _ = key;
        true
    }
    /// Whether the model is loaded and queries can be answered.
    fn ready(&self) -> bool;
    fn pause(&self, paused: bool) {
        let _ = paused;
    }
    /// Run without pacing until told otherwise (`gy index boost`).
    fn set_boost(&self, on: bool) {
        let _ = on;
    }
}

/// The user's answer to a data-sharing request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Consent {
    Allow,
    Deny,
    /// Not answered in time, or the prompt was dismissed.
    Cancel,
}

/// Asks the user before an API or MCP client receives document data, when
/// `general.data_sharing_control` is `ask_every_time` (the desktop app
/// shows a prompt; a host without one refuses such requests).
pub trait SharingGate: Send + Sync {
    /// `client` names the key that made the request, `what` the data asked
    /// for. Blocks until the user answers or the prompt times out.
    fn ask(&self, client: &str, what: &str) -> Consent;
}
