//! Full-text index: compact, memory-mapped, crash-safe.
//!
//! Replaces the reference's SQLite FTS5 table. Matching and ranking follow
//! what was measured on the reference (see
//! `docs/reverse-engineering/04-search.md`); tokenization and query parsing
//! are `gy-text`'s.
//!
//! # Semantics
//!
//! * **Matching**: a [`gy_text::Query`] is a list of alternative words; a
//!   document matches a word when every searchable token of the word occurs
//!   in it (anywhere). A prefix term matches every indexed token starting
//!   with it. Punctuation tokens are indexed (they count for the document
//!   length) but never queried.
//! * **Ranking**: FTS5's `bm25()` exactly: for every distinct query term
//!   `t` (text and prefix flag) occurring in the document,
//!   `idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))` with k1 = 1.2,
//!   b = 0.75, `idf = ln((N − n + 0.5)/(n + 0.5))` clamped to 1e-6, where N
//!   is the number of live documents, n the live documents containing the
//!   term (a prefix term: any expansion, counted once), tf its occurrences
//!   (all expansions), dl the document's token count and avgdl the mean
//!   over live documents. Same expression and evaluation order as FTS5, so
//!   scores are bit-identical to the definition. Ties: ascending key.
//! * **Snippets**: windows of at most 160 UTF-16 code units around the
//!   densest clusters of hits, rebuilt from the stored text (see
//!   [`Index::snippets`] and `snippet.rs`).
//!
//! # Storage
//!
//! ```text
//! <dir>/MANIFEST              live segments + tombstones, replaced atomically
//! <dir>/<id:016x>.seg         immutable segments, memory-mapped
//! ```
//!
//! * **Write buffer**: [`Index::upsert`] tokenizes outside any lock (pure
//!   ASCII stretches through a byte loop proven equal to `gy-text` by a
//!   test, everything else through `gy-text`), then appends the document to
//!   an in-memory segment: interned terms, per-term varint posting lists
//!   already in the on-disk encoding, the raw text. Searches see it
//!   immediately. [`Index::commit`] (or a buffer above 32 MiB of text)
//!   freezes it, writes it as a segment *without* blocking searches or
//!   further writes, swaps it in and writes the manifest.
//! * **Segment** (one file, written once, fsynced; see `segment.rs`):
//!   - a document store: documents packed into ~16 KiB blocks, each block
//!     compressed with zstd level 3, plus a block index; read with
//!     positioned reads (not through the mapping), so serving snippets does
//!     not grow the resident set;
//!   - postings per term without positions (snippets re-tokenize the stored
//!     text, which keeps the index small): `varint(gap << 1 | tf == 1)
//!     [varint(tf)]` with `gap` the distance to the previous document minus
//!     one, so dense lists cost about a byte per document;
//!   - a front-coded term dictionary in blocks of 32 terms with a block
//!     index for binary search and prefix range scans;
//!   - precomputed prefix unions (FTS5's `prefix=` index, built on the fly
//!     while the sorted terms are written): for prefixes of 1–3 characters
//!     whose expansions add up to many postings, the union with summed term
//!     frequencies is stored in a second small dictionary, so the
//!     search-as-you-type prefix on the last query token stays cheap;
//!   - per-document keys and token counts; a checksummed footer with the
//!     section table.
//! * **Manifest** (see `manifest.rs`): generation, next segment id and, per
//!   live segment, its id, file length, document count and tombstones (a
//!   delta-coded list or a raw bitmap, whichever is smaller). Written to
//!   `MANIFEST.tmp`, fsynced, renamed over `MANIFEST`, directory fsynced: a
//!   commit is atomic and durable once the rename is. On open, segment files
//!   the manifest does not list (a crash between writing a segment and the
//!   manifest, a merge input not yet deleted) are removed, and every listed
//!   segment is checked against its recorded length and its footer.
//! * **Deletes and updates** set a tombstone bit in memory at once; the
//!   manifest records the tombstones as of the last commit, so an update is
//!   never half-durable (old version deleted, new one lost). The key →
//!   (segment, local document) map is rebuilt from the segments' key
//!   columns on open.
//! * **Merges** ([`Index::maintain`]): segments sorted by live size are
//!   merged in runs where each is at most twice the sum of the smaller ones
//!   (segments under 2 MiB count as 2 MiB), which keeps write amplification
//!   logarithmic; a segment with ≥ 20 % committed deletes is rewritten on
//!   its own. Untouched document blocks are copied still compressed;
//!   postings are merged term by term with doc ids remapped and prefix
//!   unions rebuilt; deletes made since the last commit or during the merge
//!   are carried over as tombstones. When nothing is left to merge, the
//!   mapped pages are released (`MADV_DONTNEED`), so an idle host is small.
//!
//! # Search
//!
//! Phase 1 resolves every term in every source (prefix terms through the
//! stored union, else the dictionary's range scan and a union of the
//! expansions) and computes exact live document frequencies (the
//! dictionary's df when a segment has no tombstones, a count otherwise).
//! Phase 2 is term-at-a-time per source with dense score accumulators and
//! term masks (pooled across queries): every posting is visited once (the
//! exact total count needs the whole union anyway), decoded in batches of
//! 256, then one pass over the touched documents applies the boolean
//! match, the host's filter and a bounded heap. A single-term query skips
//! the accumulators. Queries with 64 Ki postings or more score sources on
//! up to four threads, each into its own heap, merged exactly.
//!
//! # Concurrency
//!
//! [`Index`] is `Send + Sync`. Searches and reads take a shared lock;
//! upserts and deletes take the exclusive lock only to apply an
//! already-tokenized document. Commits and merges are serialised among
//! themselves and build segment files without holding the lock. Uncommitted
//! changes are lost when the index is dropped without [`Index::commit`].

mod dict;
mod manifest;
mod mem;
mod prefix;
mod search;
mod segment;
mod snippet;
mod store;
mod util;

use manifest::{Manifest, SegEntry, segment_id, segment_path};
use mem::MemSegment;
use search::{SrcRef, View};
use segment::{Segment, SegmentWriter};
use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use util::{Bitmap, FxHashMap};

pub use snippet::WINDOW as SNIPPET_WINDOW;

/// Opaque document key chosen by the host.
pub type DocKey = u64;

/// Format of a document's text (affects snippets only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Plain,
    Markdown,
}

impl Format {
    fn to_u8(self) -> u8 {
        match self {
            Format::Plain => 0,
            Format::Markdown => 1,
        }
    }

    fn from_u8(v: u8) -> Format {
        if v == 1 { Format::Markdown } else { Format::Plain }
    }
}

/// One ranked document.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub key: DocKey,
    pub score: f64,
    /// Distinct query terms (text and prefix flag) the document contains.
    pub terms: u32,
}

/// A highlighted excerpt of a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snippet {
    /// Excerpt text (Markdown heading markers and blank-line runs removed).
    pub text: String,
    /// Offset of the excerpt's original span in the content, UTF-16 units.
    pub utf16_offset: usize,
    /// Length of the original span, UTF-16 units.
    pub utf16_len: usize,
    /// Highlighted ranges, UTF-16 units relative to `text`.
    pub highlights: Vec<std::ops::Range<usize>>,
    /// Offset in the content of the first highlight (of the span when
    /// nothing is highlighted), bytes.
    pub hit_offset: usize,
    /// The 1-based page of that highlight, for paged documents.
    pub page: Option<u32>,
}

/// Called with a document's text (prefix), format, page starts and
/// whether the text was cut.
type PagedFn<'a, T> = dyn Fn(&str, Format, &[u32], bool) -> T + Sync + 'a;

/// The 1-based page holding byte `offset` of a text whose pages start at
/// `pages` (`None` when the text is not paged).
pub fn page_of(pages: &[u32], offset: usize) -> Option<u32> {
    (!pages.is_empty()).then(|| pages.partition_point(|&s| s as usize <= offset).max(1) as u32)
}

fn set_pages(snippets: &mut [Snippet], pages: &[u32]) {
    for s in snippets {
        s.page = page_of(pages, s.hit_offset);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Live documents.
    pub docs: u64,
    /// Tokens of live documents.
    pub tokens: u64,
    /// Segments on disk.
    pub segments: usize,
    /// Bytes of segment files and manifest.
    pub disk_bytes: u64,
    /// Approximate heap use (key map, write buffer, tombstones); mapped
    /// segment pages are not included.
    pub memory_bytes: u64,
}

/// Flush the write buffer once it holds this much text...
const FLUSH_TEXT_BYTES: usize = 32 << 20;
/// ...or this many postings.
const FLUSH_POSTINGS: usize = 4 << 20;
/// Text searched for snippets of one result of a page (bytes): matches
/// further into a document give no snippet.
const SNIPPET_SCAN: usize = 512 * 1024;

/// zstd level of the document store.
const ZSTD_LEVEL: i32 = 3;
/// A merge takes the next larger segment while it is at most this many
/// times the size of the segments already taken.
const MERGE_RATIO: f64 = 2.0;
/// Segments smaller than this count as this size when picking merges, so
/// small segments always merge with each other.
const MERGE_FLOOR: f64 = (2 << 20) as f64;
/// Segments with at least this fraction of deleted documents are rewritten.
const PURGE_RATIO: f64 = 0.2;
/// Merges stop growing a segment past a share of the index (one per
/// search thread, so large queries keep scoring segments in parallel) or
/// this size, whichever is larger.
const MERGE_CAP_MIN: f64 = (32 << 20) as f64;

enum Kind {
    Disk(Arc<Segment>),
    /// A write buffer being written out by a commit.
    Frozen(Arc<MemSegment>),
}

struct Source {
    id: u64,
    kind: Kind,
    /// Tombstones searches honour.
    dead: Bitmap,
    /// Tombstones of the last commit: what the manifest records and merges
    /// purge. Later deletes become durable with the next commit (an update
    /// must not lose its old version before its new one is durable).
    durable: Bitmap,
}

impl Source {
    fn view(&self) -> View<'_> {
        match &self.kind {
            Kind::Disk(s) => View::Disk(s),
            Kind::Frozen(m) => View::Mem(m),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Loc {
    src: u64,
    doc: u32,
}

/// Documents of one compressed block to read: (result slot, local doc).
struct BlockReads {
    seg: Arc<Segment>,
    block: usize,
    docs: Vec<(usize, u32)>,
}

struct Inner {
    /// Oldest first.
    sources: Vec<Source>,
    active: MemSegment,
    active_dead: Bitmap,
    keys: FxHashMap<DocKey, Loc>,
    live_docs: u64,
    live_tokens: u64,
    next_id: u64,
    generation: u64,
    manifest_bytes: u64,
    /// Changes since the last durable manifest.
    dirty: bool,
}

impl Inner {
    fn take_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn view(&self, src: u64) -> Option<View<'_>> {
        if src == self.active.id {
            return Some(View::Mem(&self.active));
        }
        self.sources.iter().find(|s| s.id == src).map(Source::view)
    }

    /// Mark a document dead and update the live counters.
    fn kill(&mut self, loc: Loc) {
        let dl = self.view(loc.src).map_or(0, |v| v.dl(loc.doc)) as u64;
        let fresh = if loc.src == self.active.id {
            self.active_dead.set(loc.doc)
        } else {
            self.sources.iter_mut().find(|s| s.id == loc.src).is_some_and(|s| s.dead.set(loc.doc))
        };
        if fresh {
            self.live_docs -= 1;
            self.live_tokens -= dl;
        }
    }

    fn manifest(&self) -> Manifest {
        let segments = self
            .sources
            .iter()
            .filter_map(|s| match &s.kind {
                Kind::Disk(seg) => {
                    Some(SegEntry { id: s.id, file_len: seg.file_len, n_docs: seg.n_docs, dead: s.durable.clone() })
                }
                Kind::Frozen(_) => None,
            })
            .collect();
        Manifest { generation: self.generation, next_id: self.next_id, segments }
    }
}

/// The full-text index of one directory.
pub struct Index {
    dir: PathBuf,
    inner: RwLock<Inner>,
    /// Serialises commits and merges; holds files waiting to be deleted.
    writer: Mutex<Vec<PathBuf>>,
}

impl Index {
    /// Open (or create) the index in `dir`, recovering the last commit.
    pub fn open(dir: &Path) -> io::Result<Index> {
        fs::create_dir_all(dir)?;
        manifest::remove_temp(dir);
        let man = Manifest::load(dir)?.unwrap_or_default();
        let mut sources = Vec::with_capacity(man.segments.len());
        let mut max_id = 0;
        for e in man.segments {
            let path = segment_path(dir, e.id);
            let seg = Segment::open(&path)?;
            if seg.file_len != e.file_len || seg.n_docs != e.n_docs {
                return Err(util::corrupt(format!("segment {}: does not match the manifest", path.display())));
            }
            max_id = max_id.max(e.id);
            sources.push(Source { id: e.id, kind: Kind::Disk(Arc::new(seg)), dead: e.dead.clone(), durable: e.dead });
        }
        // Remove segment files no manifest refers to.
        let live: HashSet<u64> = sources.iter().map(|s| s.id).collect();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            if let Some(id) = name.to_str().and_then(segment_id)
                && !live.contains(&id)
            {
                let _ = fs::remove_file(entry.path());
            }
        }
        // Rebuild the key map and the live statistics.
        let total: usize = sources.iter().map(|s| s.view().n_docs() as usize).sum();
        let mut keys = FxHashMap::with_capacity_and_hasher(total, Default::default());
        let (mut live_docs, mut live_tokens) = (0u64, 0u64);
        let mut shadowed = Vec::new();
        for s in &sources {
            let Kind::Disk(seg) = &s.kind else { continue };
            if s.dead.count() == 0 {
                live_tokens += seg.total_tokens;
            }
            for doc in 0..seg.n_docs {
                if s.dead.get(doc) {
                    continue;
                }
                live_docs += 1;
                if s.dead.count() > 0 {
                    live_tokens += seg.dl(doc) as u64;
                }
                if let Some(old) = keys.insert(seg.key(doc), Loc { src: s.id, doc }) {
                    shadowed.push(old);
                }
            }
        }
        let next_id = man.next_id.max(max_id + 1);
        let mut inner = Inner {
            sources,
            active: MemSegment::new(next_id),
            active_dead: Bitmap::default(),
            keys,
            live_docs,
            live_tokens,
            next_id: next_id + 1,
            generation: man.generation,
            manifest_bytes: fs::metadata(dir.join(manifest::FILE)).map_or(0, |m| m.len()),
            dirty: false,
        };
        // A key live in two segments cannot result from our own writes;
        // keep the newest and persist the repair with the next commit.
        for old in shadowed {
            inner.kill(old);
            inner.dirty = true;
        }
        Ok(Index { dir: dir.to_path_buf(), inner: RwLock::new(inner), writer: Mutex::new(Vec::new()) })
    }

    fn read(&self) -> RwLockReadGuard<'_, Inner> {
        self.inner.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, Inner> {
        self.inner.write().unwrap_or_else(PoisonError::into_inner)
    }

    fn writer(&self) -> MutexGuard<'_, Vec<PathBuf>> {
        self.writer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Add or replace the document `key`. Visible to searches immediately,
    /// durable after the next [`Index::commit`].
    pub fn upsert(&self, key: DocKey, text: &str, format: Format) -> io::Result<()> {
        self.upsert_paged(key, text, format, &[])
    }

    /// [`upsert`](Self::upsert) of a paged document (PDF pages, slides):
    /// `pages` are the byte offsets in `text` where its pages start, in
    /// order; offsets past the text are dropped.
    pub fn upsert_paged(&self, key: DocKey, text: &str, format: Format, pages: &[u32]) -> io::Result<()> {
        let n = pages.partition_point(|&p| (p as usize) <= text.len());
        let pages = &pages[..n];
        // Tokenize before taking the lock.
        let full = mem::with_analyzed(text, |a| {
            let mut g = self.write();
            if let Some(old) = g.keys.get(&key).copied() {
                g.kill(old);
            }
            let doc = g.active.add(key, text, format, pages, a);
            let src = g.active.id;
            g.keys.insert(key, Loc { src, doc });
            g.live_docs += 1;
            g.live_tokens += a.dl as u64;
            g.dirty = true;
            g.active.text_bytes() >= FLUSH_TEXT_BYTES || g.active.postings() >= FLUSH_POSTINGS
        });
        if full { self.commit() } else { Ok(()) }
    }

    /// Remove the document `key` (no-op when absent).
    pub fn delete(&self, key: DocKey) -> io::Result<()> {
        let mut g = self.write();
        if let Some(loc) = g.keys.remove(&key) {
            g.kill(loc);
            g.dirty = true;
        }
        Ok(())
    }

    /// Make every change made before this call durable.
    pub fn commit(&self) -> io::Result<()> {
        let mut garbage = self.writer();
        // Freeze the write buffer (searches keep seeing it as a source) and
        // snapshot the tombstones: together they are the state to persist.
        let (frozen, snapshot) = {
            let mut g = self.write();
            if !g.dirty {
                drop(g);
                remove_files(&mut garbage);
                return Ok(());
            }
            g.dirty = false;
            let live = g.active.n_docs() - g.active_dead.count();
            if live > 0 {
                let id = g.take_id();
                let m = Arc::new(std::mem::replace(&mut g.active, MemSegment::new(id)));
                let dead = std::mem::take(&mut g.active_dead);
                g.sources.push(Source { id: m.id, kind: Kind::Frozen(m.clone()), dead, durable: Bitmap::default() });
            } else if g.active.n_docs() > 0 {
                let id = g.take_id();
                g.active = MemSegment::new(id);
                g.active_dead = Bitmap::default();
            }
            // Also retries buffers left frozen by a failed commit.
            let mut frozen = Vec::new();
            let mut snapshot = Vec::new();
            for s in &g.sources {
                match &s.kind {
                    Kind::Frozen(m) => frozen.push((m.clone(), s.dead.clone())),
                    Kind::Disk(_) => snapshot.push((s.id, s.dead.clone())),
                }
            }
            (frozen, snapshot)
        };
        let result = self.flush_frozen(frozen, snapshot);
        if result.is_err() {
            self.write().dirty = true;
        }
        remove_files(&mut garbage);
        result
    }

    fn flush_frozen(&self, frozen: Vec<(Arc<MemSegment>, Bitmap)>, snapshot: Vec<(u64, Bitmap)>) -> io::Result<()> {
        // Write the segments without holding the lock.
        let mut built = Vec::with_capacity(frozen.len());
        for (m, dead) in frozen {
            let path = segment_path(&self.dir, m.id);
            let remap = write_buffer(&path, &m, &dead)?;
            let seg = match remap {
                Some(_) => Some(Arc::new(Segment::open(&path)?)),
                None => None,
            };
            built.push((m, remap, seg));
        }
        // Swap them in and build the manifest of the snapshot.
        let bytes = {
            let mut g = self.write();
            let Inner { sources, keys, .. } = &mut *g;
            for (id, durable) in snapshot {
                if let Some(s) = sources.iter_mut().find(|s| s.id == id) {
                    s.durable = durable;
                }
            }
            for (m, remap, seg) in built {
                let Some(pos) = sources.iter().position(|s| s.id == m.id) else { continue };
                let (Some(remap), Some(seg)) = (remap, seg) else {
                    // Every document died before the flush.
                    sources.remove(pos);
                    continue;
                };
                let src = &mut sources[pos];
                // Deleted while the segment was written: live tombstones.
                let mut dead = Bitmap::new(seg.n_docs as usize);
                for d in src.dead.iter() {
                    if let Some(&r) = remap.get(d as usize).filter(|&&r| r != u32::MAX) {
                        dead.set(r);
                    }
                }
                for (old, &r) in remap.iter().enumerate() {
                    if r == u32::MAX {
                        continue;
                    }
                    if let Some(l) = keys.get_mut(&m.key(old as u32))
                        && *l == (Loc { src: m.id, doc: old as u32 })
                    {
                        l.doc = r;
                    }
                }
                src.durable = Bitmap::new(seg.n_docs as usize);
                src.kind = Kind::Disk(seg);
                src.dead = dead;
            }
            g.generation += 1;
            g.manifest().encode()
        };
        manifest::store(&self.dir, &bytes)?;
        self.write().manifest_bytes = bytes.len() as u64;
        Ok(())
    }

    /// Top `limit` documents (0 = all) by BM25 among those matching `q` and
    /// accepted by `filter`, and the number of such documents. `filter` is
    /// called once per matching document, possibly from several threads at
    /// once (large queries score segments in parallel), while the index is
    /// read-locked: it must not modify this index.
    pub fn search(&self, q: &gy_text::Query, filter: &(dyn Fn(DocKey) -> bool + Sync), limit: usize) -> (Vec<Hit>, usize) {
        let g = self.read();
        let mut srcs: Vec<SrcRef<'_>> = g.sources.iter().map(|s| SrcRef { view: s.view(), dead: &s.dead }).collect();
        srcs.push(SrcRef { view: View::Mem(&g.active), dead: &g.active_dead });
        search::search(&srcs, g.live_docs, g.live_tokens, q, filter, limit)
    }

    pub fn contains(&self, key: DocKey) -> bool {
        self.read().keys.contains_key(&key)
    }

    /// The stored text of `key` and its format.
    pub fn content(&self, key: DocKey) -> Option<(String, Format)> {
        self.content_paged(key).map(|(t, f, _)| (t, f))
    }

    /// The stored text of `key`, its format and its page starts (empty
    /// when it is not paged).
    pub fn content_paged(&self, key: DocKey) -> Option<(String, Format, Vec<u32>)> {
        let (seg, doc) = {
            let g = self.read();
            let loc = *g.keys.get(&key)?;
            if loc.src == g.active.id {
                let (t, f) = g.active.text(loc.doc);
                return Some((t.to_string(), f, g.active.pages(loc.doc).to_vec()));
            }
            match &g.sources.iter().find(|s| s.id == loc.src)?.kind {
                Kind::Frozen(m) => {
                    let (t, f) = m.text(loc.doc);
                    return Some((t.to_string(), f, m.pages(loc.doc).to_vec()));
                }
                Kind::Disk(seg) => (seg.clone(), loc.doc),
            }
        };
        seg.doc(doc).ok().map(|(f, p, t)| (t, Format::from_u8(f), p))
    }

    /// `f` applied to the stored text of each of `keys` (`None` for unknown
    /// keys), in order. Each compressed document block is read and
    /// decompressed once, and blocks are spread over up to `threads`
    /// threads — the cheap way to look at many documents' text at once.
    pub fn map_contents<T: Send>(&self, keys: &[DocKey], threads: usize, f: &(dyn Fn(&str, Format) -> T + Sync)) -> Vec<Option<T>> {
        self.map_content_prefixes(keys, threads, usize::MAX, &|t, fmt, _| f(t, fmt))
    }

    /// As [`map_contents`](Self::map_contents) with every text cut to at
    /// most `max` bytes (at a character boundary); `f` also learns whether
    /// the text was cut. Large documents are decompressed only as far as
    /// the prefix reaches.
    pub fn map_content_prefixes<T: Send>(&self, keys: &[DocKey], threads: usize, max: usize, f: &(dyn Fn(&str, Format, bool) -> T + Sync)) -> Vec<Option<T>> {
        self.map_paged_prefixes(keys, threads, max, &|t, fmt, _, cut| f(t, fmt, cut))
    }

    /// [`map_content_prefixes`](Self::map_content_prefixes), `f` also
    /// given the page starts.
    fn map_paged_prefixes<T: Send>(&self, keys: &[DocKey], threads: usize, max: usize, f: &PagedFn<T>) -> Vec<Option<T>> {
        let cut = |t: &str, fmt: Format, pages: &[u32]| {
            let n = store::floor_char_boundary(t, max);
            f(&t[..n], fmt, pages, n < t.len())
        };
        let mut out: Vec<Option<T>> = (0..keys.len()).map(|_| None).collect();
        // (source id, block) -> documents of that block to read.
        let mut groups: FxHashMap<(u64, usize), BlockReads> = FxHashMap::default();
        {
            let g = self.read();
            for (slot, key) in keys.iter().enumerate() {
                let Some(loc) = g.keys.get(key) else { continue };
                if loc.src == g.active.id {
                    let (t, fmt) = g.active.text(loc.doc);
                    out[slot] = Some(cut(t, fmt, g.active.pages(loc.doc)));
                    continue;
                }
                match g.sources.iter().find(|s| s.id == loc.src).map(|s| &s.kind) {
                    Some(Kind::Frozen(m)) => {
                        let (t, fmt) = m.text(loc.doc);
                        out[slot] = Some(cut(t, fmt, m.pages(loc.doc)));
                    }
                    Some(Kind::Disk(seg)) if loc.doc < seg.n_docs => {
                        let b = seg.store().block_of(loc.doc);
                        groups.entry((loc.src, b)).or_insert_with(|| BlockReads { seg: seg.clone(), block: b, docs: Vec::new() }).docs.push((slot, loc.doc));
                    }
                    _ => {}
                }
            }
        }
        let groups: Vec<BlockReads> = groups.into_values().collect();
        let run = |part: &[BlockReads]| -> Vec<(usize, T)> {
            let mut got = Vec::new();
            for r in part {
                let ids: Vec<u32> = r.docs.iter().map(|d| d.1).collect();
                let _ = if max == usize::MAX {
                    r.seg.store().with_docs(r.block, &ids, &mut |i, fmt, p, t| got.push((r.docs[i].0, f(t, Format::from_u8(fmt), p, false))))
                } else {
                    r.seg.store().with_doc_prefixes(r.block, &ids, max, &mut |i, fmt, p, t, cut| got.push((r.docs[i].0, f(t, Format::from_u8(fmt), p, cut))))
                };
            }
            got
        };
        let threads = threads.clamp(1, 16).min(groups.len().div_ceil(4)).max(1);
        let results: Vec<Vec<(usize, T)>> = if threads == 1 {
            vec![run(&groups)]
        } else {
            let per = groups.len().div_ceil(threads);
            std::thread::scope(|sc| {
                let hs: Vec<_> = groups.chunks(per).map(|part| sc.spawn(move || run(part))).collect();
                hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
            })
        };
        for (slot, v) in results.into_iter().flatten() {
            out[slot] = Some(v);
        }
        out
    }

    /// Snippets (as [`Index::snippets`]), the stored format and the
    /// number of pages (0: not paged) of several documents, reading each
    /// compressed block once, in parallel.
    pub fn snippets_many(&self, keys: &[DocKey], q: &gy_text::Query, max: usize, threads: usize) -> Vec<Option<(Vec<Snippet>, Format, u32)>> {
        self.snippets_many_or_lead(keys, q, max, threads, 0)
    }

    /// [`snippets_many`](Self::snippets_many), giving a document with
    /// stored text but no matching window (a title-only match) its first
    /// `lead` UTF-16 units as a snippet without highlights, as the
    /// reference does; `lead` 0 (or `max` 0) gives none.
    pub fn snippets_many_or_lead(&self, keys: &[DocKey], q: &gy_text::Query, max: usize, threads: usize, lead: usize) -> Vec<Option<(Vec<Snippet>, Format, u32)>> {
        // The first chunk of every document; documents with no match there
        // (long ones matching further on) are searched again over longer
        // prefixes, up to SNIPPET_SCAN bytes. Matches beyond that get no
        // snippet: a page of results stays fast whatever the documents'
        // size. The steps keep a match found early from costing the
        // decompression of the whole SNIPPET_SCAN.
        let scan = |text: &str, format: Format, pages: &[u32], cut: bool| {
            let mut s = snippet::snippets(text, format, q, max);
            set_pages(&mut s, pages);
            (s, format, pages.len() as u32, cut)
        };
        // The first pass also cuts the lead (every prefix starts at 0).
        let first = |text: &str, format: Format, pages: &[u32], cut: bool| {
            let mut l: Vec<Snippet> = if lead > 0 && max > 0 { snippet::lead(text, lead).into_iter().collect() } else { Vec::new() };
            set_pages(&mut l, pages);
            (scan(text, format, pages, cut), l.pop())
        };
        let firsts = self.map_paged_prefixes(keys, threads, snippet::CHUNK, &first);
        let mut leads: Vec<Option<Snippet>> = Vec::with_capacity(keys.len());
        // Per document: snippets, format, page count, whether the text was cut.
        type Found = (Vec<Snippet>, Format, u32, bool);
        let mut out: Vec<Option<Found>> = firsts
            .into_iter()
            .map(|r| {
                let (o, l) = r.map_or((None, None), |(o, l)| (Some(o), l));
                leads.push(l);
                o
            })
            .collect();
        for step in [SNIPPET_SCAN / 4, SNIPPET_SCAN] {
            let again: Vec<usize> = (0..keys.len()).filter(|&i| out[i].as_ref().is_some_and(|(s, _, _, cut)| s.is_empty() && *cut)).collect();
            if again.is_empty() {
                break;
            }
            let more_keys: Vec<DocKey> = again.iter().map(|&i| keys[i]).collect();
            let more = self.map_paged_prefixes(&more_keys, threads, step, &scan);
            for (i, r) in again.into_iter().zip(more) {
                if r.is_some() {
                    out[i] = r;
                }
            }
        }
        out.into_iter()
            .zip(leads)
            .map(|(r, l)| {
                r.map(|(mut s, format, pages, _)| {
                    if s.is_empty() {
                        s.extend(l);
                    }
                    (s, format, pages)
                })
            })
            .collect()
    }

    /// Up to `max` snippets of `key` for `q`, best first; none when the
    /// document does not match. Windows hold at most 160 UTF-16 units of
    /// the original text, start and end on token boundaries and do not
    /// overlap; every hit inside a window is highlighted. The whole text is
    /// searched (see [`snippets_many`](Self::snippets_many) for a bounded
    /// search of many documents).
    pub fn snippets(&self, key: DocKey, q: &gy_text::Query, max: usize) -> Vec<Snippet> {
        match self.content_paged(key) {
            Some((text, format, pages)) => {
                let mut s = snippet::snippets(&text, format, q, max);
                set_pages(&mut s, &pages);
                s
            }
            None => Vec::new(),
        }
    }

    pub fn stats(&self) -> Stats {
        let g = self.read();
        let mut s = Stats { docs: g.live_docs, tokens: g.live_tokens, ..Stats::default() };
        let mut mem = g.keys.capacity() as u64 * 32 + g.active.heap_bytes() as u64 + g.active_dead.heap_bytes() as u64;
        for src in &g.sources {
            mem += src.dead.heap_bytes() as u64;
            match &src.kind {
                Kind::Disk(seg) => {
                    s.segments += 1;
                    s.disk_bytes += seg.file_len;
                }
                Kind::Frozen(m) => mem += m.heap_bytes() as u64,
            }
        }
        s.disk_bytes += g.manifest_bytes;
        s.memory_bytes = mem;
        s
    }

    /// Bytes of postings + dictionaries and of the document store on disk.
    pub fn disk_breakdown(&self) -> (u64, u64) {
        let g = self.read();
        g.sources.iter().fold((0, 0), |(i, d), s| match &s.kind {
            Kind::Disk(seg) => (i + seg.index_bytes(), d + seg.store_bytes()),
            Kind::Frozen(_) => (i, d),
        })
    }

    /// Merge small segments and purge deleted documents; call when idle.
    pub fn maintain(&self) -> io::Result<()> {
        loop {
            let mut garbage = self.writer();
            let inputs = {
                let g = self.read();
                choose_merge(&g)
            };
            let Some(inputs) = inputs else {
                remove_files(&mut garbage);
                // Idle: hand mapped pages and search buffers back.
                search::release_scratch();
                for s in &self.read().sources {
                    if let Kind::Disk(seg) = &s.kind {
                        seg.release();
                    }
                }
                return Ok(());
            };
            let id = self.write().take_id();
            let path = segment_path(&self.dir, id);
            let merged = merge(&path, &inputs)?;
            let seg = match &merged {
                Some(_) => Some(Arc::new(Segment::open(&path)?)),
                None => None,
            };
            let bytes = {
                let mut g = self.write();
                let Inner { sources, keys, .. } = &mut *g;
                let mut dead = Bitmap::new(seg.as_ref().map_or(0, |s| s.n_docs as usize));
                for (i, (src_id, old, _)) in inputs.iter().enumerate() {
                    let src = sources.iter().find(|s| s.id == *src_id).expect("merge input vanished");
                    let Some(remaps) = &merged else { break };
                    // Deleted since the last commit (or during the merge):
                    // still live on disk, tombstoned in memory.
                    for d in src.dead.iter() {
                        let r = remaps[i][d as usize];
                        if r != u32::MAX {
                            dead.set(r);
                        }
                    }
                    for (d, &r) in remaps[i].iter().enumerate() {
                        if r == u32::MAX {
                            continue;
                        }
                        if let Some(l) = keys.get_mut(&old.key(d as u32))
                            && *l == (Loc { src: *src_id, doc: d as u32 })
                        {
                            *l = Loc { src: id, doc: r };
                        }
                    }
                }
                let first = sources.iter().position(|s| inputs.iter().any(|x| x.0 == s.id)).unwrap_or(0);
                sources.retain(|s| !inputs.iter().any(|x| x.0 == s.id));
                if let Some(seg) = seg {
                    let durable = Bitmap::new(seg.n_docs as usize);
                    sources.insert(first.min(sources.len()), Source { id, kind: Kind::Disk(seg), dead, durable });
                }
                g.generation += 1;
                g.manifest().encode()
            };
            manifest::store(&self.dir, &bytes)?;
            self.write().manifest_bytes = bytes.len() as u64;
            garbage.extend(inputs.iter().map(|x| segment_path(&self.dir, x.0)));
            drop(inputs);
            remove_files(&mut garbage);
        }
    }
}

/// Delete files, keeping those that cannot be deleted yet (mapped by a
/// reader on Windows) for a later attempt.
fn remove_files(files: &mut Vec<PathBuf>) {
    files.retain(|p| match fs::remove_file(p) {
        Ok(()) => false,
        Err(e) => e.kind() != io::ErrorKind::NotFound,
    });
}

/// Write a frozen buffer as a segment; returns the old → new document map
/// (`u32::MAX` for dead documents), or `None` when nothing is live.
fn write_buffer(path: &Path, m: &MemSegment, dead: &Bitmap) -> io::Result<Option<Vec<u32>>> {
    let n = m.n_docs();
    if n == dead.count() {
        return Ok(None);
    }
    let mut w = SegmentWriter::create(path, ZSTD_LEVEL)?;
    let mut remap = vec![u32::MAX; n as usize];
    for doc in 0..n {
        if dead.get(doc) {
            continue;
        }
        remap[doc as usize] = w.n_docs();
        let (text, format) = m.text(doc);
        w.add_doc(m.key(doc), m.dl(doc), text, format.to_u8(), m.pages(doc))?;
    }
    for (term, list) in m.sorted_terms() {
        if dead.count() == 0 {
            // Same local ids: the buffer's encoding is the on-disk one.
            w.add_term_encoded(term, list.df(), list.encoded())?;
        } else {
            let r = &remap;
            w.add_term(term, list.iter().filter_map(|(d, tf)| Some((*r.get(d as usize).filter(|&&x| x != u32::MAX)?, tf))))?;
        }
    }
    w.finish()?;
    Ok(Some(remap))
}

type MergeInput = (u64, Arc<Segment>, Bitmap);

/// Pick segments to merge (in source order), or one to purge.
/// The segments to merge, as a range of `sizes` (ascending): the first run
/// of at least two in which each is at most [`MERGE_RATIO`] times the sum
/// of the smaller ones and which stays within `cap`; a segment too large
/// for the run so far starts a new one, segments of `cap` or more are left
/// alone.
fn merge_run(sizes: &[f64], cap: f64) -> Option<std::ops::Range<usize>> {
    let (mut start, mut acc) = (0, 0.0);
    let mut run = None;
    for (i, &s) in sizes.iter().enumerate() {
        if s >= cap {
            break;
        }
        if i > start && (s > MERGE_RATIO * acc || acc + s > cap) {
            if i - start >= 2 {
                break;
            }
            (start, acc) = (i, 0.0);
        }
        acc += s;
        if i + 1 - start >= 2 {
            run = Some(start..i + 1);
        }
    }
    run
}

fn choose_merge(g: &Inner) -> Option<Vec<MergeInput>> {
    let mut segs: Vec<(f64, f64, &Source, &Arc<Segment>)> = g
        .sources
        .iter()
        .filter_map(|s| match &s.kind {
            Kind::Disk(seg) => {
                let n = seg.n_docs.max(1) as f64;
                let dead = s.durable.count() as f64 / n;
                Some(((seg.file_len as f64 * (1.0 - dead)).max(MERGE_FLOOR), dead, s, seg))
            }
            Kind::Frozen(_) => None,
        })
        .collect();
    segs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let sizes: Vec<f64> = segs.iter().map(|s| s.0).collect();
    let cap = (sizes.iter().sum::<f64>() / search::SEARCH_THREADS as f64).max(MERGE_CAP_MIN);
    let mut chosen: Vec<&Source> = if let Some(r) = merge_run(&sizes, cap) {
        segs[r].iter().map(|s| s.2).collect()
    } else {
        match segs.iter().find(|s| s.1 >= PURGE_RATIO) {
            Some(s) => vec![s.2],
            None => return None,
        }
    };
    chosen.sort_by_key(|s| g.sources.iter().position(|x| x.id == s.id));
    Some(
        chosen
            .into_iter()
            .map(|s| match &s.kind {
                Kind::Disk(seg) => (s.id, seg.clone(), s.durable.clone()),
                Kind::Frozen(_) => unreachable!(),
            })
            .collect(),
    )
}

/// Merge segments into a new file; returns per input the old → new
/// document map, or `None` (and no file) when no document is live.
fn merge(path: &Path, inputs: &[MergeInput]) -> io::Result<Option<Vec<Vec<u32>>>> {
    let live: u64 = inputs.iter().map(|(_, s, d)| (s.n_docs - d.count()) as u64).sum();
    if live == 0 {
        return Ok(None);
    }
    let mut w = SegmentWriter::create(path, ZSTD_LEVEL)?;
    let mut remaps = Vec::with_capacity(inputs.len());
    let (mut keys, mut lens) = (Vec::new(), Vec::new());
    for (_, s, dead) in inputs {
        let mut remap = vec![u32::MAX; s.n_docs as usize];
        let store = s.store();
        for b in 0..store.n_blocks {
            let raw = store.raw_block(b)?;
            let docs = raw.first_doc..raw.first_doc.saturating_add(raw.n_docs).min(s.n_docs);
            if !docs.clone().any(|d| dead.get(d)) {
                keys.clear();
                lens.clear();
                for d in docs.clone() {
                    remap[d as usize] = w.n_docs() + (d - raw.first_doc);
                    keys.push(s.key(d));
                    lens.push(s.dl(d));
                }
                w.add_raw_docs(&raw.packed, &keys, &lens, raw.raw_len)?;
            } else {
                let block = store::unpack(&raw)?;
                for d in docs {
                    if dead.get(d) {
                        continue;
                    }
                    let (format, pages, text) = block.doc((d - raw.first_doc) as usize)?;
                    remap[d as usize] = w.n_docs();
                    w.add_doc(s.key(d), s.dl(d), text, format, &pages)?;
                }
            }
        }
        remaps.push(remap);
    }
    // Terms: k-way merge of the dictionaries.
    let mut iters: Vec<_> = inputs.iter().map(|(_, s, _)| s.dict().iter()).collect();
    let mut cur: Vec<Option<dict::TermInfo>> = iters.iter_mut().map(|it| it.next_term()).collect();
    let mut term = Vec::new();
    let mut postings: Vec<(u32, u32)> = Vec::new();
    loop {
        let mut min: Option<usize> = None;
        for i in 0..iters.len() {
            if cur[i].is_some() && min.is_none_or(|m| iters[i].term() < iters[m].term()) {
                min = Some(i);
            }
        }
        let Some(m) = min else { break };
        term.clear();
        term.extend_from_slice(iters[m].term());
        postings.clear();
        for i in 0..iters.len() {
            let Some(info) = cur[i] else { continue };
            if iters[i].term() != term.as_slice() {
                continue;
            }
            let remap = &remaps[i];
            postings.extend(inputs[i].1.postings(info).filter_map(|(d, tf)| {
                let r = *remap.get(d as usize)?;
                (r != u32::MAX).then_some((r, tf))
            }));
            cur[i] = iters[i].next_term();
        }
        w.add_term(&term, postings.iter().copied())?;
    }
    w.finish()?;
    Ok(Some(remaps))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn index_is_send_and_sync() {
        assert_send_sync::<Index>();
    }

    #[test]
    fn merges_stay_below_the_cap() {
        const M: f64 = (1 << 20) as f64;
        // Small segments merge together.
        assert_eq!(merge_run(&[2.0 * M, 2.0 * M, 2.0 * M, 40.0 * M], 32.0 * M), Some(0..3));
        // Not past the cap: the run ends before it.
        assert_eq!(merge_run(&[10.0 * M, 12.0 * M, 15.0 * M], 32.0 * M), Some(0..2));
        // Segments at the cap are left alone, even two of them.
        assert_eq!(merge_run(&[40.0 * M, 40.0 * M], 32.0 * M), None);
        assert_eq!(merge_run(&[2.0 * M, 40.0 * M, 40.0 * M], 32.0 * M), None);
        // A too-large next segment starts a new run.
        assert_eq!(merge_run(&[2.0 * M, 20.0 * M, 20.0 * M], 64.0 * M), Some(1..3));
    }
}
