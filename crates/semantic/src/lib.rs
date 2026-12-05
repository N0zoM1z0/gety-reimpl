//! The semantic index service.
//!
//! Documents arrive through [`gy_host::plug::SemanticIndex::index`] and are
//! queued (a newer version of a document replaces a queued older one). A
//! background worker cuts each document into the reference's chunks
//! (`gy-embed`: title chunks always, content chunks for types with semantic
//! indexing), embeds `"passage: " + chunk` in length-sorted batches,
//! mean-pools and normalises, and stores the vectors in a `gy-vector`
//! store. Queries are embedded as `"query: " + text`; the 30 best chunks
//! are grouped to documents, as the reference does.
//!
//! The model is loaded on first use and dropped again after a while
//! without work, so an idle host does not keep hundreds of megabytes of
//! weights resident. Work pauses on request and is paced so a background
//! batch never monopolises the CPU (unless boosted).

use gy_embed::{Field, TextSplitter, Tokenizer};
use gy_host::plug::{SemanticIndex, SemanticProgress};
use gy_vector::{Chunk as VChunk, Store};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

/// Documents a query returns at most (the reference's value).
pub const QUERY_DOCS: usize = 30;
/// Cosine similarity below which a document is not a semantic match. The
/// reference's cut-off: on its own stored vectors, the documents it returns
/// are exactly those at or above 0.70 (up to quantisation noise at the
/// boundary), for the e5-style query/passage prefixes.
pub const MIN_SIMILARITY: f32 = 0.70;
/// Chunks embedded per batch.
const BATCH: usize = 16;
/// Tokens per embedded sequence (the model's limit).
const MAX_SEQ: usize = 512;
/// Drop the model after this long without use.
const IDLE_UNLOAD: Duration = Duration::from_secs(300);
/// Chunk index bit marking content (vs title) chunks in the store.
const CONTENT_BIT: u32 = 1 << 31;

/// A sentence encoder: token batches in, one vector per row out.
pub trait Encoder: Send + Sync {
    fn dim(&self) -> usize;
    /// Embed a right-padded batch; vectors need not be normalised.
    fn embed(&self, batch: &gy_embed::Batch) -> Result<Vec<Vec<f32>>, String>;
}

/// Loads the tokenizer and encoder (called lazily, possibly again after an
/// idle unload).
pub type Loader = Box<dyn Fn() -> Result<(Tokenizer, Arc<dyn Encoder>), String> + Send + Sync>;

struct Loaded {
    tokenizer: Arc<Tokenizer>,
    encoder: Arc<dyn Encoder>,
    last_used: Instant,
}

struct Job {
    title: String,
    /// `None`: read from the text source when the job runs.
    text: Option<String>,
    full: bool,
}

pub struct Semantic {
    me: Weak<Semantic>,
    store: Store,
    loader: Loader,
    model: Mutex<Option<Loaded>>,
    load_error: Mutex<Option<String>>,
    /// Keys in order (possibly stale: a key without a job is skipped) and
    /// their jobs.
    queue: Mutex<(VecDeque<u64>, HashMap<u64, Job>)>,
    text_source: std::sync::OnceLock<gy_host::plug::TextSource>,
    wake: Condvar,
    splitter: TextSplitter,
    paused: AtomicBool,
    boost: AtomicBool,
    stop: AtomicBool,
    done_docs: AtomicU64,
    threads: usize,
}

impl Semantic {
    /// Open the store at `dir` (vectors of `dim` dimensions) and start the
    /// worker. `threads` bounds the search scan's parallelism.
    pub fn start(dir: &std::path::Path, dim: usize, loader: Loader, threads: usize) -> std::io::Result<Arc<Semantic>> {
        let store = Store::open(dir, dim)?;
        let s = Arc::new_cyclic(|me| Semantic {
            me: me.clone(),
            store,
            loader,
            model: Mutex::new(None),
            load_error: Mutex::new(None),
            queue: Mutex::new((VecDeque::new(), HashMap::new())),
            text_source: std::sync::OnceLock::new(),
            wake: Condvar::new(),
            splitter: TextSplitter::new(),
            paused: AtomicBool::new(false),
            boost: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            done_docs: AtomicU64::new(0),
            threads: threads.max(1),
        });
        let w = s.me.clone();
        std::thread::Builder::new().name("gy-embed".into()).spawn(move || worker(w))?;
        Ok(s)
    }

    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.wake.notify_all();
        let _ = self.store.sync();
    }

    /// The model's handles, loading it if needed. The lock is released
    /// before the caller encodes, so queries do not wait behind a batch.
    fn handles(&self) -> Result<(Arc<Tokenizer>, Arc<dyn Encoder>), String> {
        let mut g = self.model.lock().unwrap();
        if g.is_none() {
            let (tokenizer, encoder) = (self.loader)().inspect_err(|e| *self.load_error.lock().unwrap() = Some(e.clone()))?;
            *self.load_error.lock().unwrap() = None;
            *g = Some(Loaded { tokenizer: Arc::new(tokenizer), encoder, last_used: Instant::now() });
        }
        let m = g.as_mut().unwrap();
        m.last_used = Instant::now();
        Ok((m.tokenizer.clone(), m.encoder.clone()))
    }

    fn with_model<R>(&self, f: impl FnOnce(&Tokenizer, &Arc<dyn Encoder>) -> R) -> Result<R, String> {
        let (tok, enc) = self.handles()?;
        Ok(f(&tok, &enc))
    }

    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
        self.with_model(|tok, enc| {
            let mut order: Vec<usize> = (0..texts.len()).collect();
            let encs: Vec<gy_embed::Encoding> = texts
                .iter()
                .map(|t| {
                    let mut e = tok.encode(t, true);
                    if e.ids.len() > MAX_SEQ {
                        // Keep `</s>` at the end of a truncated sequence.
                        let last = *e.ids.last().unwrap();
                        e.ids.truncate(MAX_SEQ);
                        e.offsets.truncate(MAX_SEQ);
                        e.ids[MAX_SEQ - 1] = last;
                    }
                    e
                })
                .collect();
            order.sort_by_key(|&i| encs[i].ids.len());
            let mut out = vec![Vec::new(); texts.len()];
            for group in order.chunks(BATCH) {
                let batch_encs: Vec<gy_embed::Encoding> = group.iter().map(|&i| encs[i].clone()).collect();
                let batch = tok.pad(&batch_encs);
                let vecs = enc.embed(&batch)?;
                for (&i, mut v) in group.iter().zip(vecs) {
                    gy_embed::l2_normalize(&mut v);
                    out[i] = v;
                }
            }
            Ok(out)
        })?
    }

    /// Embed and store one document.
    fn process(&self, key: u64, job: Job) -> Result<(), String> {
        let text = match (job.full, job.text) {
            (false, _) => String::new(),
            (true, Some(t)) => t,
            (true, None) => match self.text_source.get().map(|src| src(key)) {
                Some(Some(t)) => t,
                // Gone from the content index since it was queued.
                _ => return Ok(()),
            },
        };
        let (chunks, texts): (Vec<(Field, gy_embed::Chunk)>, Vec<String>) = self.with_model(|tok, _| {
            let fcs = self.splitter.document_chunks(tok, &job.title, &text, job.full);
            let texts = fcs
                .iter()
                .map(|fc| {
                    let src = if fc.field == Field::Title { &job.title } else { &text };
                    format!("{}{}", gy_embed::PASSAGE_PREFIX, &src[fc.chunk.start..fc.chunk.end])
                })
                .collect();
            (fcs.into_iter().map(|fc| (fc.field, fc.chunk)).collect(), texts)
        })?;
        let vecs = if texts.is_empty() { Vec::new() } else { self.embed_texts(&texts)? };
        let stored: Vec<VChunk> = chunks
            .iter()
            .zip(vecs)
            .enumerate()
            .map(|(i, ((field, c), v))| VChunk {
                index: i as u32 | if *field == Field::Content { CONTENT_BIT } else { 0 },
                start: c.start as u32,
                end: c.end as u32,
                vector: v,
            })
            .collect();
        self.store.put(key, &stored).map_err(|e| e.to_string())
    }

    fn unload_if_idle(&self) {
        let mut g = self.model.lock().unwrap();
        if g.as_ref().is_some_and(|m| m.last_used.elapsed() > IDLE_UNLOAD) {
            *g = None;
        }
    }

    pub fn load_error(&self) -> Option<String> {
        self.load_error.lock().unwrap().clone()
    }

    pub fn model_loaded(&self) -> bool {
        self.model.lock().unwrap().is_some()
    }
}

fn worker(me: Weak<Semantic>) {
    loop {
        let Some(s) = me.upgrade() else { return };
        let next = {
            let mut q = s.queue.lock().unwrap();
            loop {
                if s.stop.load(Ordering::SeqCst) {
                    return;
                }
                if !s.paused.load(Ordering::SeqCst)
                    && let Some(k) = q.0.pop_front()
                {
                    match q.1.remove(&k) {
                        Some(job) => break Some((k, job)),
                        // Deleted while queued.
                        None => continue,
                    }
                }
                let (g, t) = s.wake.wait_timeout(q, Duration::from_secs(5)).unwrap();
                q = g;
                if t.timed_out() {
                    break None;
                }
            }
        };
        match next {
            None => s.unload_if_idle(),
            Some((key, job)) => {
                let t = Instant::now();
                match s.process(key, job) {
                    Ok(()) => {
                        s.done_docs.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => {
                        // The model is unavailable: back off; the document stays out of the index.
                        eprintln!("gy-semantic: {e}");
                        std::thread::sleep(Duration::from_secs(5));
                    }
                }
                // Pacing: idle for half the time the work took, unless boosted.
                if !s.boost.load(Ordering::SeqCst) {
                    std::thread::sleep(t.elapsed() / 2);
                }
            }
        }
        drop(s);
    }
}

impl SemanticIndex for Semantic {
    fn index(&self, key: u64, title: &str, text: &str, full: bool) {
        // Only the title and flags are queued when the text can be read
        // back: a large backlog would otherwise hold every text in memory.
        let text = (full && self.text_source.get().is_none()).then(|| text.to_string());
        let mut q = self.queue.lock().unwrap();
        if q.1.insert(key, Job { title: title.to_string(), text, full }).is_none() {
            q.0.push_back(key);
        }
        self.wake.notify_all();
    }

    fn set_text_source(&self, source: gy_host::plug::TextSource) {
        let _ = self.text_source.set(source);
    }

    fn reads_text(&self) -> bool {
        self.text_source.get().is_some()
    }

    fn delete(&self, key: u64) {
        // The key stays in the order queue; the worker skips it.
        self.queue.lock().unwrap().1.remove(&key);
        let _ = self.store.delete(key);
    }

    fn search(&self, query: &str, filter: &(dyn Fn(u64) -> bool + Sync), k: usize) -> Vec<(u64, f32)> {
        match self.embed_query(query) {
            Some(q) => self.search_vector(&q, filter, k),
            None => Vec::new(),
        }
    }

    fn embed_query(&self, query: &str) -> Option<Vec<f32>> {
        self.embed_texts(&[format!("{}{}", gy_embed::QUERY_PREFIX, query)]).ok()?.pop()
    }

    fn search_vector(&self, vector: &[f32], filter: &(dyn Fn(u64) -> bool + Sync), k: usize) -> Vec<(u64, f32)> {
        self.store.search_docs(vector, k.max(1), MIN_SIMILARITY, filter, self.threads)
    }

    fn progress(&self) -> SemanticProgress {
        let pending = self.queue.lock().unwrap().1.len() as u64;
        SemanticProgress { done: self.store.counts().0 as u64, pending }
    }

    fn contains(&self, key: u64) -> bool {
        self.store.contains(key) || self.queue.lock().unwrap().1.contains_key(&key)
    }

    fn ready(&self) -> bool {
        self.model_loaded() || self.load_error().is_none()
    }

    fn pause(&self, paused: bool) {
        self.paused.store(paused, Ordering::SeqCst);
        self.wake.notify_all();
    }

    fn set_boost(&self, on: bool) {
        self.boost.store(on, Ordering::SeqCst);
        self.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bag-of-words "encoder" over a small vocabulary hash: similar
    /// texts get similar vectors.
    struct Bow;
    impl Encoder for Bow {
        fn dim(&self) -> usize {
            64
        }
        fn embed(&self, b: &gy_embed::Batch) -> Result<Vec<Vec<f32>>, String> {
            Ok((0..b.batch)
                .map(|r| {
                    let mut v = vec![0f32; 64];
                    for c in 0..b.seq_len {
                        if b.attention_mask[r * b.seq_len + c] == 1 {
                            let id = b.input_ids[r * b.seq_len + c] as usize;
                            if id > 3 {
                                v[id % 64] += 1.0;
                            }
                        }
                    }
                    v
                })
                .collect())
        }
    }

    fn tokenizer() -> Option<Tokenizer> {
        let p = std::env::var("GY_TEST_TOKENIZER").unwrap_or_else(|_| "/mnt/d/Installed Software/Gety/lib/models/gety-embed-v0/tokenizer.json".into());
        Tokenizer::from_file(p).ok()
    }

    #[test]
    fn indexes_searches_and_deletes() {
        let Some(_) = tokenizer() else {
            eprintln!("skipping: no tokenizer.json");
            return;
        };
        let dir = std::env::temp_dir().join(format!("gy-sem-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let loader: Loader = Box::new(|| Ok((tokenizer().ok_or("no tokenizer")?, Arc::new(Bow) as Arc<dyn Encoder>)));
        let s = Semantic::start(&dir, 64, loader, 2).unwrap();
        s.set_boost(true);
        s.index(1, "galaxy.md", "telescopes observe galaxies and nebulae", true);
        s.index(2, "recipe.md", "garlic noodle recipe with ginger", true);
        s.index(3, "notes.txt", "ignored content", false);
        for _ in 0..200 {
            if s.progress().pending == 0 && s.progress().done == 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(s.progress(), SemanticProgress { done: 3, pending: 0 });
        let hits = s.search("garlic noodle recipe", &|_| true, 30);
        assert_eq!(hits[0].0, 2, "{hits:?}");
        assert!(s.search("garlic", &|k| k != 2, 30).iter().all(|h| h.0 != 2));
        s.delete(2);
        assert!(s.search("garlic noodle recipe", &|_| true, 30).iter().all(|h| h.0 != 2));
        assert_eq!(s.progress().done, 2);
        s.shutdown();
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn queued_jobs_read_their_text_back() {
        let Some(_) = tokenizer() else {
            eprintln!("skipping: no tokenizer.json");
            return;
        };
        let dir = std::env::temp_dir().join(format!("gy-sem-src-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let loader: Loader = Box::new(|| Ok((tokenizer().ok_or("no tokenizer")?, Arc::new(Bow) as Arc<dyn Encoder>)));
        let s = Semantic::start(&dir, 64, loader, 2).unwrap();
        let texts: HashMap<u64, String> = [(1, "telescopes observe galaxies and nebulae"), (2, "garlic noodle recipe with ginger"), (3, "deleted")]
            .into_iter()
            .map(|(k, t)| (k, t.to_string()))
            .collect();
        assert!(!s.reads_text());
        s.set_text_source(Arc::new(move |k| texts.get(&k).cloned()));
        assert!(s.reads_text());
        s.pause(true);
        // No text is queued; a deleted job and one whose text is gone are skipped.
        for (k, title) in [(1, "galaxy.md"), (2, "recipe.md"), (3, "deleted.md"), (4, "vanished.md")] {
            s.index(k, title, "", true);
        }
        assert!(s.queue.lock().unwrap().1.values().all(|j| j.text.is_none()));
        s.delete(3);
        assert_eq!(s.progress().pending, 3);
        s.set_boost(true);
        s.pause(false);
        for _ in 0..200 {
            if s.progress().pending == 0 && s.queue.lock().unwrap().0.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(s.progress(), SemanticProgress { done: 2, pending: 0 });
        assert_eq!(s.search("garlic noodle recipe", &|_| true, 30)[0].0, 2);
        assert!(!s.contains(3) && !s.contains(4));
        s.shutdown();
        let _ = std::fs::remove_dir_all(dir);
    }
}
