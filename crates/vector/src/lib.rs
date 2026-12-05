//! The semantic index: one int8 vector per text chunk.
//!
//! # Layout
//!
//! A store is a directory with one append-only file `vectors.bin` of fixed
//! size records and an in-memory tombstone set rebuilt from the records:
//!
//! ```text
//! header: "GYVS" u32 version u32 dim u32 reserved
//! record: u64 key | u32 chunk | u32 start | u32 end | f32 scale | i8[dim] | pad to 8
//! ```
//!
//! `key` is the host's document key, `chunk` the chunk's index in its
//! document, `start..end` its byte range in the document text. A record
//! with `scale == 0` deletes every earlier record of its key (written by
//! [`Store::delete`]). Vectors are quantised symmetrically per vector,
//! `q = round(x / max|x| · 127)`, with `scale = 1 / ‖q‖`, so
//! `scale_a · scale_b · Σ q_a q_b` is exactly the cosine of the two int8
//! vectors — the reference's similarity (it quantises the query the same
//! way and compares int8 vectors by cosine; measured on its stored
//! vectors, `docs/reverse-engineering/04-search.md`).
//!
//! The file is memory-mapped for searching (resident memory stays at what
//! the OS caches) and compacted by [`Store::compact`] when deletes pile up.
//!
//! # Search
//!
//! An exhaustive scan: the query is quantised once, every live record is
//! scored with an integer dot product (AVX2 when available) in parallel
//! chunks, a bounded heap keeps the best `k` chunks, which are grouped per
//! document (best chunk wins). One million 384-dimension chunks scan in
//! tens of milliseconds on four cores — the reference keeps a 4-bit copy
//! of everything in RAM for the same job.

use memmap2::Mmap;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

const MAGIC: &[u8; 4] = b"GYVS";
/// Format version; 2 stores `1/‖q‖` as the scale.
pub const VERSION: u32 = 2;
const HEADER: usize = 16;
const FIXED: usize = 8 + 4 + 4 + 4 + 4;

/// One chunk to store.
#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    pub index: u32,
    pub start: u32,
    pub end: u32,
    /// Embedding (normalised or not; it is normalised on insert).
    pub vector: Vec<f32>,
}

/// A chunk hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkHit {
    pub key: u64,
    pub chunk: u32,
    pub start: u32,
    pub end: u32,
    pub score: f32,
}

struct Inner {
    file: File,
    map: Option<Mmap>,
    /// Records in the file (live and dead).
    records: usize,
    /// Record index of the latest delete marker per key: records of the key
    /// before it are dead.
    deleted_before: HashMap<u64, usize>,
    /// Keys with at least one live chunk → count.
    live: HashMap<u64, u32>,
    dead_records: usize,
}

pub struct Store {
    dir: PathBuf,
    dim: usize,
    rec: usize,
    inner: RwLock<Inner>,
}

fn record_size(dim: usize) -> usize {
    (FIXED + dim).next_multiple_of(8)
}

/// Quantise a vector: codes `round(x / max|x| · 127)` and scale `1 / ‖codes‖`.
pub fn quantize(v: &[f32]) -> (Vec<i8>, f32) {
    let max = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-30);
    let q: Vec<i8> = v.iter().map(|x| (x / max * 127.0).round().clamp(-127.0, 127.0) as i8).collect();
    let norm = q.iter().map(|&c| f32::from(c) * f32::from(c)).sum::<f32>().sqrt();
    let scale = if norm > 0.0 { 1.0 / norm } else { f32::MIN_POSITIVE };
    (q, scale)
}

impl Store {
    pub fn open(dir: &Path, dim: usize) -> io::Result<Store> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join("vectors.bin");
        let mut file = OpenOptions::new().read(true).append(true).create(true).open(&path)?;
        let len = file.metadata()?.len() as usize;
        let rec = record_size(dim);
        if len == 0 {
            let mut h = Vec::with_capacity(HEADER);
            h.extend_from_slice(MAGIC);
            h.extend_from_slice(&VERSION.to_le_bytes());
            h.extend_from_slice(&(dim as u32).to_le_bytes());
            h.extend_from_slice(&0u32.to_le_bytes());
            file.write_all(&h)?;
            file.sync_all()?;
        } else {
            let mut h = [0u8; HEADER];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut h)?;
            if &h[..4] != MAGIC || u32::from_le_bytes(h[4..8].try_into().unwrap()) != VERSION {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "not a vector store"));
            }
            let fdim = u32::from_le_bytes(h[8..12].try_into().unwrap()) as usize;
            if fdim != dim {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("store has dimension {fdim}, model has {dim}")));
            }
            // Drop a torn tail record.
            let whole = HEADER + (len - HEADER) / rec * rec;
            if whole != len {
                file.set_len(whole as u64)?;
            }
        }
        let s = Store {
            dir: dir.to_path_buf(),
            dim,
            rec,
            inner: RwLock::new(Inner { file, map: None, records: 0, deleted_before: HashMap::new(), live: HashMap::new(), dead_records: 0 }),
        };
        s.reload()?;
        Ok(s)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Re-map the file and rebuild the live-key bookkeeping.
    fn reload(&self) -> io::Result<()> {
        let mut g = self.inner.write().unwrap();
        g.map = None;
        let len = g.file.metadata()?.len() as usize;
        g.records = (len - HEADER) / self.rec;
        // SAFETY: the file is only appended to by this process while mapped
        // and never truncated below the mapped length while a map exists
        // (compaction drops the map first).
        g.map = if g.records > 0 { Some(unsafe { Mmap::map(&g.file)? }) } else { None };
        let mut deleted_before = HashMap::new();
        let mut keys = Vec::with_capacity(g.records);
        if let Some(m) = &g.map {
            for i in 0..g.records {
                let r = &m[HEADER + i * self.rec..];
                let key = u64::from_le_bytes(r[..8].try_into().unwrap());
                let scale = f32::from_le_bytes(r[20..24].try_into().unwrap());
                if scale == 0.0 {
                    deleted_before.insert(key, i);
                }
                keys.push((key, scale));
            }
        }
        let mut live: HashMap<u64, u32> = HashMap::new();
        let mut dead = 0;
        for (i, &(key, scale)) in keys.iter().enumerate() {
            let alive = scale != 0.0 && deleted_before.get(&key).is_none_or(|&d| i > d);
            if alive {
                *live.entry(key).or_default() += 1;
            } else {
                dead += 1;
            }
        }
        g.deleted_before = deleted_before;
        g.live = live;
        g.dead_records = dead;
        Ok(())
    }

    fn encode(&self, key: u64, c: &Chunk) -> Vec<u8> {
        let mut b = vec![0u8; self.rec];
        b[..8].copy_from_slice(&key.to_le_bytes());
        b[8..12].copy_from_slice(&c.index.to_le_bytes());
        b[12..16].copy_from_slice(&c.start.to_le_bytes());
        b[16..20].copy_from_slice(&c.end.to_le_bytes());
        let (q, scale) = quantize(&c.vector);
        b[20..24].copy_from_slice(&scale.max(f32::MIN_POSITIVE).to_le_bytes());
        for (d, x) in b[FIXED..FIXED + self.dim].iter_mut().zip(q) {
            *d = x as u8;
        }
        b
    }

    /// Replace a document's chunks.
    pub fn put(&self, key: u64, chunks: &[Chunk]) -> io::Result<()> {
        let mut buf = Vec::with_capacity((chunks.len() + 1) * self.rec);
        if self.contains(key) {
            buf.extend(self.delete_marker(key));
        }
        for c in chunks {
            if c.vector.len() != self.dim {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "wrong vector dimension"));
            }
            buf.extend(self.encode(key, c));
        }
        self.append(&buf)
    }

    fn delete_marker(&self, key: u64) -> Vec<u8> {
        let mut b = vec![0u8; self.rec];
        b[..8].copy_from_slice(&key.to_le_bytes());
        b
    }

    pub fn delete(&self, key: u64) -> io::Result<()> {
        if !self.contains(key) {
            return Ok(());
        }
        let m = self.delete_marker(key);
        self.append(&m)
    }

    fn append(&self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut g = self.inner.write().unwrap();
        g.map = None;
        g.file.write_all(bytes)?;
        // Update the bookkeeping from the appended records only.
        for r in bytes.chunks_exact(self.rec) {
            let i = g.records;
            g.records += 1;
            let key = u64::from_le_bytes(r[..8].try_into().unwrap());
            let scale = f32::from_le_bytes(r[20..24].try_into().unwrap());
            if scale == 0.0 {
                g.deleted_before.insert(key, i);
                let n = g.live.remove(&key).unwrap_or(0) as usize;
                g.dead_records += n + 1;
            } else {
                *g.live.entry(key).or_default() += 1;
            }
        }
        // SAFETY: see `reload`; the map is recreated after every append.
        g.map = Some(unsafe { Mmap::map(&g.file)? });
        Ok(())
    }

    /// Flush appended records to disk.
    pub fn sync(&self) -> io::Result<()> {
        self.inner.read().unwrap().file.sync_data()
    }

    pub fn contains(&self, key: u64) -> bool {
        self.inner.read().unwrap().live.contains_key(&key)
    }

    /// Documents and live chunks.
    pub fn counts(&self) -> (usize, usize) {
        let g = self.inner.read().unwrap();
        (g.live.len(), g.live.values().map(|&n| n as usize).sum())
    }

    /// Rewrite the file without dead records when they are a quarter or more.
    pub fn compact(&self) -> io::Result<()> {
        let mut g = self.inner.write().unwrap();
        if g.dead_records * 4 < g.records.max(1) {
            return Ok(());
        }
        let tmp = self.dir.join("vectors.tmp");
        {
            let mut out = io::BufWriter::new(File::create(&tmp)?);
            let m = g.map.as_ref().map(|m| &m[..]).unwrap_or(&[]);
            out.write_all(&m[..HEADER.min(m.len())])?;
            for i in 0..g.records {
                let r = &m[HEADER + i * self.rec..HEADER + (i + 1) * self.rec];
                let key = u64::from_le_bytes(r[..8].try_into().unwrap());
                let scale = f32::from_le_bytes(r[20..24].try_into().unwrap());
                if scale != 0.0 && g.deleted_before.get(&key).is_none_or(|&d| i > d) {
                    out.write_all(r)?;
                }
            }
            out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        }
        g.map = None;
        std::fs::rename(&tmp, self.dir.join("vectors.bin"))?;
        g.file = OpenOptions::new().read(true).append(true).open(self.dir.join("vectors.bin"))?;
        drop(g);
        self.reload()
    }

    /// Best `k` chunks for `query` among keys admitted by `filter`.
    pub fn search(&self, query: &[f32], k: usize, filter: &(dyn Fn(u64) -> bool + Sync), threads: usize) -> Vec<ChunkHit> {
        if query.len() != self.dim || k == 0 {
            return Vec::new();
        }
        let (q, qscale) = quantize(query);
        let g = self.inner.read().unwrap();
        let Some(m) = &g.map else { return Vec::new() };
        let n = g.records;
        let threads = threads.clamp(1, 32).min(n / 4096 + 1);
        let per = n.div_ceil(threads);
        let rec = self.rec;
        let dim = self.dim;
        let deleted = &g.deleted_before;
        let parts: Vec<Vec<Scored>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    let q = &q;
                    s.spawn(move || {
                        let mut heap: BinaryHeap<Scored> = BinaryHeap::with_capacity(k + 1);
                        let mut last_key = u64::MAX;
                        let mut last_ok = false;
                        for i in t * per..((t + 1) * per).min(n) {
                            let r = &m[HEADER + i * rec..HEADER + (i + 1) * rec];
                            let key = u64::from_le_bytes(r[..8].try_into().unwrap());
                            let scale = f32::from_le_bytes(r[20..24].try_into().unwrap());
                            if scale == 0.0 {
                                // A delete marker: the same key may follow
                                // (re-indexed), now live.
                                last_key = u64::MAX;
                                continue;
                            }
                            // A document's chunks are contiguous, written by
                            // one put: decide once per run (a hash lookup and
                            // the filter), not per chunk.
                            if key != last_key {
                                last_key = key;
                                last_ok = deleted.get(&key).is_none_or(|&d| i >= d) && filter(key);
                            }
                            if !last_ok {
                                continue;
                            }
                            // SAFETY: i8 and u8 have the same layout.
                            let codes = unsafe { std::slice::from_raw_parts(r[FIXED..FIXED + dim].as_ptr().cast::<i8>(), dim) };
                            let score = dot_i8(q, codes) as f32 * scale * qscale;
                            if heap.len() < k {
                                heap.push(Scored(score, i));
                            } else if heap.peek().is_some_and(|w| score > w.0) {
                                heap.pop();
                                heap.push(Scored(score, i));
                            }
                        }
                        heap.into_vec()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let mut all: Vec<Scored> = parts.into_iter().flatten().collect();
        all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        all.truncate(k);
        all.into_iter()
            .map(|Scored(score, i)| {
                let r = &m[HEADER + i * rec..];
                ChunkHit {
                    key: u64::from_le_bytes(r[..8].try_into().unwrap()),
                    chunk: u32::from_le_bytes(r[8..12].try_into().unwrap()),
                    start: u32::from_le_bytes(r[12..16].try_into().unwrap()),
                    end: u32::from_le_bytes(r[16..20].try_into().unwrap()),
                    score,
                }
            })
            .collect()
    }

    /// The `k` best documents scoring at least `min_score`, each scored by
    /// its best chunk, best first. Chunk candidates are widened until `k`
    /// distinct documents are found or the store is exhausted.
    pub fn search_docs(&self, query: &[f32], k: usize, min_score: f32, filter: &(dyn Fn(u64) -> bool + Sync), threads: usize) -> Vec<(u64, f32)> {
        let mut want = k.saturating_mul(4).max(16);
        loop {
            let hits = self.search(query, want, filter, threads);
            let exhausted = hits.len() < want || hits.last().is_some_and(|h| h.score < min_score);
            let mut seen = HashSet::new();
            let docs: Vec<(u64, f32)> = hits
                .into_iter()
                .filter(|h| h.score >= min_score && seen.insert(h.key))
                .map(|h| (h.key, h.score))
                .take(k)
                .collect();
            if docs.len() >= k || exhausted {
                return docs;
            }
            want = want.saturating_mul(4);
        }
    }
}

/// Min-heap entry (score, record index).
#[derive(PartialEq)]
struct Scored(f32, usize);
impl Eq for Scored {}
impl PartialOrd for Scored {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Scored {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        // Reversed: the heap's top is the worst kept score.
        o.0.partial_cmp(&self.0).unwrap_or(std::cmp::Ordering::Equal).then(self.1.cmp(&o.1))
    }
}

/// Integer dot product.
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected at run time.
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    dot_i8_scalar(a, b)
}

fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_si256();
    let mut i = 0;
    while i + 16 <= n {
        // SAFETY: 16 bytes are in bounds of both slices.
        let (va, vb) = unsafe {
            (
                _mm256_cvtepi8_epi16(_mm_loadu_si128(a.as_ptr().add(i).cast())),
                _mm256_cvtepi8_epi16(_mm_loadu_si128(b.as_ptr().add(i).cast())),
            )
        };
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
        i += 16;
    }
    let mut lanes = [0i32; 8];
    // SAFETY: storing 32 bytes into an 8 x i32 array.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc) };
    lanes.iter().sum::<i32>() + dot_i8_scalar(&a[i..n], &b[i..n])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gy-vec-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn v(seed: u64, dim: usize) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..dim)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    #[test]
    fn dot_products_agree() {
        let a: Vec<i8> = (0..385).map(|i| (i * 7 % 255 - 127) as i8).collect();
        let b: Vec<i8> = (0..385).map(|i| (i * 13 % 255 - 127) as i8).collect();
        assert_eq!(dot_i8(&a, &b), dot_i8_scalar(&a, &b));
    }

    #[test]
    fn quantisation_keeps_cosine() {
        let (a, b) = (v(1, 384), v(2, 384));
        let cos = |x: &[f32], y: &[f32]| {
            let d: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
            d / (x.iter().map(|p| p * p).sum::<f32>().sqrt() * y.iter().map(|q| q * q).sum::<f32>().sqrt())
        };
        let (qa, sa) = quantize(&a);
        let (qb, sb) = quantize(&b);
        let approx = dot_i8(&qa, &qb) as f32 * sa * sb;
        assert!((approx - cos(&a, &b)).abs() < 0.01, "{approx} vs {}", cos(&a, &b));
        let (qa2, sa2) = quantize(&a);
        assert!((dot_i8(&qa, &qa2) as f32 * sa * sa2 - 1.0).abs() < 0.01);
    }

    #[test]
    fn store_put_search_delete_reopen() {
        let dir = tmp("store");
        let dim = 64;
        let s = Store::open(&dir, dim).unwrap();
        for key in 1..=50u64 {
            let chunks: Vec<Chunk> = (0..3).map(|c| Chunk { index: c, start: c * 10, end: c * 10 + 9, vector: v(key * 10 + c as u64, dim) }).collect();
            s.put(key, &chunks).unwrap();
        }
        assert_eq!(s.counts(), (50, 150));
        // The query equals chunk 1 of key 7: that must be the best hit.
        let q = v(71, dim);
        let hits = s.search(&q, 5, &|_| true, 2);
        assert_eq!((hits[0].key, hits[0].chunk, hits[0].start), (7, 1, 10));
        assert!(hits[0].score > 0.98);
        assert!(s.search(&q, 5, &|k| k != 7, 2).iter().all(|h| h.key != 7));
        // Replace and delete.
        s.put(7, &[Chunk { index: 0, start: 0, end: 5, vector: v(999, dim) }]).unwrap();
        assert_ne!(s.search(&q, 1, &|_| true, 1)[0].key, 7);
        s.delete(8).unwrap();
        assert_eq!(s.counts(), (49, 145));
        let docs = s.search_docs(&v(999, dim), 10, f32::MIN, &|_| true, 4);
        assert_eq!(docs[0].0, 7);
        assert_eq!(docs.iter().filter(|d| d.0 == 7).count(), 1);
        // k distinct documents even though each has three chunks; a floor
        // drops weaker documents.
        assert_eq!(docs.len(), 10);
        assert!(s.search_docs(&v(999, dim), 10, 0.98, &|_| true, 4).iter().all(|d| d.1 >= 0.98));
        drop(s);
        let s = Store::open(&dir, dim).unwrap();
        assert_eq!(s.counts(), (49, 145));
        s.compact().unwrap();
        assert_eq!(s.counts(), (49, 145));
        assert_eq!(s.search_docs(&v(999, dim), 1, f32::MIN, &|_| true, 1)[0].0, 7);
        assert!(Store::open(&dir, 32).is_err());
        // Re-put at once: the old chunks, the delete marker and the new
        // chunks of one key lie next to each other.
        s.put(60, &[Chunk { index: 0, start: 0, end: 1, vector: v(600, dim) }]).unwrap();
        s.put(60, &[Chunk { index: 0, start: 0, end: 2, vector: v(601, dim) }]).unwrap();
        let hit = &s.search(&v(601, dim), 1, &|_| true, 1)[0];
        assert_eq!((hit.key, hit.end), (60, 2));
        assert!(s.search(&v(600, dim), 50, &|_| true, 1).iter().all(|h| h.key != 60 || h.end == 2));
        let _ = std::fs::remove_dir_all(dir);
    }
}
