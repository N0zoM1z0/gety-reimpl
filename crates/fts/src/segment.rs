//! Immutable segment files: writer and memory-mapped reader.
//!
//! ```text
//! header      "GYFTSEG\0" u32 version u32 0                       16 bytes
//! store       zstd blocks of documents (see store.rs)
//! postings    per term, in dictionary order: (varint(gap << 1 | tf == 1) [varint(tf)])*,
//!             then the precomputed prefix unions in prefix order (see prefix.rs)
//! dict        front-coded blocks (see dict.rs)
//! padding     to 8 bytes
//! dict index  u64 per dictionary block
//! store index 16 bytes per document block + sentinel
//! keys        u64 per document (host keys, local document order)
//! lens        u32 per document (token count, punctuation included)
//! pdict       prefix dictionary (same format as dict), padding, its block index
//! footer      22 × u64: magic, counts, section offsets, checksum of the footer
//! ```
//!
//! Postings hold no positions: snippets re-tokenize the stored text. `gap`
//! is the distance to the previous document minus one (the first document
//! counts from zero), so dense lists cost one byte per document.

use crate::dict::{DictView, DictWriter, TermInfo};
use crate::prefix::PrefixBuilder;
use crate::store::{INDEX_ENTRY, StoreView, StoreWriter};
use crate::util::{checksum, corrupt, get_varint, le_u32, le_u64, put_varint};
use memmap2::Mmap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

const HEADER: &[u8; 8] = b"GYFTSEG\0";
const FOOTER_MAGIC: u64 = u64::from_le_bytes(*b"GYFTEND\0");
const VERSION: u32 = 1;
const HEADER_LEN: u64 = 16;
const FOOTER_FIELDS: usize = 22;
const FOOTER_LEN: u64 = FOOTER_FIELDS as u64 * 8;

/// Sequential file writer that tracks its position.
pub struct Out {
    w: BufWriter<File>,
    pub pos: u64,
}

impl Out {
    pub fn write(&mut self, b: &[u8]) -> io::Result<()> {
        self.w.write_all(b)?;
        self.pos += b.len() as u64;
        Ok(())
    }

    fn pad8(&mut self) -> io::Result<()> {
        let n = (8 - self.pos % 8) % 8;
        self.write(&[0u8; 8][..n as usize])
    }
}

/// Encode one posting list.
pub fn encode_postings(out: &mut Vec<u8>, postings: impl IntoIterator<Item = (u32, u32)>) -> u32 {
    let mut next = 0u32;
    let mut df = 0u32;
    for (doc, tf) in postings {
        debug_assert!(doc >= next && tf > 0);
        let gap = (doc - next) as u64;
        if tf == 1 {
            put_varint(out, gap << 1 | 1);
        } else {
            put_varint(out, gap << 1);
            put_varint(out, tf as u64);
        }
        next = doc + 1;
        df += 1;
    }
    df
}

/// Decodes one posting list: `(local doc, term frequency)` in doc order.
#[derive(Clone)]
pub struct PostingsIter<'a> {
    buf: &'a [u8],
    pos: usize,
    next: u32,
    left: u32,
}

impl<'a> PostingsIter<'a> {
    pub fn new(buf: &'a [u8], df: u32) -> Self {
        PostingsIter { buf, pos: 0, next: 0, left: df }
    }
}

impl Iterator for PostingsIter<'_> {
    type Item = (u32, u32);

    #[inline]
    fn next(&mut self) -> Option<(u32, u32)> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let v = match self.buf.get(self.pos) {
            Some(&b) if b < 0x80 => {
                self.pos += 1;
                b as u64
            }
            _ => get_varint(self.buf, &mut self.pos),
        };
        let doc = self.next.wrapping_add((v >> 1) as u32);
        let tf = if v & 1 == 1 { 1 } else { (get_varint(self.buf, &mut self.pos) as u32).max(1) };
        self.next = doc.wrapping_add(1);
        Some((doc, tf))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left as usize, Some(self.left as usize))
    }
}

/// Writes one segment file: documents first, then terms in sorted order.
pub struct SegmentWriter {
    out: Out,
    store: StoreWriter,
    keys: Vec<u8>,
    lens: Vec<u8>,
    n_docs: u32,
    total_tokens: u64,
    store_done: Option<(u64, u64, u64, Vec<u8>)>, // offset, len, blocks, index
    postings_off: u64,
    dict: DictWriter,
    prefixes: PrefixBuilder,
    scratch: Vec<u8>,
}

impl SegmentWriter {
    pub fn create(path: &Path, level: i32) -> io::Result<SegmentWriter> {
        let file = File::create(path)?;
        let mut out = Out { w: BufWriter::with_capacity(256 * 1024, file), pos: 0 };
        out.write(HEADER)?;
        out.write(&VERSION.to_le_bytes())?;
        out.write(&0u32.to_le_bytes())?;
        let store = StoreWriter::new(&out, level)?;
        Ok(SegmentWriter {
            out,
            store,
            keys: Vec::new(),
            lens: Vec::new(),
            n_docs: 0,
            total_tokens: 0,
            store_done: None,
            postings_off: 0,
            dict: DictWriter::default(),
            prefixes: PrefixBuilder::default(),
            scratch: Vec::new(),
        })
    }

    fn note_doc(&mut self, key: u64, dl: u32) {
        self.keys.extend_from_slice(&key.to_le_bytes());
        self.lens.extend_from_slice(&dl.to_le_bytes());
        self.n_docs += 1;
        self.total_tokens += dl as u64;
    }

    /// Append the next document (local ids are assigned in call order).
    pub fn add_doc(&mut self, key: u64, dl: u32, text: &str, format: u8, pages: &[u32]) -> io::Result<()> {
        debug_assert!(self.store_done.is_none());
        self.note_doc(key, dl);
        self.store.add(&mut self.out, text, format, pages)
    }

    /// Append a compressed document block copied from another segment.
    pub fn add_raw_docs(&mut self, packed: &[u8], keys: &[u64], lens: &[u32], raw_len: u32) -> io::Result<()> {
        debug_assert!(self.store_done.is_none());
        for (&k, &l) in keys.iter().zip(lens) {
            self.note_doc(k, l);
        }
        self.store.add_raw(&mut self.out, packed, keys.len() as u32, raw_len)
    }

    pub fn n_docs(&self) -> u32 {
        self.n_docs
    }

    fn finish_store(&mut self) -> io::Result<()> {
        if self.store_done.is_none() {
            let blocks = self.store.finish(&mut self.out)?;
            let index = std::mem::take(&mut self.store.index);
            self.store_done = Some((HEADER_LEN, self.out.pos - HEADER_LEN, blocks, index));
            self.postings_off = self.out.pos;
        }
        Ok(())
    }

    /// Append the next term (bytewise greater than the previous one) with
    /// its postings in doc order; terms without postings are skipped.
    pub fn add_term(&mut self, term: &[u8], postings: impl IntoIterator<Item = (u32, u32)>) -> io::Result<()> {
        self.finish_store()?;
        self.scratch.clear();
        let df = encode_postings(&mut self.scratch, postings);
        if df == 0 {
            return Ok(());
        }
        let scratch = std::mem::take(&mut self.scratch);
        let r = self.add_term_encoded(term, df, &scratch);
        self.scratch = scratch;
        r
    }

    /// Append the next term with postings already in the on-disk encoding.
    pub fn add_term_encoded(&mut self, term: &[u8], df: u32, encoded: &[u8]) -> io::Result<()> {
        self.finish_store()?;
        if df == 0 {
            return Ok(());
        }
        let info = TermInfo { df, off: self.out.pos - self.postings_off, len: encoded.len() as u32 };
        self.dict.add(term, info);
        self.prefixes.observe(self.n_docs, term, PostingsIter::new(encoded, df));
        self.out.write(encoded)
    }

    /// Write the remaining sections and the footer, flush and fsync;
    /// returns the file length.
    pub fn finish(mut self) -> io::Result<u64> {
        self.finish_store()?;
        let (store_off, store_len, store_blocks, store_index) = self.store_done.take().unwrap();
        let mut pdict = DictWriter::default();
        for (prefix, df, encoded) in std::mem::take(&mut self.prefixes).finish(self.n_docs) {
            pdict.add(&prefix, TermInfo { df, off: self.out.pos - self.postings_off, len: encoded.len() as u32 });
            self.out.write(&encoded)?;
        }
        let postings_len = self.out.pos - self.postings_off;
        let dict_off = self.out.pos;
        let dict = std::mem::take(&mut self.dict);
        self.out.write(&dict.data)?;
        let dict_len = dict.data.len() as u64;
        self.out.pad8()?;
        let dict_index_off = self.out.pos;
        for o in &dict.index {
            self.out.write(&o.to_le_bytes())?;
        }
        let store_index_off = self.out.pos;
        self.out.write(&store_index)?;
        let keys_off = self.out.pos;
        let keys = std::mem::take(&mut self.keys);
        self.out.write(&keys)?;
        let lens_off = self.out.pos;
        let lens = std::mem::take(&mut self.lens);
        self.out.write(&lens)?;
        let pdict_off = self.out.pos;
        self.out.write(&pdict.data)?;
        self.out.pad8()?;
        let pdict_index_off = self.out.pos;
        for o in &pdict.index {
            self.out.write(&o.to_le_bytes())?;
        }
        let mut footer = [0u64; FOOTER_FIELDS];
        footer[..21].copy_from_slice(&[
            FOOTER_MAGIC,
            self.n_docs as u64,
            dict.n_terms,
            self.total_tokens,
            store_off,
            store_len,
            self.postings_off,
            postings_len,
            dict_off,
            dict_len,
            dict_index_off,
            dict.index.len() as u64,
            store_index_off,
            store_blocks,
            keys_off,
            lens_off,
            pdict_off,
            pdict.data.len() as u64,
            pdict_index_off,
            pdict.index.len() as u64,
            pdict.n_terms,
        ]);
        let bytes: Vec<u8> = footer[..21].iter().flat_map(|v| v.to_le_bytes()).collect();
        footer[21] = checksum(&bytes);
        self.out.write(&bytes)?;
        self.out.write(&footer[21].to_le_bytes())?;
        let len = self.out.pos;
        let file = self.out.w.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
        Ok(len)
    }
}

/// A memory-mapped, immutable segment.
pub struct Segment {
    map: Mmap,
    file: File,
    pub n_docs: u32,
    pub n_terms: u64,
    pub total_tokens: u64,
    pub file_len: u64,
    store: (usize, usize),
    n_store_blocks: usize,
    store_index: usize,
    postings: (usize, usize),
    dict: (usize, usize),
    dict_index: usize,
    n_dict_blocks: usize,
    keys: usize,
    lens: usize,
    pdict: (usize, usize),
    pdict_index: usize,
    n_pdict_blocks: usize,
    n_prefixes: u64,
}

impl Segment {
    pub fn open(path: &Path) -> io::Result<Segment> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let bad = |what: &str| corrupt(format!("segment {}: {what}", path.display()));
        if file_len < HEADER_LEN + FOOTER_LEN {
            return Err(bad("truncated"));
        }
        // SAFETY: segment files are written once, fsynced and never modified
        // afterwards; the index owns its directory, so nothing truncates or
        // rewrites a file while it is mapped. Every read below is bounds
        // checked against the mapping's length.
        let map = unsafe { Mmap::map(&file)? };
        let m = &map[..];
        if &m[..8] != HEADER || le_u32(m, 8) != VERSION {
            return Err(bad("bad header"));
        }
        let fstart = (file_len - FOOTER_LEN) as usize;
        let f: Vec<u64> = (0..FOOTER_FIELDS).map(|i| le_u64(m, fstart + 8 * i)).collect();
        if f[0] != FOOTER_MAGIC || f[21] != checksum(&m[fstart..fstart + 21 * 8]) {
            return Err(bad("bad footer (torn write?)"));
        }
        let n_docs = u32::try_from(f[1]).map_err(|_| bad("document count"))?;
        let end = fstart as u64;
        let range = |off: u64, len: u64| -> io::Result<(usize, usize)> {
            match off.checked_add(len) {
                Some(e) if off >= HEADER_LEN && e <= end => Ok((off as usize, e as usize)),
                _ => Err(bad("section out of range")),
            }
        };
        let store = range(f[4], f[5])?;
        let postings = range(f[6], f[7])?;
        let dict = range(f[8], f[9])?;
        let n_dict_blocks = f[11] as usize;
        let n_store_blocks = f[13] as usize;
        range(f[10], (n_dict_blocks as u64).saturating_mul(8))?;
        range(f[12], (n_store_blocks as u64 + 1).saturating_mul(INDEX_ENTRY as u64))?;
        range(f[14], f[1] * 8)?;
        range(f[15], f[1] * 4)?;
        let pdict = range(f[16], f[17])?;
        let n_pdict_blocks = f[19] as usize;
        range(f[18], (n_pdict_blocks as u64).saturating_mul(8))?;
        if n_dict_blocks as u64 != f[2].div_ceil(crate::dict::BLOCK_TERMS as u64)
            || n_pdict_blocks as u64 != f[20].div_ceil(crate::dict::BLOCK_TERMS as u64)
        {
            return Err(bad("dictionary block count"));
        }
        Ok(Segment {
            n_docs,
            n_terms: f[2],
            total_tokens: f[3],
            file_len,
            store,
            n_store_blocks,
            store_index: f[12] as usize,
            postings,
            dict,
            dict_index: f[10] as usize,
            n_dict_blocks,
            keys: f[14] as usize,
            lens: f[15] as usize,
            pdict,
            pdict_index: f[18] as usize,
            n_pdict_blocks,
            n_prefixes: f[20],
            map,
            file,
        })
    }

    #[inline]
    pub fn key(&self, doc: u32) -> u64 {
        le_u64(&self.map, self.keys + doc as usize * 8)
    }

    #[inline]
    pub fn dl(&self, doc: u32) -> u32 {
        le_u32(&self.map, self.lens + doc as usize * 4)
    }

    pub fn dict(&self) -> DictView<'_> {
        DictView {
            data: &self.map[self.dict.0..self.dict.1],
            index: &self.map[self.dict_index..self.dict_index + self.n_dict_blocks * 8],
            n_blocks: self.n_dict_blocks,
            n_terms: self.n_terms,
        }
    }

    /// The stored union of all terms starting with `prefix`, if the
    /// segment has one (see prefix.rs).
    pub fn prefix_union(&self, prefix: &[u8]) -> Option<TermInfo> {
        DictView {
            data: &self.map[self.pdict.0..self.pdict.1],
            index: &self.map[self.pdict_index..self.pdict_index + self.n_pdict_blocks * 8],
            n_blocks: self.n_pdict_blocks,
            n_terms: self.n_prefixes,
        }
        .get(prefix)
    }

    pub fn store(&self) -> StoreView<'_> {
        StoreView {
            file: &self.file,
            base: self.store.0 as u64,
            len: (self.store.1 - self.store.0) as u64,
            index: &self.map[self.store_index..self.store_index + (self.n_store_blocks + 1) * INDEX_ENTRY],
            n_blocks: self.n_store_blocks,
        }
    }

    pub fn postings(&self, info: TermInfo) -> PostingsIter<'_> {
        let p = &self.map[self.postings.0..self.postings.1];
        let a = (info.off as usize).min(p.len());
        let b = a.saturating_add(info.len as usize).min(p.len());
        PostingsIter::new(&p[a..b], info.df)
    }

    /// Format byte, page starts and text of local document `doc`.
    pub fn doc(&self, doc: u32) -> io::Result<(u8, Vec<u32>, String)> {
        if doc >= self.n_docs {
            return Err(corrupt("document out of range"));
        }
        self.store().doc(doc)
    }

    /// Drop the mapping's resident pages; they are read back from the file
    /// on next use. Keeps an idle process small (no-op off Unix, where the
    /// system trims working sets itself).
    pub fn release(&self) {
        #[cfg(unix)]
        // SAFETY: the mapping is a read-only, shared mapping of a file that
        // is never modified; after MADV_DONTNEED its pages are simply
        // re-read from that file, so every reference into the mapping keeps
        // seeing the same bytes.
        unsafe {
            let _ = self.map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
        }
    }

    /// Bytes of postings and dictionary (the inverted index proper).
    pub fn index_bytes(&self) -> u64 {
        (self.postings.1 - self.postings.0 + self.dict.1 - self.dict.0 + self.n_dict_blocks * 8 + self.pdict.1 - self.pdict.0
            + self.n_pdict_blocks * 8) as u64
    }

    /// Bytes of the compressed document store.
    pub fn store_bytes(&self) -> u64 {
        (self.store.1 - self.store.0) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postings_roundtrip() {
        let list = vec![(0, 1), (1, 3), (2, 1), (1000, 1), (1001, 70000), (u32::MAX - 1, 2)];
        let mut b = Vec::new();
        assert_eq!(encode_postings(&mut b, list.iter().copied()), list.len() as u32);
        assert_eq!(PostingsIter::new(&b, list.len() as u32).collect::<Vec<_>>(), list);
    }

    #[test]
    fn segment_roundtrip_and_torn_files() {
        let dir = std::env::temp_dir().join(format!("gy-fts-seg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("1.seg");
        let mut w = SegmentWriter::create(&path, 3).unwrap();
        let big = "word ".repeat(30_000);
        for i in 0..50u64 {
            let text = if i == 7 { big.clone() } else { format!("doc {i} text") };
            // Paged: the big document (a block of its own) and a small one.
            let pages: &[u32] = match i {
                7 => &[0, 60_000, 120_000],
                9 => &[0, 4],
                _ => &[],
            };
            w.add_doc(100 + i, i as u32, &text, (i % 2) as u8, pages).unwrap();
        }
        w.add_term(b"doc", (0..50).map(|d| (d, 1))).unwrap();
        w.add_term(b"empty", std::iter::empty()).unwrap();
        w.add_term(b"text", [(3, 2), (49, 1)]).unwrap();
        let len = w.finish().unwrap();
        let s = Segment::open(&path).unwrap();
        assert_eq!((s.n_docs, s.n_terms, s.file_len), (50, 2, len));
        assert_eq!(s.total_tokens, (0..50).sum::<u64>());
        assert_eq!((s.key(49), s.dl(49)), (149, 49));
        assert_eq!(s.doc(3).unwrap(), (1, vec![], "doc 3 text".to_string()));
        assert_eq!(s.doc(7).unwrap().2.len(), big.len());
        assert_eq!(s.doc(7).unwrap().1, [0, 60_000, 120_000]);
        assert_eq!(s.doc(9).unwrap(), (1, vec![0, 4], "doc 9 text".to_string()));
        assert_eq!(s.doc(49).unwrap(), (1, vec![], "doc 49 text".to_string()));
        assert!(s.doc(50).is_err());
        // Prefix reads skip the page table, whether the block is decoded
        // whole or only as far as the prefixes reach.
        for max in [6, 100] {
            let st = s.store();
            let mut got = Vec::new();
            for d in [7u32, 9] {
                st.with_doc_prefixes(st.block_of(d), &[d], max, &mut |_, f, p, t, cut| got.push((f, p.to_vec(), t.to_string(), cut))).unwrap();
            }
            let big_prefix = &big[..max];
            assert_eq!(got[0], (1, vec![0, 60_000, 120_000], big_prefix.to_string(), true), "max {max}");
            assert_eq!(got[1], (1, vec![0, 4], "doc 9 text"[..max.min(10)].to_string(), max < 10), "max {max}");
        }
        let info = s.dict().get(b"text").unwrap();
        assert_eq!(s.postings(info).collect::<Vec<_>>(), [(3, 2), (49, 1)]);
        assert!(s.dict().get(b"empty").is_none());
        drop(s);
        // A torn (truncated) file is rejected.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 5]).unwrap();
        assert!(Segment::open(&path).is_err());
        std::fs::write(&path, &bytes[..10]).unwrap();
        assert!(Segment::open(&path).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stores_prefix_unions() {
        let dir = std::env::temp_dir().join(format!("gy-fts-prefix-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("2.seg");
        let mut w = SegmentWriter::create(&path, 3).unwrap();
        let n = 5000u32;
        for i in 0..n {
            w.add_doc(i as u64, 3, "x", 0, &[]).unwrap();
        }
        w.add_term(b"aa", (0..n).map(|d| (d, 1))).unwrap();
        w.add_term(b"ab", (0..n).step_by(2).map(|d| (d, 2))).unwrap();
        w.add_term(b"b", [(1, 1)]).unwrap();
        w.finish().unwrap();
        let s = Segment::open(&path).unwrap();
        let info = s.prefix_union(b"a").unwrap();
        assert_eq!(info.df, n);
        let u: Vec<(u32, u32)> = s.postings(info).take(2).collect();
        assert_eq!(u, [(0, 3), (1, 1)]);
        assert!(s.prefix_union(b"aa").is_none() && s.prefix_union(b"b").is_none());
        drop(s);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
