//! Compressed document store.
//!
//! Documents are packed in their local order into blocks of about
//! [`BLOCK_BYTES`] uncompressed bytes, each block compressed on its own with
//! zstd:
//!
//! ```text
//! block (uncompressed) := u32 n  u32 offset[n + 1]  payload
//! payload[i]           := u8 format  utf-8 text
//!                       | u8 (format | 0x80)  u32 pages  u32 page_start[pages]  utf-8 text
//! ```
//!
//! The second form carries the byte offsets in the text where the pages
//! of a paged document (PDF pages, slides) start.
//!
//! The block index holds one 16-byte entry per block, plus a sentinel:
//! `u64 offset (in the store section)  u32 first_doc  u32 uncompressed_len`.
//! A document read decompresses one block; merges copy untouched blocks
//! verbatim.

use crate::segment::Out;
use crate::util::{corrupt, le_u32, le_u64};
use std::cell::RefCell;
use std::fs::File;
use std::io::{self, Read};

/// Called with a document's slot in the request, format byte, page
/// starts and text.
pub type DocFn<'a> = dyn FnMut(usize, u8, &[u32], &str) + 'a;
/// [`DocFn`] for a text prefix, also told whether the text was cut.
pub type PrefixFn<'a> = dyn FnMut(usize, u8, &[u32], &str, bool) + 'a;

/// Format-byte flag: a page table follows.
const PAGED: u8 = 0x80;

/// Bytes before the text of a stored document whose payload starts with
/// `head` (at least the first 5 bytes when there are that many).
fn header_len(head: &[u8]) -> usize {
    match head {
        [f, a, b, c, d, ..] if f & PAGED != 0 => 5 + 4 * u32::from_le_bytes([*a, *b, *c, *d]) as usize,
        _ => 1,
    }
}

/// A stored payload: format, page starts, text bytes.
fn split_doc(bytes: &[u8]) -> io::Result<(u8, Vec<u32>, &[u8])> {
    let Some(&f) = bytes.first() else { return Err(corrupt("document out of block")) };
    let h = header_len(bytes);
    if h > bytes.len() {
        return Err(corrupt("document page table out of block"));
    }
    let pages = bytes[5.min(h)..h].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok((f & !PAGED, pages, &bytes[h..]))
}

/// Target uncompressed block size. Small enough that reading one
/// document (snippets, the proximity re-rank of up to 200 candidates)
/// stays cheap: 8 KiB blocks read about twice as fast as 16 KiB ones for
/// ~6 % more space (and about six times as fast as 64 KiB ones). Only
/// writers use it: segments with other block sizes read the same.
pub const BLOCK_BYTES: usize = 8 * 1024;
pub const INDEX_ENTRY: usize = 16;
/// Target size of the compressed blocks inside a zstd frame (a large
/// document is one frame): prefix reads decode only the blocks they need.
const TARGET_CBLOCK: u32 = 4 * 1024;

pub struct StoreWriter {
    start: u64,
    payload: Vec<u8>,
    offsets: Vec<u32>,
    first_doc: u32,
    next_doc: u32,
    raw: Vec<u8>,
    pub index: Vec<u8>,
    cctx: zstd::bulk::Compressor<'static>,
}

impl StoreWriter {
    pub fn new(out: &Out, level: i32) -> io::Result<StoreWriter> {
        Ok(StoreWriter {
            start: out.pos,
            payload: Vec::with_capacity(BLOCK_BYTES + 4096),
            offsets: Vec::new(),
            first_doc: 0,
            next_doc: 0,
            raw: Vec::new(),
            index: Vec::new(),
            cctx: {
                let mut c = zstd::bulk::Compressor::new(level)?;
                // Small compressed blocks inside a large document's frame:
                // a prefix read stops after the first few.
                c.set_parameter(zstd::zstd_safe::CParameter::TargetCBlockSize(TARGET_CBLOCK))?;
                c
            },
        })
    }

    fn push_entry(&mut self, out: &Out, raw_len: usize) {
        self.index.extend_from_slice(&(out.pos - self.start).to_le_bytes());
        self.index.extend_from_slice(&self.first_doc.to_le_bytes());
        self.index.extend_from_slice(&(raw_len as u32).to_le_bytes());
    }

    /// Append a document; `pages` are the byte offsets where its pages
    /// start (empty: not paged).
    pub fn add(&mut self, out: &mut Out, text: &str, format: u8, pages: &[u32]) -> io::Result<()> {
        self.offsets.push(self.payload.len() as u32);
        if pages.is_empty() {
            self.payload.push(format & !PAGED);
        } else {
            self.payload.push(format | PAGED);
            self.payload.extend_from_slice(&(pages.len() as u32).to_le_bytes());
            for p in pages {
                self.payload.extend_from_slice(&p.to_le_bytes());
            }
        }
        self.payload.extend_from_slice(text.as_bytes());
        self.next_doc += 1;
        if self.payload.len() >= BLOCK_BYTES {
            self.flush(out)?;
        }
        Ok(())
    }

    fn flush(&mut self, out: &mut Out) -> io::Result<()> {
        if self.offsets.is_empty() {
            return Ok(());
        }
        self.raw.clear();
        self.raw.extend_from_slice(&(self.offsets.len() as u32).to_le_bytes());
        for &o in &self.offsets {
            self.raw.extend_from_slice(&o.to_le_bytes());
        }
        self.raw.extend_from_slice(&(self.payload.len() as u32).to_le_bytes());
        self.raw.extend_from_slice(&self.payload);
        let packed = self.cctx.compress(&self.raw)?;
        let raw_len = self.raw.len();
        self.push_entry(out, raw_len);
        out.write(&packed)?;
        self.first_doc = self.next_doc;
        self.offsets.clear();
        self.payload.clear();
        Ok(())
    }

    /// Append an already compressed block of `n_docs` documents.
    pub fn add_raw(&mut self, out: &mut Out, packed: &[u8], n_docs: u32, raw_len: u32) -> io::Result<()> {
        self.flush(out)?;
        self.push_entry(out, raw_len as usize);
        out.write(packed)?;
        self.next_doc += n_docs;
        self.first_doc = self.next_doc;
        Ok(())
    }

    /// Flush the last block and append the sentinel entry; returns the
    /// number of blocks.
    pub fn finish(&mut self, out: &mut Out) -> io::Result<u64> {
        self.flush(out)?;
        self.push_entry(out, 0);
        Ok((self.index.len() / INDEX_ENTRY - 1) as u64)
    }
}

thread_local! {
    static DCTX: RefCell<Option<zstd::bulk::Decompressor<'static>>> = const { RefCell::new(None) };
}

fn decompress(packed: &[u8], raw_len: usize) -> io::Result<Vec<u8>> {
    DCTX.with(|d| {
        let mut d = d.borrow_mut();
        if d.is_none() {
            *d = Some(zstd::bulk::Decompressor::new()?);
        }
        let out = d.as_mut().unwrap().decompress(packed, raw_len)?;
        if out.len() != raw_len {
            return Err(corrupt("document block has the wrong size"));
        }
        Ok(out)
    })
}

/// Read `buf.len()` bytes at `off` without moving a file cursor.
pub fn read_exact_at(file: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], off + done as u64)?;
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
}

/// Reads `[pos, end)` of a file with positioned reads, as needed: a
/// stream decoder pulls only the compressed bytes it decodes.
struct RangeReader<'a> {
    file: &'a File,
    pos: u64,
    end: u64,
}

impl Read for RangeReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = buf.len().min((self.end - self.pos) as usize);
        if n == 0 {
            return Ok(0);
        }
        read_exact_at(self.file, &mut buf[..n], self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

/// Compressed bytes read per request while streaming a block.
const STREAM_READ: usize = 16 * 1024;

/// Read-only view of a segment's document store. Blocks are read with
/// positioned reads rather than through the mapping, so reading documents
/// (snippets) does not grow the resident set.
#[derive(Clone, Copy)]
pub struct StoreView<'a> {
    pub file: &'a File,
    /// Absolute offset and length of the store section.
    pub base: u64,
    pub len: u64,
    pub index: &'a [u8],
    pub n_blocks: usize,
}

/// One block of a store, as stored.
pub struct RawBlock {
    pub packed: Vec<u8>,
    pub first_doc: u32,
    pub n_docs: u32,
    pub raw_len: u32,
}

/// A decompressed block.
pub struct Block {
    raw: Vec<u8>,
    pub first_doc: u32,
}

impl Block {
    pub fn len(&self) -> usize {
        le_u32(&self.raw, 0) as usize
    }

    /// Document `i` of the block: format byte, page starts and text.
    pub fn doc(&self, i: usize) -> io::Result<(u8, Vec<u32>, &str)> {
        let n = self.len();
        let base = 4 + 4 * (n + 1);
        if i >= n || base > self.raw.len() {
            return Err(corrupt("document block index out of range"));
        }
        let a = base + le_u32(&self.raw, 4 + 4 * i) as usize;
        let b = base + le_u32(&self.raw, 8 + 4 * i) as usize;
        let bytes = self.raw.get(a..b).filter(|s| !s.is_empty()).ok_or_else(|| corrupt("document out of block"))?;
        let (f, pages, text) = split_doc(bytes)?;
        let text = std::str::from_utf8(text).map_err(|_| corrupt("document text is not UTF-8"))?;
        Ok((f, pages, text))
    }
}

impl<'a> StoreView<'a> {
    fn entry(&self, b: usize) -> (u64, u32, u32) {
        let at = b * INDEX_ENTRY;
        (le_u64(self.index, at), le_u32(self.index, at + 8), le_u32(self.index, at + 12))
    }

    /// Block `b`'s extent in the store section, first document, document
    /// count and uncompressed size.
    fn extent(&self, b: usize) -> io::Result<(u64, u64, u32, u32, u32)> {
        let (off, first_doc, raw_len) = self.entry(b);
        let (end, next_doc, _) = self.entry(b + 1);
        if off > end || end > self.len || raw_len > i32::MAX as u32 {
            return Err(corrupt("document block out of range"));
        }
        Ok((off, end, first_doc, next_doc.saturating_sub(first_doc), raw_len))
    }

    pub fn raw_block(&self, b: usize) -> io::Result<RawBlock> {
        let (off, end, first_doc, n_docs, raw_len) = self.extent(b)?;
        let mut packed = vec![0u8; (end - off) as usize];
        read_exact_at(self.file, &mut packed, self.base + off)?;
        Ok(RawBlock { packed, first_doc, n_docs, raw_len })
    }

    pub fn block(&self, b: usize) -> io::Result<Block> {
        unpack(&self.raw_block(b)?)
    }

    /// Block holding `doc`.
    pub fn block_of(&self, doc: u32) -> usize {
        let (mut lo, mut hi) = (0usize, self.n_blocks);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.entry(mid).1 <= doc { lo = mid + 1 } else { hi = mid }
        }
        lo.saturating_sub(1)
    }

    /// Call `f` on each of `docs` (all in block `b`), decompressing the
    /// block once.
    pub fn with_docs(&self, b: usize, docs: &[u32], f: &mut DocFn) -> io::Result<()> {
        let block = self.block(b)?;
        for (i, &d) in docs.iter().enumerate() {
            let (fmt, pages, t) = block.doc(d.wrapping_sub(block.first_doc) as usize)?;
            f(i, fmt, &pages, t);
        }
        Ok(())
    }

    /// Like [`with_docs`](Self::with_docs), with each text cut to at most
    /// `max` bytes (at a character boundary; `f` is told whether it was
    /// cut). A block larger than the prefixes asked for (a large document
    /// has a block of its own) is decompressed only as far as they reach.
    pub fn with_doc_prefixes(&self, b: usize, docs: &[u32], max: usize, f: &mut PrefixFn) -> io::Result<()> {
        let (start, end, first_doc, n_docs, raw_len) = self.extent(b)?;
        if (raw_len as usize) <= max.saturating_add(BLOCK_BYTES) {
            let block = unpack(&self.raw_block(b)?)?;
            for (i, &d) in docs.iter().enumerate() {
                let (fmt, pages, t) = block.doc(d.wrapping_sub(block.first_doc) as usize)?;
                let cut = floor_char_boundary(t, max);
                f(i, fmt, &pages, &t[..cut], cut < t.len());
            }
            return Ok(());
        }
        // A large block (a large document has one of its own): decode it
        // as a stream that reads only the compressed bytes it needs.
        let packed = io::BufReader::with_capacity(STREAM_READ, RangeReader { file: self.file, pos: self.base + start, end: self.base + end });
        let mut dec = zstd::stream::read::Decoder::with_buffer(packed)?;
        let mut head = [0u8; 4];
        dec.read_exact(&mut head)?;
        let n = u32::from_le_bytes(head) as usize;
        if n != n_docs as usize || 4 + 4 * (n + 1) > raw_len as usize {
            return Err(corrupt("document block has the wrong count"));
        }
        let mut offsets = vec![0u8; 4 * (n + 1)];
        dec.read_exact(&mut offsets)?;
        let off = |i: usize| le_u32(&offsets, 4 * i) as usize;
        let mut payload = Vec::new();
        // Decode the payload up to `upto` bytes (or its end).
        let mut fill = |payload: &mut Vec<u8>, upto: usize| -> io::Result<()> {
            if payload.len() < upto {
                (&mut dec).take((upto - payload.len()) as u64).read_to_end(payload)?;
            }
            Ok(())
        };
        let mut spans = Vec::with_capacity(docs.len());
        for &d in docs {
            let i = d.wrapping_sub(first_doc) as usize;
            if i >= n || off(i) >= off(i + 1) {
                return Err(corrupt("document block index out of range"));
            }
            // The header (format byte, page table) plus at most `max` text bytes.
            fill(&mut payload, off(i + 1).min(off(i) + 5))?;
            let head = payload.get(off(i)..).ok_or_else(|| corrupt("document out of block"))?;
            let h = header_len(&head[..head.len().min(off(i + 1) - off(i))]);
            spans.push((off(i), off(i + 1).min(off(i).saturating_add(h).saturating_add(max)), off(i + 1)));
        }
        let need = spans.iter().map(|s| s.1).max().unwrap_or(0);
        fill(&mut payload, need)?;
        for (i, &(a, b, end)) in spans.iter().enumerate() {
            let bytes = payload.get(a..b).filter(|s| !s.is_empty()).ok_or_else(|| corrupt("document out of block"))?;
            let (fmt, pages, text) = split_doc(bytes)?;
            let text = match std::str::from_utf8(text) {
                Ok(t) => t,
                // Cut inside a character: keep the complete ones.
                Err(e) if e.error_len().is_none() && b < end => std::str::from_utf8(&text[..e.valid_up_to()]).expect("valid prefix"),
                Err(_) => return Err(corrupt("document text is not UTF-8")),
            };
            f(i, fmt, &pages, text, b < end);
        }
        Ok(())
    }

    pub fn doc(&self, doc: u32) -> io::Result<(u8, Vec<u32>, String)> {
        let block = self.block(self.block_of(doc))?;
        let (f, pages, t) = block.doc(doc.wrapping_sub(block.first_doc) as usize)?;
        Ok((f, pages, t.to_string()))
    }
}

/// The largest character boundary of `s` at or below `max`.
pub fn floor_char_boundary(s: &str, max: usize) -> usize {
    if max >= s.len() {
        return s.len();
    }
    let mut i = max;
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Decompress a block read with [`StoreView::raw_block`].
pub fn unpack(r: &RawBlock) -> io::Result<Block> {
    let raw = decompress(&r.packed, r.raw_len as usize)?;
    let block = Block { raw, first_doc: r.first_doc };
    if block.len() != r.n_docs as usize {
        return Err(corrupt("document block has the wrong count"));
    }
    Ok(block)
}
