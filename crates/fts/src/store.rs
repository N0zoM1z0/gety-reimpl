//! Compressed document store.
//!
//! Documents are packed in their local order into blocks of about
//! [`BLOCK_BYTES`] uncompressed bytes, each block compressed on its own with
//! zstd:
//!
//! ```text
//! block (uncompressed) := u32 n  u32 offset[n + 1]  payload
//! payload[i]           := u8 format  utf-8 text
//! ```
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

    pub fn add(&mut self, out: &mut Out, text: &str, format: u8) -> io::Result<()> {
        self.offsets.push(self.payload.len() as u32);
        self.payload.push(format);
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

    /// Document `i` of the block: format byte and text.
    pub fn doc(&self, i: usize) -> io::Result<(u8, &str)> {
        let n = self.len();
        let base = 4 + 4 * (n + 1);
        if i >= n || base > self.raw.len() {
            return Err(corrupt("document block index out of range"));
        }
        let a = base + le_u32(&self.raw, 4 + 4 * i) as usize;
        let b = base + le_u32(&self.raw, 8 + 4 * i) as usize;
        let bytes = self.raw.get(a..b).filter(|s| !s.is_empty()).ok_or_else(|| corrupt("document out of block"))?;
        let text = std::str::from_utf8(&bytes[1..]).map_err(|_| corrupt("document text is not UTF-8"))?;
        Ok((bytes[0], text))
    }
}

impl<'a> StoreView<'a> {
    fn entry(&self, b: usize) -> (u64, u32, u32) {
        let at = b * INDEX_ENTRY;
        (le_u64(self.index, at), le_u32(self.index, at + 8), le_u32(self.index, at + 12))
    }

    pub fn raw_block(&self, b: usize) -> io::Result<RawBlock> {
        let (off, first_doc, raw_len) = self.entry(b);
        let (end, next_doc, _) = self.entry(b + 1);
        if off > end || end > self.len || raw_len > i32::MAX as u32 {
            return Err(corrupt("document block out of range"));
        }
        let mut packed = vec![0u8; (end - off) as usize];
        read_exact_at(self.file, &mut packed, self.base + off)?;
        Ok(RawBlock { packed, first_doc, n_docs: next_doc.saturating_sub(first_doc), raw_len })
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
    pub fn with_docs(&self, b: usize, docs: &[u32], f: &mut dyn FnMut(usize, u8, &str)) -> io::Result<()> {
        let block = self.block(b)?;
        for (i, &d) in docs.iter().enumerate() {
            let (fmt, t) = block.doc(d.wrapping_sub(block.first_doc) as usize)?;
            f(i, fmt, t);
        }
        Ok(())
    }

    /// Like [`with_docs`](Self::with_docs), with each text cut to at most
    /// `max` bytes (at a character boundary; `f` is told whether it was
    /// cut). A block larger than the prefixes asked for (a large document
    /// has a block of its own) is decompressed only as far as they reach.
    pub fn with_doc_prefixes(&self, b: usize, docs: &[u32], max: usize, f: &mut dyn FnMut(usize, u8, &str, bool)) -> io::Result<()> {
        let r = self.raw_block(b)?;
        if (r.raw_len as usize) <= max.saturating_add(BLOCK_BYTES) {
            let block = unpack(&r)?;
            for (i, &d) in docs.iter().enumerate() {
                let (fmt, t) = block.doc(d.wrapping_sub(block.first_doc) as usize)?;
                let cut = floor_char_boundary(t, max);
                f(i, fmt, &t[..cut], cut < t.len());
            }
            return Ok(());
        }
        let mut dec = zstd::stream::read::Decoder::with_buffer(&r.packed[..])?;
        let mut head = [0u8; 4];
        dec.read_exact(&mut head)?;
        let n = u32::from_le_bytes(head) as usize;
        if n != r.n_docs as usize || 4 + 4 * (n + 1) > r.raw_len as usize {
            return Err(corrupt("document block has the wrong count"));
        }
        let mut offsets = vec![0u8; 4 * (n + 1)];
        dec.read_exact(&mut offsets)?;
        let off = |i: usize| le_u32(&offsets, 4 * i) as usize;
        let mut spans = Vec::with_capacity(docs.len());
        for &d in docs {
            let i = d.wrapping_sub(r.first_doc) as usize;
            if i >= n || off(i) >= off(i + 1) {
                return Err(corrupt("document block index out of range"));
            }
            // Format byte plus at most `max` text bytes.
            spans.push((off(i), off(i + 1).min(off(i).saturating_add(1 + max)), off(i + 1)));
        }
        let need = spans.iter().map(|s| s.1).max().unwrap_or(0);
        let mut payload = Vec::with_capacity(need);
        (&mut dec).take(need as u64).read_to_end(&mut payload)?;
        for (i, &(a, b, end)) in spans.iter().enumerate() {
            let bytes = payload.get(a..b).filter(|s| !s.is_empty()).ok_or_else(|| corrupt("document out of block"))?;
            let text = match std::str::from_utf8(&bytes[1..]) {
                Ok(t) => t,
                // Cut inside a character: keep the complete ones.
                Err(e) if e.error_len().is_none() && b < end => std::str::from_utf8(&bytes[1..1 + e.valid_up_to()]).expect("valid prefix"),
                Err(_) => return Err(corrupt("document text is not UTF-8")),
            };
            f(i, bytes[0], text, b < end);
        }
        Ok(())
    }

    pub fn doc(&self, doc: u32) -> io::Result<(u8, String)> {
        let block = self.block(self.block_of(doc))?;
        let (f, t) = block.doc(doc.wrapping_sub(block.first_doc) as usize)?;
        Ok((f, t.to_string()))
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
