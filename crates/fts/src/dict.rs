//! Sorted term dictionary: front-coded blocks plus a block index.
//!
//! Terms are sorted bytewise. Every block holds [`BLOCK_TERMS`] terms (the
//! last one fewer) and starts with the absolute postings offset of its first
//! term, then one entry per term:
//!
//! ```text
//! block  := varint(postings_base) entry*
//! entry  := varint(shared_prefix_len) varint(suffix_len) suffix
//!           varint(doc_freq) varint(postings_len)
//! ```
//!
//! The first entry of a block has no shared prefix, so the block index (one
//! `u64` offset per block) can be binary-searched on first terms directly.
//! Postings of consecutive terms are contiguous, so offsets are the base
//! plus the running sum of lengths.

use crate::util::{get_varint, le_u64, put_varint};

pub const BLOCK_TERMS: usize = 32;

/// Where a term's postings live (relative to the postings section).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TermInfo {
    pub df: u32,
    pub off: u64,
    pub len: u32,
}

#[derive(Default)]
pub struct DictWriter {
    pub data: Vec<u8>,
    pub index: Vec<u64>,
    prev: Vec<u8>,
    in_block: usize,
    pub n_terms: u64,
}

impl DictWriter {
    /// Add the next term (strictly greater than the previous one).
    pub fn add(&mut self, term: &[u8], info: TermInfo) {
        debug_assert!(self.n_terms == 0 || term > self.prev.as_slice());
        let shared = if self.in_block == 0 {
            self.index.push(self.data.len() as u64);
            put_varint(&mut self.data, info.off);
            0
        } else {
            term.iter().zip(&self.prev).take_while(|(a, b)| a == b).count()
        };
        put_varint(&mut self.data, shared as u64);
        put_varint(&mut self.data, (term.len() - shared) as u64);
        self.data.extend_from_slice(&term[shared..]);
        put_varint(&mut self.data, info.df as u64);
        put_varint(&mut self.data, info.len as u64);
        self.prev.clear();
        self.prev.extend_from_slice(term);
        self.in_block = (self.in_block + 1) % BLOCK_TERMS;
        self.n_terms += 1;
    }
}

/// Read-only view of a dictionary inside a segment.
#[derive(Clone, Copy)]
pub struct DictView<'a> {
    pub data: &'a [u8],
    pub index: &'a [u8],
    pub n_blocks: usize,
    pub n_terms: u64,
}

/// Decoding state inside one block.
struct BlockCursor<'a> {
    data: &'a [u8],
    pos: usize,
    off: u64,
    left: usize,
    term: Vec<u8>,
}

impl<'a> BlockCursor<'a> {
    #[inline]
    fn next(&mut self) -> Option<TermInfo> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let d = self.data;
        let shared = get_varint(d, &mut self.pos) as usize;
        let slen = get_varint(d, &mut self.pos) as usize;
        let end = (self.pos + slen).min(d.len());
        self.term.truncate(shared.min(self.term.len()));
        self.term.extend_from_slice(&d[self.pos.min(end)..end]);
        self.pos = end;
        let df = get_varint(d, &mut self.pos) as u32;
        let len = get_varint(d, &mut self.pos) as u32;
        let info = TermInfo { df, off: self.off, len };
        self.off += len as u64;
        Some(info)
    }
}

impl<'a> DictView<'a> {
    fn block_start(&self, b: usize) -> usize {
        (le_u64(self.index, b * 8) as usize).min(self.data.len())
    }

    fn block_len(&self, b: usize) -> usize {
        if b + 1 == self.n_blocks {
            (self.n_terms as usize).saturating_sub(b * BLOCK_TERMS).min(BLOCK_TERMS)
        } else {
            BLOCK_TERMS
        }
    }

    fn cursor(&self, b: usize, term: Vec<u8>) -> BlockCursor<'a> {
        let mut pos = self.block_start(b);
        let off = get_varint(self.data, &mut pos);
        BlockCursor { data: self.data, pos, off, left: self.block_len(b), term }
    }

    /// First term of block `b` (stored without a shared prefix).
    fn first_term(&self, b: usize) -> &'a [u8] {
        let d = self.data;
        let mut pos = self.block_start(b);
        get_varint(d, &mut pos); // postings base
        get_varint(d, &mut pos); // shared = 0
        let slen = get_varint(d, &mut pos) as usize;
        let end = (pos + slen).min(d.len());
        &d[pos.min(end)..end]
    }

    /// Index of the last block whose first term is `<= key`.
    fn find_block(&self, key: &[u8]) -> Option<usize> {
        if self.n_blocks == 0 {
            return None;
        }
        // partition_point: number of blocks whose first term is <= key.
        let (mut lo, mut hi) = (0usize, self.n_blocks);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.first_term(mid) <= key { lo = mid + 1 } else { hi = mid }
        }
        lo.checked_sub(1)
    }

    pub fn get(&self, term: &[u8]) -> Option<TermInfo> {
        let b = self.find_block(term)?;
        let mut c = self.cursor(b, Vec::with_capacity(32));
        while let Some(info) = c.next() {
            match c.term.as_slice().cmp(term) {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal => return Some(info),
                std::cmp::Ordering::Greater => return None,
            }
        }
        None
    }

    /// Call `f` for every term starting with `prefix`, in order.
    pub fn prefix(&self, prefix: &[u8], mut f: impl FnMut(&[u8], TermInfo)) {
        if self.n_blocks == 0 {
            return;
        }
        let mut b = self.find_block(prefix).unwrap_or(0);
        let mut term = Vec::with_capacity(32);
        while b < self.n_blocks {
            let mut c = self.cursor(b, term);
            while let Some(info) = c.next() {
                if c.term.starts_with(prefix) {
                    f(&c.term, info);
                } else if c.term.as_slice() > prefix {
                    return;
                }
            }
            term = c.term;
            b += 1;
        }
    }

    pub fn iter(&self) -> DictIter<'a> {
        DictIter { view: *self, block: 0, cursor: None }
    }
}

/// Iterates all terms in order (used by merges).
pub struct DictIter<'a> {
    view: DictView<'a>,
    block: usize,
    cursor: Option<BlockCursor<'a>>,
}

impl<'a> DictIter<'a> {
    /// Advance; returns the term info, the term is then in [`Self::term`].
    pub fn next_term(&mut self) -> Option<TermInfo> {
        loop {
            if let Some(info) = self.cursor.as_mut().and_then(BlockCursor::next) {
                return Some(info);
            }
            if self.block >= self.view.n_blocks {
                return None;
            }
            let term = self.cursor.take().map(|c| c.term).unwrap_or_default();
            self.cursor = Some(self.view.cursor(self.block, term));
            self.block += 1;
        }
    }

    pub fn term(&self) -> &[u8] {
        self.cursor.as_ref().map_or(&[], |c| &c.term)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(terms: &[&str]) -> DictWriter {
        let mut w = DictWriter::default();
        let mut off = 0;
        for (i, t) in terms.iter().enumerate() {
            w.add(t.as_bytes(), TermInfo { df: i as u32 + 1, off, len: 3 });
            off += 3;
        }
        w
    }

    fn view(w: &DictWriter) -> (Vec<u8>, Vec<u8>) {
        (w.data.clone(), w.index.iter().flat_map(|o| o.to_le_bytes()).collect())
    }

    #[test]
    fn lookups_and_prefix_scans() {
        let mut terms: Vec<String> = (0..1000).map(|i| format!("t{i:04}")).collect();
        terms.extend(["a", "ab", "abc", "abd", "b", "预", "算"].iter().map(|s| s.to_string()));
        terms.sort();
        let refs: Vec<&str> = terms.iter().map(|s| s.as_str()).collect();
        let w = build(&refs);
        let (data, index) = view(&w);
        let d = DictView { data: &data, index: &index, n_blocks: w.index.len(), n_terms: w.n_terms };
        for (i, t) in refs.iter().enumerate() {
            let info = d.get(t.as_bytes()).unwrap();
            assert_eq!(info, TermInfo { df: i as u32 + 1, off: 3 * i as u64, len: 3 });
        }
        assert!(d.get(b"t").is_none() && d.get(b"zz").is_none() && d.get(b"").is_none() && d.get(b"t00000").is_none());
        let mut seen = Vec::new();
        d.prefix(b"ab", |t, _| seen.push(String::from_utf8(t.to_vec()).unwrap()));
        assert_eq!(seen, ["ab", "abc", "abd"]);
        let mut n = 0;
        d.prefix(b"t01", |t, _| {
            assert!(t.starts_with(b"t01"));
            n += 1
        });
        assert_eq!(n, 100);
        let mut n = 0;
        d.prefix(b"", |_, _| n += 1);
        assert_eq!(n, refs.len());
        let mut it = d.iter();
        let mut all = Vec::new();
        while it.next_term().is_some() {
            all.push(String::from_utf8(it.term().to_vec()).unwrap());
        }
        assert_eq!(all, terms);
    }

    #[test]
    fn empty_dictionary() {
        let d = DictView { data: &[], index: &[], n_blocks: 0, n_terms: 0 };
        assert!(d.get(b"x").is_none());
        d.prefix(b"x", |_, _| panic!());
        assert!(d.iter().next_term().is_none());
    }
}
