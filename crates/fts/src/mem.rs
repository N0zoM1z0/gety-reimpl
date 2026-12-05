//! Document analysis and the in-memory write buffer (documents added since
//! the last flush, searchable right away, written out as a segment on
//! commit).

use crate::Format;
use crate::util::{Interner, hash_bytes, put_varint};
use std::cell::RefCell;

/// A tokenized document: its distinct terms with frequencies and its
/// length in tokens.
#[derive(Default)]
pub struct Analyzed {
    terms: Interner,
    tfs: Vec<u32>,
    pub dl: u32,
}

impl Analyzed {
    #[inline]
    fn add(&mut self, t: &[u8]) {
        self.dl += 1;
        let (id, new) = self.terms.intern(hash_bytes(t), t);
        if new {
            self.tfs.push(1);
        } else {
            self.tfs[id as usize] += 1;
        }
    }

    /// Distinct terms: bytes, hash, frequency.
    pub fn terms(&self) -> impl Iterator<Item = (&[u8], u64, u32)> {
        (0..self.terms.len() as u32).map(|i| (self.terms.get(i), self.terms.hash(i), self.tfs[i as usize]))
    }

    fn clear(&mut self) {
        self.terms.clear();
        self.tfs.clear();
        self.dl = 0;
    }
}

/// Tokenize `text` exactly as [`gy_text::for_each_token`] does (through
/// its ASCII fast path, [`gy_text::for_each_term`]).
fn analyze_into(text: &str, a: &mut Analyzed, buf: &mut String, lower: &mut Vec<u8>) {
    gy_text::for_each_term(text, buf, lower, |t| a.add(t));
}

thread_local! {
    static SCRATCH: RefCell<(Analyzed, String, Vec<u8>)> = RefCell::new(Default::default());
}

/// Analyze `text` into a reused per-thread buffer and hand it to `f`.
pub fn with_analyzed<R>(text: &str, f: impl FnOnce(&Analyzed) -> R) -> R {
    SCRATCH.with(|s| {
        let (a, buf, lower) = &mut *s.borrow_mut();
        a.clear();
        analyze_into(text, a, buf, lower);
        f(a)
    })
}

/// One term's postings in the buffer: `(gap, tf)` varints as on disk.
#[derive(Default)]
pub struct MemList {
    bytes: Vec<u8>,
    df: u32,
    next: u32,
}

impl MemList {
    pub fn iter(&self) -> crate::segment::PostingsIter<'_> {
        crate::segment::PostingsIter::new(&self.bytes, self.df)
    }

    pub fn df(&self) -> u32 {
        self.df
    }

    /// The postings in the on-disk encoding.
    pub fn encoded(&self) -> &[u8] {
        &self.bytes
    }
}

pub struct MemSegment {
    pub id: u64,
    terms: Interner,
    lists: Vec<MemList>,
    keys: Vec<u64>,
    lens: Vec<u32>,
    texts: Vec<(Box<str>, Format)>,
    /// Page starts of paged documents (empty for the others).
    pages: Vec<Box<[u32]>>,
    text_bytes: usize,
    postings: usize,
}

impl MemSegment {
    pub fn new(id: u64) -> MemSegment {
        MemSegment {
            id,
            terms: Interner::default(),
            lists: Vec::new(),
            keys: Vec::new(),
            lens: Vec::new(),
            texts: Vec::new(),
            pages: Vec::new(),
            text_bytes: 0,
            postings: 0,
        }
    }

    pub fn n_docs(&self) -> u32 {
        self.keys.len() as u32
    }

    /// Append a document; returns its local id.
    pub fn add(&mut self, key: u64, text: &str, format: Format, pages: &[u32], a: &Analyzed) -> u32 {
        let doc = self.keys.len() as u32;
        for (t, h, tf) in a.terms() {
            let (id, new) = self.terms.intern(h, t);
            if new {
                self.lists.push(MemList::default());
            }
            let l = &mut self.lists[id as usize];
            let gap = (doc - l.next) as u64;
            if tf == 1 {
                put_varint(&mut l.bytes, gap << 1 | 1);
            } else {
                put_varint(&mut l.bytes, gap << 1);
                put_varint(&mut l.bytes, tf as u64);
            }
            l.next = doc + 1;
            l.df += 1;
        }
        self.postings += a.terms.len();
        self.keys.push(key);
        self.lens.push(a.dl);
        self.text_bytes += text.len();
        self.texts.push((text.into(), format));
        self.pages.push(pages.into());
        self.text_bytes += 4 * pages.len();
        doc
    }

    #[inline]
    pub fn key(&self, doc: u32) -> u64 {
        self.keys[doc as usize]
    }

    #[inline]
    pub fn dl(&self, doc: u32) -> u32 {
        self.lens[doc as usize]
    }

    pub fn text(&self, doc: u32) -> (&str, Format) {
        let (t, f) = &self.texts[doc as usize];
        (t, *f)
    }

    pub fn pages(&self, doc: u32) -> &[u32] {
        &self.pages[doc as usize]
    }

    pub fn term(&self, t: &str) -> Option<&MemList> {
        self.terms.find(hash_bytes(t.as_bytes()), t.as_bytes()).map(|id| &self.lists[id as usize])
    }

    /// Every list whose term starts with `prefix` (unordered).
    pub fn prefix<'a>(&'a self, prefix: &str, mut f: impl FnMut(&'a MemList)) {
        for id in 0..self.terms.len() as u32 {
            if self.terms.get(id).starts_with(prefix.as_bytes()) {
                f(&self.lists[id as usize]);
            }
        }
    }

    /// Terms in bytewise order with their lists (for writing a segment).
    pub fn sorted_terms(&self) -> Vec<(&[u8], &MemList)> {
        let mut v: Vec<(&[u8], &MemList)> =
            (0..self.terms.len() as u32).map(|id| (self.terms.get(id), &self.lists[id as usize])).collect();
        v.sort_unstable_by(|a, b| a.0.cmp(b.0));
        v
    }

    pub fn text_bytes(&self) -> usize {
        self.text_bytes
    }

    pub fn postings(&self) -> usize {
        self.postings
    }

    /// Approximate heap use.
    pub fn heap_bytes(&self) -> usize {
        let lists: usize = self.lists.iter().map(|l| l.bytes.capacity() + 32).sum();
        lists + self.terms.heap_bytes() + self.text_bytes + self.texts.capacity() * 24 + self.pages.capacity() * 16 + self.keys.capacity() * 12
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn analyzed(text: &str) -> (u32, Vec<(String, u32)>) {
        with_analyzed(text, |a| {
            let mut t: Vec<(String, u32)> = a.terms().map(|(t, _, n)| (String::from_utf8(t.to_vec()).unwrap(), n)).collect();
            t.sort();
            (a.dl, t)
        })
    }

    fn reference(text: &str) -> (u32, Vec<(String, u32)>) {
        let mut counts = std::collections::BTreeMap::new();
        let toks = gy_text::tokens(text);
        for t in &toks {
            *counts.entry(t.text.clone()).or_insert(0u32) += 1;
        }
        (toks.len() as u32, counts.into_iter().collect())
    }

    #[test]
    fn analysis_counts_tokens_and_terms() {
        let (dl, t) = analyzed("Galaxy galaxy, 预算预算!");
        assert_eq!(dl, gy_text::token_count("Galaxy galaxy, 预算预算!"));
        assert_eq!(t, [("!".into(), 1), (",".into(), 1), ("galaxy".into(), 2), ("算".into(), 2), ("预".into(), 2)]);
    }

    #[test]
    fn fast_path_is_gy_text() {
        let alphabet: Vec<char> =
            "aZ09_-.,#( )\t\n\r\u{b}\u{c}\u{0}\u{7f}\u{1f}é\u{301}ÅßİΣ预算。ＡＢ１\u{3000}\u{a0}😀데이ーxyzABC".chars().collect();
        let mut seed = 1u64;
        for len in 0..400 {
            let mut s = String::new();
            for _ in 0..len % 60 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s.push(alphabet[(seed >> 33) as usize % alphabet.len()]);
            }
            assert_eq!(analyzed(&s), reference(&s), "{s:?}");
        }
        for s in ["", "   ", "ABC def_ghi", "Zürich, café", "parse_config_file()", "x\u{b}y\u{c}z"] {
            assert_eq!(analyzed(s), reference(s), "{s:?}");
        }
    }

    #[test]
    fn buffer_postings() {
        let mut m = MemSegment::new(1);
        for (i, text) in ["a b a", "b c", "a"].iter().enumerate() {
            with_analyzed(text, |a| m.add(10 + i as u64, text, Format::Plain, &[], a));
        }
        assert_eq!(m.term("a").unwrap().iter().collect::<Vec<_>>(), [(0, 2), (2, 1)]);
        assert_eq!(m.term("c").unwrap().iter().collect::<Vec<_>>(), [(1, 1)]);
        assert!(m.term("d").is_none());
        let mut n = 0;
        m.prefix("", |_| n += 1);
        assert_eq!(n, 3);
        assert_eq!(m.sorted_terms().iter().map(|t| t.0).collect::<Vec<_>>(), [b"a", b"b", b"c"]);
        assert_eq!((m.key(1), m.dl(1), m.text(1).0), (11, 2, "b c"));
    }
}
