//! Precomputed prefix unions (the counterpart of FTS5's `prefix=` index).
//!
//! The last token of every query is a prefix term, and a short prefix
//! (`a`, `th`, `con`) can expand to thousands of terms whose postings must
//! be unioned at query time. While a segment is written, terms arrive in
//! sorted order, so all terms sharing their first `L` characters are
//! contiguous; for `L` = 1..=[`MAX_CHARS`] the builder unions each such
//! group on the fly. A group of at least two terms whose postings add up to
//! a noticeable amount of work is stored as an extra posting list (doc ids
//! with summed term frequencies) in a small second dictionary keyed by the
//! prefix. A query prefix of at most `MAX_CHARS` characters uses the stored
//! list when there is one, which is exactly the union of its expansions.

use crate::segment::encode_postings;

pub const MAX_CHARS: usize = 3;

/// Groups whose postings add up to fewer than this are cheap to union at
/// query time and are not stored.
const MIN_POSTINGS: u64 = 4096;

#[derive(Default)]
struct Level {
    key: Vec<u8>,
    terms: u32,
    postings: u64,
    acc: Vec<u32>,
    touched: Vec<u32>,
}

#[derive(Default)]
pub struct PrefixBuilder {
    levels: [Level; MAX_CHARS],
    /// Finished lists: prefix, document frequency, encoded postings.
    lists: Vec<(Vec<u8>, u32, Vec<u8>)>,
}

/// Byte length of the first `n` characters of `t`, if it has that many.
fn chars_len(t: &[u8], n: usize) -> Option<usize> {
    let mut seen = 0;
    for (i, &b) in t.iter().enumerate() {
        if b & 0xC0 != 0x80 {
            if seen == n {
                return Some(i);
            }
            seen += 1;
        }
    }
    (seen == n).then_some(t.len())
}

impl PrefixBuilder {
    /// Feed the next term (in sorted order) and its postings.
    pub fn observe(&mut self, n_docs: u32, term: &[u8], postings: impl Iterator<Item = (u32, u32)> + Clone) {
        // CJK units and symbols are tokens of one character that no other
        // token starts with: their groups never hold two terms.
        let first = std::str::from_utf8(&term[..chars_len(term, 1).unwrap_or(0)]).ok().and_then(|s| s.chars().next());
        if first.is_none_or(|c| gy_text::class(c) != gy_text::Class::Word) {
            return;
        }
        for l in 0..MAX_CHARS {
            let Some(len) = chars_len(term, l + 1) else { continue };
            let key = &term[..len];
            if self.levels[l].key != key {
                self.finalize(l, n_docs);
                self.levels[l].key.clear();
                self.levels[l].key.extend_from_slice(key);
            }
            let lv = &mut self.levels[l];
            if lv.acc.len() < n_docs as usize {
                lv.acc.resize(n_docs as usize, 0);
            }
            lv.terms += 1;
            for (d, tf) in postings.clone() {
                if let Some(slot) = lv.acc.get_mut(d as usize) {
                    if *slot == 0 {
                        lv.touched.push(d);
                    }
                    *slot = slot.saturating_add(tf);
                    lv.postings += 1;
                }
            }
        }
    }

    fn finalize(&mut self, l: usize, n_docs: u32) {
        let lv = &mut self.levels[l];
        if lv.terms >= 2 && lv.postings >= MIN_POSTINGS.max(n_docs as u64 / 16) {
            lv.touched.sort_unstable();
            let mut enc = Vec::new();
            let acc = &lv.acc;
            let df = encode_postings(&mut enc, lv.touched.iter().map(|&d| (d, acc[d as usize])));
            self.lists.push((lv.key.clone(), df, enc));
        }
        for &d in &lv.touched {
            lv.acc[d as usize] = 0;
        }
        lv.touched.clear();
        lv.terms = 0;
        lv.postings = 0;
    }

    /// The stored lists, sorted by prefix.
    pub fn finish(mut self, n_docs: u32) -> Vec<(Vec<u8>, u32, Vec<u8>)> {
        for l in 0..MAX_CHARS {
            self.finalize(l, n_docs);
        }
        self.lists.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        self.lists
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_prefixes() {
        assert_eq!(chars_len(b"abc", 2), Some(2));
        assert_eq!(chars_len(b"ab", 2), Some(2));
        assert_eq!(chars_len(b"a", 2), None);
        assert_eq!(chars_len("é中x".as_bytes(), 2), Some(5));
    }

    #[test]
    fn unions_heavy_groups() {
        let mut b = PrefixBuilder::default();
        let n = 10_000u32;
        let all: Vec<(u32, u32)> = (0..n).map(|d| (d, 1)).collect();
        let even: Vec<(u32, u32)> = (0..n).step_by(2).map(|d| (d, 2)).collect();
        b.observe(n, b"a", all.iter().copied()); // shorter than level 2: level 1 only
        b.observe(n, b"ab", even.iter().copied());
        b.observe(n, b"abc", all.iter().copied());
        b.observe(n, b"b", [(5, 1)].into_iter());
        let lists = b.finish(n);
        let keys: Vec<&[u8]> = lists.iter().map(|l| l.0.as_slice()).collect();
        assert_eq!(keys, [b"a".as_slice(), b"ab"]);
        let ab = &lists[1];
        assert_eq!(ab.1, n);
        let got: Vec<(u32, u32)> = crate::segment::PostingsIter::new(&ab.2, ab.1).take(3).collect();
        assert_eq!(got, [(0, 3), (1, 1), (2, 3)]);
    }
}
