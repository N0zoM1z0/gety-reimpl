//! SentencePiece unigram model: Viterbi segmentation of one pre-token.
//!
//! Tie-breaking and unknown handling follow the Hugging Face
//! implementation the reference uses:
//!
//! - positions are visited left to right, and for each start the matching
//!   pieces in increasing length; a candidate replaces the best path ending
//!   at its end only when its score is strictly greater (scores are `f64`);
//! - when no piece covers exactly the first char at a position, an unknown
//!   candidate of that one char is added with score `min_score - 10`;
//! - consecutive unknown tokens of the best path are fused into one token,
//!   whose id is looked up again (normally the unknown id);
//! - with `byte_fallback`, a token whose text is not in the vocabulary
//!   becomes one `<0xXX>` token per byte (all with the token's offsets).

use crate::trie::DoubleArray;

const UNK_PENALTY: f64 = 10.0;
const NONE: u32 = u32::MAX;

pub(crate) struct Unigram {
    /// Process-unique id, so a thread's memo is never reused across models.
    id: u64,
    trie: DoubleArray,
    scores: Vec<f64>,
    unk_id: Option<u32>,
    unk_score: f64,
    byte_fallback: bool,
    byte_ids: Option<Box<[u32; 256]>>,
}

#[derive(Clone, Copy)]
struct Node {
    score: f64,
    start: u32,
    id: u32,
}

/// `(id, start, end)` of a token within its piece.
type Token = (u32, u32, u32);

/// Pieces up to this many bytes are memoized.
const CACHE_MAX_PIECE: usize = 48;
/// The memo is dropped when it grows past this many pieces.
const CACHE_MAX_ENTRIES: usize = 16_384;

/// Reusable lattice storage and a memo of recent pieces, one per thread.
#[derive(Default)]
pub(crate) struct Scratch {
    nodes: Vec<Node>,
    path: Vec<(u32, u32, u32)>,
    /// Model the memo belongs to (see [`Unigram::id`]).
    owner: u64,
    cache: std::collections::HashMap<Box<str>, Box<[Token]>, BuildFxHasher>,
}

impl Unigram {
    pub(crate) fn new(vocab: &[(String, f64)], unk_id: Option<u32>, byte_fallback: bool) -> Unigram {
        let entries: Vec<(&[u8], u32)> = vocab
            .iter()
            .enumerate()
            .map(|(i, (p, _))| (p.as_bytes(), i as u32))
            .collect();
        let trie = DoubleArray::build(&entries);
        let scores: Vec<f64> = vocab.iter().map(|(_, s)| *s).collect();
        let min_score = scores.iter().copied().fold(f64::INFINITY, f64::min);
        let byte_ids = byte_fallback.then(|| {
            let mut ids = Box::new([NONE; 256]);
            for (b, id) in ids.iter_mut().enumerate() {
                if let Some(v) = trie.get(format!("<0x{b:02X}>").as_bytes()) {
                    *id = v;
                }
            }
            ids
        });
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Unigram {
            id,
            trie,
            scores,
            unk_id,
            unk_score: min_score - UNK_PENALTY,
            byte_fallback,
            byte_ids,
        }
    }

    pub(crate) fn token_to_id(&self, piece: &str) -> Option<u32> {
        self.trie.get(piece.as_bytes())
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.trie.heap_bytes() + self.scores.len() * 8
    }

    /// Segments `piece` and calls `emit(id, start, end)` with byte offsets
    /// into `piece`, in order.
    pub(crate) fn tokenize(&self, piece: &str, scratch: &mut Scratch, mut emit: impl FnMut(u32, usize, usize)) {
        if piece.is_empty() {
            return;
        }
        if piece.len() > CACHE_MAX_PIECE {
            self.segment(piece, scratch, &mut emit);
            return;
        }
        if scratch.owner != self.id {
            scratch.cache.clear();
            scratch.owner = self.id;
        }
        if let Some(tokens) = scratch.cache.get(piece) {
            for &(id, a, b) in tokens.iter() {
                emit(id, a as usize, b as usize);
            }
            return;
        }
        let mut tokens = Vec::new();
        self.segment(piece, scratch, &mut |id, a, b| tokens.push((id, a as u32, b as u32)));
        for &(id, a, b) in &tokens {
            emit(id, a as usize, b as usize);
        }
        if scratch.cache.len() >= CACHE_MAX_ENTRIES {
            scratch.cache.clear();
        }
        scratch.cache.insert(piece.into(), tokens.into_boxed_slice());
    }

    fn segment(&self, piece: &str, scratch: &mut Scratch, emit: &mut dyn FnMut(u32, usize, usize)) {
        let bytes = piece.as_bytes();
        let size = bytes.len();
        let nodes = &mut scratch.nodes;
        nodes.clear();
        nodes.resize(
            size + 1,
            Node {
                score: 0.0,
                start: NONE,
                id: 0,
            },
        );
        let mut pos = 0usize;
        while pos < size {
            let here = nodes[pos].score;
            let mblen = utf8_len(bytes[pos]);
            let mut single = false;
            self.trie.common_prefixes(&bytes[pos..], |len, id| {
                let cand = here + self.scores[id as usize];
                let t = &mut nodes[pos + len];
                if t.start == NONE || cand > t.score {
                    *t = Node {
                        score: cand,
                        start: pos as u32,
                        id,
                    };
                }
                if len == mblen {
                    single = true;
                }
            });
            if !single {
                let cand = here + self.unk_score;
                let t = &mut nodes[pos + mblen];
                if t.start == NONE || cand > t.score {
                    // Without an unknown id the reference fails the whole
                    // encoding; this only happens for broken vocabularies.
                    *t = Node {
                        score: cand,
                        start: pos as u32,
                        id: self.unk_id.unwrap_or(0),
                    };
                }
            }
            pos += mblen;
        }

        // Backtrack, fusing runs of unknown tokens.
        let path = &mut scratch.path;
        path.clear();
        let mut end = size;
        while end > 0 {
            let n = nodes[end];
            let start = n.start as usize;
            let is_unk = Some(n.id) == self.unk_id;
            match path.last_mut() {
                Some(last) if is_unk && last.0 == NONE => last.1 = start as u32,
                _ => path.push((if is_unk { NONE } else { n.id }, start as u32, end as u32)),
            }
            end = start;
        }
        for &(id, start, end) in path.iter().rev() {
            let (start, end) = (start as usize, end as usize);
            let id = if id == NONE {
                match self.trie.get(&bytes[start..end]) {
                    Some(v) => v,
                    None => {
                        if self.byte_fallback {
                            let ids = self.byte_ids.as_ref().unwrap();
                            if bytes[start..end].iter().all(|&b| ids[b as usize] != NONE) {
                                for &b in &bytes[start..end] {
                                    emit(ids[b as usize], start, end);
                                }
                                continue;
                            }
                        }
                        self.unk_id.unwrap_or(0)
                    }
                }
            } else {
                id
            };
            emit(id, start, end);
        }
    }
}

/// A small multiplicative hasher for the piece memo (keys are short and
/// not attacker-controlled in a way that matters: the memo is bounded and
/// per thread).
#[derive(Default, Clone, Copy)]
pub(crate) struct BuildFxHasher;

impl std::hash::BuildHasher for BuildFxHasher {
    type Hasher = FxHasher;
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

pub(crate) struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0xf135_7aea_2e62_a9c5;
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            h = (h.rotate_left(5) ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(K);
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rest.len()].copy_from_slice(rest);
            h = (h.rotate_left(5) ^ u64::from_le_bytes(buf)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0xf135_7aea_2e62_a9c5);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

#[inline]
fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        _ => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(items: &[(&str, f64)]) -> Vec<(String, f64)> {
        items.iter().map(|(p, s)| (p.to_string(), *s)).collect()
    }

    fn run(u: &Unigram, s: &str) -> Vec<(u32, usize, usize)> {
        let mut out = Vec::new();
        u.tokenize(s, &mut Scratch::default(), |id, a, b| out.push((id, a, b)));
        out
    }

    #[test]
    fn best_path_and_ties() {
        let v = vocab(&[
            ("<unk>", 0.0),
            ("a", -1.0),
            ("b", -1.0),
            ("ab", -2.0),
            ("abc", -10.0),
            ("c", -3.0),
        ]);
        let u = Unigram::new(&v, Some(0), false);
        // "ab" (-2) ties with "a"+"b" (-2): the first candidate reaching the
        // end (the single piece, found from position 0) is kept.
        assert_eq!(run(&u, "ab"), [(3, 0, 2)]);
        assert_eq!(run(&u, "abc"), [(3, 0, 2), (5, 2, 3)]);
    }

    #[test]
    fn unknowns_are_fused() {
        let v = vocab(&[("<unk>", 0.0), ("a", -1.0), ("xy", -1.0)]);
        let u = Unigram::new(&v, Some(0), false);
        assert_eq!(run(&u, "a\u{4e00}\u{4e01}a"), [(1, 0, 1), (0, 1, 7), (1, 7, 8)]);
        assert_eq!(run(&u, "x"), [(0, 0, 1)]);
        assert_eq!(run(&u, "xy"), [(2, 0, 2)]);
    }

    #[test]
    fn byte_fallback() {
        let mut v = vocab(&[("<unk>", 0.0), ("a", -1.0)]);
        for b in 0..=255u32 {
            v.push((format!("<0x{b:02X}>"), -5.0));
        }
        let u = Unigram::new(&v, Some(0), true);
        let got = run(&u, "a\u{e9}");
        assert_eq!(got, [(1, 0, 1), (2 + 0xC3, 1, 3), (2 + 0xA9, 1, 3)]);
    }
}
