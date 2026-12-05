//! How one name char can consume query chars.
//!
//! A plain char consumes one query char when the folded chars are equal. A
//! Han char can additionally consume, per reading:
//!
//! * `Initial` — the first letter of the syllable (`z` for 中)
//! * `Pinyin` — the whole syllable (`zhong`)
//! * `IncompletePinyin` — a prefix of at least two letters, only when it
//!   consumes the rest of the query (the user is still typing: `zho`)

use crate::pinyin::PinyinTable;
use crate::text::Text;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepKind {
    Plain,
    Initial,
    Pinyin,
    IncompletePinyin,
}

impl StepKind {
    /// Score penalty of consuming query chars this way.
    #[inline]
    pub const fn penalty(self) -> i32 {
        match self {
            StepKind::Plain | StepKind::Initial => 0,
            StepKind::Pinyin => 50,
            StepKind::IncompletePinyin => 400,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub len: u8,
    pub kind: StepKind,
}

const CAP: usize = 12;

/// Small fixed-capacity list of steps (no allocation on the hot path).
pub struct Steps {
    items: [Step; CAP],
    n: usize,
}

impl Steps {
    #[inline]
    fn new() -> Self {
        Steps { items: [Step { len: 0, kind: StepKind::Plain }; CAP], n: 0 }
    }
    #[inline]
    fn push(&mut self, s: Step) {
        if self.n < CAP && !self.items[..self.n].contains(&s) {
            self.items[self.n] = s;
            self.n += 1;
        }
    }
    #[inline]
    pub fn as_slice(&self) -> &[Step] {
        &self.items[..self.n]
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// All ways name char `p` can consume `q[k..]`.
#[inline]
pub fn steps<T: Text + ?Sized>(t: &T, p: usize, q: &[char], k: usize, allow_incomplete: bool) -> Steps {
    let mut out = Steps::new();
    let qc = q[k];
    if t.folded(p) == qc {
        out.push(Step { len: 1, kind: StepKind::Plain });
    }
    if t.plain_only() {
        return out;
    }
    let c = t.orig(p);
    if !PinyinTable::is_candidate(c) || !qc.is_ascii_lowercase() {
        return out;
    }
    let table = PinyinTable::global();
    let rest = &q[k..];
    for &id in table.reading_ids(c) {
        let syl = table.syllable(id).as_bytes();
        if syl[0] as char == qc {
            out.push(Step { len: 1, kind: StepKind::Initial });
        }
        if syl.len() < 2 {
            continue;
        }
        if rest.len() < syl.len() {
            if allow_incomplete
                && rest.len() >= 2
                && rest.iter().zip(syl).all(|(&a, &b)| a == b as char)
            {
                out.push(Step { len: rest.len() as u8, kind: StepKind::IncompletePinyin });
            }
        } else if rest[..syl.len()].iter().zip(syl).all(|(&a, &b)| a == b as char) {
            out.push(Step { len: syl.len() as u8, kind: StepKind::Pinyin });
        }
    }
    out
}

/// Fast check: can name char `p` consume query char `qc` in any way?
/// Used by prefilters that only need a yes/no.
#[inline]
pub fn may_start<T: Text + ?Sized>(t: &T, p: usize, qc: char) -> bool {
    if t.folded(p) == qc {
        return true;
    }
    if t.plain_only() || !qc.is_ascii_lowercase() {
        return false;
    }
    let c = t.orig(p);
    PinyinTable::is_candidate(c) && PinyinTable::global().letters(c) & (1 << (qc as u8 - b'a')) != 0
}
