//! Fuzzy (subsequence) matcher, score-compatible with the reference engine.
//!
//! The model was measured against the reference `listary_engine.dll`
//! through the differential oracle (`docs/reverse-engineering/02-string-matching.md`):
//!
//! * `base = 1000 * query_chars - 10 * name_chars`
//! * **word DP**: words start at index 0, after a separator (`space - _ . \ /`)
//!   and at camelCase humps. A word can only be entered at its first char
//!   (cost `100 + 2 * byte_pos`). Inside a word the walk is greedy; a match
//!   costs `2 * byte_pos` while the name/query *byte* distances from the
//!   word entry stay equal, otherwise `400 + 2 * byte_pos`. Separators in
//!   the query match separators in the name for free.
//! * **acronym walk**: visits index 0, then every separator and every hump
//!   (but not the char after a separator); a matching position consumes
//!   query chars, a non-matching one costs 50. Starts at `base - 100`.
//! * pinyin steps add 50 (whole syllable) or 400 (incomplete syllable).
//! * result = the better of the two when positive, otherwise 1.
//!
//! Positions are UTF-8 byte offsets, which is why a pinyin syllable (one
//! byte per letter) never stays "aligned" with the 3-byte Han char it
//! matched: `zg` on `中国` pays the 400 gap cost for `国`.

use crate::fold::fold;
use crate::pinyin::PinyinTable;
use crate::step::{Step, StepKind, steps};
use crate::text::{Text, is_separator};

/// Longest query evaluated; extra chars are ignored.
pub const MAX_QUERY: usize = 64;

const NEG: i32 = i32::MIN / 4;
const WORD_ENTRY: i32 = 100;
const GAP_IN_WORD: i32 = 400;
const ACRONYM_BASE: i32 = 100;
const ACRONYM_SKIP: i32 = 50;
/// Cap on pinyin alignments scored per name.
const ALIGNMENT_BUDGET: u32 = 256;

#[derive(Clone, Debug)]
pub struct FuzzyMatcher {
    query: Vec<char>,
    /// UTF-8 byte offset of each query char (plus the total at the end).
    qbytes: Vec<u32>,
}

/// 256-bit set of matched name positions (names longer than that only
/// highlight their first 256 chars).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Bits([u64; 4]);

impl Bits {
    #[inline]
    fn with(mut self, p: usize) -> Bits {
        if p < 256 {
            self.0[p >> 6] |= 1 << (p & 63);
        }
        self
    }
    fn positions(&self) -> Vec<usize> {
        (0..256).filter(|&p| self.0[p >> 6] >> (p & 63) & 1 == 1).collect()
    }
}

#[derive(Clone, Copy)]
struct Cell {
    score: i32,
    bits: Bits,
}

const EMPTY: Cell = Cell { score: NEG, bits: Bits([0; 4]) };

type Row = [Cell; MAX_QUERY + 1];

impl FuzzyMatcher {
    pub fn new(query: &str) -> Self {
        let query: Vec<char> = query.chars().map(fold).take(MAX_QUERY).collect();
        let mut qbytes = Vec::with_capacity(query.len() + 1);
        let mut acc = 0u32;
        for c in &query {
            qbytes.push(acc);
            acc += c.len_utf8() as u32;
        }
        qbytes.push(acc);
        FuzzyMatcher { query, qbytes }
    }

    pub fn query(&self) -> &[char] {
        &self.query
    }

    /// Exact match test without scoring.
    #[inline]
    pub fn is_match<T: Text + ?Sized>(&self, t: &T) -> bool {
        let q = &self.query[..];
        if q.is_empty() {
            return true;
        }
        if t.is_empty() {
            return false;
        }
        if t.plain_only() {
            return plain_subsequence(q, t);
        }
        pinyin_subsequence(q, t)
    }

    /// Upper bound of [`Self::score`] for any name of `name_chars` chars.
    #[inline]
    pub fn upper_bound(&self, name_chars: usize) -> i32 {
        let m = self.query.len() as i32;
        let base = m * 1000 - name_chars as i32 * 10;
        let entry = if self.query.iter().all(|&c| is_separator(c)) { 0 } else { WORD_ENTRY.min(ACRONYM_BASE) };
        (base - entry).max(1)
    }

    /// Score `t`, or `None` when the query is not a subsequence.
    #[inline]
    pub fn score<T: Text + ?Sized>(&self, t: &T) -> Option<i32> {
        self.run::<T, false>(t).map(|(s, _)| s)
    }

    /// Score plus matched char positions (for highlighting).
    pub fn score_positions<T: Text + ?Sized>(&self, t: &T) -> Option<(i32, Vec<usize>)> {
        self.run::<T, true>(t).map(|(s, b)| (s, b.positions()))
    }

    fn run<T: Text + ?Sized, const TRACK: bool>(&self, t: &T) -> Option<(i32, Bits)> {
        let m = self.query.len();
        let n = t.len();
        if m == 0 {
            return Some((-(n as i32) * 10, Bits::default()));
        }
        if n == 0 {
            return None;
        }
        let base = m as i32 * 1000 - n as i32 * 10;
        if t.plain_only() {
            if !plain_subsequence(&self.query, t) {
                return None;
            }
            let src = PlainSteps;
            return Some(finish(self.dp::<T, _, TRACK>(t, &src, base), self.acronym::<T, _, TRACK>(t, &src, base)));
        }
        // Names with Han chars: enumerate pinyin-aware alignments the way the
        // reference does, score each with its positions fixed, keep the best.
        let mut best: Option<(i32, Bits)> = None;
        let mut marks = vec![None; n];
        let mut budget = ALIGNMENT_BUDGET;
        let mut emit = |marks: &[Option<Step>]| {
            let src = MarkedSteps(marks);
            let r = finish(self.dp::<T, _, TRACK>(t, &src, base), self.acronym::<T, _, TRACK>(t, &src, base));
            if best.is_none_or(|b| r.0 > b.0) {
                best = Some(r);
            }
        };
        self.align_scan(t, 0, 0, &mut marks, &mut budget, &mut emit);
        best
    }

    /// Alignments of `q[k..]` starting anywhere at or after `from`.
    fn align_scan<T: Text + ?Sized>(&self, t: &T, k: usize, from: usize, marks: &mut [Option<Step>], budget: &mut u32, emit: &mut dyn FnMut(&[Option<Step>])) {
        for i in from..t.len() {
            if *budget == 0 {
                return;
            }
            self.align_at(t, k, i, marks, budget, emit);
        }
    }

    /// Alignments of `q[k..]` whose next match is exactly name char `i`.
    /// After a whole syllable the following match must be contiguous; after
    /// a plain char or an initial it may skip ahead.
    fn align_at<T: Text + ?Sized>(&self, t: &T, k: usize, i: usize, marks: &mut [Option<Step>], budget: &mut u32, emit: &mut dyn FnMut(&[Option<Step>])) {
        let q = &self.query[..];
        let m = q.len();
        if t.folded(i) == q[k] {
            marks[i] = Some(Step { len: 1, kind: StepKind::Plain });
            if k + 1 == m {
                emit_once(marks, budget, emit);
            } else {
                self.align_scan(t, k + 1, i + 1, marks, budget, emit);
            }
            marks[i] = None;
        }
        let c = t.orig(i);
        if !PinyinTable::is_candidate(c) || !q[k].is_ascii_lowercase() {
            return;
        }
        let table = PinyinTable::global();
        for &id in table.reading_ids(c) {
            let syl = table.syllable(id).as_bytes();
            if syl[0] as char == q[k] {
                marks[i] = Some(Step { len: 1, kind: StepKind::Initial });
                if k + 1 == m {
                    emit_once(marks, budget, emit);
                    marks[i] = None;
                    continue;
                }
                self.align_scan(t, k + 1, i + 1, marks, budget, emit);
                marks[i] = None;
            }
            let rest = &q[k..];
            if rest.len() < syl.len() {
                if rest.iter().zip(syl).all(|(&a, &b)| a == b as char) {
                    marks[i] = Some(Step { len: rest.len() as u8, kind: StepKind::IncompletePinyin });
                    emit_once(marks, budget, emit);
                    marks[i] = None;
                }
            } else if syl.len() > 1 && rest[..syl.len()].iter().zip(syl).all(|(&a, &b)| a == b as char) {
                marks[i] = Some(Step { len: syl.len() as u8, kind: StepKind::Pinyin });
                if k + syl.len() == m {
                    emit_once(marks, budget, emit);
                } else if i + 1 < t.len() {
                    self.align_at(t, k + syl.len(), i + 1, marks, budget, emit);
                }
                marks[i] = None;
            }
        }
    }

    /// Word DP (see the module docs). `src` decides which name chars can
    /// consume query chars.
    fn dp<T: Text + ?Sized, S: StepSource, const TRACK: bool>(&self, t: &T, src: &S, base: i32) -> Option<Cell> {
        let q = &self.query[..];
        let m = q.len();
        let n = t.len();
        let mut prev: Row = [EMPTY; MAX_QUERY + 1];
        prev[0] = Cell { score: base, bits: Bits::default() };
        let mut cur: Row = prev;
        let mut p = 0;
        while p < n {
            cur[..=m].copy_from_slice(&prev[..=m]);
            if is_separator(t.orig(p)) {
                let c = t.folded(p);
                for i in 0..m {
                    if q[i] == c && prev[i].score > NEG {
                        relax::<TRACK>(&mut cur[i + 1], prev[i].score, prev[i].bits.with(p));
                    }
                }
                prev[..=m].copy_from_slice(&cur[..=m]);
                p += 1;
                continue;
            }
            let end = next_word(t, p);
            for j in (0..m).rev() {
                if prev[j].score <= NEG || src.step(t, p, q, j).is_none() {
                    continue;
                }
                let mut pp = p;
                let mut k = j;
                while k < m && pp < end {
                    match src.step(t, pp, q, k) {
                        Some(step) => {
                            let bp = t.byte_pos(pp) as i32;
                            let (from, cost) = if pp == p {
                                (prev[j], WORD_ENTRY)
                            } else if t.byte_pos(pp) - t.byte_pos(p) == (self.qbytes[k] - self.qbytes[j]) as usize {
                                (cur[k], 0)
                            } else {
                                (cur[k], GAP_IN_WORD)
                            };
                            let v = from.score - 2 * bp - cost - step.kind.penalty();
                            let bits = from.bits.with(pp);
                            let to = (k + step.len as usize).min(m);
                            for cell in &mut cur[k + 1..=to] {
                                relax::<TRACK>(cell, v, bits);
                            }
                            k = to;
                        }
                        None if pp == p => break,
                        None => {}
                    }
                    pp += 1;
                }
            }
            prev[..=m].copy_from_slice(&cur[..=m]);
            p = end;
        }
        let last = prev[m];
        (last.score > NEG).then_some(last)
    }

    fn acronym<T: Text + ?Sized, S: StepSource, const TRACK: bool>(&self, t: &T, src: &S, base: i32) -> Option<(i32, Bits)> {
        let q = &self.query[..];
        let m = q.len();
        let n = t.len();
        let mut score = base - ACRONYM_BASE;
        let mut b = Bits::default();
        let mut k = 0;
        let mut p = 0;
        while k < m && p < n {
            match src.step(t, p, q, k) {
                Some(step) => {
                    score -= step.kind.penalty();
                    k += step.len as usize;
                    if TRACK {
                        b = b.with(p);
                    }
                }
                None => score -= ACRONYM_SKIP,
            }
            p = next_word(t, p);
        }
        (k >= m).then_some((score, b))
    }
}

#[inline]
fn emit_once(marks: &[Option<Step>], budget: &mut u32, emit: &mut dyn FnMut(&[Option<Step>])) {
    if *budget > 0 {
        *budget -= 1;
        emit(marks);
    }
}

/// Combine DP and acronym results (reference rule: the DP wins when strictly
/// better than the acronym score, 0 when the acronym walk fails; non-positive
/// results collapse to 1).
fn finish(dp: Option<Cell>, acr: Option<(i32, Bits)>) -> (i32, Bits) {
    let acr_score = acr.map_or(0, |a| a.0);
    if let Some(d) = dp {
        if d.score > acr_score {
            return (d.score.max(1), d.bits);
        }
    }
    match acr {
        Some((s, b)) if s > 0 => (s, b),
        _ => (1, dp.map(|d| d.bits).or(acr.map(|a| a.1)).unwrap_or_default()),
    }
}

/// Which name chars may consume query chars during scoring.
trait StepSource {
    fn step<T: Text + ?Sized>(&self, t: &T, p: usize, q: &[char], k: usize) -> Option<Step>;
}

/// Plain names: folded char equality.
struct PlainSteps;

impl StepSource for PlainSteps {
    #[inline]
    fn step<T: Text + ?Sized>(&self, t: &T, p: usize, q: &[char], k: usize) -> Option<Step> {
        (t.folded(p) == q[k]).then_some(Step { len: 1, kind: StepKind::Plain })
    }
}

/// One alignment of a Han name: positions are fixed, whatever query
/// position the DP is at (reference behaviour).
struct MarkedSteps<'a>(&'a [Option<Step>]);

impl StepSource for MarkedSteps<'_> {
    #[inline]
    fn step<T: Text + ?Sized>(&self, _t: &T, p: usize, _q: &[char], _k: usize) -> Option<Step> {
        self.0[p]
    }
}

#[inline]
fn relax<const TRACK: bool>(cell: &mut Cell, v: i32, b: Bits) {
    if v > cell.score {
        cell.score = v;
        if TRACK {
            cell.bits = b;
        }
    }
}

/// The reference's word iterator: the next separator or camelCase hump
/// after `p` (the char right after a separator is *not* a stop).
#[inline]
fn next_word<T: Text + ?Sized>(t: &T, p: usize) -> usize {
    let n = t.len();
    let mut i = p + 1;
    while i < n {
        let c = t.orig(i);
        if is_separator(c) {
            break;
        }
        if c.is_uppercase() && ((i + 1 < n && t.orig(i + 1).is_lowercase()) || !t.orig(i - 1).is_uppercase()) {
            break;
        }
        i += 1;
    }
    i
}

#[inline]
fn plain_subsequence<T: Text + ?Sized>(q: &[char], t: &T) -> bool {
    let mut k = 0;
    for p in 0..t.len() {
        if t.folded(p) == q[k] {
            k += 1;
            if k == q.len() {
                return true;
            }
        }
    }
    false
}

/// Pinyin-aware subsequence test over reachable query positions.
fn pinyin_subsequence<T: Text + ?Sized>(q: &[char], t: &T) -> bool {
    let m = q.len();
    let mut reach = [false; MAX_QUERY + 1];
    reach[0] = true;
    for p in 0..t.len() {
        for k in (0..m).rev() {
            if !reach[k] {
                continue;
            }
            for s in steps(t, p, q, k, true).as_slice() {
                reach[(k + s.len as usize).min(m)] = true;
            }
        }
        if reach[m] {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::with_text;

    fn score(q: &str, name: &str) -> Option<i32> {
        let m = FuzzyMatcher::new(q);
        with_text(name, |t| m.score(t), |t| m.score(t))
    }

    fn positions(q: &str, name: &str) -> Option<Vec<usize>> {
        let m = FuzzyMatcher::new(q);
        with_text(name, |t| m.score_positions(t), |t| m.score_positions(t)).map(|x| x.1)
    }

    /// `(query, name, score)` measured on the reference engine.
    const REFERENCE: &[(&str, &str, i32)] = &[
        ("a", "alpha", 850),
        ("rep", "report", 2834),
        ("rep", "配置_report", 2762),
        ("code", "Code.ts", 3818),
        ("vsc", "Visual Schema.pdf", 2600),
        ("vsc", "visualProjectSchemaTest.png", 2476),
        ("vsc", "visual-115.csv", 2234),
        ("src", "sourceReadme v3.11.csv", 2430),
        ("src", "Studio Report Alpha Change.txt", 2400),
        ("src", "Source.csv", 2280),
        ("qs", "querySwitch.rs", 1760),
        ("qs", "Quick Search.xlsx", 1680),
        ("qs", "fileQuerySearch", 1700),
        ("qs", "query-studio.txt", 1628),
        ("qs", "Query Build Search.js", 1566),
        ("v1", "音乐会 v1.6", 1778),
        ("v1", "Index v1.0", 1774),
        (".md", "log.md", 2822),
        (".md", "说明.md", 2820),
        ("2025", "package2025.js", 1),
        ("报告", "报告.ts", 1844),
        ("年度报告", "年度报告", 3824),
        ("年度报告", "年度导出报告.rs", 2950),
        ("zhongguo", "中国", 7374),
        ("nianduo", "年度.md", 6344),
        ("zg", "中国", 1474),
        ("zg", "重要 gamma.jpg", 1666),
        ("zg", "重要工作", 1448),
        ("bj", "budgetJava.exe", 1760),
        ("bj", "备份.js", 1736),
        ("bj", "笔记.jpg", 1726),
        ("cz", "重要.zip", 1726),
        ("ndbg", "年度报告", 2624),
        ("ndbg", "nodeDraftBudget v9.19.ts", 3010),
        ("xjwjj", "新建文件夹行政.ts", 3140),
    ];

    #[test]
    fn matches_reference_scores() {
        let mut bad = Vec::new();
        for &(q, name, want) in REFERENCE {
            let got = score(q, name);
            if got != Some(want) {
                bad.push(format!("{q:?} {name:?}: want {want}, got {got:?}"));
            }
        }
        assert!(bad.is_empty(), "\n{}", bad.join("\n"));
    }

    #[test]
    fn subsequence_required() {
        assert!(score("abc", "a_b_c").is_some());
        assert!(score("abc", "acb").is_none());
        assert!(score("", "anything").is_some());
        assert!(score("xyz", "中国").is_none());
    }

    #[test]
    fn acronym_positions() {
        assert_eq!(positions("vs", "Visual Studio"), Some(vec![0, 7]));
        assert_eq!(positions("vsc", "VisualStudioCode"), Some(vec![0, 6, 12]));
    }

    #[test]
    fn diacritics_and_case() {
        assert!(score("creme", "Crème Brûlée.txt").is_some());
        assert!(score("CB", "creme brulee").is_some());
    }
}
