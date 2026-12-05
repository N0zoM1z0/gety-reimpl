//! Keyword matcher: every whitespace-separated keyword must occur as a
//! contiguous run in the name, in any order.
//!
//! Han chars may consume keyword chars through their readings (initial,
//! full syllable). The last keyword may also end in an incomplete syllable
//! unless the query ends in whitespace — i.e. the user is still typing it.
//!
//! Scoring, measured on the reference engine through the oracle:
//! `1000 * query_chars - 10 * name_chars - sum(100 + 2 * byte_pos + entry)`
//! over the keywords, where `query_chars` counts the whole trimmed query
//! (inner spaces included), `byte_pos` is the UTF-8 offset where the
//! keyword's first occurrence starts and `entry` is 300 unless that is a
//! word start. Pinyin steps cost nothing extra in keyword mode. Keywords
//! are tried longest first so mismatching names fail fast.

use crate::fold::fold;
use crate::step::steps;
use crate::text::{Text, is_word_start};

/// Longest keyword evaluated (matches the reference's cap).
pub const MAX_KEYWORD: usize = 50;
const MID_WORD: i32 = 300;
const PER_KEYWORD: i32 = 100;

#[derive(Clone, Debug)]
struct Keyword {
    chars: Vec<char>,
    allow_incomplete: bool,
}

#[derive(Clone, Debug)]
pub struct KeywordMatcher {
    keywords: Vec<Keyword>,
    query_chars: i32,
}

impl KeywordMatcher {
    pub fn new(query: &str) -> Self {
        let trailing_space = query.ends_with([' ', '\t']);
        let parts: Vec<&str> = query.split([' ', '\t']).filter(|s| !s.is_empty()).collect();
        let last = parts.len().saturating_sub(1);
        let mut keywords: Vec<Keyword> = parts
            .iter()
            .enumerate()
            .map(|(i, p)| Keyword {
                chars: p.chars().map(fold).take(MAX_KEYWORD).collect(),
                allow_incomplete: i == last && !trailing_space,
            })
            .collect();
        keywords.sort_by(|a, b| b.chars.len().cmp(&a.chars.len()));
        let query_chars = query.trim_matches([' ', '\t']).chars().count() as i32;
        KeywordMatcher { keywords, query_chars }
    }

    pub fn is_empty(&self) -> bool {
        self.keywords.is_empty()
    }

    /// All folded keyword chars (for the prefilter mask).
    pub fn chars(&self) -> impl Iterator<Item = char> + '_ {
        self.keywords.iter().flat_map(|k| k.chars.iter().copied())
    }

    /// Upper bound of [`Self::score`] for any name of `name_chars` chars.
    #[inline]
    pub fn upper_bound(&self, name_chars: usize) -> i32 {
        1000 * self.query_chars - name_chars as i32 * 10 - PER_KEYWORD * self.keywords.len() as i32
    }

    #[inline]
    pub fn score<T: Text + ?Sized>(&self, t: &T) -> Option<i32> {
        self.run(t, None)
    }

    pub fn score_positions<T: Text + ?Sized>(&self, t: &T) -> Option<(i32, Vec<usize>)> {
        let mut pos = Vec::new();
        let s = self.run(t, Some(&mut pos))?;
        pos.sort_unstable();
        pos.dedup();
        Some((s, pos))
    }

    fn run<T: Text + ?Sized>(&self, t: &T, mut positions: Option<&mut Vec<usize>>) -> Option<i32> {
        let mut score = 1000 * self.query_chars - (t.len() as i32) * 10;
        for kw in &self.keywords {
            let (start, len) = find(kw, t)?;
            let entry = if is_word_start(t, start) { 0 } else { MID_WORD };
            score -= PER_KEYWORD + 2 * t.byte_pos(start) as i32 + entry;
            if let Some(p) = positions.as_deref_mut() {
                p.extend(start..start + len);
            }
        }
        Some(score)
    }
}

/// First occurrence of `kw` in `t`: `(start, name chars covered)`.
fn find<T: Text + ?Sized>(kw: &Keyword, t: &T) -> Option<(usize, usize)> {
    let q = &kw.chars[..];
    let m = q.len();
    let n = t.len();
    if let Some(bytes) = t.ascii_bytes() {
        return find_ascii(q, bytes).map(|i| (i, m));
    }
    if t.plain_only() {
        if m > n {
            return None;
        }
        return (0..=n - m)
            .find(|&i| (0..m).all(|j| t.folded(i + j) == q[j]))
            .map(|i| (i, m));
    }
    // Reachable keyword positions after each name char, as a bitset
    // (keywords are capped at 50 chars, so 64 bits suffice).
    for start in 0..n {
        let mut reach: u64 = 1;
        let mut p = start;
        while p < n && reach != 0 {
            let mut next: u64 = 0;
            let mut r = reach;
            while r != 0 {
                let k = r.trailing_zeros() as usize;
                r &= r - 1;
                for step in steps(t, p, q, k, kw.allow_incomplete).as_slice() {
                    next |= 1 << (k + step.len as usize);
                }
            }
            if next >> m & 1 == 1 {
                return Some((start, p - start + 1));
            }
            reach = next & !(1 << m);
            p += 1;
        }
    }
    None
}

/// Case-insensitive substring search over ASCII bytes: `memchr2` finds
/// candidate first bytes (either case), then the rest is compared folded.
#[inline]
fn find_ascii(q: &[char], hay: &[u8]) -> Option<usize> {
    let m = q.len();
    if m > hay.len() || !q.iter().all(char::is_ascii) {
        return None;
    }
    let first = q[0] as u8;
    let upper = first.to_ascii_uppercase();
    let last_start = hay.len() - m;
    let mut from = 0;
    while from <= last_start {
        let i = from + memchr::memchr2(first, upper, &hay[from..=last_start])?;
        if q[1..].iter().zip(&hay[i + 1..i + m]).all(|(&c, &b)| b.to_ascii_lowercase() == c as u8) {
            return Some(i);
        }
        from = i + 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::with_text;

    fn score(q: &str, name: &str) -> Option<i32> {
        let m = KeywordMatcher::new(q);
        with_text(name, |t| m.score(t), |t| m.score(t))
    }

    /// `(query, name, score)` measured on the reference engine.
    const REFERENCE: &[(&str, &str, i32)] = &[
        ("a", "album", 850),
        ("rep", "Report.js", 2810),
        ("v1", "音乐会 v1.6", 1800),
        ("v1", "源码 v1.3.md", 1786),
        ("log", "银行.log", 2826),
        (".md", "资料.md", 2538),
        (".md", "log.md", 2534),
        ("报告", "报告.ts", 1850),
        ("bj", "笔记", 1880),
        ("nianduo", "年度", 6880),
        ("annual report", "annualStudioReport.lnk", 12556),
        ("annual report", "report.config.annual.cover.txt", 12472),
        ("budget plan", "budgetPlanArchive", 10618),
        ("quick switch", "switchQuick.md", 11648),
        ("2025", "package2025.js", 3446),
        ("cz", "导出中国", 1554),
        ("cz", "学习导出资料", 1522),
        ("xjwjj", "桌面新建文件夹 v3.15.pptx", 4408),
        ("ndbg", "年度报告", 3860),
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
    fn all_keywords_any_order() {
        assert!(score("report 2024", "2024 Annual Report.docx").is_some());
        assert!(score("report 2025", "2024 Annual Report.docx").is_none());
        assert!(score("nual", "2024 Annual Report.docx").is_some());
    }

    #[test]
    fn word_start_beats_mid_word() {
        assert!(score("port", "port.txt").unwrap() > score("port", "report.txt").unwrap());
    }

    #[test]
    fn pinyin_keywords() {
        assert!(score("zg", "我的中国心.mp3").is_some());
        assert!(score("zhongguo", "我的中国心.mp3").is_some());
        assert!(score("zhongg", "中国").is_some());
        assert!(score("zho", "中国").is_some(), "incomplete last keyword");
        assert!(score("zho ", "中国").is_none(), "trailing space completes it");
        assert!(score("zho guo", "中国").is_none(), "only the last keyword may be incomplete");
        assert!(score("wzx", "我的中国心").is_none(), "keyword runs must be contiguous");
    }
}
