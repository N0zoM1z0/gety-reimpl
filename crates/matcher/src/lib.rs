//! String matching for file search and the launcher.
//!
//! Two matcher kinds mirror the reference engine's `StringMatcherType`:
//!
//! * [`MatcherKind::Keyword`] — whitespace-separated keywords, each a
//!   contiguous run, any order.
//! * [`MatcherKind::Fuzzy`] — the query is a subsequence of the name, scored
//!   by word boundaries, contiguity and position.
//!
//! Both understand pinyin for Han characters and fold case and diacritics.
//! A [`Matcher`] is immutable and `Sync`; share one across scan threads.

pub mod fold;
pub mod fuzzy;
pub mod keyword;
pub mod mask;
pub mod pinyin;
pub mod step;
pub mod text;

use fuzzy::FuzzyMatcher;
use keyword::KeywordMatcher;
use text::with_text;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MatcherKind {
    #[default]
    Keyword,
    Fuzzy,
}

#[derive(Clone, Debug)]
enum Inner {
    Keyword(KeywordMatcher),
    Fuzzy(FuzzyMatcher),
}

/// A compiled query.
#[derive(Clone, Debug)]
pub struct Matcher {
    inner: Inner,
    mask: u32,
    empty: bool,
}

/// Result of matching one name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    pub score: i32,
    /// Matched byte ranges of the name, for highlighting.
    pub ranges: Vec<std::ops::Range<usize>>,
}

impl Matcher {
    pub fn new(query: &str, kind: MatcherKind) -> Matcher {
        match kind {
            MatcherKind::Keyword => {
                let k = KeywordMatcher::new(query);
                Matcher { mask: mask::query_mask(k.chars()), empty: k.is_empty(), inner: Inner::Keyword(k) }
            }
            MatcherKind::Fuzzy => {
                let f = FuzzyMatcher::new(query);
                let mask = mask::query_mask(f.query().iter().copied());
                Matcher { mask, empty: f.query().is_empty(), inner: Inner::Fuzzy(f) }
            }
        }
    }

    pub fn kind(&self) -> MatcherKind {
        match self.inner {
            Inner::Keyword(_) => MatcherKind::Keyword,
            Inner::Fuzzy(_) => MatcherKind::Fuzzy,
        }
    }

    /// True for an empty (all-whitespace) query, which matches everything.
    pub fn is_empty(&self) -> bool {
        self.empty
    }

    /// Bits a name's [`mask::name_mask`] must contain to possibly match.
    #[inline]
    pub fn mask(&self) -> u32 {
        self.mask
    }

    /// Cheap rejection test on a precomputed name mask.
    #[inline]
    pub fn may_match(&self, name_mask: u32) -> bool {
        self.mask & !name_mask == 0
    }

    /// Exact match test; cheaper than [`Self::score`] for fuzzy queries.
    #[inline]
    pub fn is_match(&self, name: &str) -> bool {
        if self.empty {
            return true;
        }
        match &self.inner {
            Inner::Keyword(k) => with_text(name, |t| k.score(t).is_some(), |t| k.score(t).is_some()),
            Inner::Fuzzy(f) => with_text(name, |t| f.is_match(t), |t| f.is_match(t)),
        }
    }

    /// Upper bound of [`Self::score`] over names of `name_chars` chars, for
    /// skipping the scorer when a candidate cannot reach the current top-K.
    #[inline]
    pub fn upper_bound(&self, name_chars: usize) -> i32 {
        if self.empty {
            return -(name_chars as i32) * 10;
        }
        match &self.inner {
            Inner::Keyword(k) => k.upper_bound(name_chars),
            Inner::Fuzzy(f) => f.upper_bound(name_chars),
        }
    }

    /// Whether [`Self::is_match`] is much cheaper than scoring.
    #[inline]
    pub fn cheap_match_test(&self) -> bool {
        matches!(self.inner, Inner::Fuzzy(_))
    }

    /// Score `name`, `None` if it does not match.
    #[inline]
    pub fn score(&self, name: &str) -> Option<i32> {
        if self.empty {
            return Some(-(name.chars().count() as i32) * 10);
        }
        match &self.inner {
            Inner::Keyword(k) => with_text(name, |t| k.score(t), |t| k.score(t)),
            Inner::Fuzzy(f) => with_text(name, |t| f.score(t), |t| f.score(t)),
        }
    }

    /// Score plus highlight ranges.
    pub fn find(&self, name: &str) -> Option<Match> {
        if self.empty {
            return Some(Match { score: -(name.chars().count() as i32) * 10, ranges: Vec::new() });
        }
        let (score, positions) = match &self.inner {
            Inner::Keyword(k) => with_text(name, |t| k.score_positions(t), |t| k.score_positions(t)),
            Inner::Fuzzy(f) => with_text(name, |t| f.score_positions(t), |t| f.score_positions(t)),
        }?;
        Some(Match { score, ranges: text::char_positions_to_byte_ranges(name, &positions) })
    }
}

/// Build the lazily initialised tables now (fold + pinyin), so the first
/// query does not pay for them.
pub fn warm_up() {
    fold::warm_up();
    let _ = pinyin::PinyinTable::global();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade() {
        let m = Matcher::new("vs code", MatcherKind::Keyword);
        assert!(m.may_match(mask::name_mask("Visual Studio Code.lnk")));
        assert!(m.score("VS Code.lnk").is_some());
        let f = Matcher::new("vsc", MatcherKind::Fuzzy);
        let hit = f.find("Visual Studio Code.lnk").unwrap();
        assert_eq!(hit.ranges, vec![0..1, 7..8, 14..15]);
    }

    #[test]
    fn bounds_hold() {
        let names = ["Visual Studio Code.lnk", "vsc", "a_v_s_c", "中国vsc", "VSCode", "v.s.c"];
        for kind in [MatcherKind::Fuzzy, MatcherKind::Keyword] {
            for q in ["vsc", "v", "code", "."] {
                let m = Matcher::new(q, kind);
                for n in names {
                    if let Some(s) = m.score(n) {
                        assert!(s <= m.upper_bound(n.chars().count()), "{q:?} {n:?} {s}");
                        assert!(m.is_match(n));
                    } else {
                        assert!(!m.is_match(n), "{q:?} {n:?}");
                    }
                }
            }
        }
    }
}
