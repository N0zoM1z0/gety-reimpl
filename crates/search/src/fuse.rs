//! Weighted reciprocal-rank fusion of the retrieval paths.
//!
//! Measured on the reference (72 of 72 result lists,
//! `docs/reverse-engineering/04-search.md`):
//!
//! ```text
//! score = 2.0 / rank_title + 1.0 / rank_content + 0.7 / rank_semantic
//! ```
//!
//! with 1-based ranks inside each path and a missing term when the path
//! did not return the document; `matched_strategies` has bit 1/2/4 for
//! each path that did.

use gy_core::MatchStrategies;
use std::collections::HashMap;
use std::hash::Hash;

pub const TITLE_WEIGHT: f64 = 2.0;
pub const CONTENT_WEIGHT: f64 = 1.0;
pub const SEMANTIC_WEIGHT: f64 = 0.7;

/// A fused result.
#[derive(Clone, Debug, PartialEq)]
pub struct Fused<K> {
    pub key: K,
    pub score: f64,
    pub strategies: MatchStrategies,
    /// 1-based rank in each path (0 = absent): title, content, semantic.
    pub ranks: [u32; 3],
}

/// Fuse ranked key lists. Ties keep the order of first appearance across
/// title, content and semantic lists (a stable sort).
pub fn fuse<K: Copy + Eq + Hash>(title: &[K], content: &[K], semantic: &[K]) -> Vec<Fused<K>> {
    let mut map: HashMap<K, usize> = HashMap::new();
    let mut out: Vec<Fused<K>> = Vec::new();
    let paths: [(&[K], f64, MatchStrategies); 3] = [
        (title, TITLE_WEIGHT, MatchStrategies::TITLE),
        (content, CONTENT_WEIGHT, MatchStrategies::CONTENT),
        (semantic, SEMANTIC_WEIGHT, MatchStrategies::SEMANTIC),
    ];
    for (pi, (list, weight, bit)) in paths.into_iter().enumerate() {
        for (r, &k) in list.iter().enumerate() {
            let i = *map.entry(k).or_insert_with(|| {
                out.push(Fused { key: k, score: 0.0, strategies: MatchStrategies::default(), ranks: [0; 3] });
                out.len() - 1
            });
            let f = &mut out[i];
            if f.ranks[pi] != 0 {
                continue; // a path lists each document once
            }
            f.ranks[pi] = r as u32 + 1;
            f.score += weight / (r as f64 + 1.0);
            f.strategies |= bit;
        }
    }
    out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_measured_scores() {
        // `galaxy`: title ranks 1..4, content list where résumé is 3rd and
        // galaxy_telescope 16th (see the RE note).
        let title = [1, 2, 3, 4];
        let mut content: Vec<i32> = (100..115).collect();
        content.insert(2, 2);
        content.insert(15, 3);
        let f = fuse(&title, &content, &[]);
        let get = |k| f.iter().find(|x| x.key == k).unwrap();
        assert_eq!(get(1).score, 2.0);
        assert!((get(2).score - (1.0 + 1.0 / 3.0)).abs() < 1e-12);
        assert!((get(3).score - (2.0 / 3.0 + 1.0 / 16.0)).abs() < 1e-12);
        assert_eq!(get(2).strategies.0, 3);
        assert_eq!(get(2).ranks, [2, 3, 0]);
        assert_eq!(f[0].key, 1);
        let s = fuse::<i32>(&[], &[], &[7, 8]);
        assert_eq!(s[1].score, 0.35);
        assert_eq!(s[0].strategies, MatchStrategies::SEMANTIC);
    }
}
