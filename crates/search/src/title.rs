//! Title retrieval: the document's file name against the query, with the
//! keyword scoring of the Listary lineage (`gy-matcher`): every
//! whitespace-separated keyword must occur as a contiguous run (case and
//! diacritics folded, Han characters also by pinyin), scored by query
//! length, name length and where the keywords start.
//!
//! The reference ranks title matches by that score; equal scores go to
//! the more recently modified document first, then to the older row.
//!
//! The scan runs over the catalog's columns in parallel chunks, cheapest
//! test first: the document flag, the 32-bit character mask, the scope,
//! then the matcher.

use crate::scope::Scope;
use gy_catalog::{Catalog, EntryId};
use gy_matcher::{Matcher, MatcherKind};

/// One title match.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TitleHit {
    pub id: EntryId,
    pub score: i32,
}

/// Ranked title matches of `query` among in-scope documents (all of them).
pub fn search(cat: &Catalog, query: &str, scope: &Scope, threads: usize) -> Vec<TitleHit> {
    search_top(cat, query, scope, threads, usize::MAX)
}

/// The best `limit` of [`search`]'s matches, in the same order: a short
/// query can match most of a large catalog, and only the best are kept.
pub fn search_top(cat: &Catalog, query: &str, scope: &Scope, threads: usize, limit: usize) -> Vec<TitleHit> {
    let matcher = Matcher::new(query, MatcherKind::Keyword);
    if matcher.is_empty() || query.trim().is_empty() {
        return Vec::new();
    }
    let n = cat.slots();
    let threads = threads.clamp(1, 64).min(n / 4096 + 1);
    let chunk = n.div_ceil(threads.max(1)).max(1);
    let mut hits: Vec<(i32, u64, EntryId)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                let matcher = &matcher;
                s.spawn(move || {
                    let mut out = Vec::new();
                    let lo = t * chunk;
                    let hi = ((t + 1) * chunk).min(n);
                    let masks = &cat.masks()[lo..hi];
                    for (k, &mask) in masks.iter().enumerate() {
                        let id = (lo + k) as EntryId;
                        if !cat.is_doc(id) || !matcher.may_match(mask) {
                            continue;
                        }
                        if !scope.is_unrestricted() && !scope.admits(cat, id) {
                            continue;
                        }
                        if let Some(score) = matcher.score(cat.name(id)) {
                            out.push((score, cat.mtime(id), id));
                        }
                    }
                    out
                })
            })
            .collect();
        workers.into_iter().flat_map(|w| w.join().unwrap_or_default()).collect()
    });
    // Score, then the more recently modified, then the older row (ids are
    // unique: a total order).
    let order = |a: &(i32, u64, EntryId), b: &(i32, u64, EntryId)| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2));
    if hits.len() > limit {
        hits.select_nth_unstable_by(limit, order);
        hits.truncate(limit);
    }
    hits.sort_unstable_by(order);
    hits.into_iter().map(|(score, _, id)| TitleHit { id, score }).collect()
}

/// Highlight ranges (UTF-8 byte ranges) of the query in a title: the
/// matcher's positions when the whole query matches, otherwise every
/// occurrence of each keyword (the reference highlights keywords even in
/// titles that do not match all of them).
pub fn highlights(title: &str, query: &str) -> Vec<std::ops::Range<usize>> {
    let m = Matcher::new(query, MatcherKind::Keyword);
    if let Some(found) = m.find(title) {
        return found.ranges;
    }
    let folded: Vec<char> = title.chars().map(gy_matcher::fold::fold).collect();
    let starts: Vec<usize> = title.char_indices().map(|(b, _)| b).chain([title.len()]).collect();
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    for kw in query.split_whitespace() {
        let k: Vec<char> = kw.chars().map(gy_matcher::fold::fold).collect();
        if k.is_empty() || k.len() > folded.len() {
            continue;
        }
        for i in 0..=folded.len() - k.len() {
            if folded[i..i + k.len()] == k[..] {
                out.push(starts[i]..starts[i + k.len()]);
            }
        }
    }
    out.sort_by_key(|r| r.start);
    out.dedup_by(|b, a| {
        if b.start <= a.end {
            a.end = a.end.max(b.end);
            true
        } else {
            false
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use gy_catalog::Meta;

    fn corpus() -> (Catalog, Vec<EntryId>) {
        let mut c = Catalog::new();
        let root = c.add_root("C:\\docs", Meta::dir(0, 1));
        let names = ["galaxy_gravity_155.html", "empty galaxy.txt", "résumé galaxy.md", "galaxy_telescope_190.md", "main.rs", "other.md"];
        let ids = names.iter().enumerate().map(|(i, n)| c.push(root, n, Meta::file(100 + i as u64, 1, i as u64))).collect();
        (c, ids)
    }

    #[test]
    fn ranks_like_the_reference() {
        let (c, _) = corpus();
        let hits = search(&c, "galaxy", &Scope::all(), 2);
        let names: Vec<&str> = hits.iter().map(|h| c.name(h.id)).collect();
        // Measured order (oracle): shorter names and earlier keywords first;
        // the tie between the last two goes to the newer file.
        assert_eq!(names, ["empty galaxy.txt", "résumé galaxy.md", "galaxy_telescope_190.md", "galaxy_gravity_155.html"]);
        assert_eq!(hits[0].score, 6000 - 160 - (100 + 12));
        assert_eq!(search(&c, "GAL", &Scope::all(), 1).len(), 4);
        assert!(search(&c, "galaxy telescope", &Scope::all(), 1).iter().all(|h| c.name(h.id).contains("telescope")));
        assert!(search(&c, "   ", &Scope::all(), 1).is_empty());
        // The best few, in the same order (ties by date included).
        for k in 0..=5 {
            assert_eq!(search_top(&c, "galaxy", &Scope::all(), 2, k), hits[..k.min(hits.len())], "k {k}");
        }
    }

    #[test]
    fn scope_filters() {
        let (c, ids) = corpus();
        let scope = Scope { extensions: vec!["md".into()], ..Default::default() };
        assert_eq!(search(&c, "galaxy", &scope, 1).len(), 2);
        let scope = Scope { updated: Some((101, 102)), ..Default::default() };
        let hits = search(&c, "galaxy", &scope, 1);
        assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>().len(), 2);
        assert!(hits.iter().all(|h| h.id == ids[1] || h.id == ids[2]));
        let scope = Scope { empty: true, ..Default::default() };
        assert!(search(&c, "galaxy", &scope, 1).is_empty());
    }

    #[test]
    fn highlight_ranges() {
        assert_eq!(highlights("résumé galaxy.md", "galaxy"), vec![9..15]);
        assert_eq!(highlights("invoice budget notes.md", "quarterly budget report"), vec![8..14]);
        assert_eq!(highlights("Budget budget", "budg"), vec![0..4]);
    }
}
