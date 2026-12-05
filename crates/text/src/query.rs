//! Full-text query parsing.
//!
//! Measured on the reference with the oracle corpus (all 41 recorded
//! queries reproduce the reference's matching document sets):
//!
//! * the query is split at whitespace into **words**; words are
//!   alternatives (a document matches if any word matches);
//! * a word consisting of a single stop word is dropped (`the`, `at`,
//!   `with` … — `this` is *not* dropped by the reference although its
//!   compiled stop list contains it);
//! * the searchable tokens of a word (letters/digits runs, CJK units) must
//!   all occur in the document, anywhere (`parse_config_file` needs
//!   `parse`, `config` and `file`; `星系观测` needs all four characters);
//! * the last token of the last word matches every indexed token it is a
//!   prefix of (`budg` → `budget`); all other tokens match exactly.

use crate::{for_each_token, is_searchable};

/// English stop words dropped from queries (the reference's compiled list
/// minus `this`, which it demonstrably keeps).
pub const STOP_WORDS: &[&str] = &[
    "a", "an", "the", "of", "to", "is", "was", "are", "were", "be", "been", "in", "on", "at", "with", "for", "by", "as", "and",
    "or", "but", "that", "these", "those", "from", "into", "has", "have", "had", "not", "it", "its", "their", "such", "shall",
    "which",
];

/// One query token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryTerm {
    /// Folded token text.
    pub text: String,
    /// Matches every token starting with `text`.
    pub prefix: bool,
}

/// A parsed full-text query: alternatives of conjunctions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Query {
    pub words: Vec<Vec<QueryTerm>>,
}

impl Query {
    pub fn parse(q: &str) -> Query {
        let mut words: Vec<Vec<QueryTerm>> = Vec::new();
        let mut buf = String::new();
        for w in q.split_whitespace() {
            let mut toks: Vec<QueryTerm> = Vec::new();
            for_each_token(w, &mut buf, |t, _, _| {
                if is_searchable(t) {
                    toks.push(QueryTerm { text: t.to_string(), prefix: false });
                }
            });
            if toks.is_empty() || (toks.len() == 1 && STOP_WORDS.contains(&toks[0].text.as_str())) {
                continue;
            }
            words.push(toks);
        }
        if let Some(last) = words.last_mut().and_then(|w| w.last_mut()) {
            last.prefix = true;
        }
        Query { words }
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Distinct terms (for scoring each once per document).
    pub fn terms(&self) -> Vec<&QueryTerm> {
        let mut out: Vec<&QueryTerm> = Vec::new();
        for t in self.words.iter().flatten() {
            if !out.iter().any(|o| o.text == t.text && o.prefix == t.prefix) {
                out.push(t);
            }
        }
        out
    }
}

/// Proximity of a query's terms in `text`: the number of distinct query
/// terms that occur and the smallest token window containing one
/// occurrence of each of them (`None` when fewer than two occur).
pub fn min_interval(text: &str, q: &Query) -> (usize, Option<usize>) {
    let terms = q.terms();
    let mut pos: Vec<Vec<usize>> = vec![Vec::new(); terms.len()];
    let (mut buf, mut lower) = (String::new(), Vec::new());
    let mut i = 0usize;
    crate::for_each_term(text, &mut buf, &mut lower, |t| {
        for (k, qt) in terms.iter().enumerate() {
            let qb = qt.text.as_bytes();
            if if qt.prefix { t.starts_with(qb) } else { t == qb } {
                pos[k].push(i);
            }
        }
        i += 1;
    });
    let lists: Vec<&Vec<usize>> = pos.iter().filter(|p| !p.is_empty()).collect();
    if lists.len() < 2 {
        return (lists.len(), None);
    }
    let mut ptr = vec![0usize; lists.len()];
    let mut best = usize::MAX;
    loop {
        let (mut lo, mut hi, mut lo_k) = (usize::MAX, 0, 0);
        for (k, l) in lists.iter().enumerate() {
            let v = l[ptr[k]];
            if v < lo {
                lo = v;
                lo_k = k;
            }
            hi = hi.max(v);
        }
        best = best.min(hi - lo);
        ptr[lo_k] += 1;
        if ptr[lo_k] >= lists[lo_k].len() {
            break;
        }
    }
    (lists.len(), Some(best))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(q: &str) -> Vec<Vec<(String, bool)>> {
        Query::parse(q).words.into_iter().map(|w| w.into_iter().map(|t| (t.text, t.prefix)).collect()).collect()
    }

    #[test]
    fn parses_like_the_reference() {
        assert_eq!(shape("budg"), vec![vec![("budg".into(), true)]]);
        assert_eq!(shape("galaxy recipe"), vec![vec![("galaxy".into(), false)], vec![("recipe".into(), true)]]);
        assert!(Query::parse("the").is_empty());
        assert_eq!(shape("looking at stars"), vec![vec![("looking".into(), false)], vec![("stars".into(), true)]]);
        assert_eq!(shape("spend this quarter").len(), 3);
        assert_eq!(
            shape("parse_config_file"),
            vec![vec![("parse".into(), false), ("config".into(), false), ("file".into(), true)]]
        );
        assert_eq!(shape("星系").len(), 1);
        assert_eq!(shape("星系")[0].len(), 2);
        assert_eq!(shape("Café"), vec![vec![("cafe".into(), true)]]);
        assert!(Query::parse("  ... ").is_empty());
        assert_eq!(Query::parse("x y x").terms().len(), 3); // the trailing x is a prefix term
    }

    #[test]
    fn proximity() {
        let q = Query::parse("alpha charlie");
        assert_eq!(min_interval("alpha alpha charlie charlie zz", &q), (2, Some(1)));
        assert_eq!(min_interval("alpha bravo charlie", &q), (2, Some(2)));
        assert_eq!(min_interval("alpha only", &q), (1, None));
        assert_eq!(min_interval("charlie x x alpha x charlie alpha", &q), (2, Some(1)));
    }
}
