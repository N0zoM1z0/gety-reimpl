//! Query evaluation: boolean matching and FTS5-compatible BM25.
//!
//! Evaluation is term-at-a-time per source with dense accumulators: every
//! posting of every query term is visited once (the total matching count
//! needs the whole union anyway), adding the term's BM25 contribution to
//! the document's score and setting the term's bit in its mask. A final pass
//! over the touched documents keeps those whose mask satisfies at least one
//! word, applies the host's filter and feeds a bounded heap.
//!
//! Prefix terms are expanded per source through the dictionary's range
//! scan; their postings are unioned (term frequencies summed) before
//! scoring so they count as one term, as FTS5 does for `term*`.

use crate::dict::TermInfo;
use crate::mem::{MemList, MemSegment};
use crate::segment::Segment;
use crate::util::Bitmap;
use crate::{DocKey, Hit};
use gy_text::{Query, QueryTerm};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub const K1: f64 = 1.2;
pub const B: f64 = 0.75;

#[derive(Clone, Copy)]
pub enum View<'a> {
    Disk(&'a Segment),
    Mem(&'a MemSegment),
}

impl View<'_> {
    pub fn n_docs(&self) -> u32 {
        match self {
            View::Disk(s) => s.n_docs,
            View::Mem(m) => m.n_docs(),
        }
    }

    #[inline]
    pub fn dl(&self, doc: u32) -> u32 {
        match self {
            View::Disk(s) => s.dl(doc),
            View::Mem(m) => m.dl(doc),
        }
    }
}

/// One searchable source with its tombstones.
pub struct SrcRef<'a> {
    pub view: View<'a>,
    pub dead: &'a Bitmap,
}

/// A query term's postings in one source.
enum Postings<'a> {
    None,
    Disk(&'a Segment, TermInfo),
    Mem(&'a MemList),
    /// Union of a prefix's expansions: `(doc, summed tf)`, unordered.
    Merged(Vec<(u32, u32)>),
}

impl Postings<'_> {
    #[inline]
    fn for_each(&self, mut f: impl FnMut(u32, u32)) {
        match self {
            Postings::None => {}
            Postings::Disk(s, info) => s.postings(*info).for_each(|(d, tf)| f(d, tf)),
            Postings::Mem(l) => l.iter().for_each(|(d, tf)| f(d, tf)),
            Postings::Merged(v) => v.iter().for_each(|&(d, tf)| f(d, tf)),
        }
    }

    fn df(&self) -> u32 {
        match self {
            Postings::None => 0,
            Postings::Disk(_, info) => info.df,
            Postings::Mem(l) => l.df(),
            Postings::Merged(v) => v.len() as u32,
        }
    }
}

/// Resolve `term` in `src`; returns its postings and how many live
/// documents of the source contain it.
fn resolve<'a>(term: &QueryTerm, src: &SrcRef<'a>) -> (Postings<'a>, u64) {
    let p = if !term.prefix {
        match src.view {
            View::Disk(s) => s.dict().get(term.text.as_bytes()).map_or(Postings::None, |i| Postings::Disk(s, i)),
            View::Mem(m) => m.term(&term.text).map_or(Postings::None, Postings::Mem),
        }
    } else if let View::Disk(s) = src.view
        && let Some(info) = s.prefix_union(term.text.as_bytes())
    {
        Postings::Disk(s, info)
    } else {
        let mut parts: Vec<Postings<'a>> = Vec::new();
        match src.view {
            View::Disk(s) => s.dict().prefix(term.text.as_bytes(), |_, i| parts.push(Postings::Disk(s, i))),
            View::Mem(m) => m.prefix(&term.text, |l| parts.push(Postings::Mem(l))),
        }
        if parts.len() <= 1 {
            parts.pop().unwrap_or(Postings::None)
        } else {
            Postings::Merged(union(&parts, src.view.n_docs() as usize))
        }
    };
    let live = if src.dead.count() == 0 {
        p.df() as u64
    } else {
        let mut n = 0u64;
        p.for_each(|d, _| n += !src.dead.get(d) as u64);
        n
    };
    (p, live)
}

thread_local! {
    static UNION: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Union of a prefix's expansions with summed term frequencies (unordered).
fn union(parts: &[Postings<'_>], n: usize) -> Vec<(u32, u32)> {
    let total: usize = parts.iter().map(|p| p.df() as usize).sum();
    let mut out = Vec::with_capacity(total.min(n));
    if total * 8 < n {
        // Few postings: sort and coalesce.
        parts.iter().for_each(|p| p.for_each(|d, tf| out.push((d, tf))));
        out.sort_unstable_by_key(|x| x.0);
        out.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 = a.1.saturating_add(b.1);
            }
            same
        });
        return out;
    }
    // Many: a dense per-document counter (reused per thread).
    let mut dense = |tfs: &mut Vec<u32>| {
        if tfs.len() < n {
            tfs.resize(n, 0);
        }
        for part in parts {
            part.for_each(|d, tf| {
                if let Some(slot) = tfs.get_mut(d as usize) {
                    if *slot == 0 {
                        out.push((d, 0));
                    }
                    *slot = slot.saturating_add(tf);
                }
            });
        }
        for e in &mut out {
            e.1 = std::mem::take(&mut tfs[e.0 as usize]);
        }
    };
    UNION.with(|cell| match cell.try_borrow_mut() {
        Ok(mut tfs) => dense(&mut tfs),
        Err(_) => dense(&mut Vec::new()),
    });
    out
}

/// FTS5's idf: `ln((N - n + 0.5) / (n + 0.5))`, clamped to 1e-6.
pub fn idf(n_docs: u64, n_hit: u64) -> f64 {
    let idf = ((n_docs as f64 - n_hit as f64 + 0.5) / (n_hit as f64 + 0.5)).ln();
    if idf <= 0.0 { 1e-6 } else { idf }
}

/// Ranking order: higher score first, then lower key.
#[derive(Clone, Copy)]
struct Cand {
    score: f64,
    key: DocKey,
    /// Distinct query terms present in the document.
    terms: u32,
}

impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    /// `Less` means better.
    fn cmp(&self, o: &Self) -> Ordering {
        o.score.total_cmp(&self.score).then(self.key.cmp(&o.key))
    }
}

/// Word masks over the distinct terms: `words[w]` has `stride` u64s.
pub struct Plan<'q> {
    pub terms: Vec<&'q QueryTerm>,
    pub stride: usize,
    pub words: Vec<Vec<u64>>,
}

impl<'q> Plan<'q> {
    pub fn new(q: &'q Query) -> Plan<'q> {
        let terms = q.terms();
        let stride = terms.len().div_ceil(64).max(1);
        let words = q
            .words
            .iter()
            .map(|w| {
                let mut m = vec![0u64; stride];
                for t in w {
                    let i = terms.iter().position(|o| o.text == t.text && o.prefix == t.prefix).unwrap();
                    m[i / 64] |= 1 << (i % 64);
                }
                m
            })
            .collect();
        Plan { terms, stride, words }
    }

    /// Whether a document with term mask `m` matches some word.
    #[inline]
    pub fn matches(&self, m: &[u64]) -> bool {
        self.words.iter().any(|w| w.iter().zip(m).all(|(&w, &m)| m & w == w))
    }
}

pub fn search(
    srcs: &[SrcRef<'_>],
    n_live: u64,
    live_tokens: u64,
    q: &Query,
    filter: &dyn Fn(DocKey) -> bool,
    limit: usize,
) -> (Vec<Hit>, usize) {
    if q.is_empty() || n_live == 0 {
        return (Vec::new(), 0);
    }
    let plan = Plan::new(q);
    // Phase 1: resolve every term everywhere; collection-wide statistics.
    let mut resolved: Vec<Vec<Postings<'_>>> = Vec::with_capacity(plan.terms.len());
    let mut idfs = Vec::with_capacity(plan.terms.len());
    for t in &plan.terms {
        let mut n_hit = 0;
        let per_src: Vec<Postings<'_>> = srcs
            .iter()
            .map(|s| {
                let (p, live) = resolve(t, s);
                n_hit += live;
                p
            })
            .collect();
        idfs.push(idf(n_live, n_hit));
        resolved.push(per_src);
    }
    let avgdl = live_tokens as f64 / n_live as f64;

    // Phase 2: per source, score and collect.
    let mut top = TopK { limit, total: 0, heap: BinaryHeap::new(), all: Vec::new() };
    for (si, src) in srcs.iter().enumerate() {
        if resolved.iter().all(|r| matches!(r[si], Postings::None)) {
            continue;
        }
        let ctx = Ctx { resolved: &resolved, si, idfs: &idfs, avgdl, dead: src.dead, plan: &plan, filter };
        match src.view {
            View::Disk(s) => ctx.run(s.n_docs as usize, |d| s.dl(d), |d| s.key(d), &mut top),
            View::Mem(m) => ctx.run(m.n_docs() as usize, |d| m.dl(d), |d| m.key(d), &mut top),
        }
    }
    let total = top.total;
    let sorted = if limit == 0 {
        top.all.sort_unstable();
        top.all
    } else {
        top.heap.into_sorted_vec()
    };
    (sorted.into_iter().map(|c| Hit { key: c.key, score: c.score, terms: c.terms }).collect(), total)
}

/// BM25 contribution of one term (FTS5's expression and evaluation order,
/// so scores are bit-identical to the definition).
#[inline(always)]
fn bm25(idf: f64, tf: u32, dl: u32, avgdl: f64) -> f64 {
    let tf = tf as f64;
    idf * ((tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * dl as f64 / avgdl)))
}

/// Bounded best-first collection.
struct TopK {
    limit: usize,
    total: usize,
    heap: BinaryHeap<Cand>,
    all: Vec<Cand>,
}

impl TopK {
    #[inline]
    fn push(&mut self, c: Cand) {
        self.total += 1;
        if self.limit == 0 {
            self.all.push(c);
        } else if self.heap.len() < self.limit {
            self.heap.push(c);
        } else if c < *self.heap.peek().unwrap() {
            self.heap.pop();
            self.heap.push(c);
        }
    }
}

/// Per-thread accumulators, reused across queries; only touched entries
/// are reset.
#[derive(Default)]
struct Scratch {
    acc: Vec<f64>,
    mask: Vec<u64>,
    touched: Vec<u32>,
    /// Set while in use: a panic in the filter leaves stale entries.
    dirty: bool,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

struct Ctx<'a, 'b> {
    resolved: &'a [Vec<Postings<'b>>],
    si: usize,
    idfs: &'a [f64],
    avgdl: f64,
    dead: &'a Bitmap,
    plan: &'a Plan<'a>,
    filter: &'a dyn Fn(DocKey) -> bool,
}

impl Ctx<'_, '_> {
    /// Score one source; `dl` and `key` are monomorphised per source kind.
    fn run(&self, n: usize, dl: impl Fn(u32) -> u32, key: impl Fn(u32) -> u64, top: &mut TopK) {
        let has_dead = self.dead.count() > 0;
        if self.plan.terms.len() == 1 {
            // One term: every live posting matches, nothing to accumulate.
            let idf = self.idfs[0];
            self.resolved[0][self.si].for_each(|d, tf| {
                if (d as usize) < n && !(has_dead && self.dead.get(d)) {
                    let k = key(d);
                    if (self.filter)(k) {
                        top.push(Cand { score: bm25(idf, tf, dl(d), self.avgdl), key: k, terms: 1 });
                    }
                }
            });
            return;
        }
        // A re-entrant call (from the filter) gets fresh buffers.
        SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut s) => self.accumulate(n, &dl, &key, top, &mut s),
            Err(_) => self.accumulate(n, &dl, &key, top, &mut Scratch::default()),
        });
    }

    fn accumulate(&self, n: usize, dl: &impl Fn(u32) -> u32, key: &impl Fn(u32) -> u64, top: &mut TopK, s: &mut Scratch) {
        let stride = self.plan.stride;
        // With single-term words only, every touched document matches.
        let need_mask = self.plan.words.iter().any(|w| w.iter().map(|x| x.count_ones()).sum::<u32>() > 1);
        if s.dirty {
            s.acc.fill(0.0);
            s.mask.fill(0);
        }
        if s.acc.len() < n {
            s.acc.resize(n, 0.0);
        }
        if s.mask.len() < n * stride {
            s.mask.resize(n * stride, 0);
        }
        let has_dead = self.dead.count() > 0;
        s.dirty = true;
        let Scratch { acc, mask, touched, dirty } = s;
        touched.clear();
        for (ti, r) in self.resolved.iter().enumerate() {
            let idf = self.idfs[ti];
            let (word, bit) = (ti / 64, 1u64 << (ti % 64));
            r[self.si].for_each(|d, tf| {
                let i = d as usize;
                if i >= n || (has_dead && self.dead.get(d)) {
                    return;
                }
                let m = &mut mask[i * stride..(i + 1) * stride];
                if m.iter().all(|&x| x == 0) {
                    touched.push(d);
                }
                m[word] |= bit;
                acc[i] += bm25(idf, tf, dl(d), self.avgdl);
            });
        }
        for &d in touched.iter() {
            let i = d as usize;
            let m = &mut mask[i * stride..(i + 1) * stride];
            let score = std::mem::replace(&mut acc[i], 0.0);
            let ok = !need_mask || self.plan.matches(m);
            let terms = m.iter().map(|x| x.count_ones()).sum();
            m.fill(0);
            if ok {
                let k = key(d);
                if (self.filter)(k) {
                    top.push(Cand { score, key: k, terms });
                }
            }
        }
        touched.clear();
        if touched.capacity() > 1 << 20 {
            *touched = Vec::new();
        }
        *dirty = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idf_is_clamped() {
        assert_eq!(idf(10, 10), 1e-6);
        assert_eq!(idf(10, 5), 1e-6);
        assert!((idf(10, 1) - (9.5f64 / 1.5).ln()).abs() < 1e-12);
    }

    #[test]
    fn candidate_order() {
        let mut v = [Cand { score: 1.0, key: 5, terms: 1 }, Cand { score: 2.0, key: 9, terms: 1 }, Cand { score: 1.0, key: 3, terms: 1 }];
        v.sort();
        assert_eq!(v.iter().map(|c| c.key).collect::<Vec<_>>(), [9, 3, 5]);
    }
}
