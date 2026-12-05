//! Behaviour of the public API: visibility, replacement, deletes,
//! persistence, merges, filters, concurrency, and a randomized comparison
//! with a brute-force model.

mod common;

use common::TempDir;
use gy_fts::{Format, Index};
use gy_text::Query;
use std::collections::BTreeMap;
use std::sync::Arc;

fn keys(idx: &Index, q: &str) -> Vec<u64> {
    idx.search(&Query::parse(q), &|_| true, 0).0.into_iter().map(|h| h.key).collect()
}

#[test]
fn upsert_delete_commit_reopen() {
    let tmp = TempDir::new("api");
    let idx = Index::open(tmp.path()).unwrap();
    assert_eq!(idx.search(&Query::parse("anything"), &|_| true, 0), (vec![], 0));
    idx.upsert(1, "The quarterly budget report.", Format::Plain).unwrap();
    idx.upsert(2, "# Budget\n\nGarlic noodle recipe with budget notes.", Format::Markdown).unwrap();
    idx.upsert(3, "预算报表 and 星系观测", Format::Plain).unwrap();
    // Visible before commit.
    assert_eq!(keys(&idx, "budget"), [2, 1]);
    assert_eq!(keys(&idx, "budg"), [2, 1]);
    assert_eq!(keys(&idx, "预算"), [3]);
    assert!(keys(&idx, "the").is_empty());
    assert!(idx.contains(2) && !idx.contains(9));
    assert_eq!(idx.content(2).unwrap().1, Format::Markdown);
    idx.commit().unwrap();
    // Replace: old terms gone, new ones found.
    idx.upsert(1, "Nothing about money here.", Format::Plain).unwrap();
    assert_eq!(keys(&idx, "budget"), [2]);
    assert_eq!(keys(&idx, "money"), [1]);
    idx.delete(3).unwrap();
    idx.delete(42).unwrap();
    assert!(keys(&idx, "预算").is_empty());
    assert_eq!(idx.stats().docs, 2);
    idx.commit().unwrap();
    drop(idx);

    let idx = Index::open(tmp.path()).unwrap();
    assert_eq!(keys(&idx, "budget"), [2]);
    assert_eq!(keys(&idx, "money"), [1]);
    assert!(!idx.contains(3));
    assert_eq!(idx.content(1).unwrap(), ("Nothing about money here.".to_string(), Format::Plain));
    let s = idx.stats();
    assert_eq!(
        (s.docs, s.tokens),
        (
            2,
            gy_text::token_count("Nothing about money here.") as u64
                + gy_text::token_count("# Budget\n\nGarlic noodle recipe with budget notes.") as u64
        )
    );
    assert!(s.disk_bytes > 0 && s.segments == 2);
    let sn = idx.snippets(2, &Query::parse("budget"), 2);
    assert_eq!(sn.len(), 1);
    assert_eq!(sn[0].text, "Budget\nGarlic noodle recipe with budget notes.");
    assert_eq!(sn[0].highlights, [0..6, 33..39]);
    assert!(idx.snippets(2, &Query::parse("nebula"), 2).is_empty());
    assert!(idx.snippets(77, &Query::parse("budget"), 2).is_empty());
}

#[test]
fn filter_limit_and_count() {
    let tmp = TempDir::new("api-filter");
    let idx = Index::open(tmp.path()).unwrap();
    for i in 0..100u64 {
        let text = format!("common {} {}", "rare ".repeat((i % 7) as usize), if i % 2 == 0 { "even" } else { "odd" });
        idx.upsert(i, &text, Format::Plain).unwrap();
        if i == 60 {
            idx.commit().unwrap();
        }
    }
    let q = Query::parse("common");
    let (hits, total) = idx.search(&q, &|k| k % 3 == 0, 5);
    assert_eq!(total, 34);
    assert_eq!(hits.len(), 5);
    assert!(hits.iter().all(|h| h.key % 3 == 0));
    assert!(hits.windows(2).all(|w| w[0].score > w[1].score || (w[0].score == w[1].score && w[0].key < w[1].key)));
    let (all, total) = idx.search(&q, &|_| true, 0);
    assert_eq!((all.len(), total), (100, 100));
    // Alternatives and conjunctions.
    assert_eq!(idx.search(&Query::parse("even odd"), &|_| true, 0).1, 100);
    assert_eq!(idx.search(&Query::parse("rare_even"), &|_| true, 0).1, 42);
}

#[test]
fn maintain_merges_and_purges() {
    let tmp = TempDir::new("api-merge");
    let idx = Index::open(tmp.path()).unwrap();
    for batch in 0..6u64 {
        for i in 0..50 {
            let k = batch * 1000 + i;
            idx.upsert(k, &format!("merge test batch{batch} doc{i} {}", if k % 5 == 0 { "fifth" } else { "" }), Format::Plain)
                .unwrap();
        }
        idx.commit().unwrap();
    }
    for k in (0..50).map(|i| i * 2) {
        idx.delete(k).unwrap(); // half of batch 0
    }
    idx.upsert(1001, "replaced document fifth", Format::Markdown).unwrap();
    idx.commit().unwrap();
    let before: Vec<_> =
        ["merge", "fifth", "batch3", "replaced", "doc1"].iter().map(|q| idx.search(&Query::parse(q), &|_| true, 0)).collect();
    assert_eq!(idx.stats().segments, 7);
    idx.maintain().unwrap();
    assert_eq!(idx.stats().segments, 1);
    let after: Vec<_> =
        ["merge", "fifth", "batch3", "replaced", "doc1"].iter().map(|q| idx.search(&Query::parse(q), &|_| true, 0)).collect();
    assert_eq!(before, after);
    assert_eq!(idx.content(1001).unwrap(), ("replaced document fifth".to_string(), Format::Markdown));
    let files = std::fs::read_dir(tmp.path())
        .unwrap()
        .filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|x| x == "seg"))
        .count();
    assert_eq!(files, 1);
    drop(idx);
    let idx = Index::open(tmp.path()).unwrap();
    let reopened: Vec<_> =
        ["merge", "fifth", "batch3", "replaced", "doc1"].iter().map(|q| idx.search(&Query::parse(q), &|_| true, 0)).collect();
    assert_eq!(before, reopened);
    // Purge: delete most documents of the single segment.
    for k in 2000..2050 {
        idx.delete(k).unwrap();
    }
    for k in 3000..3050 {
        idx.delete(k).unwrap();
    }
    idx.commit().unwrap();
    let disk = idx.stats().disk_bytes;
    idx.maintain().unwrap();
    assert!(idx.stats().disk_bytes < disk);
    assert_eq!(idx.stats().docs, 6 * 50 - 25 - 100);
    // Deleting everything leaves no segment behind.
    let all: Vec<u64> = keys(&idx, "merge").into_iter().chain(keys(&idx, "replaced")).collect();
    for k in all {
        idx.delete(k).unwrap();
    }
    idx.commit().unwrap();
    idx.maintain().unwrap();
    assert_eq!((idx.stats().docs, idx.stats().segments), (0, 0));
}

#[test]
fn searches_run_during_writes() {
    let tmp = TempDir::new("api-concurrent");
    let idx = Arc::new(Index::open(tmp.path()).unwrap());
    let writer = {
        let idx = idx.clone();
        std::thread::spawn(move || {
            for i in 0..2000u64 {
                idx.upsert(i % 700, &format!("concurrent writer doc{i} round{}", i / 700), Format::Plain).unwrap();
                if i % 150 == 0 {
                    idx.commit().unwrap();
                }
                if i % 500 == 0 {
                    idx.maintain().unwrap();
                }
                if i % 7 == 0 {
                    idx.delete(i % 700 + 1).unwrap();
                }
            }
            idx.commit().unwrap();
        })
    };
    let readers: Vec<_> = (0..3)
        .map(|_| {
            let idx = idx.clone();
            std::thread::spawn(move || {
                let q = Query::parse("concurrent");
                let mut n = 0;
                for _ in 0..300 {
                    let (hits, total) = idx.search(&q, &|_| true, 10);
                    assert!(hits.len() <= 10 && total <= 700);
                    if let Some(h) = hits.first() {
                        // The document may be deleted concurrently; no panic either way.
                        let _ = idx.snippets(h.key, &q, 2);
                    }
                    n += total;
                }
                n
            })
        })
        .collect();
    writer.join().unwrap();
    for r in readers {
        r.join().unwrap();
    }
    let total = idx.search(&Query::parse("concurrent"), &|_| true, 0).1;
    assert_eq!(total as u64, idx.stats().docs);
}

/// Tiny deterministic PRNG.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Brute-force ranking of the model.
fn model_search(model: &BTreeMap<u64, String>, q: &Query) -> Vec<(u64, f64)> {
    let terms = q.terms();
    let toks: Vec<(u64, Vec<String>)> =
        model.iter().map(|(k, t)| (*k, gy_text::tokens(t).into_iter().map(|t| t.text).collect())).collect();
    let n = toks.len() as f64;
    if toks.is_empty() {
        return Vec::new();
    }
    let avgdl = toks.iter().map(|t| t.1.len()).sum::<usize>() as f64 / n;
    let tf = |t: &gy_text::QueryTerm, d: &[String]| {
        d.iter().filter(|x| if t.prefix { x.starts_with(t.text.as_str()) } else { **x == t.text }).count() as f64
    };
    let idf: Vec<f64> = terms
        .iter()
        .map(|t| {
            let h = toks.iter().filter(|d| tf(t, &d.1) > 0.0).count() as f64;
            let v = ((n - h + 0.5) / (h + 0.5)).ln();
            if v <= 0.0 { 1e-6 } else { v }
        })
        .collect();
    let mut out: Vec<(u64, f64)> = toks
        .iter()
        .filter(|(_, d)| q.words.iter().any(|w| w.iter().all(|t| tf(t, d) > 0.0)))
        .map(|(k, d)| {
            let dl = d.len() as f64;
            let s = terms.iter().zip(&idf).map(|(t, i)| {
                let f = tf(t, d);
                i * ((f * 2.2) / (f + 1.2 * (0.25 + 0.75 * dl / avgdl)))
            });
            (*k, s.fold(0.0, |a, b| a + b))
        })
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out
}

#[test]
fn prefix_queries_with_stored_unions() {
    // Large enough segments that short prefixes get stored unions.
    let words = ["al", "alpha", "alpine", "alps", "alto", "beta", "bet", "betting", "x1", "x10", "x100", "预", "算", "zeta"];
    let queries = ["a", "al", "alp", "b", "bet", "x", "x1", "x10", "zeta al", "预算", "alpha b"];
    let tmp = TempDir::new("api-prefix");
    let idx = Index::open(tmp.path()).unwrap();
    let mut model: BTreeMap<u64, String> = BTreeMap::new();
    let mut rng = Rng(11);
    let check = |idx: &Index, model: &BTreeMap<u64, String>, stage: &str| {
        for q in queries {
            let q = Query::parse(q);
            let (hits, total) = idx.search(&q, &|_| true, 0);
            let want = model_search(model, &q);
            assert_eq!(total, want.len(), "{stage} {q:?}");
            for (h, w) in hits.iter().zip(&want) {
                assert_eq!(h.key, w.0, "{stage} {q:?}");
                assert!((h.score - w.1).abs() < 1e-9);
            }
        }
    };
    for batch in 0..3u64 {
        for i in 0..2500 {
            let text: Vec<&str> = (0..12).map(|_| words[rng.below(words.len() as u64) as usize]).collect();
            let text = text.join(" ");
            idx.upsert(batch * 10_000 + i, &text, Format::Plain).unwrap();
            model.insert(batch * 10_000 + i, text);
        }
        idx.commit().unwrap();
    }
    check(&idx, &model, "committed");
    for k in (0..2500).step_by(3) {
        idx.delete(k).unwrap();
        model.remove(&k);
    }
    idx.upsert(10_001, "alpine only", Format::Plain).unwrap();
    model.insert(10_001, "alpine only".into());
    check(&idx, &model, "deleted");
    idx.commit().unwrap();
    idx.maintain().unwrap();
    assert_eq!(idx.stats().segments, 1);
    check(&idx, &model, "merged");
    drop(idx);
    let idx = Index::open(tmp.path()).unwrap();
    check(&idx, &model, "reopened");
}

#[test]
fn randomized_against_model() {
    let words = ["alpha", "alps", "beta", "gamma", "gam", "delta", "预", "算", "表", "x1", "x12", "x123", "café"];
    let queries = ["alpha", "al", "alp beta", "gam", "gamma delta", "预算", "表 x1", "x12", "cafe", "beta_gamma", "x"];
    let tmp = TempDir::new("api-random");
    let mut idx = Index::open(tmp.path()).unwrap();
    let mut model: BTreeMap<u64, String> = BTreeMap::new();
    let mut committed: BTreeMap<u64, String> = BTreeMap::new();
    let mut rng = Rng(7);
    for step in 0..1500 {
        match rng.below(100) {
            0..=59 => {
                let key = rng.below(120);
                let len = 1 + rng.below(25) as usize;
                let mut text = String::new();
                for _ in 0..len {
                    text.push_str(words[rng.below(words.len() as u64) as usize]);
                    text.push_str(if rng.below(6) == 0 { ". " } else { " " });
                }
                let format = if rng.below(2) == 0 { Format::Plain } else { Format::Markdown };
                idx.upsert(key, &text, format).unwrap();
                model.insert(key, text);
            }
            60..=79 => {
                let key = rng.below(120);
                idx.delete(key).unwrap();
                model.remove(&key);
            }
            80..=89 => {
                idx.commit().unwrap();
                committed = model.clone();
            }
            90..=94 => idx.maintain().unwrap(),
            _ => {
                // Crash: reopen without committing.
                drop(idx);
                idx = Index::open(tmp.path()).unwrap();
                model = committed.clone();
            }
        }
        if step % 25 == 0 || step == 1499 {
            assert_eq!(idx.stats().docs, model.len() as u64, "step {step}");
            for q in queries {
                let q = Query::parse(q);
                let (hits, total) = idx.search(&q, &|_| true, 0);
                let want = model_search(&model, &q);
                if total != want.len() {
                    let got: Vec<u64> = hits.iter().map(|h| h.key).collect();
                    let w: Vec<u64> = want.iter().map(|h| h.0).collect();
                    for k in w.iter().filter(|k| !got.contains(k)) {
                        eprintln!("missing {k}: {:?} contains {}", model[k], idx.contains(*k));
                    }
                    for k in got.iter().filter(|k| !w.contains(k)) {
                        eprintln!("extra {k}: {:?}", idx.content(*k));
                    }
                }
                assert_eq!(total, want.len(), "step {step} {q:?}");
                for (h, w) in hits.iter().zip(&want) {
                    assert_eq!(h.key, w.0, "step {step} {q:?}");
                    assert!((h.score - w.1).abs() < 1e-9);
                }
            }
            for (k, t) in &model {
                assert_eq!(idx.content(*k).unwrap().0, *t);
            }
        }
    }
}

#[test]
fn map_contents_reads_every_source_once_per_block() {
    let dir = TempDir::new("map-contents");
    let idx = Index::open(dir.path()).unwrap();
    // Enough text for several compressed blocks on disk, plus a few
    // documents still in the write buffer.
    let text = |k: u64| format!("document {k} {}", "lorem ipsum dolor sit amet ".repeat(80 + (k as usize % 7)));
    for k in 0..300u64 {
        idx.upsert(k, &text(k), if k % 2 == 0 { Format::Plain } else { Format::Markdown }).unwrap();
    }
    idx.commit().unwrap();
    for k in 300..310u64 {
        idx.upsert(k, &text(k), Format::Plain).unwrap();
    }
    let keys: Vec<u64> = vec![305, 7, 299, 999, 0, 150, 7, 308];
    for threads in [1, 4] {
        let got = idx.map_contents(&keys, threads, &|t, f| (t.len(), f));
        for (k, g) in keys.iter().zip(&got) {
            let want = idx.content(*k).map(|(t, f)| (t.len(), f));
            assert_eq!(*g, want, "key {k}");
        }
        assert!(got[3].is_none());
    }
    // Hits report how many distinct query terms they contain.
    let (h, _) = idx.search(&Query::parse("ipsum zzzmissing"), &|_| true, 5);
    assert!(!h.is_empty() && h.iter().all(|x| x.terms == 1));
    let (h, _) = idx.search(&Query::parse("ipsum dolor"), &|_| true, 5);
    assert!(!h.is_empty() && h.iter().all(|x| x.terms == 2));
}

#[test]
fn parallel_scoring_matches_one_segment() {
    // Over 64 Ki postings in three segments: scored on several threads.
    let (a_dir, b_dir) = (TempDir::new("par-a"), TempDir::new("par-b"));
    let (a, b) = (Index::open(a_dir.path()).unwrap(), Index::open(b_dir.path()).unwrap());
    let n = 72_000u64;
    for i in 0..n {
        let text = format!("alpha beta w{} {} gamma{}", i % 97, if i % 3 == 0 { "alpha alpha" } else { "" }, i % 7);
        a.upsert(i, &text, Format::Plain).unwrap();
        b.upsert(i, &text, Format::Plain).unwrap();
        if (i + 1) % 24_000 == 0 {
            a.commit().unwrap();
        }
    }
    b.commit().unwrap();
    assert_eq!((a.stats().segments, b.stats().segments), (3, 1));
    let odd = |k: u64| k % 2 == 1;
    for q in ["alpha beta", "alpha gamma3", "beta", "w1"] {
        let q = Query::parse(q);
        for limit in [0, 10, 1000] {
            let (ra, rb) = (a.search(&q, &odd, limit), b.search(&q, &odd, limit));
            assert_eq!(ra.1, rb.1);
            assert_eq!(ra.0.len(), rb.0.len());
            for (x, y) in ra.0.iter().zip(&rb.0) {
                assert_eq!((x.key, x.score.to_bits(), x.terms), (y.key, y.score.to_bits(), y.terms));
            }
        }
    }
}

#[test]
fn long_documents_prefixes_and_snippets() {
    let tmp = TempDir::new("long");
    let idx = Index::open(tmp.path()).unwrap();
    // 300 KB of filler with the term only near the end; 200 KB of
    // three-byte characters; a short document.
    let mut long = "alpha beta gamma delta ".repeat(14_000);
    long.push_str("the distant target appears here. ");
    long.push_str(&"omega ".repeat(500));
    let cjk = "预算报表".repeat(17_000);
    let short = "a short target note";
    idx.upsert(1, &long, Format::Plain).unwrap();
    idx.upsert(2, &cjk, Format::Plain).unwrap();
    idx.upsert(3, short, Format::Plain).unwrap();
    let q = Query::parse("target");
    for committed in [false, true] {
        if committed {
            idx.commit().unwrap();
        }
        let got = idx.map_content_prefixes(&[1, 2, 3, 9], 2, 1000, &|t, _, cut| (t.to_string(), cut));
        assert_eq!(got[0].as_ref().map(|(t, c)| (t.len(), *c)), Some((1000, true)));
        let (t2, c2) = got[1].clone().unwrap();
        assert!(c2 && t2.len() <= 1000 && t2.len() > 990 && t2.chars().all(|c| "预算报表".contains(c)), "{}", t2.len());
        assert_eq!(got[2], Some((short.to_string(), false)));
        assert!(got[3].is_none());
        // The term lies far past the first chunk: found, at the right offset.
        let s = idx.snippets(1, &q, 2);
        assert_eq!(s.len(), 1, "committed {committed}");
        let units: Vec<u16> = long.encode_utf16().collect();
        let span = String::from_utf16(&units[s[0].utf16_offset..s[0].utf16_offset + s[0].utf16_len]).unwrap();
        assert!(span.contains("distant target appears"), "{span}");
        let many = idx.snippets_many(&[1, 3, 2], &q, 2, 2);
        assert_eq!(many[0].as_ref().unwrap().0, s);
        assert_eq!(many[1].as_ref().unwrap().0[0].text, short);
        assert!(many[2].as_ref().unwrap().0.is_empty());
    }
}

#[test]
fn paged_documents_keep_their_pages() {
    let tmp = TempDir::new("paged");
    let idx = Index::open(tmp.path()).unwrap();
    // Three pages; a long third page puts a match past the first chunk.
    let (p1, p2) = ("Cover page of the report.\n\n", "Budget tables on page two.\n\n");
    let p3 = format!("{}the closing budget note.", "filler words here ".repeat(4000));
    let text = format!("{p1}{p2}{p3}");
    let pages = [0, p1.len() as u32, (p1.len() + p2.len()) as u32, 10 * text.len() as u32];
    idx.upsert_paged(7, &text, Format::Plain, &pages).unwrap();
    idx.upsert(8, "budget without pages", Format::Plain).unwrap();
    let q = Query::parse("budget");
    let check = |when: &str| {
        // The start past the text is dropped.
        assert_eq!(idx.content_paged(7).unwrap().2, &pages[..3], "{when}");
        assert!(idx.content_paged(8).unwrap().2.is_empty(), "{when}");
        // The page of the hit, not of the window's start (on page one).
        assert_eq!(idx.snippets(7, &q, 2).iter().map(|s| s.page).collect::<Vec<_>>(), [Some(2)], "{when}");
        // A hit past the first chunk.
        let closing = Query::parse("closing");
        assert_eq!(idx.snippets(7, &closing, 2).iter().map(|s| s.page).collect::<Vec<_>>(), [Some(3)], "{when}");
        assert_eq!(idx.snippets_many(&[7], &closing, 2, 1)[0].as_ref().unwrap().0[0].page, Some(3), "{when}");
        let many = idx.snippets_many(&[7, 8, 99], &q, 2, 1);
        let (s7, _, n7) = many[0].as_ref().unwrap();
        assert_eq!((s7[0].page, *n7), (Some(2), 3), "{when}");
        let (s8, _, n8) = many[1].as_ref().unwrap();
        assert_eq!((s8[0].page, *n8), (None, 0), "{when}");
        assert!(many[2].is_none(), "{when}");
    };
    check("in memory");
    idx.commit().unwrap();
    check("on disk");
    // A merge that rewrites the block (a deleted neighbour) keeps them.
    idx.upsert(9, "budget filler", Format::Plain).unwrap();
    idx.commit().unwrap();
    idx.delete(8).unwrap();
    idx.upsert(8, "budget without pages", Format::Plain).unwrap();
    idx.commit().unwrap();
    idx.maintain().unwrap();
    check("merged");
    drop(idx);
    let idx = Index::open(tmp.path()).unwrap();
    assert_eq!(idx.content_paged(7).unwrap().2, &pages[..3]);
}

#[test]
fn title_only_matches_get_a_lead() {
    let tmp = TempDir::new("lead");
    let idx = Index::open(tmp.path()).unwrap();
    idx.upsert(1, "The body talks about something else entirely.\n", Format::Plain).unwrap();
    idx.upsert(2, "A budget line.", Format::Plain).unwrap();
    idx.upsert(3, "", Format::Plain).unwrap();
    let q = Query::parse("budget");
    let r = idx.snippets_many_or_lead(&[1, 2, 3], &q, 2, 1, 162);
    let s1 = &r[0].as_ref().unwrap().0;
    assert_eq!((s1.len(), s1[0].text.as_str(), s1[0].highlights.len()), (1, "The body talks about something else entirely.", 0));
    assert_eq!(r[1].as_ref().unwrap().0[0].highlights.len(), 1);
    assert!(r[2].as_ref().unwrap().0.is_empty());
    // Without a lead, or when no snippets are asked for: none.
    assert!(idx.snippets_many(&[1], &q, 2, 1)[0].as_ref().unwrap().0.is_empty());
    assert!(idx.snippets_many_or_lead(&[1], &q, 0, 1, 162)[0].as_ref().unwrap().0.is_empty());
}
