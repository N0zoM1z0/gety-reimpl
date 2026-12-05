//! Synthetic benchmark of the full-text index (single thread).
//!
//! ```text
//! cargo run --release -p gy-fts --example bench -- build <dir> [docs]   # index a generated corpus, merge
//! cargo run --release -p gy-fts --example bench -- query <dir>          # fresh process: open + queries
//! cargo run --release -p gy-fts --example bench -- maintain <dir>       # merge an existing index
//! cargo run --release -p gy-fts --example bench -- micro <dir> [file]   # indexing cost breakdown, zstd ratios
//! cargo run --release -p gy-fts --example bench -- search <dir> QUERY...  # the host's content stage per query
//! ```
//!
//! `search` times what the host does for a content query on an existing
//! index (e.g. `build/perf/home/data/fts` after `scripts/perf-run.sh`): the
//! best 1000 documents by BM25, then for queries of two or more terms the
//! proximity scan of the best 200 (reading their text, `min_interval`) on
//! four threads, and snippets of the best 20.
//!
//! The corpus mixes English-like text (Zipf-distributed pseudo-words from a
//! 30 k vocabulary) and Chinese (Zipf over 3 500 characters), 2–10 KB per
//! document, a quarter Chinese-dominant, a third Markdown.

use gy_fts::{Format, Index};
use gy_text::Query;
use std::path::Path;
use std::time::{Duration, Instant};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Zipf sampler over `n` ranks (exponent 1).
struct Zipf(Vec<f64>);

impl Zipf {
    fn new(n: usize) -> Zipf {
        let mut cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for r in 1..=n {
            acc += 1.0 / r as f64;
            cdf.push(acc);
        }
        for c in &mut cdf {
            *c /= acc;
        }
        Zipf(cdf)
    }
    fn sample(&self, rng: &mut Rng) -> usize {
        let u = rng.unit();
        self.0.partition_point(|&c| c < u).min(self.0.len() - 1)
    }
}

struct Corpus {
    words: Vec<String>,
    hanzi: Vec<char>,
    zw: Zipf,
    zh: Zipf,
}

impl Corpus {
    fn new() -> Corpus {
        let syl = [
            "ka", "lo", "mi", "ne", "ru", "sa", "ti", "vo", "pe", "qua", "dra", "sto", "len", "mar", "tes", "ion", "ber", "cal",
            "dis", "for", "gen", "har", "ing", "jun", "kel", "lim", "mon", "nor", "ost", "pra", "ric", "sel", "tor", "und",
            "ver", "wal",
        ];
        let mut rng = Rng(42);
        let mut words = Vec::new();
        let mut seen = std::collections::HashSet::new();
        while words.len() < 30_000 {
            let n = 1 + rng.below(4);
            let w: String = (0..n).map(|_| syl[rng.below(syl.len())]).collect();
            if seen.insert(w.clone()) {
                words.push(w);
            }
        }
        // Short words first: frequent words are short, as in English.
        let mut keyed: Vec<(usize, String)> = words.into_iter().map(|w| (w.len() * 1000 + rng.below(6000), w)).collect();
        keyed.sort();
        let words: Vec<String> = keyed.into_iter().map(|(_, w)| w).collect();
        let hanzi: Vec<char> = (0..3500u32).map(|i| char::from_u32(0x4E00 + (i * 7919) % 20000).unwrap()).collect();
        Corpus { zw: Zipf::new(words.len()), zh: Zipf::new(hanzi.len()), words, hanzi }
    }

    fn doc(&self, seed: u64) -> (String, Format) {
        let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0xABCD);
        let target = 2048 + rng.below(8192);
        let chinese = rng.below(4) == 0;
        let markdown = rng.below(3) == 0;
        let mut s = String::with_capacity(target + 256);
        if markdown {
            s.push_str("# ");
            for _ in 0..3 {
                s.push_str(&self.words[self.zw.sample(&mut rng)]);
                s.push(' ');
            }
            s.push_str("\n\n");
        }
        while s.len() < target {
            if chinese == (rng.below(10) != 0) {
                for _ in 0..8 + rng.below(30) {
                    s.push(self.hanzi[self.zh.sample(&mut rng)]);
                }
                s.push('。');
            } else {
                let n = 6 + rng.below(14);
                for i in 0..n {
                    let w = &self.words[self.zw.sample(&mut rng)];
                    if i == 0 {
                        let mut c = w.chars();
                        let f = c.next().unwrap();
                        s.extend(f.to_uppercase());
                        s.push_str(c.as_str());
                    } else {
                        s.push_str(w);
                    }
                    s.push(if i + 1 == n {
                        '.'
                    } else if rng.below(12) == 0 {
                        ','
                    } else {
                        ' '
                    });
                    if i + 1 < n && s.ends_with(',') {
                        s.push(' ');
                    }
                }
                s.push(' ');
            }
            if rng.below(6) == 0 {
                s.push_str("\n\n");
            }
        }
        (s, if markdown { Format::Markdown } else { Format::Plain })
    }
}

fn rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
        .map_or(0.0, |kb| kb / 1024.0)
}

fn pct(v: &mut [Duration], p: f64) -> f64 {
    v.sort();
    v[((v.len() as f64 * p) as usize).min(v.len() - 1)].as_secs_f64() * 1000.0
}

fn build(dir: &Path, n: usize) {
    let _ = std::fs::remove_dir_all(dir);
    let corpus = Corpus::new();
    let idx = Index::open(dir).unwrap();
    let mut bytes = 0usize;
    let mut busy = Duration::ZERO;
    let mut batch = Vec::with_capacity(1000);
    for start in (0..n).step_by(1000) {
        batch.clear();
        batch.extend((start..(start + 1000).min(n)).map(|i| corpus.doc(i as u64)));
        let t = Instant::now();
        for (i, (text, format)) in batch.iter().enumerate() {
            idx.upsert((start + i) as u64, text, *format).unwrap();
            bytes += text.len();
        }
        busy += t.elapsed();
    }
    let t = Instant::now();
    idx.commit().unwrap();
    busy += t.elapsed();
    let segs = idx.stats().segments;
    println!(
        "indexed {n} docs, {:.1} MB of text in {:.2} s: {:.1} MB/s ({segs} segments)",
        bytes as f64 / 1e6,
        busy.as_secs_f64(),
        bytes as f64 / 1e6 / busy.as_secs_f64()
    );
    let t = Instant::now();
    idx.maintain().unwrap();
    println!("maintain: {:.2} s -> {} segment(s)", t.elapsed().as_secs_f64(), idx.stats().segments);
    let (index, store) = idx.disk_breakdown();
    let s = idx.stats();
    println!(
        "postings + dictionary {:.1} MB = {:.1} % of text; document store {:.1} MB = {:.2}x compression; disk total {:.1} MB",
        index as f64 / 1e6,
        index as f64 * 100.0 / bytes as f64,
        store as f64 / 1e6,
        bytes as f64 / store as f64,
        s.disk_bytes as f64 / 1e6
    );
    println!("docs {} tokens {} heap estimate {:.1} MB, RSS {:.1} MB", s.docs, s.tokens, s.memory_bytes as f64 / 1e6, rss_mb());
}

fn query(dir: &Path) {
    let rss0 = rss_mb();
    let t = Instant::now();
    let idx = Index::open(dir).unwrap();
    println!(
        "open: {:.1} ms, RSS {:.1} MB -> {:.1} MB ({} docs)",
        t.elapsed().as_secs_f64() * 1000.0,
        rss0,
        rss_mb(),
        idx.stats().docs
    );
    let corpus = Corpus::new();
    let mut rng = Rng(9);
    let all = |_: u64| true;
    let mut run = |name: &str, n: usize, make: &mut dyn FnMut(&mut Rng) -> String, snippets: bool| {
        let mut lat = Vec::with_capacity(n);
        let mut matched = 0usize;
        for _ in 0..n {
            let q = Query::parse(&make(&mut rng));
            let t = Instant::now();
            let (hits, total) = idx.search(&q, &all, 20);
            if snippets {
                for h in hits.iter().take(10) {
                    std::hint::black_box(idx.snippets(h.key, &q, 2));
                }
            }
            lat.push(t.elapsed());
            matched += total;
        }
        println!(
            "{name:<34} p50 {:6.2} ms  p90 {:6.2} ms  p99 {:6.2} ms  max {:6.2} ms  (mean matches {})",
            pct(&mut lat, 0.5),
            pct(&mut lat, 0.9),
            pct(&mut lat, 0.99),
            pct(&mut lat, 1.0),
            matched / n
        );
    };
    let w = |c: &Corpus, r: &mut Rng| c.words[c.zw.sample(r)].clone();
    run("single term (Zipf), top 20", 1000, &mut |r| w(&corpus, r), false);
    run("single term (rank < 100), top 20", 300, &mut |r| corpus.words[r.below(100)].clone(), false);
    run("3 words (Zipf), top 20", 1000, &mut |r| format!("{} {} {}", w(&corpus, r), w(&corpus, r), w(&corpus, r)), false);
    run(
        "3 words (rank < 100), top 20",
        300,
        &mut |r| format!("{} {} {}", corpus.words[r.below(100)], corpus.words[r.below(100)], corpus.words[r.below(100)]),
        false,
    );
    run("prefix (3 letters), top 20", 300, &mut |r| w(&corpus, r).chars().take(3).collect(), false);
    run(
        "chinese 2 chars (Zipf), top 20",
        300,
        &mut |r| format!("{}{}", corpus.hanzi[corpus.zh.sample(r)], corpus.hanzi[corpus.zh.sample(r)]),
        false,
    );
    run("3 words + 10 x 2 snippets", 300, &mut |r| format!("{} {} {}", w(&corpus, r), w(&corpus, r), w(&corpus, r)), true);
    println!("RSS after queries {:.1} MB", rss_mb());
    idx.maintain().unwrap();
    println!("RSS after maintain (idle) {:.1} MB, heap estimate {:.1} MB", rss_mb(), idx.stats().memory_bytes as f64 / 1e6);
}

fn search(dir: &Path, queries: &[String]) {
    let idx = Index::open(dir).unwrap();
    let all = |_: u64| true;
    for text in queries {
        let q = Query::parse(text);
        let (mut bm, mut rr) = (Vec::new(), Vec::new());
        for _ in 0..30 {
            let t = Instant::now();
            let (hits, _) = idx.search(&q, &all, 1000);
            bm.push(t.elapsed());
            let t = Instant::now();
            if q.terms().len() >= 2 {
                let keys: Vec<u64> = hits.iter().take(200).filter(|h| h.terms >= 2).map(|h| h.key).collect();
                // As gy-runtime does: the first 32 KiB of each candidate.
                std::hint::black_box(idx.map_content_prefixes(&keys, 4, 32 * 1024, &|text, _, _| gy_text::min_interval(text, &q)));
            }
            rr.push(t.elapsed());
        }
        let (hits, _) = idx.search(&q, &all, 1000);
        let keys: Vec<u64> = hits.iter().take(200).filter(|h| h.terms >= 2).map(|h| h.key).collect();
        let mut rd = Vec::new();
        for _ in 0..30 {
            let t = Instant::now();
            std::hint::black_box(idx.map_content_prefixes(&keys, 4, 32 * 1024, &|text, _, _| text.len()));
            rd.push(t.elapsed());
        }
        let page: Vec<u64> = hits.iter().take(20).map(|h| h.key).collect();
        let mut sn = Vec::new();
        for _ in 0..10 {
            let t = Instant::now();
            std::hint::black_box(idx.snippets_many(&page, &q, 2, 4));
            sn.push(t.elapsed());
        }
        println!(
            "{text:<24} bm25 p50 {:5.2} ms min {:5.2} ms | re-rank p50 {:5.2} ms min {:5.2} ms (reading alone {:5.2} ms) | snippets of 20 p50 {:5.2} ms",
            pct(&mut bm, 0.5),
            pct(&mut bm, 0.0),
            pct(&mut rr, 0.5),
            pct(&mut rr, 0.0),
            pct(&mut rd, 0.5),
            pct(&mut sn, 0.5)
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(2).map_or("target/gy-fts-bench", String::as_str)).to_path_buf();
    match args.get(1).map(String::as_str) {
        Some("micro") => {
            // Where indexing time goes, on 4 000 documents (one buffer).
            let corpus = Corpus::new();
            let docs: Vec<(String, Format)> = (0..4000).map(|i| corpus.doc(i)).collect();
            let mb = docs.iter().map(|d| d.0.len()).sum::<usize>() as f64 / 1e6;
            let t = Instant::now();
            let mut n = 0u64;
            for (d, _) in &docs {
                n += gy_text::token_count(d) as u64;
            }
            let e = t.elapsed().as_secs_f64();
            println!("gy_text::token_count  {:6.1} MB/s ({:.0} ns/token)", mb / e, e * 1e9 / n as f64);
            let _ = std::fs::remove_dir_all(&dir);
            let idx = Index::open(&dir).unwrap();
            let t = Instant::now();
            for (i, (text, f)) in docs.iter().enumerate() {
                idx.upsert(i as u64, text, *f).unwrap();
            }
            let e1 = t.elapsed().as_secs_f64();
            let t = Instant::now();
            idx.commit().unwrap();
            let e2 = t.elapsed().as_secs_f64();
            println!("upsert (buffer)       {:6.1} MB/s", mb / e1);
            println!("commit (segment)      {:6.1} MB/s", mb / e2);
            println!("overall               {:6.1} MB/s", mb / (e1 + e2));
            for (name, chinese) in [("english-like", false), ("chinese", true)] {
                let mut raw = Vec::new();
                let mut i = 0;
                while raw.len() < 8 << 20 {
                    let (d, _) = corpus.doc(i);
                    i += 1;
                    let han = d.chars().filter(|c| *c as u32 >= 0x4E00).count() * 3 > d.len() / 2;
                    if han == chinese {
                        raw.extend_from_slice(d.as_bytes());
                    }
                }
                for level in [1, 3, 6, 9] {
                    let t = Instant::now();
                    let packed: usize = raw.chunks(64 << 10).map(|c| zstd::bulk::compress(c, level).unwrap().len()).sum();
                    let e = t.elapsed().as_secs_f64();
                    println!(
                        "zstd {level} 64 KiB blocks, {name:<12} {:.2}x at {:.0} MB/s",
                        raw.len() as f64 / packed as f64,
                        raw.len() as f64 / 1e6 / e
                    );
                }
            }
            if let Some(path) = args.get(3) {
                let raw = std::fs::read(path).unwrap();
                let packed: usize = raw.chunks(64 << 10).map(|c| zstd::bulk::compress(c, 3).unwrap().len()).sum();
                println!("zstd 3 64 KiB blocks, {path}: {:.2}x", raw.len() as f64 / packed as f64);
            }
        }
        Some("build") => build(&dir, args.get(3).and_then(|n| n.parse().ok()).unwrap_or(100_000)),
        Some("query") => query(&dir),
        Some("search") => search(&dir, &args[3..]),
        Some("maintain") => {
            let idx = Index::open(&dir).unwrap();
            let t = Instant::now();
            idx.maintain().unwrap();
            let (index, store) = idx.disk_breakdown();
            println!(
                "maintain: {:.2} s -> {} segment(s); postings + dictionary {:.1} MB, store {:.1} MB",
                t.elapsed().as_secs_f64(),
                idx.stats().segments,
                index as f64 / 1e6,
                store as f64 / 1e6
            );
        }
        _ => eprintln!("usage: bench build|query <dir> [docs]"),
    }
}
