//! Load time and single-thread throughput of the tokenizer and splitter.
//!
//! ```text
//! cargo run --release -p gy-embed --example bench -- <tokenizer.json> <file-or-dir>...
//! ```
//!
//! Every file given (directories recursively) is read as UTF-8 text and
//! tokenized whole; throughput is MB of input text per second.

use std::path::Path;
use std::time::Instant;

use gy_embed::{TextSplitter, Tokenizer};

fn collect(path: &Path, out: &mut Vec<String>) {
    if path.is_dir() {
        let mut entries: Vec<_> = std::fs::read_dir(path).unwrap().flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            collect(&p, out);
        }
    } else if let Ok(text) = std::fs::read_to_string(path) {
        out.push(text);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: bench <tokenizer.json> <file-or-dir>...");
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let tok = Tokenizer::from_file(&args[0]).expect("load tokenizer");
    println!(
        "load: {:.0} ms, model heap ~{:.1} MB",
        t0.elapsed().as_secs_f64() * 1e3,
        tok.heap_bytes() as f64 / 1e6
    );
    let mut texts = Vec::new();
    for a in &args[1..] {
        collect(Path::new(a), &mut texts);
    }
    let bytes: usize = texts.iter().map(String::len).sum();
    let mut best = f64::MAX;
    let mut tokens = 0;
    for _ in 0..3 {
        let t = Instant::now();
        tokens = texts.iter().map(|s| tok.tokenize(s).len()).sum::<usize>();
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!(
        "tokenize: {} texts, {:.2} MB, {} tokens, {:.3} s = {:.1} MB/s",
        texts.len(),
        bytes as f64 / 1e6,
        tokens,
        best,
        bytes as f64 / 1e6 / best
    );
    let sp = TextSplitter::new();
    let t = Instant::now();
    let chunks: usize = texts.iter().map(|s| sp.split(&tok, s).len()).sum();
    let dt = t.elapsed().as_secs_f64();
    println!(
        "split: {chunks} chunks, {dt:.3} s = {:.1} MB/s",
        bytes as f64 / 1e6 / dt
    );
}
