//! Splitter agreement with the reference: every chunk the reference stored
//! for the synthetic corpora (exported with `tools/embed/chunk_study.py`
//! into `GY_EMBED_PARITY_DIR`, default `re-cache/embed`, as
//! `chunks_*.jsonl`) must be reproduced byte for byte, with the same
//! `chunk_char_len` and `chunk_idx`. Skips when the exports or the
//! reference tokenizer (`GY_EMBED_TOKENIZER`) are absent.

use std::path::PathBuf;

use gy_embed::{Field, TextSplitter, Tokenizer};
use serde_json::Value;

fn env_path(var: &str, default: PathBuf) -> PathBuf {
    std::env::var_os(var).map(PathBuf::from).unwrap_or(default)
}

#[test]
fn splitter_matches_reference_chunks() {
    let tok_path = env_path(
        "GY_EMBED_TOKENIZER",
        PathBuf::from("/mnt/d/Installed Software/Gety/lib/models/gety-embed-v0/tokenizer.json"),
    );
    let dir = env_path(
        "GY_EMBED_PARITY_DIR",
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../re-cache/embed"),
    );
    let mut exports: Vec<PathBuf> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("chunks_") && n.ends_with(".jsonl"))
        })
        .collect();
    exports.sort();
    if !tok_path.exists() || exports.is_empty() {
        eprintln!(
            "skipping: need {} and chunks_*.jsonl in {}",
            tok_path.display(),
            dir.display()
        );
        return;
    }
    let tok = Tokenizer::from_file(&tok_path).unwrap();
    let sp = TextSplitter::new();
    let (mut total, mut same) = (0usize, 0usize);
    let mut failures = Vec::new();
    for path in &exports {
        let (mut file_total, mut file_same) = (0, 0);
        for line in std::fs::read_to_string(path).unwrap().lines() {
            let doc: Value = serde_json::from_str(line).unwrap();
            let title = doc["title"].as_str().unwrap();
            let content = doc["content"].as_str().unwrap();
            // Default policies: Markdown has semantic content indexing, plain
            // text and HTML are embedded by title only.
            let semantic = doc["doc_type"].as_str() == Some("file:md");
            let expected: Vec<(u8, usize, usize, usize, usize)> = doc["chunks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    let n = |i: usize| c[i].as_u64().unwrap() as usize;
                    (n(0) as u8, n(1), n(2), n(3), n(4))
                })
                .collect();
            let got: Vec<(u8, usize, usize, usize, usize)> = sp
                .document_chunks(&tok, title, content, semantic)
                .into_iter()
                .map(|fc| {
                    (
                        fc.field as u8,
                        fc.chunk.start,
                        fc.chunk.end,
                        fc.chunk.char_len,
                        fc.chunk.index,
                    )
                })
                .collect();
            file_total += expected.len();
            file_same += expected.iter().filter(|c| got.contains(c)).count();
            if got != expected && failures.len() < 10 {
                failures.push(format!(
                    "{}: {title}\n  got {got:?}\n  exp {expected:?}",
                    path.display()
                ));
            }
            assert!(got.iter().all(|c| c.0 == Field::Title as u8 || semantic));
        }
        eprintln!("{}: {file_same}/{file_total} chunks identical", path.display());
        total += file_total;
        same += file_same;
    }
    eprintln!("total: {same}/{total} chunks identical");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
