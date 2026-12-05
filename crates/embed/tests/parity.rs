//! Tokenizer parity with Hugging Face `tokenizers` (the reference's
//! implementation): identical ids and identical byte offsets on every
//! string of the parity corpus, for both tokenizer files.
//!
//! Inputs (all outside the repository; the test skips when one is missing):
//!
//! - `GY_EMBED_TOKENIZER` — the reference's tokenizer.json, read in place
//!   (default `/mnt/d/Installed Software/Gety/lib/models/gety-embed-v0/tokenizer.json`);
//! - `GY_E5_TOKENIZER` — `intfloat/multilingual-e5-small`'s tokenizer.json
//!   (default `re-cache/models/intfloat/multilingual-e5-small/tokenizer.json`);
//! - `GY_EMBED_PARITY_DIR` — corpus and expected outputs written by
//!   `tools/embed/gen_tok_corpus.py` and `tools/embed/hf_dump.py`
//!   (default `re-cache/embed`).

use std::path::PathBuf;

use gy_embed::Tokenizer;
use serde_json::Value;

fn workspace() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn env_path(var: &str, default: PathBuf) -> PathBuf {
    std::env::var_os(var).map(PathBuf::from).unwrap_or(default)
}

pub fn reference_tokenizer() -> PathBuf {
    env_path(
        "GY_EMBED_TOKENIZER",
        PathBuf::from("/mnt/d/Installed Software/Gety/lib/models/gety-embed-v0/tokenizer.json"),
    )
}

pub fn e5_tokenizer() -> PathBuf {
    env_path(
        "GY_E5_TOKENIZER",
        workspace().join("re-cache/models/intfloat/multilingual-e5-small/tokenizer.json"),
    )
}

fn parity_dir() -> PathBuf {
    env_path("GY_EMBED_PARITY_DIR", workspace().join("re-cache/embed"))
}

fn offsets(v: &Value) -> Vec<(usize, usize)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize))
        .collect()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn check(tokenizer_path: PathBuf, expected_name: &str) {
    let dir = parity_dir();
    let (corpus, expected) = (dir.join("tok_corpus.jsonl"), dir.join(expected_name));
    if !tokenizer_path.exists() || !corpus.exists() || !expected.exists() {
        eprintln!(
            "skipping: need {}, {} and {}",
            tokenizer_path.display(),
            corpus.display(),
            expected.display()
        );
        return;
    }
    let tok = Tokenizer::from_file(&tokenizer_path).unwrap();
    assert_eq!(tok.vocab_size(), 250_002);
    let corpus = std::fs::read_to_string(corpus).unwrap();
    let expected = std::fs::read_to_string(expected).unwrap();
    let (mut n, mut ok_plain, mut ok_special) = (0, 0, 0);
    let mut failures = Vec::new();
    for (line, exp) in corpus.lines().zip(expected.lines()) {
        let text: String = serde_json::from_str(line).unwrap();
        let exp: Value = serde_json::from_str(exp).unwrap();
        n += 1;
        let got = tok.tokenize(&text);
        if got.ids == ids(&exp["ids"]) && got.offsets == offsets(&exp["offsets"]) {
            ok_plain += 1;
        } else if failures.len() < 10 {
            failures.push(format!(
                "plain {text:?}\n  got ids {:?}\n  exp ids {:?}\n  got off {:?}\n  exp off {:?}",
                got.ids,
                ids(&exp["ids"]),
                got.offsets,
                offsets(&exp["offsets"])
            ));
        }
        let got = tok.encode(&text, true);
        if got.ids == ids(&exp["ids_special"]) && got.offsets == offsets(&exp["offsets_special"]) {
            ok_special += 1;
        } else if failures.len() < 10 {
            failures.push(format!(
                "special {text:?}\n  got {:?}\n  exp {:?}",
                got.ids,
                ids(&exp["ids_special"])
            ));
        }
    }
    eprintln!(
        "{}: {ok_plain}/{n} identical (tokens + offsets), {ok_special}/{n} identical with special tokens and truncation",
        tokenizer_path.display()
    );
    assert!(
        failures.is_empty(),
        "{} mismatches, first ones:\n{}",
        n - ok_plain + n - ok_special,
        failures.join("\n")
    );
    assert!(n > 1000);
}

#[test]
fn reference_tokenizer_matches_hf() {
    check(reference_tokenizer(), "hf_gety-embed-v0.jsonl");
}

#[test]
fn e5_tokenizer_matches_hf() {
    check(e5_tokenizer(), "hf_multilingual-e5-small.jsonl");
}
