//! Text side of semantic search: the multilingual tokenizer, the chunker
//! that decides which byte ranges of a document get embedded, and the small
//! numeric helpers around the encoder (pooling and the stored int8 code).
//! Running the encoder itself is `gy-infer`'s job.
//!
//! # Tokenizer
//!
//! [`Tokenizer`] reads a Hugging Face `tokenizer.json` of the XLM-RoBERTa
//! family (the reference's `gety-embed-v0` and `intfloat/multilingual-e5-*`)
//! and reproduces its output exactly — ids *and* byte offsets into the
//! original text — so chunk ranges and model inputs match the reference
//! bit for bit. The pipeline is:
//!
//! 1. split out added tokens (`<s>`, `</s>`, `<pad>`, `<unk>`, `<mask>`),
//!    leftmost-longest, on the raw text;
//! 2. normalize each remaining segment with the SentencePiece precompiled
//!    charsmap (`nmt_nfkc`: NFKC-like folding, control-char removal,
//!    whitespace mapping), looked up per extended grapheme cluster
//!    (UAX #29, implemented on tables generated from Unicode 17), then
//!    collapse runs of spaces;
//! 3. Metaspace pre-tokenization (`" "` → `"▁"`, a `"▁"` prepended, a new
//!    pre-token before every `"▁"`);
//! 4. unigram Viterbi segmentation over a byte-wise double-array trie of the
//!    250 002 pieces, with the reference's tie-breaking and unknown fusion;
//! 5. truncation and the `<s> … </s>` template for model input.
//!
//! The whole pipeline is a single streaming pass per segment; no per-char
//! allocation happens and memory is bounded by the longest pre-token. A
//! per-thread memo of short pre-tokens skips the lattice for repeated words.
//! Single-threaded it runs at 15–23 MB/s on the synthetic corpus, 12–18×
//! the reference implementation driven from Python (~1.3 MB/s); loading the
//! 17 MB `tokenizer.json` takes about 0.6 s.
//!
//! # Chunking
//!
//! [`TextSplitter`] reproduces the reference's token text splitter: windows
//! of 250 tokens with 50 tokens of overlap, ended at a blank line, sentence
//! end or line break in the window's second half (see [`splitter`] and
//! `docs/reverse-engineering/06-chunking.md`). The title is chunked the same
//! way; the content only for document types whose policy enables semantic
//! content indexing.
//!
//! # Pooling and storage
//!
//! [`pooling`] holds mean pooling over the attention mask, L2
//! normalization and the reference's int8 code (`round(127 · x / max|x|)`).

mod charsmap;
mod grapheme;
#[rustfmt::skip]
mod grapheme_tables;
pub mod pooling;
pub mod splitter;
mod tokenizer;
mod trie;
mod unigram;

pub use pooling::{
    PASSAGE_PREFIX, QUERY_PREFIX, bytes_to_i8, cosine_i8, dequantize_i8, i8_to_bytes, l2_normalize, mean_pool,
    mean_pool_batch, quantize_i8,
};
pub use splitter::{Chunk, Field, FieldChunk, MAX_TOKENS, OVERLAP_TOKENS, TextSplitter};
pub use tokenizer::{Batch, Encoding, Tokenizer, pad_batch};

/// Errors of this crate.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// The file is not a valid `tokenizer.json`.
    Format(String),
    /// The file uses a component this implementation does not reproduce.
    Unsupported(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Format(m) => write!(f, "format error: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported tokenizer component: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// Unicode version of the grapheme tables (the reference's segmenter uses
/// the same).
pub const UNICODE_VERSION: &str = grapheme::UNICODE_VERSION;
