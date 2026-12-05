//! The reference's "token text splitter" (rules measured in
//! `docs/reverse-engineering/06-chunking.md`).
//!
//! A field is tokenized once (no special tokens) and cut into windows of at
//! most 250 tokens. A window that does not reach the end of the field ends
//! at the best break inside its second half, by priority:
//!
//! 1. after a blank line: each non-overlapping `"\n\n"` in the window text
//!    (up to the start of the first token after the window) marks the
//!    position just after it; the chunk ends with the last token ending at
//!    or before that position, unless the position falls strictly inside a
//!    token;
//! 2. after a sentence end: a token ending in `.`, `!` or `?` followed by
//!    ASCII whitespace, or ending in `。`, `！` or `？`;
//! 3. after a line break token: a whitespace-only token with a `\n` in it or
//!    in the gap up to the next token;
//! 4. otherwise after the window's last token.
//!
//! The latest candidate of the highest level wins; a candidate counts only
//! if the chunk keeps more than half the window (126 of 250 tokens). The
//! next window starts 50 tokens before the end of the previous chunk. The
//! first chunk starts at byte 0 and the last one ends at the end of the
//! field, so leading and trailing text without tokens stays covered.

use crate::tokenizer::Tokenizer;

/// One chunk of a field: a byte range of the field's UTF-8 text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub end: usize,
    /// Number of chars in `start..end` (`chunks.chunk_char_len`).
    pub char_len: usize,
    /// Position of the chunk within its field (`chunks.chunk_idx`).
    pub index: usize,
}

/// The document field a chunk belongs to (`chunks.field_iid`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Field {
    Title = 0,
    Content = 1,
}

/// A chunk with the field it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldChunk {
    pub field: Field,
    pub chunk: Chunk,
}

/// Window size of the reference, in tokens.
pub const MAX_TOKENS: usize = 250;
/// Tokens a chunk shares with the end of the previous one.
pub const OVERLAP_TOKENS: usize = 50;

/// Cuts a field's text into the token windows the reference embeds.
#[derive(Clone, Copy, Debug)]
pub struct TextSplitter {
    max_tokens: usize,
    overlap: usize,
}

impl Default for TextSplitter {
    fn default() -> Self {
        TextSplitter {
            max_tokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
        }
    }
}

impl TextSplitter {
    /// The reference's splitter (250 tokens, 50 overlap).
    pub fn new() -> TextSplitter {
        TextSplitter::default()
    }

    /// A splitter with other sizes; `overlap` must be below half of
    /// `max_tokens` so that every window advances.
    pub fn with_sizes(max_tokens: usize, overlap: usize) -> TextSplitter {
        assert!(
            max_tokens >= 2 && overlap < max_tokens / 2,
            "overlap must be below half the window"
        );
        TextSplitter { max_tokens, overlap }
    }

    /// Chunks of one field's text.
    pub fn split(&self, tokenizer: &Tokenizer, text: &str) -> Vec<Chunk> {
        let enc = tokenizer.tokenize(text);
        self.split_tokens(text, &enc.offsets)
    }

    /// The chunks the reference stores for a document: one or more title
    /// chunks, then content chunks when the document type has semantic
    /// content indexing on (Markdown, PDF, Office, … by default; plain text
    /// and HTML are embedded by title only).
    pub fn document_chunks(
        &self,
        tokenizer: &Tokenizer,
        title: &str,
        content: &str,
        semantic_content: bool,
    ) -> Vec<FieldChunk> {
        let mut out: Vec<FieldChunk> = self
            .split(tokenizer, title)
            .into_iter()
            .map(|chunk| FieldChunk {
                field: Field::Title,
                chunk,
            })
            .collect();
        if semantic_content {
            out.extend(self.split(tokenizer, content).into_iter().map(|chunk| FieldChunk {
                field: Field::Content,
                chunk,
            }));
        }
        out
    }

    /// Chunks of `text` given its token offsets (byte ranges, in order, as
    /// produced by [`Tokenizer::tokenize`]).
    pub fn split_tokens(&self, text: &str, offsets: &[(usize, usize)]) -> Vec<Chunk> {
        let n = offsets.len();
        let mut out = Vec::new();
        if n == 0 {
            return out;
        }
        let w = self.max_tokens;
        let half = w / 2;
        let mut s = 0;
        loop {
            let start = if s == 0 { 0 } else { offsets[s].0 };
            if n - s <= w {
                out.push(make_chunk(text, start, text.len(), out.len()));
                return out;
            }
            let last = s + w - 1;
            let min_cut = s + half + 1;
            let cut = paragraph_cut(text, offsets, s, last, min_cut)
                .or_else(|| sentence_cut(text, offsets, last, min_cut))
                .or_else(|| line_cut(text, offsets, last, min_cut))
                .unwrap_or(last + 1);
            out.push(make_chunk(text, start, offsets[cut - 1].1, out.len()));
            s = cut - self.overlap;
        }
    }
}

fn make_chunk(text: &str, start: usize, end: usize, index: usize) -> Chunk {
    let end = end.max(start);
    let char_len = text.get(start..end).map_or(0, |s| s.chars().count());
    Chunk {
        start,
        end,
        char_len,
        index,
    }
}

/// Exclusive token index after the last acceptable blank-line break.
fn paragraph_cut(text: &str, offsets: &[(usize, usize)], s: usize, last: usize, min_cut: usize) -> Option<usize> {
    // The window text runs up to the next token, so a blank line right
    // after the window's last token counts (it ends the chunk there).
    let lo = offsets[s].0;
    let hi = offsets.get(last + 1).map_or(text.len(), |o| o.0).max(offsets[last].1);
    let window = text.as_bytes().get(lo..hi)?;
    let mut positions = Vec::new();
    let mut i = 0;
    while i + 1 < window.len() {
        if window[i] == b'\n' && window[i + 1] == b'\n' {
            positions.push(lo + i + 2);
            i += 2;
        } else {
            i += 1;
        }
    }
    let tokens = &offsets[s..=last];
    for &p in positions.iter().rev() {
        // Tokens of the window ending at or before p.
        let c = s + tokens.partition_point(|o| o.1 <= p);
        if c < offsets.len() && offsets[c].0 < p {
            continue; // p falls inside token c
        }
        if c >= min_cut {
            return Some(c);
        }
        // Earlier positions only give shorter chunks.
        return None;
    }
    None
}

fn sentence_cut(text: &str, offsets: &[(usize, usize)], last: usize, min_cut: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    (min_cut - 1..=last)
        .rev()
        .find(|&e| {
            let (a, b) = offsets[e];
            let Some(span) = text.get(a..b) else { return false };
            match span.chars().next_back() {
                Some('.' | '!' | '?') => bytes.get(b).is_some_and(|c| c.is_ascii_whitespace()),
                Some('。' | '！' | '？') => true,
                _ => false,
            }
        })
        .map(|e| e + 1)
}

fn line_cut(text: &str, offsets: &[(usize, usize)], last: usize, min_cut: usize) -> Option<usize> {
    (min_cut - 1..=last)
        .rev()
        .find(|&e| {
            let (a, b) = offsets[e];
            let next = offsets.get(e + 1).map_or(text.len(), |o| o.0);
            let Some(span) = text.get(a..b) else { return false };
            !span.is_empty()
                && span.chars().all(char::is_whitespace)
                && text.get(a..next.max(b)).is_some_and(|t| t.contains('\n'))
        })
        .map(|e| e + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One token per byte of `text` (enough to exercise the rules).
    fn byte_tokens(text: &str) -> Vec<(usize, usize)> {
        (0..text.len()).map(|i| (i, i + 1)).collect()
    }

    #[test]
    fn short_text_is_one_chunk() {
        let sp = TextSplitter::with_sizes(10, 2);
        let t = "abcdefghij";
        assert_eq!(
            sp.split_tokens(t, &byte_tokens(t)),
            [Chunk {
                start: 0,
                end: 10,
                char_len: 10,
                index: 0
            }]
        );
        assert!(sp.split_tokens("", &[]).is_empty());
    }

    #[test]
    fn hard_cut_and_overlap() {
        let sp = TextSplitter::with_sizes(10, 2);
        let t = "abcdefghijklmnopqrst";
        let c = sp.split_tokens(t, &byte_tokens(t));
        let ranges: Vec<_> = c.iter().map(|c| (c.start, c.end)).collect();
        assert_eq!(ranges, [(0, 10), (8, 18), (16, 20)]);
    }

    #[test]
    fn sentence_break_in_second_half() {
        let sp = TextSplitter::with_sizes(10, 2);
        // '.' at index 6 followed by a space: chunk of 7 tokens > half.
        let t = "abcdef. hijklmnopq";
        let c = sp.split_tokens(t, &byte_tokens(t));
        assert_eq!((c[0].start, c[0].end), (0, 7));
        assert_eq!(c[1].start, 5);
        // '.' at index 3 is in the first half: hard cut instead.
        let t = "abc. efghijklmnopq";
        let c = sp.split_tokens(t, &byte_tokens(t));
        assert_eq!((c[0].start, c[0].end), (0, 10));
    }

    #[test]
    fn multibyte_char_len() {
        let sp = TextSplitter::new();
        let t = "日本語";
        let c = sp.split_tokens(t, &[(0, 9)]);
        assert_eq!(c[0].char_len, 3);
    }
}
