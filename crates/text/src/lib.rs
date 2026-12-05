//! Text normalisation, the full-text tokenizer and query parsing.
//!
//! Everything here reproduces what was measured on the reference's
//! full-text index (its FTS5 tokenizer `simple`, read back through
//! `fts5vocab`, see `docs/reverse-engineering/04-search.md`):
//!
//! * **Folding**: lower case, canonical decomposition with combining marks
//!   removed (`café` → `cafe`, `Zürich` → `zurich`); Hangul syllables are
//!   kept whole. Full-width ASCII is folded to ASCII (our addition).
//! * **Tokens**: a run of letters and digits (`getusername`, `v2`, `2024`);
//!   every CJK ideograph, kana, Hangul syllable and CJK punctuation mark on
//!   its own (`预`, `算`, `デ`, `ー`, `검`, `。`); every other non-space
//!   character on its own (`#`, `_`, `.`). camelCase is not split. Token
//!   counts per document match the reference's exactly, which matters for
//!   BM25 length normalisation.
//! * **Queries** ([`Query::parse`]): whitespace-separated words; a word that
//!   is a single stop word is dropped; the letter/digit/CJK tokens of a word
//!   must all occur in a document (punctuation inside a word only splits
//!   it); words are alternatives; the very last token of the query matches
//!   as a prefix (search as you type).

mod fold;
mod query;

pub use fold::{fold_char, fold_into, fold_str};
pub use query::{Query, QueryTerm, STOP_WORDS, min_interval};

/// Character classes of the tokenizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Space,
    /// Part of a letter/digit run.
    Word,
    /// A token on its own: CJK, kana, Hangul, CJK punctuation.
    Unit,
    /// Any other visible character: a token on its own.
    Symbol,
}

/// Whether `c` (already folded) forms a token on its own as a CJK unit.
#[inline]
pub fn is_cjk_unit(c: char) -> bool {
    matches!(c as u32,
        0x2E80..=0x2FDF      // CJK radicals, Kangxi radicals
        | 0x3000..=0x303F    // CJK symbols and punctuation
        | 0x3040..=0x30FF    // Hiragana, Katakana
        | 0x3100..=0x312F    // Bopomofo
        | 0x3130..=0x318F    // Hangul compatibility jamo
        | 0x31A0..=0x31FF    // Bopomofo ext., Katakana phonetic ext.
        | 0x3200..=0x4DBF    // enclosed CJK, CJK ext. A
        | 0x4E00..=0x9FFF    // CJK unified ideographs
        | 0xA960..=0xA97F    // Hangul jamo ext. A
        | 0xAC00..=0xD7AF    // Hangul syllables
        | 0xF900..=0xFAFF    // CJK compatibility ideographs
        | 0xFE30..=0xFE4F    // CJK compatibility forms
        | 0xFF00..=0xFFEF    // half/full-width forms (not ASCII after folding)
        | 0x20000..=0x3FFFF) // CJK ext. B and beyond
}

#[inline]
pub fn class(c: char) -> Class {
    if c.is_whitespace() {
        Class::Space
    } else if is_cjk_unit(c) {
        Class::Unit
    } else if c.is_alphanumeric() {
        Class::Word
    } else {
        Class::Symbol
    }
}

/// One token: its folded text and its byte range in the original input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub text: String,
    pub start: usize,
    pub end: usize,
}

/// Call `f(folded_token, start, end)` for every token of `text`, in order
/// (positions are the call index). `buf` is scratch space reused across
/// calls.
pub fn for_each_token(text: &str, buf: &mut String, mut f: impl FnMut(&str, usize, usize)) {
    buf.clear();
    let mut run_start = usize::MAX;
    let mut run_end = 0;
    let mut folded = ['\0'; 4];
    for (i, c) in text.char_indices() {
        let n = fold_char(c, &mut folded);
        let mut cls = Class::Space;
        for &fc in &folded[..n] {
            cls = class(fc);
        }
        let end = i + c.len_utf8();
        match cls {
            Class::Word => {
                if run_start == usize::MAX {
                    run_start = i;
                }
                run_end = end;
                for &fc in &folded[..n] {
                    buf.push(fc);
                }
            }
            _ => {
                if run_start != usize::MAX {
                    f(buf, run_start, run_end);
                    buf.clear();
                    run_start = usize::MAX;
                }
                if cls != Class::Space && n > 0 {
                    for &fc in &folded[..n] {
                        buf.push(fc);
                    }
                    f(buf, i, end);
                    buf.clear();
                }
            }
        }
    }
    if run_start != usize::MAX {
        f(buf, run_start, run_end);
        buf.clear();
    }
}

/// Whitespace for the tokenizer (`char::is_whitespace` on ASCII).
#[inline]
fn is_ascii_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t'..=b'\r')
}

/// Call `f(folded_token, start, end)` for every token of `text`: exactly
/// what [`for_each_token`] produces, much faster on ASCII text. Tokens
/// never span whitespace, so the text is cut at ASCII whitespace; pure
/// ASCII pieces take a byte loop (letter/digit runs lower-cased, any other
/// byte a token of its own), everything else goes through
/// [`for_each_token`]. `buf` and `lower` are scratch space reused across
/// calls.
pub fn for_each_token_fast(text: &str, buf: &mut String, lower: &mut Vec<u8>, mut f: impl FnMut(&str, usize, usize)) {
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        while i < b.len() && is_ascii_space(b[i]) {
            i += 1;
        }
        let start = i;
        while i < b.len() && !is_ascii_space(b[i]) {
            i += 1;
        }
        // Both ends sit next to ASCII bytes (or the text ends), so they are
        // character boundaries.
        let piece = &text[start..i];
        if !piece.is_ascii() {
            for_each_token(piece, buf, |t, s, e| f(t, start + s, start + e));
            continue;
        }
        let p = piece.as_bytes();
        let mut k = 0;
        while k < p.len() {
            let s = k;
            if p[k].is_ascii_alphanumeric() {
                lower.clear();
                while k < p.len() && p[k].is_ascii_alphanumeric() {
                    lower.push(p[k].to_ascii_lowercase());
                    k += 1;
                }
            } else {
                lower.clear();
                lower.push(p[k]);
                k += 1;
            }
            // SAFETY: `lower` holds ASCII bytes only, which are valid UTF-8.
            f(unsafe { std::str::from_utf8_unchecked(lower) }, start + s, start + k);
        }
    }
}

/// Call `f(folded_token)` for every token of `text`: the same tokens in
/// the same order as [`for_each_token`], without their offsets (see
/// [`for_each_token_fast`]).
pub fn for_each_term(text: &str, buf: &mut String, lower: &mut Vec<u8>, mut f: impl FnMut(&[u8])) {
    for_each_token_fast(text, buf, lower, |t, _, _| f(t.as_bytes()));
}

/// All tokens of `text` (convenience form of [`for_each_token`]).
pub fn tokens(text: &str) -> Vec<Token> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for_each_token(text, &mut buf, |t, s, e| out.push(Token { text: t.to_string(), start: s, end: e }));
    out
}

/// Number of tokens of `text` (the document length used by BM25).
pub fn token_count(text: &str) -> u32 {
    let mut n = 0u32;
    let mut buf = String::new();
    for_each_token(text, &mut buf, |_, _, _| n += 1);
    n
}

/// Whether a token is searchable on its own (letters, digits or CJK);
/// punctuation tokens are indexed (they count for length) but never
/// queried.
pub fn is_searchable(token: &str) -> bool {
    token.chars().next().is_some_and(|c| matches!(class(c), Class::Word | Class::Unit) && !is_cjk_punct(c))
}

fn is_cjk_punct(c: char) -> bool {
    matches!(c as u32, 0x3000..=0x303F | 0xFE30..=0xFE4F) || (matches!(c as u32, 0xFF00..=0xFFEF) && !c.is_alphanumeric())
}

/// UTF-16 length of a UTF-8 string slice (the reference reports positions in
/// UTF-16 code units).
pub fn utf16_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_fast_path_matches_for_each_token() {
        let alphabet: Vec<char> =
            "aZ09_-.,#( )\t\n\r\u{b}\u{c}\u{0}\u{7f}\u{1f}é\u{301}ÅßİΣ预算。ＡＢ１\u{3000}\u{a0}😀데이ーxyzABC".chars().collect();
        let fast = |s: &str| {
            let mut v = Vec::new();
            for_each_term(s, &mut String::new(), &mut Vec::new(), |t| v.push(String::from_utf8(t.to_vec()).unwrap()));
            v
        };
        let slow = |s: &str| tokens(s).into_iter().map(|t| t.text).collect::<Vec<_>>();
        let fast_offsets = |s: &str| {
            let mut v = Vec::new();
            for_each_token_fast(s, &mut String::new(), &mut Vec::new(), |t, a, b| v.push(Token { text: t.to_string(), start: a, end: b }));
            v
        };
        let mut seed = 7u64;
        for len in 0..600 {
            let mut s = String::new();
            for _ in 0..len % 80 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s.push(alphabet[(seed >> 33) as usize % alphabet.len()]);
            }
            assert_eq!(fast(&s), slow(&s), "{s:?}");
            assert_eq!(fast_offsets(&s), tokens(&s), "{s:?}");
        }
        for s in ["", "   ", "ABC def_ghi", "Zürich, café", "parse_config_file()", "x\u{b}y\u{c}z", "budget-report 2024 预算 Report"] {
            assert_eq!(fast(s), slow(s), "{s:?}");
        }
    }

    fn texts(s: &str) -> Vec<String> {
        tokens(s).into_iter().map(|t| t.text).collect()
    }

    #[test]
    fn tokenizes_like_the_reference() {
        assert_eq!(texts("# galaxy_telescope_190"), ["#", "galaxy", "_", "telescope", "_", "190"]);
        assert_eq!(texts("getUserName index_v2"), ["getusername", "index", "_", "v2"]);
        assert_eq!(texts("Café résumé Zürich São"), ["cafe", "resume", "zurich", "sao"]);
        assert_eq!(texts("预算报表。"), ["预", "算", "报", "表", "。"]);
        assert_eq!(texts("データベース 검색"), ["デ", "ー", "タ", "ベ", "ー", "ス", "검", "색"]);
        assert_eq!(texts("(see) [x](./y.md)"), ["(", "see", ")", "[", "x", "]", "(", ".", "/", "y", ".", "md", ")"]);
        assert_eq!(texts("ＡＢＣ１２３"), ["abc123"]);
        assert!(texts("  \n\t ").is_empty());
    }

    #[test]
    fn offsets_point_into_the_original() {
        let s = "Zürich, 预算";
        let t = tokens(s);
        assert_eq!(&s[t[0].start..t[0].end], "Zürich");
        assert_eq!(&s[t[1].start..t[1].end], ",");
        assert_eq!(&s[t[2].start..t[2].end], "预");
        assert_eq!(token_count(s), 4);
        assert_eq!(utf16_len("a预😀"), 4);
    }

    #[test]
    fn searchable_tokens() {
        assert!(is_searchable("galaxy") && is_searchable("预") && is_searchable("2024"));
        assert!(!is_searchable("_") && !is_searchable("。") && !is_searchable("#"));
    }
}
