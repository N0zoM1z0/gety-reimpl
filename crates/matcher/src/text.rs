//! Character views over candidate names.
//!
//! Matchers are generic over [`Text`] so the pure-ASCII path (the vast
//! majority of file names) works straight on bytes, while other names are
//! decoded once into a stack buffer of original + folded chars.

use crate::fold::fold;

pub trait Text {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The char as stored (case preserved; needed for camelCase boundaries).
    fn orig(&self, i: usize) -> char;
    /// The folded char used for comparisons.
    fn folded(&self, i: usize) -> char;
    /// True when no char can carry a pinyin reading.
    fn plain_only(&self) -> bool;
    /// UTF-8 byte offset of char `i` (the reference engine measures match
    /// positions in bytes of the UTF-8 name).
    fn byte_pos(&self, i: usize) -> usize;
    /// The raw bytes when the text is pure ASCII (enables byte-level fast paths).
    #[inline]
    fn ascii_bytes(&self) -> Option<&[u8]> {
        None
    }
}

/// Zero-copy view over an ASCII name.
pub struct AsciiText<'a>(pub &'a [u8]);

impl Text for AsciiText<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    fn orig(&self, i: usize) -> char {
        self.0[i] as char
    }
    #[inline]
    fn folded(&self, i: usize) -> char {
        self.0[i].to_ascii_lowercase() as char
    }
    #[inline]
    fn plain_only(&self) -> bool {
        true
    }
    #[inline]
    fn byte_pos(&self, i: usize) -> usize {
        i
    }
    #[inline]
    fn ascii_bytes(&self) -> Option<&[u8]> {
        Some(self.0)
    }
}

/// Longest name decoded on the stack; NTFS caps names at 255 UTF-16 units.
pub const INLINE_CHARS: usize = 256;

/// Decoded non-ASCII name. `orig`/`folded` hold `len` chars each.
pub struct WideText<'a> {
    orig: &'a [char],
    folded: &'a [char],
    bytes: &'a [u32],
    has_han: bool,
}

impl Text for WideText<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.orig.len()
    }
    #[inline]
    fn orig(&self, i: usize) -> char {
        self.orig[i]
    }
    #[inline]
    fn folded(&self, i: usize) -> char {
        self.folded[i]
    }
    #[inline]
    fn plain_only(&self) -> bool {
        !self.has_han
    }
    #[inline]
    fn byte_pos(&self, i: usize) -> usize {
        self.bytes[i] as usize
    }
}

/// Run `f` over the best [`Text`] view of `name`.
#[inline]
pub fn with_text<R>(
    name: &str,
    ascii: impl FnOnce(&AsciiText<'_>) -> R,
    wide: impl FnOnce(&WideText<'_>) -> R,
) -> R {
    if name.is_ascii() {
        return ascii(&AsciiText(name.as_bytes()));
    }
    let count = name.chars().count();
    if count <= INLINE_CHARS {
        let mut o = ['\0'; INLINE_CHARS];
        let mut f = ['\0'; INLINE_CHARS];
        let mut b = [0u32; INLINE_CHARS];
        let has_han = decode(name, &mut o, &mut f, &mut b);
        wide(&WideText { orig: &o[..count], folded: &f[..count], bytes: &b[..count], has_han })
    } else {
        let mut o = vec!['\0'; count];
        let mut f = vec!['\0'; count];
        let mut b = vec![0u32; count];
        let has_han = decode(name, &mut o, &mut f, &mut b);
        wide(&WideText { orig: &o, folded: &f, bytes: &b, has_han })
    }
}

fn decode(name: &str, o: &mut [char], f: &mut [char], b: &mut [u32]) -> bool {
    let mut has_han = false;
    for (i, (bi, c)) in name.char_indices().enumerate() {
        o[i] = c;
        f[i] = fold(c);
        b[i] = bi as u32;
        has_han |= crate::pinyin::PinyinTable::is_candidate(c);
    }
    has_han
}

/// Word separators: a char after one of these starts a new word.
#[inline]
pub fn is_separator(c: char) -> bool {
    matches!(c, ' ' | '-' | '_' | '.' | '\\' | '/')
}

/// Whether position `i` starts a word: the first char, the char after a
/// separator, or a camelCase hump (`fooBar`, the `B` of `HTMLBar`'s `Bar`).
#[inline]
pub fn is_word_start<T: Text + ?Sized>(t: &T, i: usize) -> bool {
    if i == 0 {
        return true;
    }
    let prev = t.orig(i - 1);
    if is_separator(prev) {
        return true;
    }
    let c = t.orig(i);
    if !c.is_uppercase() {
        return false;
    }
    let next_lower = i + 1 < t.len() && t.orig(i + 1).is_lowercase();
    next_lower || !prev.is_uppercase()
}

/// Convert sorted char positions into byte ranges of `name` (for highlighting).
pub fn char_positions_to_byte_ranges(name: &str, positions: &[usize]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let mut want = positions.iter().copied().peekable();
    for (ci, (bi, c)) in name.char_indices().enumerate() {
        match want.peek() {
            Some(&p) if p == ci => {
                want.next();
                let end = bi + c.len_utf8();
                match out.last_mut() {
                    Some(r) if r.end == bi => r.end = end,
                    _ => out.push(bi..end),
                }
            }
            Some(_) => {}
            None => break,
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_starts() {
        let t = AsciiText(b"myHTMLParser_v2.txt");
        let starts: Vec<usize> = (0..t.len()).filter(|&i| is_word_start(&t, i)).collect();
        // m, H(after lower y), P(HTML|Parser hump), v, t
        assert_eq!(starts, vec![0, 2, 6, 13, 16]);
    }

    #[test]
    fn byte_ranges() {
        assert_eq!(char_positions_to_byte_ranges("a中b", &[1, 2]), vec![1..5]);
        assert_eq!(char_positions_to_byte_ranges("abc", &[0, 2]), vec![0..1, 2..3]);
    }
}
