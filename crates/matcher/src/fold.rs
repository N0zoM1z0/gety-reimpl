//! Character folding: lowercase + strip diacritics, one char in, one char out.
//!
//! Matching compares folded query chars against folded name chars, so
//! `É`, `é` and `e` are interchangeable. A fold that would expand into
//! several chars (e.g. `ß` lowercases to itself, `İ` lowercases to two chars)
//! keeps the original char. ASCII never touches the table.

use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

static TABLE: OnceLock<Box<[u16]>> = OnceLock::new();

fn build() -> Box<[u16]> {
    let mut table = vec![0u16; 0x1_0000].into_boxed_slice();
    for (cp, slot) in table.iter_mut().enumerate() {
        *slot = cp as u16;
        let Some(c) = char::from_u32(cp as u32) else { continue }; // surrogates
        if cp < 0x80 {
            *slot = c.to_ascii_lowercase() as u16;
            continue;
        }
        if let Some(f) = fold_slow(c) {
            if (f as u32) <= 0xFFFF {
                *slot = f as u16;
            }
        }
    }
    table
}

fn fold_slow(c: char) -> Option<char> {
    let mut lower = c.to_lowercase();
    let l = lower.next()?;
    if lower.next().is_some() {
        return None;
    }
    let mut base = None;
    for d in std::iter::once(l).nfd() {
        if is_combining_mark(d) {
            continue;
        }
        if base.is_some() {
            return Some(l);
        }
        base = Some(d);
    }
    Some(base.unwrap_or(l))
}

/// Force the table to be built (useful before timing-sensitive work).
pub fn warm_up() {
    TABLE.get_or_init(build);
}

/// Fold one char.
#[inline]
pub fn fold(c: char) -> char {
    let cp = c as u32;
    if cp < 0x80 {
        return (c as u8).to_ascii_lowercase() as char;
    }
    if cp <= 0xFFFF {
        let t = TABLE.get_or_init(build);
        // SAFETY of unwrap: the table only stores valid BMP scalar values or
        // the identity for surrogates, which `c` can never be.
        return char::from_u32(t[cp as usize] as u32).unwrap_or(c);
    }
    fold_slow(c).unwrap_or(c)
}

/// Fold a whole string (used for queries, never on the hot scan path).
pub fn fold_str(s: &str) -> String {
    s.chars().map(fold).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_case_and_diacritics() {
        assert_eq!(fold('A'), 'a');
        assert_eq!(fold('É'), 'e');
        assert_eq!(fold('ü'), 'u');
        assert_eq!(fold('Ω'), 'ω');
        assert_eq!(fold('中'), '中');
        assert_eq!(fold_str("Crème BRÛLÉE"), "creme brulee");
    }
}
