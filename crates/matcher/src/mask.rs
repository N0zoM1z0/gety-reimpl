//! 32-bit character-class masks for scan prefiltering.
//!
//! Every indexed name stores `name_mask(name)`. A query can only match a
//! name whose mask contains every bit of `query_mask`, which rejects most of
//! an index with one AND per entry before any matcher runs.
//!
//! Bits 0..=25 are the letters `a..=z`, bits 26..=30 pair up the digits
//! (`01`, `23`, ...), and bit 31 stands for any other char. A Han char
//! contributes the letters of all its readings (so `zhong` passes the
//! filter for `中`) plus bit 31 (so the char itself can be typed).

use crate::fold::fold;
use crate::pinyin::PinyinTable;

pub const OTHER: u32 = 1 << 31;

/// Mask bit of one folded char.
#[inline]
pub fn char_bit(c: char) -> u32 {
    match c {
        'a'..='z' => 1 << (c as u32 - 'a' as u32),
        '0'..='9' => 1 << (26 + (c as u32 - '0' as u32) / 2),
        _ => OTHER,
    }
}

/// Mask of an index entry name.
pub fn name_mask(name: &str) -> u32 {
    if name.is_ascii() {
        return name.bytes().fold(0, |m, b| m | char_bit(b.to_ascii_lowercase() as char));
    }
    let mut m = 0;
    for c in name.chars() {
        m |= char_bit(fold(c));
        if PinyinTable::is_candidate(c) {
            m |= PinyinTable::global().letters(c);
        }
    }
    m
}

/// Mask of the folded query chars that must each be found in a name.
pub fn query_mask(chars: impl IntoIterator<Item = char>) -> u32 {
    chars
        .into_iter()
        .filter(|c| !c.is_whitespace())
        .fold(0, |m, c| m | char_bit(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks() {
        let n = name_mask("Report_2024.DOCX");
        assert_eq!(query_mask("rep".chars()) & !n, 0);
        assert_ne!(query_mask("xyz".chars()) & !n, 0);
        let han = name_mask("中国");
        assert_eq!(query_mask("zhongguo".chars()) & !han, 0);
        assert_eq!(query_mask("中".chars()) & !han, 0);
    }
}
