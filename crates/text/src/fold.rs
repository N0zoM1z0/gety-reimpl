//! Character folding: lower case, diacritics removed, Hangul kept whole,
//! full-width ASCII mapped to ASCII.

use unicode_normalization::char::{canonical_combining_class, decompose_canonical};

/// Fold one character into `out`; returns how many characters were
/// written (0 when the character folds to nothing, e.g. a lone combining
/// mark). At most four characters are produced.
#[inline]
pub fn fold_char(c: char, out: &mut [char; 4]) -> usize {
    if c.is_ascii() {
        out[0] = c.to_ascii_lowercase();
        return 1;
    }
    // Full-width ASCII variants.
    if ('\u{FF01}'..='\u{FF5E}').contains(&c) {
        let a = char::from_u32(c as u32 - 0xFF01 + 0x21).unwrap_or(c);
        out[0] = a.to_ascii_lowercase();
        return 1;
    }
    // Hangul syllables and CJK never carry diacritics; skip decomposition.
    if crate::is_cjk_unit(c) {
        out[0] = c;
        return 1;
    }
    let mut n = 0;
    for l in c.to_lowercase() {
        decompose_canonical(l, |d| {
            if canonical_combining_class(d) == 0 && !is_mark(d) && n < 4 {
                out[n] = d;
                n += 1;
            }
        });
    }
    n
}

/// Combining marks with class 0 that canonical decomposition can emit.
fn is_mark(c: char) -> bool {
    matches!(c as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

/// Append the folded form of `s` to `out`.
pub fn fold_into(s: &str, out: &mut String) {
    let mut buf = ['\0'; 4];
    for c in s.chars() {
        let n = fold_char(c, &mut buf);
        out.extend(&buf[..n]);
    }
}

pub fn fold_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    fold_into(s, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds() {
        assert_eq!(fold_str("Crème Brûlée NAÏVE jalapeño façade"), "creme brulee naive jalapeno facade");
        assert_eq!(fold_str("검색 データ 預算"), "검색 データ 預算");
        assert_eq!(fold_str("ＡＢＣ"), "abc");
        assert_eq!(fold_str("ÅNGSTRÖM"), "angstrom");
        assert_eq!(fold_str("Ελληνικά"), "ελληνικα");
    }
}
