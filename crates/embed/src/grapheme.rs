//! Extended grapheme cluster boundaries (Unicode Standard Annex #29).
//!
//! The SentencePiece normalizer looks a whole cluster up before falling
//! back to single characters, so the clusters must match the segmenter the
//! reference uses (Unicode 17.0.0 rules, including GB9c for Indic conjuncts
//! and GB11 for emoji ZWJ sequences). Properties come from the generated
//! two-level table in `grapheme_tables.rs`.

use crate::grapheme_tables::{BLOCK_INDEX, BLOCK_SHIFT, BLOCKS};

pub(crate) use crate::grapheme_tables::UNICODE_VERSION;

// Grapheme_Cluster_Break values (low four bits of a table entry).
const OTHER: u8 = 0;
const CR: u8 = 1;
const LF: u8 = 2;
const CONTROL: u8 = 3;
const EXTEND: u8 = 4;
const ZWJ: u8 = 5;
const REGIONAL_INDICATOR: u8 = 6;
const PREPEND: u8 = 7;
const SPACING_MARK: u8 = 8;
const L: u8 = 9;
const V: u8 = 10;
const T: u8 = 11;
const LV: u8 = 12;
const LVT: u8 = 13;

const EXT_PICT: u8 = 0x10;
const INCB_MASK: u8 = 0x60;
const INCB_LINKER: u8 = 0x20;
const INCB_CONSONANT: u8 = 0x40;
const INCB_EXTEND: u8 = 0x60;

#[inline]
fn props(c: char) -> u8 {
    let cp = c as u32;
    let block = BLOCK_INDEX[(cp >> BLOCK_SHIFT) as usize] as usize;
    BLOCKS[(block << BLOCK_SHIFT) | (cp & ((1 << BLOCK_SHIFT) - 1)) as usize]
}

/// State carried from the start of the current cluster to its last char.
#[derive(Clone, Copy)]
struct State {
    prev: u8,
    /// GB11: 1 after `ExtPict Extend*`, 2 after `ExtPict Extend* ZWJ`.
    pict: u8,
    /// GB9c: 1 after `Consonant [Extend Linker]*` without a linker yet, 2 once a linker was seen.
    incb: u8,
    /// GB12/13: the run of regional indicators ending at `prev` has odd length.
    ri_odd: bool,
}

impl State {
    fn start(p: u8) -> State {
        State {
            prev: p,
            pict: u8::from(p & EXT_PICT != 0),
            incb: u8::from(p & INCB_MASK == INCB_CONSONANT),
            ri_odd: p & 0x0F == REGIONAL_INDICATOR,
        }
    }

    fn push(&mut self, p: u8) {
        let gcb = p & 0x0F;
        self.pict = if p & EXT_PICT != 0 || (self.pict == 1 && gcb == EXTEND) {
            1
        } else if self.pict == 1 && gcb == ZWJ {
            2
        } else {
            0
        };
        self.incb = match p & INCB_MASK {
            INCB_CONSONANT => 1,
            INCB_LINKER if self.incb >= 1 => 2,
            INCB_EXTEND if self.incb >= 1 => self.incb,
            _ => 0,
        };
        self.ri_odd = gcb == REGIONAL_INDICATOR && !self.ri_odd;
        self.prev = p;
    }

    /// Whether there is a boundary between the cluster so far and `next`.
    fn breaks_before(&self, next: u8) -> bool {
        let a = self.prev & 0x0F;
        let b = next & 0x0F;
        if a == CR && b == LF {
            return false; // GB3
        }
        if matches!(a, CR | LF | CONTROL) || matches!(b, CR | LF | CONTROL) {
            return true; // GB4, GB5
        }
        if a == L && matches!(b, L | V | LV | LVT) {
            return false; // GB6
        }
        if matches!(a, LV | V) && matches!(b, V | T) {
            return false; // GB7
        }
        if matches!(a, LVT | T) && b == T {
            return false; // GB8
        }
        if matches!(b, EXTEND | ZWJ | SPACING_MARK) || a == PREPEND {
            return false; // GB9, GB9a, GB9b
        }
        if self.incb == 2 && next & INCB_MASK == INCB_CONSONANT {
            return false; // GB9c
        }
        if self.pict == 2 && next & EXT_PICT != 0 {
            return false; // GB11
        }
        if a == REGIONAL_INDICATOR && b == REGIONAL_INDICATOR && self.ri_odd {
            return false; // GB12, GB13
        }
        true // GB999
    }
}

/// Returns the byte index where the grapheme cluster starting at `start`
/// ends. `start` must be a char boundary below `s.len()`.
pub(crate) fn cluster_end(s: &str, start: usize) -> usize {
    let bytes = s.as_bytes();
    let b0 = bytes[start];
    // Fast path: an ASCII char other than CR followed by an ASCII char (or
    // the end) always forms a cluster of its own.
    if b0 < 0x80 && b0 != b'\r' {
        match bytes.get(start + 1) {
            None => return start + 1,
            Some(&b1) if b1 < 0x80 => return start + 1,
            _ => {}
        }
    }
    let mut chars = s[start..].char_indices();
    let (_, c0) = chars.next().expect("cluster_end at the end of the string");
    let mut state = State::start(props(c0));
    for (i, c) in chars {
        let p = if (c as u32) < 0x80 {
            ascii_props(c as u8)
        } else {
            props(c)
        };
        if state.breaks_before(p) {
            return start + i;
        }
        state.push(p);
    }
    s.len()
}

#[inline]
fn ascii_props(b: u8) -> u8 {
    match b {
        b'\r' => CR,
        b'\n' => LF,
        0..=0x1F | 0x7F => CONTROL,
        // No printable ASCII char is Extend, Prepend or Extended_Pictographic.
        _ => OTHER,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clusters(s: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < s.len() {
            let e = cluster_end(s, i);
            out.push(&s[i..e]);
            i = e;
        }
        out
    }

    #[test]
    fn ascii_props_match_table() {
        for b in 0u8..0x80 {
            assert_eq!(ascii_props(b), props(b as char), "byte {b:#x}");
        }
    }

    #[test]
    fn basic_clusters() {
        assert_eq!(clusters("ab"), ["a", "b"]);
        assert_eq!(clusters("a\r\nb"), ["a", "\r\n", "b"]);
        assert_eq!(clusters("e\u{301}x"), ["e\u{301}", "x"]);
        assert_eq!(
            clusters("\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}!"),
            ["\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}", "!"]
        );
        assert_eq!(
            clusters("\u{1F1E9}\u{1F1EA}\u{1F1EB}"),
            ["\u{1F1E9}\u{1F1EA}", "\u{1F1EB}"]
        );
        assert_eq!(clusters("\u{1100}\u{1161}\u{11A8}a"), ["\u{1100}\u{1161}\u{11A8}", "a"]);
        assert_eq!(clusters("\u{915}\u{94D}\u{937}"), ["\u{915}\u{94D}\u{937}"]);
    }

    /// Runs the official GraphemeBreakTest.txt when it is available
    /// (`GY_UCD_DIR`, default `re-cache/unicode/17.0.0` at the workspace root).
    #[test]
    fn unicode_break_test() {
        let dir = std::env::var("GY_UCD_DIR")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../re-cache/unicode/17.0.0").to_string());
        let Ok(text) = std::fs::read_to_string(format!("{dir}/GraphemeBreakTest.txt")) else {
            eprintln!("skipping: GraphemeBreakTest.txt not found in {dir}");
            return;
        };
        let mut n = 0;
        for line in text.lines() {
            let line = line.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let mut s = String::new();
            let mut expected = Vec::new();
            for tok in line.split_whitespace() {
                match tok {
                    "÷" => expected.push(s.len()),
                    "×" => {}
                    hex => s.push(char::from_u32(u32::from_str_radix(hex, 16).unwrap()).unwrap()),
                }
            }
            let mut got = vec![0];
            let mut i = 0;
            while i < s.len() {
                i = cluster_end(&s, i);
                got.push(i);
            }
            assert_eq!(got, expected, "line: {line}");
            n += 1;
        }
        assert!(n > 500);
    }
}
