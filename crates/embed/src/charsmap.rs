//! SentencePiece "precompiled charsmap": the normalization rules of a
//! SentencePiece model (here `nmt_nfkc`) compiled into a darts-clone
//! double-array trie plus a blob of NUL-terminated replacement strings.
//!
//! Layout of the decoded bytes:
//!
//! ```text
//! u32 LE        size of the trie in bytes (a multiple of 4)
//! u32 LE × n    darts-clone units
//! bytes         replacement strings, each terminated by NUL
//! ```
//!
//! A unit packs `has_leaf` (bit 8), the label (bits 0-7 plus bit 31), the
//! offset to the children (bits 10-31, shifted left by 8 when bit 9 is set)
//! and, for leaf units, the value (bits 0-30) — here the byte offset of the
//! replacement string.
//!
//! Lookup semantics follow the Hugging Face implementation the reference
//! uses: the *shortest* key that is a prefix of the input wins (not the
//! longest, as in SentencePiece itself), and a NUL byte ends the key.

use crate::Error;

pub(crate) struct CharsMap {
    units: Vec<u32>,
    normalized: String,
    /// Replacement for each single ASCII byte, as a range in `normalized`.
    ascii: [Option<(u32, u32)>; 128],
}

impl CharsMap {
    pub(crate) fn from_bytes(data: &[u8]) -> Result<CharsMap, Error> {
        let bad = || Error::Format("precompiled_charsmap is truncated".into());
        let size = u32::from_le_bytes(data.get(..4).ok_or_else(bad)?.try_into().unwrap()) as usize;
        let trie = data.get(4..4 + size).ok_or_else(bad)?;
        if size % 4 != 0 || size == 0 {
            return Err(Error::Format(
                "precompiled_charsmap trie size is not a multiple of 4".into(),
            ));
        }
        let units = trie
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let normalized = String::from_utf8(data[4 + size..].to_vec())
            .map_err(|_| Error::Format("precompiled_charsmap replacements are not UTF-8".into()))?;
        let mut map = CharsMap {
            units,
            normalized,
            ascii: [None; 128],
        };
        for b in 0u8..0x80 {
            map.ascii[b as usize] = map.lookup_range(&[b]);
        }
        Ok(map)
    }

    /// The replacement of the shortest key that prefixes `key`, as a byte
    /// range of the replacement blob.
    fn lookup_range(&self, key: &[u8]) -> Option<(u32, u32)> {
        let units = &self.units;
        let mut pos = offset(*units.first()?) as usize;
        for &c in key {
            if c == 0 {
                break;
            }
            pos ^= c as usize;
            let unit = *units.get(pos)?;
            if label(unit) != c as u32 {
                return None;
            }
            pos ^= offset(unit) as usize;
            if has_leaf(unit) {
                let start = value(*units.get(pos)?) as usize;
                let len = self.normalized.as_bytes().get(start..)?.iter().position(|&b| b == 0)?;
                return Some((start as u32, (start + len) as u32));
            }
        }
        None
    }

    /// Replacement text for `key` (a grapheme cluster or a single char), if
    /// the shortest matching key exists. The empty string means "remove".
    #[inline]
    pub(crate) fn transform(&self, key: &str) -> Option<&str> {
        let bytes = key.as_bytes();
        let range = if bytes.len() == 1 && bytes[0] < 0x80 {
            self.ascii[bytes[0] as usize]
        } else {
            self.lookup_range(bytes)
        }?;
        self.normalized.get(range.0 as usize..range.1 as usize)
    }
}

#[inline]
fn has_leaf(unit: u32) -> bool {
    (unit >> 8) & 1 == 1
}

#[inline]
fn value(unit: u32) -> u32 {
    unit & 0x7FFF_FFFF
}

#[inline]
fn label(unit: u32) -> u32 {
    unit & 0x8000_00FF
}

#[inline]
fn offset(unit: u32) -> u32 {
    (unit >> 10) << ((unit & (1 << 9)) >> 6)
}

/// Standard base64 (with or without padding) as used in tokenizer.json.
pub(crate) fn base64_decode(s: &str) -> Result<Vec<u8>, Error> {
    fn val(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    }
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let body = match bytes.iter().position(|&b| b == b'=') {
        Some(p) => &bytes[..p],
        None => &bytes[..],
    };
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0;
    for &c in body {
        let v = val(c).ok_or_else(|| Error::Format("invalid base64 in tokenizer.json".into()))?;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_roundtrip_vectors() {
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("Zg==").unwrap(), b"f");
        assert_eq!(base64_decode("Zm8=").unwrap(), b"fo");
        assert_eq!(base64_decode("Zm9v").unwrap(), b"foo");
        assert_eq!(base64_decode("Zm9vYmFy").unwrap(), b"foobar");
        assert!(base64_decode("Zm9v!").is_err());
    }
}
