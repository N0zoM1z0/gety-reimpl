//! Plain text: encoding detection, binary rejection, newline normalisation.
//!
//! Detection order: byte-order mark (UTF-8, UTF-16LE/BE), valid UTF-8
//! (an incomplete sequence cut off at the end of a truncated read is
//! tolerated), UTF-16 without BOM (zero bytes concentrated on one parity of
//! an ASCII-heavy sample), then binary rejection (NUL bytes or a high share
//! of control bytes) and finally `chardetng`, decoded with `encoding_rs`.

use std::borrow::Cow;

use chardetng::{EncodingDetector, Iso2022JpDetection, Utf8Detection};
use encoding_rs::{Encoding, UTF_8, UTF_16BE, UTF_16LE};

use crate::error::{Error, Result};

const SAMPLE: usize = 64 * 1024;

/// The detected encoding and the length of its byte-order mark.
pub(crate) fn sniff_bom(data: &[u8]) -> Option<(&'static Encoding, usize)> {
    if data.starts_with(&[0xEF, 0xBB, 0xBF]) {
        Some((UTF_8, 3))
    } else if data.starts_with(&[0xFF, 0xFE]) {
        Some((UTF_16LE, 2))
    } else if data.starts_with(&[0xFE, 0xFF]) {
        Some((UTF_16BE, 2))
    } else {
        None
    }
}

/// The input as `str` if it is UTF-8 apart from an incomplete sequence at
/// the very end (a read cut short); validated once.
fn utf8_prefix(data: &[u8]) -> Option<&str> {
    match std::str::from_utf8(data) {
        Ok(s) => Some(s),
        Err(e) if e.error_len().is_none() && data.len() - e.valid_up_to() < 4 => {
            std::str::from_utf8(&data[..e.valid_up_to()]).ok()
        }
        Err(_) => None,
    }
}

fn utf16_without_bom(sample: &[u8]) -> Option<&'static Encoding> {
    let pairs = sample.len() / 2;
    if pairs < 2 {
        return None;
    }
    let (mut even, mut odd) = (0usize, 0usize);
    for p in sample.chunks_exact(2) {
        if p[0] == 0 {
            even += 1;
        }
        if p[1] == 0 {
            odd += 1;
        }
    }
    if odd * 10 >= pairs * 3 && even * 20 < pairs {
        Some(UTF_16LE)
    } else if even * 10 >= pairs * 3 && odd * 20 < pairs {
        Some(UTF_16BE)
    } else {
        None
    }
}

fn looks_binary(sample: &[u8]) -> bool {
    if sample.contains(&0) {
        return true;
    }
    let controls = sample
        .iter()
        .filter(|&&b| b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r' | 0x0c | 0x1b))
        .count();
    controls * 10 > sample.len()
}

/// Guesses a legacy encoding with `chardetng`.
pub(crate) fn guess_legacy(data: &[u8]) -> &'static Encoding {
    let mut det = EncodingDetector::new(Iso2022JpDetection::Deny);
    let sample = &data[..data.len().min(4 * SAMPLE)];
    det.feed(sample, true);
    det.guess(None, Utf8Detection::Deny)
}

/// Decodes bytes of unknown encoding, rejecting binary data.
pub(crate) fn decode(data: &[u8]) -> Result<Cow<'_, str>> {
    if let Some((enc, bom)) = sniff_bom(data) {
        let body = &data[bom..];
        if enc == UTF_8 {
            return Ok(String::from_utf8_lossy(body));
        }
        return Ok(enc.decode_without_bom_handling(body).0);
    }
    // NUL bytes are valid UTF-8, so BOM-less UTF-16 must be ruled in first.
    let sample = &data[..data.len().min(SAMPLE) & !1];
    if sample.contains(&0) {
        if let Some(enc) = utf16_without_bom(sample) {
            let text = enc.decode_without_bom_handling(data).0;
            let head = &text[..crate::output::floor_char_boundary(&text, SAMPLE)];
            if looks_binary(head.as_bytes())
                || head.chars().filter(|&c| c == '\u{fffd}').count() * 20 > head.len()
            {
                return Err(Error::Binary);
            }
            return Ok(text);
        }
        return Err(Error::Binary);
    }
    if let Some(s) = utf8_prefix(data) {
        if looks_binary(&s.as_bytes()[..s.len().min(SAMPLE)]) {
            return Err(Error::Binary);
        }
        return Ok(Cow::Borrowed(s));
    }
    if looks_binary(&data[..data.len().min(SAMPLE)]) {
        return Err(Error::Binary);
    }
    Ok(guess_legacy(data).decode_without_bom_handling(data).0)
}

/// Decodes with a known encoding (markup that declared its charset).
pub(crate) fn decode_with<'a>(enc: &'static Encoding, data: &'a [u8]) -> Cow<'a, str> {
    if let Some((bom_enc, bom)) = sniff_bom(data) {
        return bom_enc.decode_without_bom_handling(&data[bom..]).0;
    }
    if enc == UTF_8 {
        return match utf8_prefix(data) {
            Some(s) => Cow::Borrowed(s),
            None => String::from_utf8_lossy(data),
        };
    }
    enc.decode_without_bom_handling(data).0
}

/// Decodes without rejecting binary-looking input (markup formats).
pub(crate) fn decode_lenient(data: &[u8]) -> Cow<'_, str> {
    if let Some((enc, bom)) = sniff_bom(data) {
        return enc.decode_without_bom_handling(&data[bom..]).0;
    }
    let sample = &data[..data.len().min(SAMPLE) & !1];
    if sample.contains(&0) {
        if let Some(enc) = utf16_without_bom(sample) {
            return enc.decode_without_bom_handling(data).0;
        }
    }
    if let Some(s) = utf8_prefix(data) {
        return Cow::Borrowed(s);
    }
    guess_legacy(data).decode_without_bom_handling(data).0
}

/// CRLF and lone CR become LF.
pub(crate) fn normalize_newlines(s: &str) -> Cow<'_, str> {
    if memchr::memchr(b'\r', s.as_bytes()).is_none() {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = memchr::memchr(b'\r', rest.as_bytes()) {
        out.push_str(&rest[..i]);
        out.push('\n');
        rest = &rest[i + 1..];
        if rest.starts_with('\n') {
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// Maps a Windows code page number to an encoding (RTF, legacy Office).
pub(crate) fn codepage(cp: u32) -> Option<&'static Encoding> {
    let label: &[u8] = match cp {
        437 | 850 | 1252 | 20127 | 28591 => b"windows-1252",
        866 => b"ibm866",
        874 => b"windows-874",
        932 => b"shift_jis",
        936 | 20936 => b"gbk",
        949 | 1361 | 51949 => b"euc-kr",
        950 => b"big5",
        1200 => b"utf-16le",
        1201 => b"utf-16be",
        1250 => b"windows-1250",
        1251 => b"windows-1251",
        1253 => b"windows-1253",
        1254 => b"windows-1254",
        1255 => b"windows-1255",
        1256 => b"windows-1256",
        1257 => b"windows-1257",
        1258 => b"windows-1258",
        10000 => b"macintosh",
        10007 => b"x-mac-cyrillic",
        20866 => b"koi8-r",
        21866 => b"koi8-u",
        20932 | 51932 => b"euc-jp",
        28592 => b"iso-8859-2",
        28593 => b"iso-8859-3",
        28594 => b"iso-8859-4",
        28595 => b"iso-8859-5",
        28596 => b"iso-8859-6",
        28597 => b"iso-8859-7",
        28598 => b"iso-8859-8",
        28603 => b"iso-8859-13",
        28605 => b"iso-8859-15",
        50220..=50222 => b"iso-2022-jp",
        54936 => b"gb18030",
        65001 => b"utf-8",
        _ => return None,
    };
    Encoding::for_label(label)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boms() {
        assert_eq!(decode(b"\xEF\xBB\xBFhi").unwrap(), "hi");
        assert_eq!(decode(b"\xFF\xFEh\0i\0").unwrap(), "hi");
        assert_eq!(decode(b"\xFE\xFF\0h\0i").unwrap(), "hi");
    }

    #[test]
    fn utf16_heuristic() {
        let le: Vec<u8> = "hello world"
            .encode_utf16()
            .flat_map(|u| u.to_le_bytes())
            .collect();
        assert_eq!(decode(&le).unwrap(), "hello world");
        let be: Vec<u8> = "hello world"
            .encode_utf16()
            .flat_map(|u| u.to_be_bytes())
            .collect();
        assert_eq!(decode(&be).unwrap(), "hello world");
    }

    #[test]
    fn truncated_utf8_tail() {
        let s = "日本語";
        let b = &s.as_bytes()[..7];
        assert_eq!(decode(b).unwrap(), "日本");
    }

    #[test]
    fn binary_rejected() {
        assert!(matches!(
            decode(b"\x7fELF\x02\x01\x01\0\0\0\0\0"),
            Err(Error::Binary)
        ));
    }

    #[test]
    fn legacy_cjk() {
        let (gbk, _, _) = encoding_rs::GBK.encode("中文文本测试，这是一个简单的句子。");
        assert_eq!(decode(&gbk).unwrap(), "中文文本测试，这是一个简单的句子。");
        let (sjis, _, _) =
            encoding_rs::SHIFT_JIS.encode("日本語のテキストです。これはテストです。");
        assert_eq!(
            decode(&sjis).unwrap(),
            "日本語のテキストです。これはテストです。"
        );
    }

    #[test]
    fn newlines() {
        assert_eq!(normalize_newlines("a\r\nb\rc\n"), "a\nb\nc\n");
    }
}
