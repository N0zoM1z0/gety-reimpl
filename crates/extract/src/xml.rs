//! Helpers around the quick-xml pull parser: lenient configuration,
//! namespace-agnostic names, attribute access and text decoding.

use std::borrow::Cow;
use std::io::BufRead;

use quick_xml::Reader;
use quick_xml::events::{BytesStart, Event};

use crate::error::{Result, xml_error};

/// A reader configured to keep going over sloppy markup.
pub(crate) fn reader<R: BufRead>(r: R) -> Reader<R> {
    let mut rd = Reader::from_reader(r);
    let c = rd.config_mut();
    c.check_end_names = false;
    c.allow_unmatched_ends = true;
    c.allow_dangling_amp = true;
    c.expand_empty_elements = false;
    c.trim_text(false);
    rd
}

/// Next event; `None` at the end of input or after a syntax error (what was
/// parsed so far is kept). I/O errors, including decompression limits,
/// propagate.
pub(crate) fn next<'b, R: BufRead>(
    rd: &mut Reader<R>,
    buf: &'b mut Vec<u8>,
) -> Result<Option<Event<'b>>> {
    buf.clear();
    match rd.read_event_into(buf) {
        Ok(Event::Eof) => Ok(None),
        Ok(ev) => Ok(Some(ev)),
        Err(e) => match xml_error(e) {
            Some(err) => Err(err),
            None => Ok(None),
        },
    }
}

/// The local part of a qualified name (`w:p` → `p`).
pub(crate) fn local(name: &[u8]) -> &[u8] {
    match name.iter().rposition(|&b| b == b':') {
        Some(i) => &name[i + 1..],
        None => name,
    }
}

/// Attribute value by local name (any prefix).
pub(crate) fn attr(e: &BytesStart<'_>, name: &[u8]) -> Option<String> {
    for a in e.attributes().with_checks(false).flatten() {
        if local(a.key.as_ref()) == name {
            return Some(unescape(&a.value));
        }
    }
    None
}

/// Attribute value by exact qualified name (`r:id`).
pub(crate) fn attr_q(e: &BytesStart<'_>, qname: &[u8]) -> Option<String> {
    for a in e.attributes().with_checks(false).flatten() {
        if a.key.as_ref() == qname {
            return Some(unescape(&a.value));
        }
    }
    None
}

/// Resolves XML's predefined entities and character references.
pub(crate) fn unescape(raw: &[u8]) -> String {
    let s = String::from_utf8_lossy(raw);
    if !s.contains('&') {
        return s.into_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest: &str = &s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        // References are short; looking further would be quadratic on `&&&…`.
        let end = rest.as_bytes()[1..]
            .iter()
            .take(12)
            .position(|&b| b == b';')
            .map(|e| e + 1);
        let Some(end) = end else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        match resolve_ref(&rest[1..end]) {
            Some(c) => out.push(c),
            None => out.push_str(&rest[..=end]),
        }
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    out
}

fn resolve_ref(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => {
            let num = name.strip_prefix('#')?;
            let v = match num.strip_prefix(['x', 'X']) {
                Some(h) => u32::from_str_radix(h, 16).ok()?,
                None => num.parse::<u32>().ok()?,
            };
            Some(char::from_u32(v).unwrap_or('\u{fffd}'))
        }
    }
}

/// The text carried by a text-like event (text, CDATA, entity reference).
pub(crate) fn event_text<'b>(ev: &'b Event<'_>) -> Option<Cow<'b, str>> {
    match ev {
        Event::Text(t) => Some(String::from_utf8_lossy(t)),
        Event::CData(t) => Some(String::from_utf8_lossy(t)),
        Event::GeneralRef(r) => {
            let name = String::from_utf8_lossy(r);
            resolve_ref(&name).map(|c| Cow::Owned(c.to_string()))
        }
        _ => None,
    }
}

/// Converts a whole XML part to UTF-8 if it is UTF-16 or declares another
/// encoding; strips a UTF-8 BOM.
pub(crate) fn to_utf8(data: Vec<u8>) -> Vec<u8> {
    if let Some((enc, bom)) = crate::text::sniff_bom(&data) {
        if enc == encoding_rs::UTF_8 {
            return data[bom..].to_vec();
        }
        return enc
            .decode_without_bom_handling(&data[bom..])
            .0
            .into_owned()
            .into_bytes();
    }
    if let Some(enc) = declared_encoding(&data) {
        if enc != encoding_rs::UTF_8 {
            return enc
                .decode_without_bom_handling(&data)
                .0
                .into_owned()
                .into_bytes();
        }
    }
    data
}

/// Whether the head of an XML document needs transcoding before parsing.
pub(crate) fn needs_transcoding(head: &[u8]) -> bool {
    matches!(crate::text::sniff_bom(head), Some((enc, _)) if enc != encoding_rs::UTF_8)
        || declared_encoding(head).is_some_and(|e| e != encoding_rs::UTF_8)
}

fn declared_encoding(data: &[u8]) -> Option<&'static encoding_rs::Encoding> {
    let head = &data[..data.len().min(256)];
    if !head.starts_with(b"<?xml") {
        return None;
    }
    let end = head.iter().position(|&b| b == b'>')?;
    let decl = &head[..end];
    let pos = decl.windows(8).position(|w| w == b"encoding")?;
    let rest = &decl[pos + 8..];
    let q = rest.iter().position(|&b| b == b'"' || b == b'\'')?;
    let quote = rest[q];
    let val = &rest[q + 1..];
    let e = val.iter().position(|&b| b == quote)?;
    let enc = encoding_rs::Encoding::for_label(&val[..e])?;
    // UTF-16 declared in an ASCII-compatible byte stream is a lie.
    if enc == encoding_rs::UTF_16LE || enc == encoding_rs::UTF_16BE {
        return None;
    }
    Some(enc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unescapes() {
        assert_eq!(
            unescape(b"a &amp; b &#x41;&#66; &bogus; &"),
            "a & b AB &bogus; &"
        );
    }

    #[test]
    fn local_names() {
        assert_eq!(local(b"w:p"), b"p");
        assert_eq!(local(b"p"), b"p");
    }

    #[test]
    fn transcodes_utf16() {
        let mut d = vec![0xFF, 0xFE];
        d.extend("<a>é</a>".encode_utf16().flat_map(|u| u.to_le_bytes()));
        assert_eq!(to_utf8(d), "<a>é</a>".as_bytes());
        let latin = b"<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?><a>\xe9</a>".to_vec();
        assert!(
            String::from_utf8(to_utf8(latin))
                .unwrap()
                .contains("<a>é</a>")
        );
    }
}
