//! HWP 5 (Hangul Word Processor) binary documents.
//!
//! An HWP 5 file is a compound file. `FileHeader` holds the signature
//! `HWP Document File` and a flags word at offset 36 (bit 0: sections are
//! compressed, bit 1: password protected, bit 2: distribution document,
//! whose sections are encrypted). The text lives in
//! `BodyText/Section0`, `Section1`, … — raw-deflate compressed when flagged
//! — as a sequence of records: a 32-bit header (tag in bits 0–9, level in
//! 10–19, size in 20–31, `0xFFF` meaning a 32-bit size follows). Paragraph
//! text records (`HWPTAG_PARA_TEXT`, tag 67) are UTF-16LE where code units
//! below 32 are controls: 0, 10 (line break), 13 (paragraph end) and 24–31
//! take one unit; every other control takes eight (the control plus seven
//! units of inline data: tables, footnotes, fields, …).
//!
//! Tables and footnotes are stored as nested paragraph lists in the same
//! stream, so their text comes out in document order with the rest; one
//! page per section is reported.

use crate::cfb::Cfb;
use crate::error::{Error, Result};
use crate::output::Output;
use crate::{ContentFormat, Extracted, Options, Page};
use std::io::Read;

const TAG_PARA_TEXT: u32 = 67;
const SIGNATURE: &[u8] = b"HWP Document File";
/// Cap on one inflated section (bomb protection).
const MAX_SECTION: u64 = 256 << 20;

fn bad(msg: &str) -> Error {
    Error::Malformed(format!("hwp: {msg}"))
}

pub(crate) fn extract(cfb: &Cfb<'_>, opts: &Options) -> Result<Extracted> {
    let header = cfb.read("FileHeader").ok_or_else(|| bad("no FileHeader stream"))?;
    if header.len() < 40 || !header.starts_with(SIGNATURE) {
        return Err(bad("not an HWP 5 document"));
    }
    let flags = u32::from_le_bytes(header[36..40].try_into().unwrap());
    if flags & 0b110 != 0 {
        return Err(Error::Encrypted);
    }
    let compressed = flags & 1 != 0;
    let mut out = Output::new(opts.max_bytes);
    let mut pages = Vec::new();
    for n in 0.. {
        let Some(raw) = cfb.read(&format!("BodyText/Section{n}")) else { break };
        let data = if compressed { inflate(&raw)? } else { raw };
        let start = out.len();
        section_text(&data, &mut out);
        out.trim_end();
        if out.len() > start {
            pages.push(Page { number: pages.len() as u32 + 1, range: start..out.len() });
        }
        if out.is_full() {
            break;
        }
        out.push_str("\n\n");
    }
    out.trim_end();
    let truncated = out.truncated;
    Ok(Extracted {
        text: out.text,
        format: ContentFormat::Plaintext,
        pages,
        anchors: Vec::new(),
        title: cfb.summary_title(),
        truncated,
    })
}

fn inflate(raw: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    flate2::read::DeflateDecoder::new(raw)
        .take(MAX_SECTION)
        .read_to_end(&mut out)
        .map_err(|e| bad(&format!("cannot inflate a section: {e}")))?;
    Ok(out)
}

/// Append the paragraph text of one section's records.
fn section_text(d: &[u8], out: &mut Output) {
    let mut off = 0usize;
    while off + 4 <= d.len() {
        let h = u32::from_le_bytes(d[off..off + 4].try_into().unwrap());
        off += 4;
        let tag = h & 0x3FF;
        let mut size = (h >> 20) as usize;
        if size == 0xFFF {
            let Some(s) = d.get(off..off + 4) else { return };
            size = u32::from_le_bytes(s.try_into().unwrap()) as usize;
            off += 4;
        }
        let Some(body) = d.get(off..off.saturating_add(size)) else { return };
        off += size;
        if tag == TAG_PARA_TEXT && !para_text(body, out) {
            return;
        }
    }
}

/// Decode one paragraph text record; false when the output is full.
fn para_text(b: &[u8], out: &mut Output) -> bool {
    let units: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let mut i = 0;
    let mut run: Vec<u16> = Vec::new();
    let flush = |run: &mut Vec<u16>, out: &mut Output| -> bool {
        let ok = out.push_str(&String::from_utf16_lossy(run));
        run.clear();
        ok
    };
    while i < units.len() {
        let u = units[i];
        if u >= 32 {
            run.push(u);
            i += 1;
            continue;
        }
        if !flush(&mut run, out) {
            return false;
        }
        match u {
            10 => {
                if !out.push('\n') {
                    return false;
                }
                i += 1;
            }
            13 => {
                if !out.push('\n') {
                    return false;
                }
                i += 1;
            }
            9 => {
                // Tab: an inline control of eight units shown as a tab.
                if !out.push('\t') {
                    return false;
                }
                i += 8;
            }
            0 | 24..=31 => i += 1,
            _ => i += 8,
        }
    }
    flush(&mut run, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(tag: u32, body: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        if body.len() < 0xFFF {
            v.extend(((tag) | (body.len() as u32) << 20).to_le_bytes());
        } else {
            v.extend((tag | 0xFFF << 20).to_le_bytes());
            v.extend((body.len() as u32).to_le_bytes());
        }
        v.extend_from_slice(body);
        v
    }

    fn utf16(s: &str) -> Vec<u8> {
        s.encode_utf16().flat_map(|u| u.to_le_bytes()).collect()
    }

    #[test]
    fn decodes_paragraph_text_and_controls() {
        let mut body = utf16("안녕 세계");
        // A table control (11) with seven units of inline data.
        body.extend([11u16, 0, 0, 0, 0, 0, 0, 11].iter().flat_map(|u| u.to_le_bytes()));
        body.extend(utf16("표"));
        body.extend(13u16.to_le_bytes());
        let mut sec = record(66, &[0u8; 10]); // a paragraph header record, ignored
        sec.extend(record(TAG_PARA_TEXT, &body));
        sec.extend(record(TAG_PARA_TEXT, &utf16(&"x".repeat(3000)))); // long record (size 0xFFF form)
        let mut out = Output::new(1 << 20);
        section_text(&sec, &mut out);
        assert!(out.text.starts_with("안녕 세계표\n"), "{:?}", &out.text[..20]);
        assert_eq!(out.text.matches('x').count(), 3000);
    }

    #[test]
    fn truncated_records_stop_cleanly() {
        let sec = record(TAG_PARA_TEXT, &utf16("abc"));
        let mut out = Output::new(1 << 20);
        section_text(&sec[..sec.len() - 2], &mut out);
        assert!(out.text.is_empty());
        let mut small = Output::new(2);
        section_text(&sec, &mut small);
        assert_eq!(small.text, "ab");
    }
}
