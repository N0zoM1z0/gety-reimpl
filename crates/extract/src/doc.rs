//! Word 97-2003 binary documents (also Kingsoft WPS Writer files, which use
//! the same layout).
//!
//! The FIB locates the CLX in the table stream; its piece table maps
//! character positions to runs of either "compressed" 8-bit text
//! (Windows-1252) or UTF-16LE in the `WordDocument` stream. The document's
//! story ranges (main text, footnotes, headers, comments, endnotes, text
//! boxes) follow each other in character-position order. Table row ends are
//! found from the paragraph properties (`sprmPFTtp`) in the PAPX FKPs, so
//! rows become lines and cells are tab-separated.

use std::collections::HashSet;

use crate::cfb::{Cfb, le};
use crate::error::{Error, Result};
use crate::output::Output;
use crate::{ContentFormat, Extracted, Options};

const ROW_END: u16 = 0xFFFF;
const MAX_CHARS: usize = 64 << 20;

fn bad(m: &str) -> Error {
    Error::Malformed(format!("Word binary: {m}"))
}

/// File offsets just past paragraph marks that end table rows.
fn row_end_fcs(wd: &[u8], table: &[u8], fc: usize, lcb: usize) -> HashSet<u32> {
    let mut out = HashSet::new();
    let Some(plc) = table.get(fc..fc.saturating_add(lcb)) else {
        return out;
    };
    if plc.len() < 12 {
        return out;
    }
    let n = (plc.len() - 4) / 8;
    for k in 0..n.min(1 << 16) {
        let Some(pn) = le::u32(plc, 4 * (n + 1) + 4 * k) else {
            break;
        };
        let base = (pn & 0x3F_FFFF) as usize * 512;
        let Some(page) = wd.get(base..base + 512) else {
            continue;
        };
        let crun = usize::from(page[511]).min(101);
        for i in 0..crun {
            let Some(end) = le::u32(page, 4 * (i + 1)) else {
                break;
            };
            let Some(&bx) = page.get(4 * (crun + 1) + 13 * i) else {
                break;
            };
            let off = usize::from(bx) * 2;
            if off == 0 || off >= 511 {
                continue;
            }
            let cb = usize::from(page[off]);
            let (start, len) = if cb == 0 {
                (off + 2, 2 * usize::from(*page.get(off + 1).unwrap_or(&0)))
            } else {
                (off + 1, 2 * cb - 1)
            };
            let Some(papx) = page.get(start..(start + len).min(511)) else {
                continue;
            };
            if is_ttp(papx.get(2..).unwrap_or(&[])) {
                out.insert(end);
            }
        }
    }
    out
}

/// Scans a grpprl for `sprmPFTtp` / `sprmPFInnerTtp` set to 1.
fn is_ttp(grpprl: &[u8]) -> bool {
    let mut i = 0;
    while i + 2 <= grpprl.len() {
        let sprm = u16::from_le_bytes([grpprl[i], grpprl[i + 1]]);
        i += 2;
        let operand = match sprm >> 13 {
            0 | 1 => 1,
            2 | 4 | 5 => 2,
            3 => 4,
            7 => 3,
            _ => {
                if sprm == 0xD608 {
                    // sprmTDefTable: a 2-byte size that counts itself minus one.
                    le::u16(grpprl, i).map_or(0, usize::from) + 1
                } else {
                    let n = grpprl.get(i).map_or(0, |&b| usize::from(b));
                    n + 1
                }
            }
        };
        if (sprm == 0x2417 || sprm == 0x244C) && grpprl.get(i) == Some(&1) {
            return true;
        }
        i += operand;
    }
    false
}

/// Turns story text into plain text: paragraph marks to newlines, cell
/// marks to tabs, field instructions dropped.
fn render(units: &[u16], out: &mut Output) {
    let mut fields: Vec<bool> = Vec::new();
    let mut buf: Vec<u16> = Vec::with_capacity(4096);
    let flush = |buf: &mut Vec<u16>, out: &mut Output| {
        if !buf.is_empty() {
            out.push_str(&String::from_utf16_lossy(buf));
            buf.clear();
        }
    };
    for &u in units {
        match u {
            0x13 => {
                if fields.len() < 64 {
                    fields.push(true);
                }
                continue;
            }
            0x14 => {
                if let Some(f) = fields.last_mut() {
                    *f = false;
                }
                continue;
            }
            0x15 => {
                fields.pop();
                continue;
            }
            _ => {}
        }
        if fields.iter().any(|&f| f) {
            continue;
        }
        let mapped = match u {
            ROW_END => Some(u16::from(b'\n')),
            0x0B..=0x0D => Some(u16::from(b'\n')),
            0x07 | 0x09 => Some(u16::from(b'\t')),
            0x1E => Some(u16::from(b'-')),
            0xA0 => Some(u16::from(b' ')),
            0x1F => None,
            u if u < 0x20 => None,
            u => Some(u),
        };
        if let Some(m) = mapped {
            buf.push(m);
            if buf.len() >= 4096 {
                flush(&mut buf, out);
                if out.is_full() {
                    return;
                }
            }
        }
    }
    flush(&mut buf, out);
}

pub(crate) fn extract(cfb: &Cfb<'_>, opts: &Options) -> Result<Extracted> {
    let wd = cfb
        .read("WordDocument")
        .ok_or_else(|| bad("no WordDocument stream"))?;
    let ident = le::u16(&wd, 0).ok_or_else(|| bad("short FIB"))?;
    let nfib = le::u16(&wd, 2).unwrap_or(0);
    if ident != 0xA5EC || nfib < 0x00C1 {
        return Err(Error::Unsupported(
            "Word 6/95 or older binary documents".into(),
        ));
    }
    let flags = le::u16(&wd, 0x0A).unwrap_or(0);
    if flags & 0x0100 != 0 || flags & 0x8000 != 0 {
        return Err(Error::Encrypted);
    }
    let table_name = if flags & 0x0200 != 0 {
        "1Table"
    } else {
        "0Table"
    };
    let table = cfb.read(table_name).ok_or_else(|| bad("no table stream"))?;

    let csw = usize::from(le::u16(&wd, 0x20).ok_or_else(|| bad("short FIB"))?);
    let lw_len_at = 0x22 + csw * 2;
    let cslw = usize::from(le::u16(&wd, lw_len_at).ok_or_else(|| bad("short FIB"))?);
    let lw = lw_len_at + 2;
    let ccp = |i: usize| le::u32(&wd, lw + i * 4).unwrap_or(0) as usize;
    let (ccp_text, ccp_ftn, ccp_hdd, ccp_atn, ccp_edn, ccp_txbx) =
        (ccp(3), ccp(4), ccp(5), ccp(7), ccp(8), ccp(9));
    let blob = lw + cslw * 4;
    let n_fclcb = usize::from(le::u16(&wd, blob).ok_or_else(|| bad("short FIB"))?);
    let fclcb = blob + 2;
    let pair = |i: usize| -> (usize, usize) {
        if i >= n_fclcb {
            return (0, 0);
        }
        (
            le::u32(&wd, fclcb + i * 8).unwrap_or(0) as usize,
            le::u32(&wd, fclcb + i * 8 + 4).unwrap_or(0) as usize,
        )
    };
    let (fc_clx, lcb_clx) = pair(33);
    let clx = table
        .get(fc_clx..fc_clx.saturating_add(lcb_clx))
        .ok_or_else(|| bad("CLX out of range"))?;
    let (fc_papx, lcb_papx) = pair(13);
    let row_ends = row_end_fcs(&wd, &table, fc_papx, lcb_papx);

    // Skip Prc entries to the Pcdt.
    let mut i = 0;
    let plc = loop {
        match clx.get(i) {
            Some(1) => {
                let cb = le::u16(clx, i + 1).ok_or_else(|| bad("bad Prc"))? as usize;
                i += 3 + cb;
            }
            Some(2) => {
                let lcb = le::u32(clx, i + 1).ok_or_else(|| bad("bad Pcdt"))? as usize;
                break clx
                    .get(i + 5..(i + 5).saturating_add(lcb))
                    .ok_or_else(|| bad("Pcdt out of range"))?;
            }
            _ => return Err(bad("no piece table")),
        }
    };
    if plc.len() < 16 {
        return Err(bad("empty piece table"));
    }
    let n = (plc.len() - 4) / 12;
    let total = ccp_text + ccp_ftn + ccp_hdd + ccp_atn + ccp_edn + ccp_txbx;
    let wanted = total.max(ccp_text).min(MAX_CHARS);
    let mut units: Vec<u16> = Vec::with_capacity(wanted.min(16 << 20));
    for k in 0..n {
        if units.len() >= wanted {
            break;
        }
        let cp0 = le::u32(plc, 4 * k).unwrap_or(0) as usize;
        let cp1 = le::u32(plc, 4 * (k + 1)).unwrap_or(0) as usize;
        let count = cp1.saturating_sub(cp0).min(wanted - units.len());
        let pcd = 4 * (n + 1) + 8 * k;
        let fc_raw = le::u32(plc, pcd + 2).unwrap_or(0);
        let compressed = fc_raw & 0x4000_0000 != 0;
        let fc = (fc_raw & 0x3FFF_FFFF) as usize;
        if compressed {
            let off = fc / 2;
            let Some(bytes) = wd.get(off..off.saturating_add(count).min(wd.len())) else {
                continue;
            };
            let (s, _) = encoding_rs::WINDOWS_1252.decode_without_bom_handling(bytes);
            for (j, ch) in s.chars().enumerate() {
                let mut b = [0u16; 2];
                let enc = ch.encode_utf16(&mut b);
                if enc[0] == 0x07 && row_ends.contains(&((off + j + 1) as u32)) {
                    units.push(ROW_END);
                } else {
                    units.extend_from_slice(enc);
                }
            }
        } else {
            let Some(bytes) = wd.get(fc..fc.saturating_add(count * 2).min(wd.len())) else {
                continue;
            };
            for (j, c) in bytes.chunks_exact(2).enumerate() {
                let u = u16::from_le_bytes([c[0], c[1]]);
                if u == 0x07 && row_ends.contains(&((fc + 2 * j + 2) as u32)) {
                    units.push(ROW_END);
                } else {
                    units.push(u);
                }
            }
        }
    }
    let mut out = Output::new(opts.max_bytes);
    // Story order: main, footnotes, headers, comments, endnotes, text boxes.
    let mut at = 0usize;
    let mut stories = Vec::new();
    for (len, keep) in [
        (ccp_text, true),
        (ccp_ftn, true),
        (ccp_hdd, false),
        (ccp_atn, false),
        (ccp_edn, true),
        (ccp_txbx, true),
    ] {
        let s = at.min(units.len());
        let e = at.saturating_add(len).min(units.len());
        if keep && e > s {
            stories.push(s..e);
        }
        at = at.saturating_add(len);
    }
    if stories.is_empty() && !units.is_empty() {
        stories.push(0..units.len());
    }
    for r in stories {
        if !out.is_empty() {
            out.trim_end();
            out.push_str("\n\n");
        }
        render(&units[r], &mut out);
        if out.is_full() {
            break;
        }
    }
    let truncated = out.truncated;
    let mut text = out.text;
    let lines: Vec<&str> = text
        .split('\n')
        .map(|l| l.trim_end_matches([' ', '\t']))
        .collect();
    let mut joined = lines.join("\n");
    while joined.contains("\n\n\n") {
        joined = joined.replace("\n\n\n", "\n\n");
    }
    text = joined.trim().to_owned();
    Ok(Extracted {
        text,
        format: ContentFormat::Plaintext,
        pages: Vec::new(),
        anchors: Vec::new(),
        title: cfb.summary_title(),
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_and_marks() {
        let s: Vec<u16> = "a\u{13} HYPERLINK x \u{14}link\u{15}\u{7}b\u{7}\u{ffff}c\r"
            .encode_utf16()
            .collect();
        let mut out = Output::new(1000);
        render(&s, &mut out);
        assert_eq!(out.text, "alink\tb\t\nc\n");
    }

    #[test]
    fn ttp_sprm() {
        assert!(is_ttp(&[0x17, 0x24, 0x01]));
        assert!(!is_ttp(&[0x17, 0x24, 0x00]));
        assert!(is_ttp(&[0x16, 0x24, 0x01, 0x17, 0x24, 0x01]));
    }
}
