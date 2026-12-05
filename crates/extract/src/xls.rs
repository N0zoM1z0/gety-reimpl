//! Excel 97-2003 binary workbooks (BIFF8), with BIFF5 (Excel 5/95) as a
//! best effort.
//!
//! The globals substream supplies sheet names and offsets (`BOUNDSHEET`),
//! the shared string table (`SST`, which may span `CONTINUE` records, each
//! continuation of character data restarting with its own high-byte flag),
//! number formats and cell styles (for dates), the date system and the code
//! page. Each worksheet substream is then read from its offset; cells are
//! collected, sorted and laid out like XLSX.

use std::collections::HashMap;

use encoding_rs::Encoding;

use crate::cfb::{Cfb, le};
use crate::error::{Error, Result};
use crate::sheet::{
    DateKind, Grid, builtin_date_kind, custom_date_kind, format_number, format_serial,
};
use crate::text::codepage;
use crate::{Extracted, Options};

const BOF: u16 = 0x0809;
const EOF: u16 = 0x000A;
const CONTINUE: u16 = 0x003C;

struct Record<'a> {
    typ: u16,
    body: &'a [u8],
    offset: usize,
}

fn record(d: &[u8], off: usize) -> Option<Record<'_>> {
    let typ = le::u16(d, off)?;
    let len = usize::from(le::u16(d, off + 2)?);
    let body = d.get(off + 4..(off + 4 + len).min(d.len()))?;
    Some(Record {
        typ,
        body,
        offset: off,
    })
}

/// Reads across a record and its CONTINUE records.
struct Segs<'a> {
    segs: Vec<&'a [u8]>,
    i: usize,
    pos: usize,
}

impl<'a> Segs<'a> {
    fn remaining_in_seg(&self) -> usize {
        self.segs
            .get(self.i)
            .map_or(0, |s| s.len().saturating_sub(self.pos))
    }

    fn advance_seg(&mut self) -> bool {
        if self.i + 1 < self.segs.len() {
            self.i += 1;
            self.pos = 0;
            true
        } else {
            self.i = self.segs.len();
            false
        }
    }

    fn byte(&mut self) -> Option<u8> {
        while self.remaining_in_seg() == 0 {
            if !self.advance_seg() {
                return None;
            }
        }
        let b = self.segs[self.i][self.pos];
        self.pos += 1;
        Some(b)
    }

    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes([self.byte()?, self.byte()?]))
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes([
            self.byte()?,
            self.byte()?,
            self.byte()?,
            self.byte()?,
        ]))
    }

    fn skip(&mut self, mut n: usize) {
        while n > 0 {
            let r = self.remaining_in_seg();
            if r == 0 {
                if !self.advance_seg() {
                    return;
                }
                continue;
            }
            let k = r.min(n);
            self.pos += k;
            n -= k;
        }
    }

    /// `cch` characters; a continuation inside character data starts with
    /// a fresh option byte that carries the high-byte flag.
    fn chars(&mut self, cch: usize, mut high: bool, out: &mut String) {
        let mut left = cch;
        let mut units: Vec<u16> = Vec::new();
        while left > 0 {
            if self.remaining_in_seg() == 0 {
                if !self.advance_seg() {
                    break;
                }
                match self.byte() {
                    Some(f) => high = f & 1 != 0,
                    None => break,
                }
                continue;
            }
            let seg = self.segs[self.i];
            let width = if high { 2 } else { 1 };
            let n = left.min(self.remaining_in_seg() / width);
            if n == 0 {
                self.pos = seg.len();
                continue;
            }
            let bytes = &seg[self.pos..self.pos + n * width];
            if high {
                units.extend(
                    bytes
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]])),
                );
            } else {
                units.extend(bytes.iter().map(|&b| u16::from(b)));
            }
            self.pos += n * width;
            left -= n;
        }
        out.push_str(&String::from_utf16_lossy(&units));
    }
}

/// XLUnicodeString (BIFF8: `cch` u16 + flags) or a BIFF5 byte string.
fn unicode_string(b: &[u8], off: usize, biff8: bool, enc: &'static Encoding) -> Option<String> {
    let cch = usize::from(le::u16(b, off)?);
    if !biff8 {
        let bytes = b.get(off + 2..(off + 2 + cch).min(b.len()))?;
        return Some(enc.decode_without_bom_handling(bytes).0.into_owned());
    }
    let flags = *b.get(off + 2)?;
    let mut start = off + 3;
    if flags & 0x08 != 0 {
        start += 2;
    }
    if flags & 0x04 != 0 {
        start += 4;
    }
    Some(chars_at(b, start, cch, flags & 1 != 0))
}

fn chars_at(b: &[u8], start: usize, cch: usize, high: bool) -> String {
    if high {
        let end = start.saturating_add(cch * 2).min(b.len());
        let units: Vec<u16> = b
            .get(start..end)
            .unwrap_or(&[])
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        let end = start.saturating_add(cch).min(b.len());
        b.get(start..end)
            .unwrap_or(&[])
            .iter()
            .map(|&c| char::from(c))
            .collect()
    }
}

fn read_sst(segs: Vec<&[u8]>, cap: usize) -> Vec<String> {
    let mut r = Segs { segs, i: 0, pos: 0 };
    r.skip(4);
    let unique = r.u32().unwrap_or(0) as usize;
    let mut out = Vec::with_capacity(unique.min(1 << 16));
    let mut total = 0usize;
    for _ in 0..unique.min(1 << 24) {
        let Some(cch) = r.u16() else {
            break;
        };
        let Some(flags) = r.byte() else {
            break;
        };
        let runs = if flags & 0x08 != 0 {
            r.u16().unwrap_or(0) as usize
        } else {
            0
        };
        let ext = if flags & 0x04 != 0 {
            r.u32().unwrap_or(0) as usize
        } else {
            0
        };
        let mut s = String::new();
        r.chars(usize::from(cch), flags & 1 != 0, &mut s);
        r.skip(runs * 4);
        r.skip(ext);
        total += s.len();
        out.push(if total > cap.saturating_mul(4) {
            String::new()
        } else {
            s
        });
    }
    out
}

fn rk_value(rk: u32) -> f64 {
    let v = if rk & 2 != 0 {
        f64::from((rk as i32) >> 2)
    } else {
        f64::from_bits(u64::from(rk & 0xFFFF_FFFC) << 32)
    };
    if rk & 1 != 0 { v / 100.0 } else { v }
}

fn error_text(code: u8) -> &'static str {
    match code {
        0x00 => "#NULL!",
        0x07 => "#DIV/0!",
        0x0F => "#VALUE!",
        0x17 => "#REF!",
        0x1D => "#NAME?",
        0x24 => "#NUM!",
        0x2A => "#N/A",
        _ => "#ERR",
    }
}

struct Book {
    biff8: bool,
    enc: &'static Encoding,
    date1904: bool,
    sst: Vec<String>,
    formats: HashMap<u16, Option<DateKind>>,
    xfs: Vec<u16>,
    sheets: Vec<(String, usize, u8)>,
}

impl Book {
    fn number(&self, xf: u16, v: f64) -> String {
        let fmt = self.xfs.get(usize::from(xf)).copied().unwrap_or(0);
        let kind = match self.formats.get(&fmt) {
            Some(k) => *k,
            None => builtin_date_kind(u32::from(fmt)),
        };
        match kind {
            Some(k) => format_serial(v, k, self.date1904).unwrap_or_else(|| format_number(v)),
            None => format_number(v),
        }
    }
}

fn read_globals(d: &[u8], cap: usize) -> Result<Book> {
    let first =
        record(d, 0).ok_or_else(|| Error::Malformed("XLS: empty workbook stream".into()))?;
    if first.typ != BOF {
        return Err(Error::Unsupported("Excel 2-4 binary workbooks".into()));
    }
    let version = le::u16(first.body, 0).unwrap_or(0);
    let biff8 = version >= 0x0600;
    let mut book = Book {
        biff8,
        enc: encoding_rs::WINDOWS_1252,
        date1904: false,
        sst: Vec::new(),
        formats: HashMap::new(),
        xfs: Vec::new(),
        sheets: Vec::new(),
    };
    let mut off = 4 + first.body.len();
    while let Some(rec) = record(d, off) {
        off = rec.offset + 4 + rec.body.len();
        let b = rec.body;
        match rec.typ {
            EOF => break,
            0x002F => return Err(Error::Encrypted),
            0x0042 => {
                if let Some(enc) = le::u16(b, 0).and_then(|cp| codepage(u32::from(cp))) {
                    if enc != encoding_rs::UTF_16LE {
                        book.enc = enc;
                    }
                }
            }
            0x0022 => book.date1904 = le::u16(b, 0) == Some(1),
            0x0085 => {
                let pos = le::u32(b, 0).unwrap_or(0) as usize;
                let dt = b.get(5).copied().unwrap_or(0);
                let cch = usize::from(b.get(6).copied().unwrap_or(0));
                let name = if biff8 {
                    let high = b.get(7).is_some_and(|f| f & 1 != 0);
                    chars_at(b, 8, cch, high)
                } else {
                    let bytes = b.get(7..(7 + cch).min(b.len())).unwrap_or(&[]);
                    book.enc.decode_without_bom_handling(bytes).0.into_owned()
                };
                book.sheets.push((name, pos, dt));
            }
            0x00FC if biff8 => {
                let mut segs = vec![b];
                let mut next = off;
                while let Some(c) = record(d, next) {
                    if c.typ != CONTINUE {
                        break;
                    }
                    segs.push(c.body);
                    next = c.offset + 4 + c.body.len();
                }
                off = next;
                book.sst = read_sst(segs, cap);
            }
            0x041E | 0x001E => {
                let id = le::u16(b, 0).unwrap_or(0);
                let code = if biff8 {
                    unicode_string(b, 2, true, book.enc).unwrap_or_default()
                } else {
                    let cch = usize::from(b.get(2).copied().unwrap_or(0));
                    book.enc
                        .decode_without_bom_handling(
                            b.get(3..(3 + cch).min(b.len())).unwrap_or(&[]),
                        )
                        .0
                        .into_owned()
                };
                book.formats.insert(id, custom_date_kind(&code));
            }
            0x00E0 => {
                if book.xfs.len() < 1 << 16 {
                    book.xfs.push(le::u16(b, 2).unwrap_or(0));
                }
            }
            _ => {}
        }
    }
    Ok(book)
}

fn read_sheet(
    d: &[u8],
    start: usize,
    book: &Book,
    cells: &mut Vec<(u32, u32, String)>,
    budget: &mut usize,
) {
    let Some(bof) = record(d, start) else {
        return;
    };
    if bof.typ != BOF {
        return;
    }
    let mut depth = 1u32;
    let mut off = start + 4 + bof.body.len();
    let mut pending_formula: Option<(u32, u32)> = None;
    let mut push = |cells: &mut Vec<(u32, u32, String)>, r: u16, c: u16, s: String| {
        if *budget == 0 || s.trim().is_empty() {
            return;
        }
        *budget = budget.saturating_sub(s.len());
        cells.push((u32::from(r), u32::from(c), s));
    };
    while let Some(rec) = record(d, off) {
        off = rec.offset + 4 + rec.body.len();
        let b = rec.body;
        match rec.typ {
            BOF => depth += 1,
            EOF => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ if depth > 1 => {}
            0x00FD => {
                if let (Some(r), Some(c), Some(i)) = (le::u16(b, 0), le::u16(b, 2), le::u32(b, 6)) {
                    let s = book.sst.get(i as usize).cloned().unwrap_or_default();
                    push(cells, r, c, s);
                }
            }
            0x0203 => {
                if let (Some(r), Some(c), Some(xf), Some(v)) =
                    (le::u16(b, 0), le::u16(b, 2), le::u16(b, 4), le::f64(b, 6))
                {
                    push(cells, r, c, book.number(xf, v));
                }
            }
            0x027E => {
                if let (Some(r), Some(c), Some(xf), Some(rk)) =
                    (le::u16(b, 0), le::u16(b, 2), le::u16(b, 4), le::u32(b, 6))
                {
                    push(cells, r, c, book.number(xf, rk_value(rk)));
                }
            }
            0x00BD => {
                if let (Some(r), Some(c0)) = (le::u16(b, 0), le::u16(b, 2)) {
                    let n = b.len().saturating_sub(6) / 6;
                    for k in 0..n {
                        if let (Some(xf), Some(rk)) = (le::u16(b, 4 + 6 * k), le::u32(b, 6 + 6 * k))
                        {
                            push(
                                cells,
                                r,
                                c0.saturating_add(k as u16),
                                book.number(xf, rk_value(rk)),
                            );
                        }
                    }
                }
            }
            0x0006 | 0x0406 => {
                let (Some(r), Some(c), Some(xf)) = (le::u16(b, 0), le::u16(b, 2), le::u16(b, 4))
                else {
                    continue;
                };
                let Some(val) = b.get(6..14) else {
                    continue;
                };
                if val[6] == 0xFF && val[7] == 0xFF {
                    match val[0] {
                        0 => pending_formula = Some((u32::from(r), u32::from(c))),
                        1 => push(
                            cells,
                            r,
                            c,
                            if val[2] != 0 { "TRUE" } else { "FALSE" }.to_owned(),
                        ),
                        2 => push(cells, r, c, error_text(val[2]).to_owned()),
                        _ => {}
                    }
                } else {
                    let v = f64::from_le_bytes([
                        val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
                    ]);
                    push(cells, r, c, book.number(xf, v));
                }
            }
            0x0207 => {
                if let Some((r, c)) = pending_formula.take() {
                    let s = unicode_string(b, 0, book.biff8, book.enc).unwrap_or_default();
                    push(cells, r as u16, c as u16, s);
                }
            }
            0x0205 => {
                if let (Some(r), Some(c), Some(&v), Some(&e)) =
                    (le::u16(b, 0), le::u16(b, 2), b.get(6), b.get(7))
                {
                    let s = if e != 0 {
                        error_text(v).to_owned()
                    } else if v != 0 {
                        "TRUE".to_owned()
                    } else {
                        "FALSE".to_owned()
                    };
                    push(cells, r, c, s);
                }
            }
            0x0204 | 0x00D6 => {
                if let (Some(r), Some(c)) = (le::u16(b, 0), le::u16(b, 2)) {
                    let s = unicode_string(b, 6, book.biff8, book.enc).unwrap_or_default();
                    push(cells, r, c, s);
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn extract(cfb: &Cfb<'_>, opts: &Options) -> Result<Extracted> {
    let d = cfb
        .read("Workbook")
        .or_else(|| cfb.read("Book"))
        .ok_or_else(|| Error::Malformed("XLS: no Workbook stream".into()))?;
    let book = read_globals(&d, opts.max_bytes)?;
    let mut grid = Grid::new(opts.max_bytes);
    let mut budget = opts.max_bytes.saturating_mul(2).max(1024);
    for (i, (name, pos, dt)) in book.sheets.iter().enumerate() {
        if *dt != 0 {
            continue;
        }
        let mut cells = Vec::new();
        read_sheet(&d, *pos, &book, &mut cells, &mut budget);
        cells.sort_by_key(|&(r, c, _)| (r, c));
        grid.begin_sheet(i as u32, name);
        for (r, c, s) in &cells {
            grid.cell(*r, *c, s);
        }
        if grid.is_full() {
            break;
        }
        if budget == 0 {
            grid.mark_truncated();
            break;
        }
    }
    Ok(grid.finish(cfb.summary_title()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rk_numbers() {
        assert_eq!(rk_value((1234 << 2) | 2), 1234.0);
        assert_eq!(rk_value((1234 << 2) | 3), 12.34);
        let bits = 3.5f64.to_bits();
        assert_eq!(rk_value((bits >> 32) as u32), 3.5);
    }

    #[test]
    fn sst_across_continue() {
        // Two strings; the second switches from 8-bit to 16-bit characters
        // in the CONTINUE record.
        let first: Vec<u8> = [
            &2u32.to_le_bytes()[..],
            &2u32.to_le_bytes(),
            &[2, 0, 0],
            b"ab",
            &[4, 0, 0],
            b"cd",
        ]
        .concat();
        let cont: Vec<u8> = [
            &[1u8][..],
            &"éf"
                .encode_utf16()
                .flat_map(|u| u.to_le_bytes())
                .collect::<Vec<_>>(),
        ]
        .concat();
        let s = read_sst(vec![&first, &cont], 1 << 20);
        assert_eq!(s, vec!["ab".to_owned(), "cdéf".to_owned()]);
    }
}
