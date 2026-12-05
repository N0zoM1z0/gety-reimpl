//! SpreadsheetML (XLSX, XLSM, templates).

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::{Read, Seek};

use quick_xml::events::Event;

use crate::error::Result;
use crate::package::Package;
use crate::sheet::{
    DateKind, Grid, builtin_date_kind, custom_date_kind, format_number, format_serial,
};
use crate::{Extracted, Options, xml};

/// Shared strings packed into one buffer.
#[derive(Default)]
struct Strings {
    buf: String,
    spans: Vec<(u32, u32)>,
}

impl Strings {
    fn get(&self, i: usize) -> &str {
        match self.spans.get(i) {
            Some(&(s, e)) => self.buf.get(s as usize..e as usize).unwrap_or(""),
            None => "",
        }
    }
}

/// Decodes OOXML `_xHHHH_` escapes (e.g. `_x000D_`).
pub(crate) fn decode_x_escapes(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.contains("_x") {
        return std::borrow::Cow::Borrowed(s);
    }
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut last = 0;
    while i + 7 <= b.len() {
        if b[i] == b'_'
            && b[i + 1] == b'x'
            && b[i + 6] == b'_'
            && b[i + 2..i + 6].iter().all(u8::is_ascii_hexdigit)
        {
            let v = u32::from_str_radix(&s[i + 2..i + 6], 16).unwrap_or(0xfffd);
            out.push_str(&s[last..i]);
            if let Some(c) = char::from_u32(v) {
                out.push(c);
            }
            i += 7;
            last = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&s[last..]);
    std::borrow::Cow::Owned(out)
}

fn read_strings<R: Read + Seek>(pkg: &mut Package<R>, part: &str, cap: usize) -> Result<Strings> {
    let mut st = Strings::default();
    let Some(mut rd) = pkg.xml(part)? else {
        return Ok(st);
    };
    let mut buf = Vec::new();
    let (mut in_si, mut in_t, mut skip) = (false, false, 0u32);
    let mut cur = String::new();
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        match &ev {
            Event::Start(e) => {
                if skip > 0 {
                    skip += 1;
                    continue;
                }
                match xml::local(e.name().as_ref()) {
                    b"si" => {
                        in_si = true;
                        cur.clear();
                    }
                    b"t" if in_si => in_t = true,
                    b"rPh" | b"phoneticPr" => skip = 1,
                    _ => {}
                }
            }
            Event::Empty(e) if xml::local(e.name().as_ref()) == b"si" => {
                st.spans.push((st.buf.len() as u32, st.buf.len() as u32));
            }
            Event::End(e) => {
                if skip > 0 {
                    skip -= 1;
                    continue;
                }
                match xml::local(e.name().as_ref()) {
                    b"t" => in_t = false,
                    b"si" if in_si => {
                        in_si = false;
                        let start = st.buf.len();
                        if start + cur.len() < u32::MAX as usize && start < cap.saturating_mul(4) {
                            st.buf.push_str(&decode_x_escapes(&cur));
                        }
                        st.spans.push((start as u32, st.buf.len() as u32));
                    }
                    _ => {}
                }
            }
            ev if in_t && skip == 0 => {
                if let Some(t) = xml::event_text(ev) {
                    cur.push_str(&t);
                }
            }
            _ => {}
        }
    }
    Ok(st)
}

/// Date kind per cell style (`cellXfs` index).
fn read_styles<R: Read + Seek>(pkg: &mut Package<R>, part: &str) -> Result<Vec<Option<DateKind>>> {
    let mut out = Vec::new();
    let Some(mut rd) = pkg.xml(part)? else {
        return Ok(out);
    };
    let mut custom: HashMap<u32, Option<DateKind>> = HashMap::new();
    let mut buf = Vec::new();
    let mut in_xfs = false;
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        match &ev {
            Event::Start(e) | Event::Empty(e) => match xml::local(e.name().as_ref()) {
                b"numFmt" => {
                    let id = xml::attr(e, b"numFmtId").and_then(|v| v.parse().ok());
                    if let (Some(id), Some(code)) = (id, xml::attr(e, b"formatCode")) {
                        custom.insert(id, custom_date_kind(&code));
                    }
                }
                b"cellXfs" => in_xfs = matches!(ev, Event::Start(_)),
                b"xf" if in_xfs => {
                    let id: u32 = xml::attr(e, b"numFmtId")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    let kind = match custom.get(&id) {
                        Some(k) => *k,
                        None => builtin_date_kind(id),
                    };
                    if out.len() < 1 << 20 {
                        out.push(kind);
                    }
                }
                _ => {}
            },
            Event::End(e) if xml::local(e.name().as_ref()) == b"cellXfs" => in_xfs = false,
            _ => {}
        }
    }
    Ok(out)
}

/// `"AB12"` → (row 11, column 27), both 0-based.
#[cfg(test)]
fn parse_ref(r: &str) -> Option<(u32, u32)> {
    parse_ref_bytes(r.as_bytes())
}

fn parse_ref_bytes(b: &[u8]) -> Option<(u32, u32)> {
    let mut i = 0;
    let mut col: u32 = 0;
    while i < b.len() && b[i].is_ascii_alphabetic() {
        col = col
            .checked_mul(26)?
            .checked_add(u32::from(b[i].to_ascii_uppercase() - b'A') + 1)?;
        i += 1;
    }
    if i == 0 || i == b.len() {
        return None;
    }
    let row = parse_u32(&b[i..])?;
    Some((row.checked_sub(1)?, col - 1))
}

fn parse_u32(b: &[u8]) -> Option<u32> {
    if b.is_empty() || b.len() > 10 {
        return None;
    }
    let mut v: u32 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add(u32::from(c - b'0'))?;
    }
    Some(v)
}

/// A plain decimal (`-12.5`, `42`) with at most 15 significant digits is
/// already in its displayed form; anything else goes through `format_number`.
fn plain_decimal(s: &str) -> bool {
    let b = s.as_bytes();
    let digits = b.strip_prefix(b"-").unwrap_or(b);
    if digits.is_empty() || digits.len() > 17 || s == "-0" {
        return false;
    }
    let (int, frac) = match digits.iter().position(|&c| c == b'.') {
        Some(p) => (&digits[..p], Some(&digits[p + 1..])),
        None => (digits, None),
    };
    if int.is_empty() || !int.iter().all(u8::is_ascii_digit) || (int.len() > 1 && int[0] == b'0') {
        return false;
    }
    let significant = match frac {
        Some(f) => {
            if f.is_empty() || !f.iter().all(u8::is_ascii_digit) || f.last() == Some(&b'0') {
                return false;
            }
            if int == b"0" {
                f.iter().skip_while(|&&c| c == b'0').count()
            } else {
                int.len() + f.len()
            }
        }
        None => int.len(),
    };
    significant <= 15
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CellType {
    Number,
    Shared,
    Inline,
    Str,
    Bool,
}

fn cell_type(t: &[u8]) -> CellType {
    match t {
        b"s" => CellType::Shared,
        b"inlineStr" => CellType::Inline,
        b"b" => CellType::Bool,
        b"str" | b"e" | b"d" => CellType::Str,
        _ => CellType::Number,
    }
}

struct Ctx<'a> {
    strings: &'a Strings,
    styles: &'a [Option<DateKind>],
    date1904: bool,
}

fn cell_text<'a>(
    ctx: &'a Ctx<'_>,
    t: CellType,
    style: usize,
    value: &'a str,
    inline: &'a str,
) -> Cow<'a, str> {
    match t {
        CellType::Shared => parse_u32(value.trim().as_bytes()).map_or(Cow::Borrowed(""), |i| {
            Cow::Borrowed(ctx.strings.get(i as usize))
        }),
        CellType::Inline => decode_x_escapes(inline),
        CellType::Str => decode_x_escapes(value),
        CellType::Bool => match value.trim() {
            "1" | "true" => Cow::Borrowed("TRUE"),
            "0" | "false" => Cow::Borrowed("FALSE"),
            v => Cow::Borrowed(v),
        },
        CellType::Number => {
            let v = value.trim();
            let date = ctx.styles.get(style).copied().flatten();
            if date.is_none() && plain_decimal(v) {
                return Cow::Borrowed(v);
            }
            match v.parse::<f64>() {
                Ok(n) => Cow::Owned(match date {
                    Some(kind) => {
                        format_serial(n, kind, ctx.date1904).unwrap_or_else(|| format_number(n))
                    }
                    None => format_number(n),
                }),
                Err(_) => Cow::Borrowed(v),
            }
        }
    }
}

fn read_sheet<R: Read + Seek>(
    pkg: &mut Package<R>,
    part: &str,
    ctx: &Ctx<'_>,
    grid: &mut Grid,
) -> Result<()> {
    let Some(mut rd) = pkg.xml(part)? else {
        return Ok(());
    };
    let mut buf = Vec::new();
    let mut row: u32 = 0;
    let mut next_row: u32 = 0;
    let mut col: u32 = 0;
    let mut next_col: u32 = 0;
    let (mut t, mut style) = (CellType::Number, 0usize);
    let (mut value, mut inline) = (String::new(), String::new());
    let (mut in_v, mut in_is_t, mut in_cell, mut skip) = (false, false, false, 0u32);
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        match &ev {
            Event::Start(e) | Event::Empty(e) => {
                let empty = matches!(ev, Event::Empty(_));
                if skip > 0 {
                    if !empty {
                        skip += 1;
                    }
                    continue;
                }
                match xml::local(e.name().as_ref()) {
                    b"row" => {
                        row = xml::attr(e, b"r")
                            .and_then(|v| parse_u32(v.as_bytes()))
                            .and_then(|r| r.checked_sub(1))
                            .unwrap_or(next_row);
                        next_row = row.saturating_add(1);
                        next_col = 0;
                        if grid.is_full() {
                            break;
                        }
                    }
                    b"c" => {
                        // Hot path: read r/t/s straight from the raw attributes.
                        let mut pos = None;
                        t = CellType::Number;
                        style = 0;
                        for a in e.attributes().with_checks(false).flatten() {
                            match xml::local(a.key.as_ref()) {
                                b"r" => pos = parse_ref_bytes(&a.value),
                                b"t" => t = cell_type(&a.value),
                                b"s" => style = parse_u32(&a.value).unwrap_or(0) as usize,
                                _ => {}
                            }
                        }
                        if let Some((r, c)) = pos {
                            row = r;
                            col = c;
                        } else {
                            col = next_col;
                        }
                        next_col = col.saturating_add(1);
                        value.clear();
                        inline.clear();
                        in_cell = !empty;
                    }
                    b"v" if in_cell && !empty => in_v = true,
                    b"t" if in_cell && !empty => in_is_t = true,
                    b"f" | b"rPh" | b"extLst" if !empty => skip = 1,
                    _ => {}
                }
            }
            Event::End(e) => {
                if skip > 0 {
                    skip -= 1;
                    continue;
                }
                match xml::local(e.name().as_ref()) {
                    b"v" => in_v = false,
                    b"t" => in_is_t = false,
                    b"c" if in_cell => {
                        in_cell = false;
                        let text = cell_text(ctx, t, style, &value, &inline);
                        grid.cell(row, col, &text);
                    }
                    _ => {}
                }
            }
            ev => {
                if skip == 0 && (in_v || in_is_t) {
                    if let Some(s) = xml::event_text(ev) {
                        let dst = if in_v { &mut value } else { &mut inline };
                        if dst.len() < 1 << 20 {
                            dst.push_str(&s);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn extract<R: Read + Seek>(pkg: &mut Package<R>, opts: &Options) -> Result<Extracted> {
    let wb = pkg
        .root_target("/officeDocument")?
        .unwrap_or_else(|| "xl/workbook.xml".to_owned());
    let mut sheets: Vec<(String, String)> = Vec::new();
    let mut date1904 = false;
    if let Some(mut rd) = pkg.xml(&wb)? {
        let mut buf = Vec::new();
        while let Some(ev) = xml::next(&mut rd, &mut buf)? {
            if let Event::Start(e) | Event::Empty(e) = &ev {
                match xml::local(e.name().as_ref()) {
                    b"sheet" => {
                        let name = xml::attr(e, b"name").unwrap_or_default();
                        let rid = xml::attr(e, b"id").unwrap_or_default();
                        sheets.push((name, rid));
                    }
                    b"workbookPr" => {
                        date1904 =
                            xml::attr(e, b"date1904").is_some_and(|v| v == "1" || v == "true");
                    }
                    _ => {}
                }
            }
        }
    }
    let rels = pkg.rels(&wb)?;
    let find_rel = |suffix: &str, default: &str| {
        rels.iter()
            .find(|r| r.typ.ends_with(suffix))
            .map_or_else(|| default.to_owned(), |r| r.target.clone())
    };
    let sst_part = find_rel("/sharedStrings", "xl/sharedStrings.xml");
    let styles_part = find_rel("/styles", "xl/styles.xml");
    let strings = read_strings(pkg, &sst_part, opts.max_bytes)?;
    let styles = read_styles(pkg, &styles_part)?;
    let ctx = Ctx {
        strings: &strings,
        styles: &styles,
        date1904,
    };
    let mut grid = Grid::new(opts.max_bytes);
    if sheets.is_empty() {
        // No workbook part: fall back to the worksheets present.
        let mut names: Vec<String> = pkg
            .names()
            .into_iter()
            .filter(|n| n.starts_with("xl/worksheets/") && n.ends_with(".xml"))
            .collect();
        names.sort_by_key(|n| {
            n.trim_start_matches("xl/worksheets/sheet")
                .trim_end_matches(".xml")
                .parse::<u32>()
                .unwrap_or(u32::MAX)
        });
        for n in names {
            let label = n
                .trim_start_matches("xl/worksheets/")
                .trim_end_matches(".xml")
                .to_owned();
            sheets.push((label, format!("\0{n}")));
        }
    }
    for (i, (name, rid)) in sheets.iter().enumerate() {
        let target = match rid.strip_prefix('\0') {
            Some(direct) => Some(direct.to_owned()),
            None => rels
                .iter()
                .find(|r| {
                    &r.id == rid
                        && !r.typ.ends_with("/chartsheet")
                        && !r.typ.ends_with("/dialogsheet")
                })
                .map(|r| r.target.clone()),
        };
        let Some(target) = target else {
            continue;
        };
        grid.begin_sheet(i as u32, name);
        read_sheet(pkg, &target, &ctx, &mut grid)?;
        if grid.is_full() {
            break;
        }
    }
    let title = pkg.core_title()?;
    Ok(grid.finish(title))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refs() {
        assert_eq!(parse_ref("A1"), Some((0, 0)));
        assert_eq!(parse_ref("AB12"), Some((11, 27)));
        assert_eq!(parse_ref("XFD1048576"), Some((1_048_575, 16_383)));
        assert_eq!(parse_ref("A0"), None);
        assert_eq!(parse_ref("12"), None);
        assert_eq!(parse_ref("ZZZZZZZZZZ1"), None);
    }

    #[test]
    fn plain_decimals() {
        for ok in [
            "0",
            "42",
            "-7",
            "1234.5",
            "0.000123",
            "-0.5",
            "123456789012345",
        ] {
            assert!(plain_decimal(ok), "{ok}");
        }
        for no in [
            "",
            "-",
            "-0",
            "007",
            "1.50",
            "1.",
            ".5",
            "1e5",
            "0.30000000000000004",
            "1234567890123456",
            "+1",
            "1,5",
        ] {
            assert!(!plain_decimal(no), "{no}");
        }
    }

    #[test]
    fn x_escapes() {
        assert_eq!(decode_x_escapes("a_x000D_b_x0041_ _xZZ_"), "a\rbA _xZZ_");
    }
}
