//! WordprocessingML (DOCX, DOCM, templates) to Markdown.
//!
//! `word/document.xml` is streamed once. Paragraph properties come first in
//! a paragraph, so the paragraph's heading level and list membership are
//! known when it ends. Styles (`styles.xml`) resolve headings from style
//! names (`heading N`, `Title`) or outline levels through `basedOn` chains;
//! `numbering.xml` decides bullets versus ordered markers and start values.

use std::collections::HashMap;
use std::io::{Read, Seek};

use quick_xml::events::{BytesStart, Event};

use crate::error::Result;
use crate::md::{BlockKind, BlockStyle, Inline, Md, Saved};
use crate::package::{Package, XmlReader};
use crate::{Extracted, Kind, Options, xml};

#[derive(Default, Debug)]
struct StyleInfo {
    name: String,
    based_on: Option<String>,
    outline: Option<u8>,
    num: Option<(u32, u8)>,
}

#[derive(Default)]
struct Styles {
    map: HashMap<String, StyleInfo>,
}

impl Styles {
    fn heading(&self, id: &str) -> Option<u8> {
        let mut cur = id.to_owned();
        for _ in 0..16 {
            let Some(s) = self.map.get(&cur) else {
                return heading_from_name(&cur.to_ascii_lowercase());
            };
            if let Some(level) = heading_from_name(&s.name) {
                return Some(level);
            }
            if let Some(o) = s.outline {
                return (o < 6).then_some(o + 1);
            }
            cur = s.based_on.clone()?;
        }
        None
    }

    fn num(&self, id: &str) -> Option<(u32, u8)> {
        let mut cur = id;
        for _ in 0..16 {
            let s = self.map.get(cur)?;
            if s.num.is_some() {
                return s.num;
            }
            cur = s.based_on.as_deref()?;
        }
        None
    }
}

/// `heading 3` → 3, `title` → 1 (built-in names are English in styles.xml).
fn heading_from_name(name: &str) -> Option<u8> {
    let n = name.trim();
    if n == "title" {
        return Some(1);
    }
    let rest = n.strip_prefix("heading")?.trim();
    let level: u8 = rest.parse().ok()?;
    (1..=9).contains(&level).then_some(level.min(6))
}

fn read_styles<R: Read + Seek>(pkg: &mut Package<R>, part: &str) -> Result<Styles> {
    let mut styles = Styles::default();
    let Some(mut rd) = pkg.xml(part)? else {
        return Ok(styles);
    };
    let mut buf = Vec::new();
    let mut cur: Option<(String, StyleInfo)> = None;
    let mut in_rpr = 0u32;
    let mut num_id: Option<u32> = None;
    let mut ilvl: u8 = 0;
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        match &ev {
            Event::Start(e) | Event::Empty(e) => {
                let start = matches!(ev, Event::Start(_));
                match xml::local(e.name().as_ref()) {
                    b"style" if start => {
                        let id = xml::attr(e, b"styleId").unwrap_or_default();
                        cur = Some((id, StyleInfo::default()));
                        num_id = None;
                        ilvl = 0;
                    }
                    b"rPr" | b"tblPr" | b"tcPr" | b"trPr" if start => in_rpr += 1,
                    _ if in_rpr > 0 => {}
                    b"name" => {
                        if let Some((_, s)) = cur.as_mut() {
                            s.name = xml::attr(e, b"val")
                                .unwrap_or_default()
                                .to_ascii_lowercase();
                        }
                    }
                    b"basedOn" => {
                        if let Some((_, s)) = cur.as_mut() {
                            s.based_on = xml::attr(e, b"val");
                        }
                    }
                    b"outlineLvl" => {
                        if let Some((_, s)) = cur.as_mut() {
                            s.outline = xml::attr(e, b"val").and_then(|v| v.parse().ok());
                        }
                    }
                    b"numId" => num_id = xml::attr(e, b"val").and_then(|v| v.parse().ok()),
                    b"ilvl" => {
                        ilvl = xml::attr(e, b"val")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(0)
                    }
                    _ => {}
                }
            }
            Event::End(e) => match xml::local(e.name().as_ref()) {
                b"rPr" | b"tblPr" | b"tcPr" | b"trPr" => in_rpr = in_rpr.saturating_sub(1),
                b"style" => {
                    if let Some((id, mut s)) = cur.take() {
                        s.num = num_id.map(|n| (n, ilvl.min(8)));
                        if styles.map.len() < 100_000 {
                            styles.map.insert(id, s);
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
    Ok(styles)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NumFmt {
    Bullet,
    Ordered,
    Plain,
}

#[derive(Default)]
struct Numbering {
    /// numId → (abstractNumId, start overrides per level)
    nums: HashMap<u32, (u32, HashMap<u8, u32>)>,
    /// abstractNumId → level → (format, start)
    abstracts: HashMap<u32, HashMap<u8, (NumFmt, u32)>>,
}

impl Numbering {
    fn level(&self, num_id: u32, ilvl: u8) -> (NumFmt, u32) {
        let Some((abs, overrides)) = self.nums.get(&num_id) else {
            return (NumFmt::Bullet, 1);
        };
        let (fmt, start) = self
            .abstracts
            .get(abs)
            .and_then(|a| a.get(&ilvl))
            .copied()
            .unwrap_or((NumFmt::Bullet, 1));
        (fmt, overrides.get(&ilvl).copied().unwrap_or(start))
    }
}

fn read_numbering<R: Read + Seek>(pkg: &mut Package<R>, part: &str) -> Result<Numbering> {
    let mut nb = Numbering::default();
    let Some(mut rd) = pkg.xml(part)? else {
        return Ok(nb);
    };
    let mut buf = Vec::new();
    let mut abs: Option<u32> = None;
    let mut lvl: Option<(u8, NumFmt, u32)> = None;
    let mut num: Option<u32> = None;
    let mut override_lvl: Option<u8> = None;
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        match &ev {
            Event::Start(e) | Event::Empty(e) => {
                let val = |e: &BytesStart<'_>| xml::attr(e, b"val");
                match xml::local(e.name().as_ref()) {
                    b"abstractNum" => {
                        abs = xml::attr(e, b"abstractNumId").and_then(|v| v.parse().ok())
                    }
                    b"lvl" if abs.is_some() => {
                        let i = xml::attr(e, b"ilvl")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(0u8);
                        lvl = Some((i.min(8), NumFmt::Ordered, 1));
                    }
                    b"start" => {
                        if let (Some(l), Some(v)) =
                            (lvl.as_mut(), val(e).and_then(|v| v.parse().ok()))
                        {
                            l.2 = v;
                        }
                    }
                    b"numFmt" => {
                        if let Some(l) = lvl.as_mut() {
                            l.1 = match val(e).as_deref() {
                                Some("bullet") => NumFmt::Bullet,
                                Some("none") => NumFmt::Plain,
                                _ => NumFmt::Ordered,
                            };
                        }
                    }
                    b"num" => {
                        num = xml::attr(e, b"numId").and_then(|v| v.parse().ok());
                        if let Some(n) = num {
                            nb.nums.entry(n).or_insert((u32::MAX, HashMap::new()));
                        }
                    }
                    b"abstractNumId" => {
                        if let (Some(n), Some(a)) = (num, val(e).and_then(|v| v.parse().ok())) {
                            if let Some(entry) = nb.nums.get_mut(&n) {
                                entry.0 = a;
                            }
                        }
                    }
                    b"lvlOverride" => {
                        override_lvl = xml::attr(e, b"ilvl").and_then(|v| v.parse().ok())
                    }
                    b"startOverride" => {
                        if let (Some(n), Some(l), Some(v)) =
                            (num, override_lvl, val(e).and_then(|v| v.parse().ok()))
                        {
                            if let Some(entry) = nb.nums.get_mut(&n) {
                                entry.1.insert(l, v);
                            }
                        }
                    }
                    _ => {}
                }
            }
            Event::End(e) => match xml::local(e.name().as_ref()) {
                b"lvl" => {
                    if let (Some(a), Some((i, f, s))) = (abs, lvl.take()) {
                        nb.abstracts.entry(a).or_default().insert(i, (f, s));
                    }
                }
                b"abstractNum" => abs = None,
                b"num" => num = None,
                b"lvlOverride" => override_lvl = None,
                _ => {}
            },
            _ => {}
        }
        if nb.nums.len() > 100_000 {
            break;
        }
    }
    Ok(nb)
}

#[derive(Default, Clone, Debug)]
struct ParaProps {
    style: Option<String>,
    num_id: Option<u32>,
    ilvl: Option<u8>,
    outline: Option<u8>,
}

struct Field {
    instr: String,
    result: bool,
    link: bool,
}

/// `HYPERLINK "url" \o "tip"` → url; internal (`\l` only) links → None.
pub(crate) fn hyperlink_target(instr: &str) -> Option<String> {
    let s = instr.trim_start();
    if s.len() < 9 || !s[..9].eq_ignore_ascii_case("HYPERLINK") {
        return None;
    }
    let mut rest = s[9..].trim_start();
    let mut skip_arg = false;
    while !rest.is_empty() {
        let (tok, after) = if let Some(r) = rest.strip_prefix('"') {
            match r.find('"') {
                Some(e) => (&r[..e], &r[e + 1..]),
                None => (r, ""),
            }
        } else {
            let e = rest.find(char::is_whitespace).unwrap_or(rest.len());
            (&rest[..e], &rest[e..])
        };
        rest = after.trim_start();
        if tok.starts_with('\\') && !tok.starts_with("\\\\") {
            skip_arg = matches!(tok, "\\l" | "\\o" | "\\t" | "\\m");
            continue;
        }
        if skip_arg {
            skip_arg = false;
            continue;
        }
        if !tok.is_empty() {
            return Some(tok.replace("\\\\", "\\"));
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NoteKind {
    Body,
    Footnote,
    Endnote,
}

struct Conv<'a> {
    md: &'a mut Md,
    styles: &'a Styles,
    numbering: &'a Numbering,
    links: &'a HashMap<String, String>,
    mode: NoteKind,
    skip: u32,
    in_ppr: bool,
    in_tcpr: bool,
    in_t: bool,
    in_instr: bool,
    para: ParaProps,
    para_stack: Vec<ParaProps>,
    saved: Vec<Saved>,
    fields: Vec<Field>,
    fld_simple: Vec<bool>,
    counters: HashMap<u32, [Option<u32>; 9]>,
    run: Vec<(u8, usize)>,
    note_label: Option<String>,
    note_first: bool,
}

/// Elements whose whole subtree carries no document text.
fn skipped(name: &[u8]) -> bool {
    matches!(
        name,
        b"rPr"
            | b"tblPr"
            | b"tblGrid"
            | b"trPr"
            | b"sectPr"
            | b"sdtPr"
            | b"sdtEndPr"
            | b"delText"
            | b"del"
            | b"moveFrom"
            | b"Fallback"
            | b"rt"
            | b"fldData"
            | b"docPr"
            | b"cNvGraphicFramePr"
            | b"tblPrEx"
            | b"customXmlPr"
            | b"smartTagPr"
            | b"pPrChange"
            | b"rPrChange"
            | b"bookmarkStart"
            | b"commentReference"
            | b"annotationRef"
            | b"chart"
            | b"blipFill"
    )
}

impl Conv<'_> {
    fn suppressed(&self) -> bool {
        self.fields.iter().any(|f| !f.result)
    }

    fn start(&mut self, e: &BytesStart<'_>, empty: bool) {
        let qname = e.name();
        let name = xml::local(qname.as_ref());
        if self.skip > 0 {
            if !empty {
                self.skip += 1;
            }
            return;
        }
        if self.in_ppr {
            match name {
                b"pStyle" => self.para.style = xml::attr(e, b"val"),
                b"numId" => self.para.num_id = xml::attr(e, b"val").and_then(|v| v.parse().ok()),
                b"ilvl" => self.para.ilvl = xml::attr(e, b"val").and_then(|v| v.parse().ok()),
                b"outlineLvl" => {
                    self.para.outline = xml::attr(e, b"val").and_then(|v| v.parse().ok())
                }
                _ if !empty && name != b"numPr" => self.skip = 1,
                _ => {}
            }
            return;
        }
        if self.in_tcpr {
            if name == b"gridSpan" {
                let span = xml::attr(e, b"val")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1);
                self.md.cell_span(span);
            }
            return;
        }
        if skipped(name) {
            if !empty {
                self.skip = 1;
            }
            return;
        }
        match name {
            b"pPr" if !empty => self.in_ppr = true,
            b"tcPr" if !empty => self.in_tcpr = true,
            b"p" if !empty => {
                if self.para_stack.len() < 64 {
                    self.para_stack.push(std::mem::take(&mut self.para));
                }
            }
            b"t" if !empty => self.in_t = true,
            b"instrText" if !empty => self.in_instr = true,
            b"tab" | b"ptab" => {
                if !self.suppressed() {
                    self.md.tab();
                }
            }
            b"br" | b"cr" => {
                if !self.suppressed() {
                    self.md.line_break();
                }
            }
            b"noBreakHyphen" => {
                if !self.suppressed() {
                    self.md.text_raw("-");
                }
            }
            b"sym" => {
                let ch = xml::attr(e, b"char")
                    .and_then(|c| u32::from_str_radix(&c, 16).ok())
                    .filter(|c| !(0xF000..=0xF0FF).contains(c))
                    .and_then(char::from_u32);
                if let Some(ch) = ch {
                    self.md.text_raw(ch.encode_utf8(&mut [0u8; 4]));
                }
            }
            b"fldChar" => match xml::attr(e, b"fldCharType").as_deref() {
                Some("begin") => {
                    if self.fields.len() < 64 {
                        self.fields.push(Field {
                            instr: String::new(),
                            result: false,
                            link: false,
                        });
                    }
                }
                Some("separate") => {
                    let outer_ok = self.fields.len() < 2
                        || self.fields[..self.fields.len() - 1]
                            .iter()
                            .all(|f| f.result);
                    if let Some(f) = self.fields.last_mut() {
                        f.result = true;
                        if outer_ok {
                            if let Some(url) = hyperlink_target(&f.instr) {
                                f.link = true;
                                self.md.open(Inline::Link, Some(url));
                            }
                        }
                    }
                }
                Some("end") => {
                    if let Some(f) = self.fields.pop() {
                        if f.link {
                            self.md.close(Inline::Link);
                        }
                    }
                }
                _ => {}
            },
            b"fldSimple" if !empty => {
                let url = xml::attr(e, b"instr").and_then(|i| hyperlink_target(&i));
                let opened = url.is_some();
                if opened {
                    self.md.open(Inline::Link, url);
                }
                self.fld_simple.push(opened);
            }
            b"hyperlink" if !empty => {
                let url = xml::attr_q(e, b"r:id")
                    .or_else(|| xml::attr(e, b"id"))
                    .and_then(|id| self.links.get(&id).cloned());
                self.md.open(Inline::Link, url);
            }
            b"footnoteReference" => {
                if let Some(id) = xml::attr(e, b"id") {
                    self.md.text_raw(&format!("[^{id}]"));
                }
            }
            b"endnoteReference" => {
                if let Some(id) = xml::attr(e, b"id") {
                    self.md.text_raw(&format!("[^e{id}]"));
                }
            }
            b"tbl" if !empty => {
                self.md.table_start();
            }
            b"tr" if !empty => self.md.row_start(),
            b"tc" if !empty => self.md.cell_start(1),
            b"txbxContent" if !empty => {
                if self.saved.len() < 16 {
                    self.saved.push(self.md.push_context());
                    self.para_stack.push(std::mem::take(&mut self.para));
                } else {
                    self.skip = 1;
                }
            }
            b"footnote" | b"endnote" if !empty && self.mode != NoteKind::Body => {
                if xml::attr(e, b"type").is_some_and(|t| t != "normal") {
                    self.skip = 1;
                    return;
                }
                let id = xml::attr(e, b"id").unwrap_or_default();
                self.note_label = Some(match self.mode {
                    NoteKind::Endnote => format!("[^e{id}]: "),
                    _ => format!("[^{id}]: "),
                });
                self.note_first = true;
            }
            _ => {}
        }
    }

    fn end(&mut self, name: &[u8]) {
        if self.skip > 0 {
            self.skip -= 1;
            return;
        }
        match name {
            b"pPr" => self.in_ppr = false,
            b"tcPr" => self.in_tcpr = false,
            b"t" => self.in_t = false,
            b"instrText" => self.in_instr = false,
            b"p" => {
                self.end_paragraph();
                self.para = self.para_stack.pop().unwrap_or_default();
            }
            b"hyperlink" => self.md.close(Inline::Link),
            b"fldSimple" => {
                if self.fld_simple.pop() == Some(true) {
                    self.md.close(Inline::Link);
                }
            }
            b"tc" => self.md.cell_end(),
            b"tr" => self.md.row_end(),
            b"tbl" => self.md.table_end(&BlockStyle::PARA),
            b"txbxContent" => {
                if let Some(s) = self.saved.pop() {
                    self.md.pop_context(s);
                }
                self.para = self.para_stack.pop().unwrap_or_default();
            }
            b"footnote" | b"endnote" => self.note_label = None,
            _ => {}
        }
    }

    fn text(&mut self, t: &str) {
        if self.skip > 0 {
            return;
        }
        if self.in_instr {
            if let Some(f) = self.fields.last_mut() {
                if f.instr.len() < 4096 {
                    f.instr.push_str(t);
                }
            }
            return;
        }
        if self.in_t && !self.suppressed() {
            self.md.text_raw(t);
        }
    }

    fn end_paragraph(&mut self) {
        let p = std::mem::take(&mut self.para);
        if let Some(label) = self.note_label.clone() {
            let first = if self.note_first {
                label
            } else {
                "    ".to_owned()
            };
            let style = BlockStyle {
                first: &first,
                rest: "    ",
                kind: BlockKind::Para,
            };
            if self.md.end_block(&style) {
                self.note_first = false;
            }
            return;
        }
        let heading = match p.outline {
            Some(o) => (o < 6).then_some(o + 1),
            None => p.style.as_deref().and_then(|s| self.styles.heading(s)),
        };
        if let Some(level) = heading {
            self.run.clear();
            self.md.end_block(&BlockStyle::heading(level));
            return;
        }
        let num = match p.num_id {
            Some(id) => Some((id, p.ilvl.unwrap_or(0).min(8))),
            None => p
                .style
                .as_deref()
                .and_then(|s| self.styles.num(s))
                .map(|(id, l)| (id, p.ilvl.unwrap_or(l).min(8))),
        };
        if let Some((num_id, ilvl)) = num.filter(|(id, _)| *id != 0) {
            let (fmt, start) = self.numbering.level(num_id, ilvl);
            if fmt != NumFmt::Plain {
                let counters = self.counters.entry(num_id).or_insert([None; 9]);
                let n = counters[ilvl as usize].map_or(start, |v| v.saturating_add(1));
                counters[ilvl as usize] = Some(n);
                for c in &mut counters[ilvl as usize + 1..] {
                    *c = None;
                }
                let marker = if fmt == NumFmt::Bullet {
                    "- ".to_owned()
                } else {
                    format!("{n}. ")
                };
                while self.run.last().is_some_and(|&(l, _)| l >= ilvl) {
                    self.run.pop();
                }
                let indent: usize = self.run.iter().map(|&(_, w)| w).sum();
                let first = format!("{}{marker}", " ".repeat(indent));
                let rest = " ".repeat(indent + marker.len());
                let style = BlockStyle {
                    first: &first,
                    rest: &rest,
                    kind: BlockKind::ListItem,
                };
                if self.md.in_table() {
                    self.md.end_block(&BlockStyle::PARA);
                } else if self.md.end_block(&style) {
                    self.run.push((ilvl, marker.len()));
                }
                return;
            }
        }
        if self.md.end_block(&BlockStyle::PARA) && !self.md.in_table() {
            self.run.clear();
        }
    }

    fn run_part(&mut self, mut rd: XmlReader<'_>) -> Result<()> {
        let mut buf = Vec::new();
        let mut n = 0u32;
        while let Some(ev) = xml::next(&mut rd, &mut buf)? {
            match &ev {
                Event::Start(e) => self.start(e, false),
                Event::Empty(e) => self.start(e, true),
                Event::End(e) => self.end(xml::local(e.name().as_ref())),
                ev => {
                    if let Some(t) = xml::event_text(ev) {
                        self.text(&t);
                    }
                }
            }
            n = n.wrapping_add(1);
            if n % 256 == 0 && self.md.is_full() {
                break;
            }
        }
        // Close whatever malformed input left open.
        while let Some(s) = self.saved.pop() {
            self.md.pop_context(s);
        }
        while self.md.in_table() {
            self.md.table_end(&BlockStyle::PARA);
        }
        self.end_paragraph();
        Ok(())
    }
}

pub(crate) fn extract<R: Read + Seek>(pkg: &mut Package<R>, opts: &Options) -> Result<Extracted> {
    let main = pkg
        .root_target("/officeDocument")?
        .unwrap_or_else(|| "word/document.xml".to_owned());
    let rels = pkg.rels(&main)?;
    let part_of = |suffix: &str, default: &str| {
        rels.iter()
            .find(|r| r.typ.ends_with(suffix))
            .map_or_else(|| default.to_owned(), |r| r.target.clone())
    };
    let styles_part = part_of("/styles", "word/styles.xml");
    let numbering_part = part_of("/numbering", "word/numbering.xml");
    let footnotes_part = part_of("/footnotes", "word/footnotes.xml");
    let endnotes_part = part_of("/endnotes", "word/endnotes.xml");
    let links: HashMap<String, String> = rels
        .iter()
        .filter(|r| r.typ.ends_with("/hyperlink"))
        .map(|r| (r.id.clone(), r.target.clone()))
        .collect();
    let styles = read_styles(pkg, &styles_part)?;
    let numbering = read_numbering(pkg, &numbering_part)?;
    let mut md = Md::new(opts.max_bytes);
    let parts = [
        (main.as_str(), NoteKind::Body),
        (footnotes_part.as_str(), NoteKind::Footnote),
        (endnotes_part.as_str(), NoteKind::Endnote),
    ];
    let mut found_main = false;
    for (part, mode) in parts {
        if md.is_full() {
            break;
        }
        let Some(rd) = pkg.xml(part)? else {
            continue;
        };
        found_main |= mode == NoteKind::Body;
        let mut conv = Conv {
            md: &mut md,
            styles: &styles,
            numbering: &numbering,
            links: &links,
            mode,
            skip: 0,
            in_ppr: false,
            in_tcpr: false,
            in_t: false,
            in_instr: false,
            para: ParaProps::default(),
            para_stack: Vec::new(),
            saved: Vec::new(),
            fields: Vec::new(),
            fld_simple: Vec::new(),
            counters: HashMap::new(),
            run: Vec::new(),
            note_label: None,
            note_first: false,
        };
        conv.run_part(rd)?;
    }
    if !found_main {
        return Err(crate::Error::Malformed("no main document part".into()));
    }
    let title = pkg.core_title()?;
    Ok(crate::finish_md(md, Kind::Docx, title))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyperlink_instructions() {
        assert_eq!(
            hyperlink_target(" HYPERLINK \"https://a.b/c\" \\o \"tip\" ").as_deref(),
            Some("https://a.b/c")
        );
        assert_eq!(hyperlink_target("HYPERLINK \\l \"_Toc1\""), None);
        assert_eq!(hyperlink_target("PAGE"), None);
        assert_eq!(
            hyperlink_target("hyperlink http://x.y"),
            Some("http://x.y".into())
        );
    }

    #[test]
    fn heading_names() {
        assert_eq!(heading_from_name("heading 2"), Some(2));
        assert_eq!(heading_from_name("title"), Some(1));
        assert_eq!(heading_from_name("heading1"), Some(1));
        assert_eq!(heading_from_name("normal"), None);
    }
}
