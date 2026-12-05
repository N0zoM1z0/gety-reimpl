//! OpenDocument: ODT and ODP to Markdown, ODS to the spreadsheet layout.
//!
//! Zipped documents are read from `content.xml` (+ list styles from
//! `styles.xml`, title from `meta.xml`); flat XML documents (`.fodt`, …)
//! carry everything in one stream. Text outside the body (styles, master
//! pages with headers and footers) is never emitted.

use std::collections::HashMap;
use std::io::{BufRead, Cursor, Read, Seek};

use quick_xml::events::{BytesStart, Event};

use crate::error::{Error, Result};
use crate::md::{BlockKind, BlockStyle, Inline, Md, Saved};
use crate::package::{Package, XmlReader};
use crate::sheet::Grid;
use crate::{Extracted, Kind, Options, xml};

/// `(list style name, level)` → numbered?
#[derive(Default)]
struct ListStyles {
    numbered: HashMap<(String, u32), bool>,
}

/// Tracks `text:list-style` definitions as they stream past.
#[derive(Default)]
struct ListStyleReader {
    current: Option<String>,
}

impl ListStyleReader {
    fn start(&mut self, e: &BytesStart<'_>, styles: &mut ListStyles) {
        match xml::local(e.name().as_ref()) {
            b"list-style" => self.current = xml::attr(e, b"name"),
            n @ (b"list-level-style-number"
            | b"list-level-style-bullet"
            | b"list-level-style-image") => {
                if let Some(name) = &self.current {
                    let level = xml::attr(e, b"level")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(1);
                    let numbered = n == b"list-level-style-number"
                        && xml::attr(e, b"num-format").is_none_or(|f| !f.is_empty());
                    if styles.numbered.len() < 100_000 {
                        styles.numbered.insert((name.clone(), level), numbered);
                    }
                }
            }
            _ => {}
        }
    }

    fn end(&mut self, name: &[u8]) {
        if name == b"list-style" {
            self.current = None;
        }
    }
}

fn read_list_styles(mut rd: XmlReader<'_>, styles: &mut ListStyles) -> Result<()> {
    let mut buf = Vec::new();
    let mut lr = ListStyleReader::default();
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        match &ev {
            Event::Start(e) | Event::Empty(e) => lr.start(e, styles),
            Event::End(e) => lr.end(xml::local(e.name().as_ref())),
            _ => {}
        }
    }
    Ok(())
}

/// Elements whose subtree never contributes body text.
fn skipped(name: &[u8]) -> bool {
    matches!(
        name,
        b"annotation"
            | b"annotation-end"
            | b"tracked-changes"
            | b"forms"
            | b"sequence-decls"
            | b"variable-decls"
            | b"user-field-decls"
            | b"scripts"
            | b"font-face-decls"
            | b"title"
            | b"desc"
            | b"image"
            | b"binary-data"
            | b"event-listeners"
            | b"shapes"
            | b"named-expressions"
            | b"database-ranges"
            | b"calculation-settings"
            | b"content-validations"
            | b"settings"
            | b"page-thumbnail"
            | b"deletion"
    )
}

/// Style and settings sections: list styles are read, text is not.
fn style_section(name: &[u8]) -> bool {
    matches!(name, b"automatic-styles" | b"styles" | b"master-styles")
}

#[derive(Debug)]
enum Open {
    List { style: Option<String>, next: u64 },
    Item { marker: String, used: bool },
}

struct TextConv<'a> {
    md: &'a mut Md,
    lists: ListStyles,
    lr: ListStyleReader,
    presentation: bool,
    page: u32,
    stack: Vec<Open>,
    heading: Option<u8>,
    skip: u32,
    style_depth: u32,
    in_meta: u32,
    in_title: bool,
    title: String,
    frames: Vec<bool>,
    /// Nested flows (note bodies, text boxes); `None` when the flow did not
    /// interrupt an open paragraph and nothing was set aside.
    saved: Vec<Option<Saved>>,
    in_par: u32,
    citation: Option<String>,
    note_label: String,
    notes: Vec<(String, String)>,
}

impl TextConv<'_> {
    fn level(&self) -> u32 {
        self.stack
            .iter()
            .filter(|o| matches!(o, Open::List { .. }))
            .count() as u32
    }

    fn flush(&mut self) {
        let in_title = self.frames.last() == Some(&true);
        if in_title {
            self.md.soft_space();
            return;
        }
        if let Some(level) = self.heading {
            self.md.end_block(&BlockStyle::heading(level));
            return;
        }
        let mut first = String::new();
        let mut rest = String::new();
        let mut list = false;
        for o in &self.stack {
            if let Open::Item { marker, used } = o {
                // Tight only for an item's first block.
                list = !*used;
                if *used {
                    first.extend(std::iter::repeat_n(' ', marker.len()));
                } else {
                    first.push_str(marker);
                }
                rest.extend(std::iter::repeat_n(' ', marker.len()));
            }
        }
        let kind = match self.heading {
            Some(n) => BlockKind::Heading(n),
            None if list => BlockKind::ListItem,
            None => BlockKind::Para,
        };
        if self.md.end_block(&BlockStyle {
            first: &first,
            rest: &rest,
            kind,
        }) && !self.md.in_table()
        {
            for o in &mut self.stack {
                if let Open::Item { used, .. } = o {
                    *used = true;
                }
            }
        }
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
        if self.style_depth > 0 {
            self.lr.start(e, &mut self.lists);
            if !empty {
                self.style_depth += 1;
            }
            return;
        }
        if style_section(name) && !empty {
            self.style_depth = 1;
            return;
        }
        if self.in_meta > 0 {
            if !empty {
                self.in_meta += 1;
                if name == b"title" && qname.as_ref().starts_with(b"dc:") {
                    self.in_title = true;
                }
            }
            return;
        }
        if name == b"meta" && !empty {
            self.in_meta = 1;
            return;
        }
        if skipped(name) {
            if !empty {
                self.skip = 1;
            }
            return;
        }
        match name {
            b"h" | b"p" => {
                if name == b"h" {
                    let level = xml::attr(e, b"outline-level")
                        .and_then(|v| v.parse::<u8>().ok())
                        .unwrap_or(1);
                    self.heading = Some(level.clamp(1, 6));
                }
                if empty {
                    self.end_par();
                } else {
                    self.in_par += 1;
                }
            }
            b"list" if !empty => {
                let style = xml::attr(e, b"style-name").or_else(|| {
                    self.stack.iter().rev().find_map(|o| match o {
                        Open::List { style, .. } => style.clone(),
                        Open::Item { .. } => None,
                    })
                });
                if self.stack.len() < 128 {
                    self.flush();
                    self.stack.push(Open::List { style, next: 1 });
                }
            }
            b"list-item" | b"list-header" if !empty => {
                let level = self.level().max(1);
                let header = name == b"list-header";
                let marker = match self.stack.iter_mut().rev().find_map(|o| match o {
                    Open::List { style, next } => Some((style, next)),
                    Open::Item { .. } => None,
                }) {
                    Some((style, next)) => {
                        let numbered = style
                            .as_ref()
                            .and_then(|s| self.lists.numbered.get(&(s.clone(), level)))
                            .copied()
                            .unwrap_or(false);
                        if header {
                            "  ".to_owned()
                        } else if numbered {
                            let m = format!("{next}. ");
                            *next += 1;
                            m
                        } else {
                            "- ".to_owned()
                        }
                    }
                    None => "- ".to_owned(),
                };
                if self.stack.len() < 128 {
                    self.flush();
                    self.stack.push(Open::Item {
                        marker,
                        used: header,
                    });
                }
            }
            b"span" | b"section" | b"index-body" => {}
            b"a" if !empty => {
                let href = xml::attr(e, b"href").filter(|h| !h.is_empty() && !h.starts_with('#'));
                self.md.open(Inline::Link, href);
            }
            b"s" => {
                let n = xml::attr(e, b"c")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1);
                self.md.spaces(n);
            }
            b"tab" => self.md.tab(),
            b"line-break" => self.md.line_break(),
            b"table" if !empty => {
                self.flush();
                self.md.table_start();
            }
            b"table-row" if !empty => self.md.row_start(),
            b"table-cell" => {
                let span = xml::attr(e, b"number-columns-spanned")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1);
                self.md.cell_start(span);
                if empty {
                    self.md.cell_end();
                }
            }
            b"covered-table-cell" if !empty => self.skip = 1,
            b"note-citation" if !empty => self.citation = Some(String::new()),
            b"note-body" if !empty => {
                if self.saved.len() < 16 {
                    let s = self.md.push_context();
                    self.saved.push(Some(s));
                    self.md.begin_capture();
                } else {
                    self.skip = 1;
                }
            }
            b"page" if self.presentation && !empty => {
                self.flush();
                self.page += 1;
                self.md.begin_page(self.page);
            }
            b"frame" if !empty => {
                let class = xml::attr(e, b"class").unwrap_or_default();
                if self.frames.len() < 64 {
                    self.frames.push(self.presentation && class == "title");
                }
            }
            b"text-box" if !empty => {
                if self.saved.len() >= 16 {
                    self.skip = 1;
                } else if self.in_par > 0 {
                    // A frame anchored inside a paragraph: write the box first.
                    let s = self.md.push_context();
                    self.saved.push(Some(s));
                } else {
                    self.saved.push(None);
                }
            }
            _ => {}
        }
    }

    fn end_par(&mut self) {
        self.flush();
        self.heading = None;
    }

    fn end(&mut self, name: &[u8]) {
        if self.skip > 0 {
            self.skip -= 1;
            return;
        }
        if self.style_depth > 0 {
            self.lr.end(name);
            self.style_depth -= 1;
            return;
        }
        if self.in_meta > 0 {
            self.in_meta -= 1;
            if name == b"title" {
                self.in_title = false;
            }
            return;
        }
        match name {
            b"h" | b"p" => {
                self.end_par();
                self.in_par = self.in_par.saturating_sub(1);
            }
            b"list" => {
                if let Some(i) = self
                    .stack
                    .iter()
                    .rposition(|o| matches!(o, Open::List { .. }))
                {
                    self.flush();
                    self.stack.truncate(i);
                    if i == 0 {
                        self.md.end_list();
                    }
                }
            }
            b"list-item" | b"list-header" => {
                if let Some(i) = self
                    .stack
                    .iter()
                    .rposition(|o| matches!(o, Open::Item { .. }))
                {
                    self.flush();
                    self.stack.truncate(i);
                }
            }
            b"a" => self.md.close(Inline::Link),
            b"table" => {
                self.flush();
                self.md.table_end(&BlockStyle::PARA);
            }
            b"table-row" => self.md.row_end(),
            b"table-cell" => self.md.cell_end(),
            b"note-citation" => {
                if let Some(c) = self.citation.take() {
                    let label = c.trim().to_owned();
                    self.md.text_raw(&format!("[^{label}]"));
                    self.note_label = label;
                }
            }
            b"note-body" => {
                if let Some(Some(s)) = self.saved.pop() {
                    let body = self.md.end_capture();
                    self.md.pop_context(s);
                    if self.notes.len() < 10_000 {
                        self.notes
                            .push((std::mem::take(&mut self.note_label), body));
                    }
                }
            }
            b"text-box" => {
                if let Some(Some(s)) = self.saved.pop() {
                    self.md.pop_context(s);
                }
            }
            b"frame" => {
                if self.frames.pop() == Some(true) {
                    self.md.end_block(&BlockStyle::heading(1));
                }
            }
            b"page" if self.presentation => {
                self.flush();
                self.md.end_page();
            }
            _ => {}
        }
    }

    fn text(&mut self, t: &str) {
        if self.in_title {
            if self.title.len() < 4096 {
                self.title.push_str(t);
            }
            return;
        }
        if self.skip > 0 || self.style_depth > 0 || self.in_meta > 0 {
            return;
        }
        if let Some(c) = self.citation.as_mut() {
            c.push_str(t);
            return;
        }
        self.md.text(t);
    }
}

fn convert_text<B: BufRead>(
    mut rd: quick_xml::Reader<B>,
    md: &mut Md,
    lists: ListStyles,
    presentation: bool,
) -> Result<String> {
    let mut conv = TextConv {
        md,
        lists,
        lr: ListStyleReader::default(),
        presentation,
        page: 0,
        stack: Vec::new(),
        heading: None,
        skip: 0,
        style_depth: 0,
        in_meta: 0,
        in_title: false,
        title: String::new(),
        frames: Vec::new(),
        saved: Vec::new(),
        in_par: 0,
        citation: None,
        note_label: String::new(),
        notes: Vec::new(),
    };
    let mut buf = Vec::new();
    let mut n = 0u32;
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        match &ev {
            Event::Start(e) => conv.start(e, false),
            Event::Empty(e) => conv.start(e, true),
            Event::End(e) => conv.end(xml::local(e.name().as_ref())),
            ev => {
                if let Some(t) = xml::event_text(ev) {
                    conv.text(&t);
                }
            }
        }
        n = n.wrapping_add(1);
        if n % 256 == 0 && conv.md.is_full() {
            break;
        }
    }
    while let Some(s) = conv.saved.pop() {
        if let Some(s) = s {
            conv.md.pop_context(s);
        }
    }
    conv.stack.clear();
    conv.end_par();
    while conv.md.in_table() {
        conv.md.table_end(&BlockStyle::PARA);
    }
    for (label, body) in std::mem::take(&mut conv.notes) {
        let first = format!("[^{label}]: ");
        conv.md.raw_block(
            &BlockStyle {
                first: &first,
                rest: "    ",
                kind: BlockKind::Para,
            },
            &body,
        );
    }
    Ok(conv.title.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn convert_sheet<B: BufRead>(mut rd: quick_xml::Reader<B>, grid: &mut Grid) -> Result<String> {
    let mut buf = Vec::new();
    let mut sheet: i64 = -1;
    let (mut row, mut col) = (0u32, 0u32);
    let mut row_rep = 1u32;
    let mut cells: Vec<(u32, String)> = Vec::new();
    let mut cell: Option<(u32, String, Option<String>)> = None;
    let mut paras = 0u32;
    let (mut skip, mut style_depth, mut in_meta, mut in_title) = (0u32, 0u32, 0u32, false);
    let mut title = String::new();
    let mut table_depth = 0u32;
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        match &ev {
            Event::Start(e) | Event::Empty(e) => {
                let empty = matches!(ev, Event::Empty(_));
                let qname = e.name();
                let name = xml::local(qname.as_ref());
                if skip > 0 || style_depth > 0 || in_meta > 0 {
                    if !empty {
                        if skip > 0 {
                            skip += 1;
                        } else if style_depth > 0 {
                            style_depth += 1;
                        } else {
                            in_meta += 1;
                            in_title |= name == b"title";
                        }
                    }
                    continue;
                }
                if style_section(name) && !empty {
                    style_depth = 1;
                    continue;
                }
                if name == b"meta" && !empty {
                    in_meta = 1;
                    continue;
                }
                if skipped(name) && name != b"title" {
                    if !empty {
                        skip = 1;
                    }
                    continue;
                }
                match name {
                    b"table" if !empty => {
                        table_depth += 1;
                        if table_depth == 1 {
                            sheet += 1;
                            grid.begin_sheet(
                                sheet as u32,
                                &xml::attr(e, b"name").unwrap_or_default(),
                            );
                            row = 0;
                        } else if cell.is_none() {
                            skip = 1;
                            table_depth -= 1;
                        }
                    }
                    b"table-row" if table_depth == 1 => {
                        row_rep = xml::attr(e, b"number-rows-repeated")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(1)
                            .max(1);
                        col = 0;
                        cells.clear();
                        if empty {
                            row = row.saturating_add(row_rep);
                        }
                    }
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 => {
                        let rep = xml::attr(e, b"number-columns-repeated")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(1u32)
                            .max(1);
                        let value = xml::attr(e, b"value")
                            .or_else(|| xml::attr(e, b"date-value"))
                            .or_else(|| xml::attr(e, b"time-value"))
                            .or_else(|| xml::attr(e, b"boolean-value"))
                            .or_else(|| xml::attr(e, b"string-value"));
                        if empty {
                            if let Some(v) = value {
                                push_repeated(&mut cells, col, rep, &v);
                            }
                            col = col.saturating_add(rep);
                        } else {
                            cell = Some((rep, String::new(), value));
                            paras = 0;
                        }
                    }
                    b"p" | b"h" if cell.is_some() => {
                        if let Some((_, text, _)) = cell.as_mut() {
                            if paras > 0 && !text.is_empty() {
                                text.push(' ');
                            }
                        }
                        paras += 1;
                    }
                    b"s" => {
                        if let Some((_, text, _)) = cell.as_mut() {
                            let n = xml::attr(e, b"c")
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(1)
                                .min(64);
                            text.extend(std::iter::repeat_n(' ', n));
                        }
                    }
                    b"tab" | b"line-break" => {
                        if let Some((_, text, _)) = cell.as_mut() {
                            text.push(' ');
                        }
                    }
                    _ => {}
                }
            }
            Event::End(e) => {
                let qname = e.name();
                let name = xml::local(qname.as_ref());
                if skip > 0 {
                    skip -= 1;
                    continue;
                }
                if style_depth > 0 {
                    style_depth -= 1;
                    continue;
                }
                if in_meta > 0 {
                    in_meta -= 1;
                    if name == b"title" {
                        in_title = false;
                    }
                    continue;
                }
                match name {
                    b"table" => table_depth = table_depth.saturating_sub(1),
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 => {
                        if let Some((rep, text, value)) = cell.take() {
                            let text = if text.trim().is_empty() {
                                value.unwrap_or_default()
                            } else {
                                text
                            };
                            if !text.trim().is_empty() {
                                push_repeated(&mut cells, col, rep, &text);
                            }
                            col = col.saturating_add(rep);
                        }
                    }
                    b"table-row" if table_depth == 1 => {
                        if !cells.is_empty() {
                            for r in 0..row_rep.min(1000) {
                                for (c, text) in &cells {
                                    grid.cell(row.saturating_add(r), *c, text);
                                }
                            }
                        }
                        row = row.saturating_add(row_rep);
                        cells.clear();
                        if grid.is_full() {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            ev => {
                if let Some(t) = xml::event_text(ev) {
                    if in_title && in_meta > 0 {
                        title.push_str(&t);
                    } else if skip == 0 && style_depth == 0 && in_meta == 0 {
                        if let Some((_, text, _)) = cell.as_mut() {
                            if text.len() < 1 << 20 {
                                let collapsed: Vec<&str> = t.split_whitespace().collect();
                                if t.starts_with(char::is_whitespace) && !text.is_empty() {
                                    text.push(' ');
                                }
                                text.push_str(&collapsed.join(" "));
                                if t.ends_with(char::is_whitespace) && !collapsed.is_empty() {
                                    text.push(' ');
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(title.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn push_repeated(cells: &mut Vec<(u32, String)>, col: u32, rep: u32, text: &str) {
    for k in 0..rep.min(256) {
        if cells.len() >= 16_384 {
            return;
        }
        cells.push((col.saturating_add(k), text.to_owned()));
    }
}

fn non_empty(s: String) -> Option<String> {
    if s.is_empty() { None } else { Some(s) }
}

fn run<B: BufRead>(
    kind: Kind,
    rd: quick_xml::Reader<B>,
    lists: ListStyles,
    opts: &Options,
    meta_title: Option<String>,
) -> Result<Extracted> {
    if kind == Kind::Ods {
        let mut grid = Grid::new(opts.max_bytes);
        let title = convert_sheet(rd, &mut grid)?;
        return Ok(grid.finish(meta_title.or_else(|| non_empty(title))));
    }
    let mut md = Md::new(opts.max_bytes);
    let title = convert_text(rd, &mut md, lists, kind == Kind::Odp)?;
    Ok(crate::finish_md(
        md,
        kind,
        meta_title.or_else(|| non_empty(title)),
    ))
}

pub(crate) fn extract_zip<R: Read + Seek>(
    kind: Kind,
    pkg: &mut Package<R>,
    opts: &Options,
) -> Result<Extracted> {
    let title = pkg.element_text("meta.xml", b"title")?;
    let mut lists = ListStyles::default();
    if kind != Kind::Ods {
        if let Some(rd) = pkg.xml("styles.xml")? {
            read_list_styles(rd, &mut lists)?;
        }
    }
    let Some(rd) = pkg.xml("content.xml")? else {
        return Err(Error::Malformed("OpenDocument without content.xml".into()));
    };
    run(kind, rd, lists, opts, title)
}

pub(crate) fn extract_flat(kind: Kind, data: Vec<u8>, opts: &Options) -> Result<Extracted> {
    let data = xml::to_utf8(data);
    let head = &data[..data.len().min(4096)];
    let has = |needle: &[u8]| head.windows(needle.len()).any(|w| w == needle);
    if !has(b"office:document") && !has(b"urn:oasis:names:tc:opendocument") {
        return Err(Error::Malformed(
            "neither a zip nor a flat OpenDocument file".into(),
        ));
    }
    let rd = xml::reader(Cursor::new(&data[..]));
    run(kind, rd, ListStyles::default(), opts, None)
}
