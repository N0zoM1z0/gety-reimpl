//! A streaming Markdown writer shared by every structured format.
//!
//! Converters push inline text into the current paragraph buffer and end
//! blocks with a [`BlockStyle`] that carries the container prefixes
//! (blockquote markers, list markers and indentation) computed by the
//! caller. Tables are buffered until they end and then written as GFM pipe
//! tables; nested tables are flattened into the enclosing cell. Everything
//! lands in a capped [`Output`]; once the cap is reached further input is
//! dropped and [`Md::is_full`] tells converters they may stop parsing.

use crate::Page;
use crate::output::Output;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BlockKind {
    Para,
    ListItem,
    Heading(u8),
}

/// How a finished paragraph is written: `first` prefixes its first line,
/// `rest` every following line.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockStyle<'a> {
    pub(crate) first: &'a str,
    pub(crate) rest: &'a str,
    pub(crate) kind: BlockKind,
}

impl BlockStyle<'static> {
    pub(crate) const PARA: BlockStyle<'static> = BlockStyle {
        first: "",
        rest: "",
        kind: BlockKind::Para,
    };

    pub(crate) fn heading(level: u8) -> BlockStyle<'static> {
        BlockStyle {
            first: "",
            rest: "",
            kind: BlockKind::Heading(level.clamp(1, 6)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Inline {
    Strong,
    Em,
    Code,
    Strike,
    Link,
}

#[derive(Debug)]
struct OpenInline {
    kind: Inline,
    /// Position in the paragraph before the optional space and the marker.
    pos: usize,
    /// Position right after the opening marker.
    marker_end: usize,
    space_before: bool,
    at_start_before: bool,
    url: Option<String>,
    /// Opened where markup is not allowed (nested link, inside code).
    noop: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Last {
    Nothing,
    Block,
    ListItem,
}

#[derive(Debug)]
struct Sink {
    out: Output,
    last: Last,
}

#[derive(Debug, Default)]
struct Table {
    rows: Vec<Vec<String>>,
    row_open: bool,
    cell: Option<String>,
    span: u32,
    caption: String,
    bytes: usize,
}

impl Table {
    fn ensure_cell(&mut self) {
        if self.cell.is_none() {
            if !self.row_open {
                self.rows.push(Vec::new());
                self.row_open = true;
            }
            self.cell = Some(String::new());
            self.span = 1;
        }
    }

    fn add_text(&mut self, s: &str) {
        self.ensure_cell();
        if let Some(c) = self.cell.as_mut() {
            if !c.is_empty() {
                c.push(' ');
            }
            c.push_str(s);
            self.bytes += s.len() + 1;
        }
    }

    fn end_cell(&mut self) {
        if let Some(c) = self.cell.take() {
            if !self.row_open || self.rows.is_empty() {
                self.rows.push(Vec::new());
                self.row_open = true;
            }
            if let Some(row) = self.rows.last_mut() {
                row.push(c);
                for _ in 1..self.span {
                    row.push(String::new());
                }
            }
        }
    }

    fn end_row(&mut self) {
        self.end_cell();
        self.row_open = false;
    }

    fn flatten(&self) -> String {
        let mut s = String::new();
        for row in &self.rows {
            for c in row {
                let c = c.trim();
                if !c.is_empty() {
                    if !s.is_empty() {
                        s.push(' ');
                    }
                    s.push_str(c);
                }
            }
        }
        s
    }
}

/// Paragraph state set aside while a nested text flow (a text box, a note
/// body) is written.
#[derive(Debug)]
pub(crate) struct Saved {
    para: String,
    inline: Vec<OpenInline>,
    pending_space: bool,
    at_start: bool,
    code_depth: u32,
    tables: Vec<Table>,
    table_overflow: u32,
    in_caption: bool,
}

const MAX_TABLE_DEPTH: usize = 32;
const MAX_INLINE_DEPTH: usize = 64;

#[derive(Debug)]
pub(crate) struct Md {
    main: Sink,
    captures: Vec<Sink>,
    para: String,
    pending_space: bool,
    at_start: bool,
    inline: Vec<OpenInline>,
    code_depth: u32,
    tables: Vec<Table>,
    table_overflow: u32,
    in_caption: bool,
    pages: Vec<Page>,
    page: Option<(u32, Option<usize>)>,
    overflow: bool,
}

fn is_html_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0c)
}

/// Appends `w` without C0 controls (except tab), DEL and BOMs; NBSP becomes
/// a plain space.
fn push_clean(dst: &mut String, w: &str) {
    let b = w.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        // (bytes to drop, replacement)
        let hit: Option<(usize, &str)> = match c {
            b'\t' => None,
            0..=0x1f | 0x7f => Some((1, "")),
            0xC2 if b.get(i + 1) == Some(&0xA0) => Some((2, " ")),
            0xEF if b.get(i + 1) == Some(&0xBB) && b.get(i + 2) == Some(&0xBF) => Some((3, "")),
            _ => None,
        };
        match hit {
            Some((len, rep)) => {
                dst.push_str(&w[start..i]);
                dst.push_str(rep);
                i += len;
                start = i;
            }
            None => i += 1,
        }
    }
    dst.push_str(&w[start..]);
}

impl Md {
    pub(crate) fn new(cap: usize) -> Md {
        Md {
            main: Sink {
                out: Output::new(cap),
                last: Last::Nothing,
            },
            captures: Vec::new(),
            para: String::new(),
            pending_space: false,
            at_start: true,
            inline: Vec::new(),
            code_depth: 0,
            tables: Vec::new(),
            table_overflow: 0,
            in_caption: false,
            pages: Vec::new(),
            page: None,
            overflow: false,
        }
    }

    /// True once the output cap is reached; converters may stop parsing.
    pub(crate) fn is_full(&self) -> bool {
        self.main.out.is_full() || self.overflow
    }

    pub(crate) fn mark_truncated(&mut self) {
        self.main.out.mark_truncated();
    }

    fn sink(&mut self) -> &mut Sink {
        match self.captures.last_mut() {
            Some(s) => s,
            None => &mut self.main,
        }
    }

    fn check_budget(&mut self) {
        if self.overflow {
            return;
        }
        let buffered = self.para.len() + self.tables.iter().map(|t| t.bytes).sum::<usize>();
        let room = match self.captures.last() {
            Some(s) => s.out.remaining(),
            None => self.main.out.remaining(),
        };
        if buffered > room.saturating_add(64) {
            self.overflow = true;
        }
    }

    // ----- inline content -------------------------------------------------

    /// Text with browser-like whitespace collapsing.
    pub(crate) fn text(&mut self, s: &str) {
        if self.overflow {
            return;
        }
        let b = s.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if is_html_space(b[i]) {
                self.pending_space = true;
                i += 1;
                continue;
            }
            // Take whole runs of words separated by single plain spaces at
            // once: they are already collapsed.
            let start = i;
            loop {
                while i < b.len() && !is_html_space(b[i]) {
                    i += 1;
                }
                if i + 1 < b.len() && b[i] == b' ' && !is_html_space(b[i + 1]) {
                    i += 1;
                    continue;
                }
                break;
            }
            if self.pending_space && !self.at_start {
                self.para.push(' ');
            }
            self.pending_space = false;
            self.at_start = false;
            push_clean(&mut self.para, &s[start..i]);
        }
        self.check_budget();
    }

    /// Literal text: whitespace is kept, `\n` becomes a line break.
    pub(crate) fn text_raw(&mut self, s: &str) {
        if self.overflow || s.is_empty() {
            return;
        }
        if self.pending_space && !self.at_start {
            self.para.push(' ');
        }
        self.pending_space = false;
        if memchr::memchr(b'\n', s.as_bytes()).is_none() {
            push_clean(&mut self.para, s);
            self.at_start = false;
        } else {
            for (i, seg) in s.split('\n').enumerate() {
                if i > 0 {
                    self.line_break();
                }
                if !seg.is_empty() {
                    push_clean(&mut self.para, seg);
                    self.at_start = false;
                }
            }
        }
        self.check_budget();
    }

    /// `n` literal spaces (ODF `text:s`).
    pub(crate) fn spaces(&mut self, n: usize) {
        if self.overflow {
            return;
        }
        self.pending_space = false;
        for _ in 0..n.min(64) {
            self.para.push(' ');
        }
        self.at_start = false;
    }

    pub(crate) fn tab(&mut self) {
        self.text_raw("\t");
    }

    /// Soft separation: a space unless at the start of a block.
    pub(crate) fn soft_space(&mut self) {
        self.pending_space = true;
    }

    pub(crate) fn line_break(&mut self) {
        if self.overflow || self.para.is_empty() {
            return;
        }
        self.para.push('\n');
        self.pending_space = false;
        self.at_start = true;
    }

    pub(crate) fn has_text(&self) -> bool {
        !self.para.trim().is_empty()
    }

    pub(crate) fn open(&mut self, kind: Inline, url: Option<String>) {
        if self.inline.len() >= MAX_INLINE_DEPTH {
            // Deeper markup is ignored; its end tag closes an outer element.
            return;
        }
        let noop = self.overflow
            || (kind != Inline::Code && self.code_depth > 0)
            || (kind == Inline::Code && self.code_depth > 0)
            || (kind == Inline::Link
                && (url.is_none()
                    || self
                        .inline
                        .iter()
                        .any(|i| i.kind == Inline::Link && !i.noop)));
        let pos = self.para.len();
        let mut it = OpenInline {
            kind,
            pos,
            marker_end: pos,
            space_before: false,
            at_start_before: self.at_start,
            url,
            noop,
        };
        if kind == Inline::Code {
            self.code_depth += 1;
        }
        if !noop {
            it.space_before = self.pending_space && !self.at_start;
            if it.space_before {
                self.para.push(' ');
            }
            self.pending_space = false;
            self.para.push_str(match kind {
                Inline::Strong => "**",
                Inline::Em => "*",
                Inline::Code => "`",
                Inline::Strike => "~~",
                Inline::Link => "[",
            });
            it.marker_end = self.para.len();
            self.at_start = true;
        }
        self.inline.push(it);
    }

    pub(crate) fn close(&mut self, kind: Inline) {
        let Some(idx) = self.inline.iter().rposition(|i| i.kind == kind) else {
            return;
        };
        while self.inline.len() > idx {
            if let Some(it) = self.inline.pop() {
                self.finish_inline(it);
            }
        }
    }

    fn finish_inline(&mut self, it: OpenInline) {
        if it.kind == Inline::Code {
            self.code_depth = self.code_depth.saturating_sub(1);
        }
        if it.noop || it.marker_end > self.para.len() {
            return;
        }
        let content = &self.para[it.marker_end..];
        if content.trim().is_empty() {
            let had_content = !content.is_empty();
            self.para.truncate(it.pos);
            self.pending_space = self.pending_space || it.space_before || had_content;
            self.at_start = it.at_start_before || self.para.is_empty();
            return;
        }
        match it.kind {
            Inline::Strong => self.para.push_str("**"),
            Inline::Em => self.para.push('*'),
            Inline::Strike => self.para.push_str("~~"),
            Inline::Code => {
                if content.contains('`') {
                    self.para
                        .replace_range(it.marker_end - 1..it.marker_end, "`` ");
                    self.para.push_str(" ``");
                } else {
                    self.para.push('`');
                }
            }
            Inline::Link => {
                let url = it.url.as_deref().unwrap_or("");
                self.para.push_str("](");
                if url.contains([' ', '(', ')', '<', '>']) {
                    self.para.push('<');
                    for ch in url.chars() {
                        match ch {
                            '<' => self.para.push_str("%3C"),
                            '>' => self.para.push_str("%3E"),
                            c => self.para.push(c),
                        }
                    }
                    self.para.push('>');
                } else {
                    self.para.push_str(url);
                }
                self.para.push(')');
            }
        }
        self.at_start = false;
    }

    // ----- blocks ---------------------------------------------------------

    /// Ends the current paragraph; returns whether anything was written.
    pub(crate) fn end_block(&mut self, style: &BlockStyle<'_>) -> bool {
        while let Some(it) = self.inline.pop() {
            self.finish_inline(it);
        }
        self.code_depth = 0;
        let mut para = std::mem::take(&mut self.para);
        self.pending_space = false;
        self.at_start = true;
        let text = para.trim_matches([' ', '\t', '\n', '\r']);
        let written = if text.is_empty() {
            false
        } else if self.in_caption && !self.tables.is_empty() {
            if let Some(t) = self.tables.last_mut() {
                if !t.caption.is_empty() {
                    t.caption.push(' ');
                }
                t.caption.push_str(text);
            }
            true
        } else if let Some(t) = self.tables.last_mut() {
            t.add_text(text);
            true
        } else {
            self.write_block(style, text);
            true
        };
        para.clear();
        self.para = para;
        written
    }

    fn write_block(&mut self, style: &BlockStyle<'_>, text: &str) {
        let list = style.kind == BlockKind::ListItem;
        let main = self.captures.is_empty();
        {
            let sink = self.sink();
            let sep = if sink.out.is_empty() {
                ""
            } else if list && sink.last == Last::ListItem {
                "\n"
            } else {
                "\n\n"
            };
            sink.out.push_str(sep);
        }
        if main {
            let len = self.main.out.len();
            if let Some((_, start @ None)) = &mut self.page {
                *start = Some(len);
            }
        }
        let sink = self.sink();
        sink.out.push_str(style.first);
        if let BlockKind::Heading(n) = style.kind {
            for _ in 0..n {
                sink.out.push('#');
            }
            sink.out.push(' ');
            for (i, line) in split_lines(text).enumerate() {
                if i > 0 {
                    sink.out.push(' ');
                }
                sink.out.push_str(line.trim());
            }
        } else if style.rest.is_empty() {
            sink.out.push_str(text);
        } else {
            for (i, line) in split_lines(text).enumerate() {
                if i > 0 {
                    sink.out.push('\n');
                    sink.out.push_str(style.rest);
                }
                sink.out.push_str(line);
            }
        }
        sink.last = if list { Last::ListItem } else { Last::Block };
    }

    /// Ends a list: the next list item starts a new, separated list.
    pub(crate) fn end_list(&mut self) {
        let sink = self.sink();
        if sink.last == Last::ListItem {
            sink.last = Last::Block;
        }
    }

    /// A thematic break.
    pub(crate) fn hr(&mut self, style: &BlockStyle<'_>) {
        self.end_block(style);
        if self.tables.is_empty() && !self.overflow {
            self.write_block(
                &BlockStyle {
                    kind: BlockKind::Para,
                    ..*style
                },
                "---",
            );
        }
    }

    /// A fenced code block (HTML `<pre>`).
    pub(crate) fn code_block(&mut self, style: &BlockStyle<'_>, code: &str) {
        let mut clean = String::with_capacity(code.len());
        for line in code.split('\n') {
            if !clean.is_empty() || !line.trim().is_empty() {
                if !clean.is_empty() {
                    clean.push('\n');
                }
                push_clean(&mut clean, line.trim_end_matches('\r'));
            }
        }
        let code = clean.trim_end();
        if code.is_empty() || self.overflow {
            return;
        }
        if let Some(t) = self.tables.last_mut() {
            let collapsed: Vec<&str> = code.split_whitespace().collect();
            t.add_text(&collapsed.join(" "));
            self.check_budget();
            return;
        }
        let mut run = 0usize;
        let mut longest = 0usize;
        for ch in code.chars() {
            if ch == '`' {
                run += 1;
                longest = longest.max(run);
            } else {
                run = 0;
            }
        }
        let fence = "`".repeat((longest + 1).max(3));
        let text = format!("{fence}\n{code}\n{fence}");
        self.write_block(
            &BlockStyle {
                kind: BlockKind::Para,
                ..*style
            },
            &text,
        );
    }

    // ----- tables -----------------------------------------------------------

    pub(crate) fn in_table(&self) -> bool {
        !self.tables.is_empty()
    }

    fn flush_para_to_table(&mut self) {
        if !self.para.is_empty() || !self.inline.is_empty() {
            self.end_block(&BlockStyle::PARA);
        }
    }

    pub(crate) fn table_start(&mut self) {
        if self.tables.len() >= MAX_TABLE_DEPTH {
            self.table_overflow += 1;
            return;
        }
        self.flush_para_to_table();
        self.tables.push(Table::default());
    }

    pub(crate) fn row_start(&mut self) {
        if self.table_overflow > 0 {
            return;
        }
        self.flush_para_to_table();
        if let Some(t) = self.tables.last_mut() {
            t.end_row();
            t.rows.push(Vec::new());
            t.row_open = true;
        }
    }

    pub(crate) fn row_end(&mut self) {
        if self.table_overflow > 0 {
            return;
        }
        self.flush_para_to_table();
        if let Some(t) = self.tables.last_mut() {
            t.end_row();
        }
    }

    /// Starts a cell spanning `span` columns.
    pub(crate) fn cell_start(&mut self, span: u32) {
        if self.table_overflow > 0 {
            return;
        }
        self.flush_para_to_table();
        if let Some(t) = self.tables.last_mut() {
            t.end_cell();
            if !t.row_open {
                t.rows.push(Vec::new());
                t.row_open = true;
            }
            t.cell = Some(String::new());
            t.span = span.clamp(1, 64);
        }
    }

    /// Sets the column span of the open cell (known after its start).
    pub(crate) fn cell_span(&mut self, span: u32) {
        if self.table_overflow > 0 {
            return;
        }
        if let Some(t) = self.tables.last_mut() {
            if t.cell.is_some() {
                t.span = span.clamp(1, 64);
            }
        }
    }

    pub(crate) fn cell_end(&mut self) {
        if self.table_overflow > 0 {
            return;
        }
        self.flush_para_to_table();
        if let Some(t) = self.tables.last_mut() {
            t.end_cell();
        }
    }

    pub(crate) fn caption_start(&mut self) {
        if self.tables.is_empty() {
            return;
        }
        self.flush_para_to_table();
        self.in_caption = true;
    }

    pub(crate) fn caption_end(&mut self) {
        if self.in_caption {
            self.end_block(&BlockStyle::PARA);
            self.in_caption = false;
        }
    }

    pub(crate) fn table_end(&mut self, style: &BlockStyle<'_>) {
        if self.table_overflow > 0 {
            self.table_overflow -= 1;
            return;
        }
        self.caption_end();
        self.flush_para_to_table();
        let Some(mut t) = self.tables.pop() else {
            return;
        };
        t.end_row();
        if let Some(outer) = self.tables.last_mut() {
            let flat = t.flatten();
            if !t.caption.is_empty() {
                outer.add_text(&t.caption);
            }
            if !flat.is_empty() {
                outer.add_text(&flat);
            }
            return;
        }
        self.write_table(style, &t);
    }

    fn write_table(&mut self, style: &BlockStyle<'_>, t: &Table) {
        let style = BlockStyle {
            kind: BlockKind::Para,
            ..*style
        };
        if !t.caption.trim().is_empty() {
            self.write_block(&style, t.caption.trim());
        }
        let rows: Vec<&Vec<String>> = t
            .rows
            .iter()
            .filter(|r| r.iter().any(|c| !c.trim().is_empty()))
            .collect();
        let Some(ncols) = rows.iter().map(|r| r.len()).max() else {
            return;
        };
        let mut text = String::new();
        for (i, row) in rows.iter().enumerate() {
            if i > 0 {
                text.push('\n');
            }
            text.push('|');
            for c in 0..ncols {
                text.push(' ');
                if let Some(cell) = row.get(c) {
                    for ch in cell.trim().chars() {
                        match ch {
                            '|' => text.push_str("\\|"),
                            '\n' | '\r' => text.push(' '),
                            c => text.push(c),
                        }
                    }
                }
                text.push_str(" |");
            }
            if i == 0 {
                text.push_str("\n|");
                for _ in 0..ncols {
                    text.push_str(" --- |");
                }
            }
        }
        self.write_block(&style, &text);
    }

    // ----- nested flows, captures and pages --------------------------------

    /// Sets the current paragraph (and open tables) aside for a nested flow.
    pub(crate) fn push_context(&mut self) -> Saved {
        Saved {
            para: std::mem::take(&mut self.para),
            inline: std::mem::take(&mut self.inline),
            pending_space: std::mem::replace(&mut self.pending_space, false),
            at_start: std::mem::replace(&mut self.at_start, true),
            code_depth: std::mem::replace(&mut self.code_depth, 0),
            tables: std::mem::take(&mut self.tables),
            table_overflow: std::mem::replace(&mut self.table_overflow, 0),
            in_caption: std::mem::replace(&mut self.in_caption, false),
        }
    }

    /// Ends the nested flow and restores the saved paragraph.
    pub(crate) fn pop_context(&mut self, saved: Saved) {
        self.end_block(&BlockStyle::PARA);
        while !self.tables.is_empty() || self.table_overflow > 0 {
            self.table_end(&BlockStyle::PARA);
        }
        self.para = saved.para;
        self.inline = saved.inline;
        self.pending_space = saved.pending_space;
        self.at_start = saved.at_start;
        self.code_depth = saved.code_depth;
        self.tables = saved.tables;
        self.table_overflow = saved.table_overflow;
        self.in_caption = saved.in_caption;
    }

    /// Redirects finished blocks into a side buffer (notes collected for the
    /// end of the document).
    pub(crate) fn begin_capture(&mut self) {
        let cap = self.main.out.remaining();
        self.captures.push(Sink {
            out: Output::new(cap),
            last: Last::Nothing,
        });
    }

    pub(crate) fn end_capture(&mut self) -> String {
        self.end_block(&BlockStyle::PARA);
        while !self.tables.is_empty() || self.table_overflow > 0 {
            self.table_end(&BlockStyle::PARA);
        }
        self.captures.pop().map(|s| s.out.text).unwrap_or_default()
    }

    /// Writes an already formatted block (e.g. a footnote collected earlier).
    pub(crate) fn raw_block(&mut self, style: &BlockStyle<'_>, text: &str) {
        let text = text.trim_matches(['\n', ' ']);
        if !text.is_empty() && !self.overflow {
            self.write_block(style, text);
        }
    }

    pub(crate) fn begin_page(&mut self, number: u32) {
        self.end_page();
        if !self.main.out.is_full() {
            self.page = Some((number, None));
        }
    }

    pub(crate) fn end_page(&mut self) {
        if let Some((number, start)) = self.page.take() {
            let end = self.main.out.len();
            let start = start.unwrap_or(end).min(end);
            self.pages.push(Page {
                number,
                range: start..end,
            });
        }
    }

    /// Flushes everything and returns `(text, truncated, pages)`.
    pub(crate) fn finish(mut self) -> (String, bool, Vec<Page>) {
        self.end_block(&BlockStyle::PARA);
        while !self.captures.is_empty() {
            self.end_capture();
        }
        while !self.tables.is_empty() || self.table_overflow > 0 {
            self.table_end(&BlockStyle::PARA);
        }
        self.end_page();
        let truncated = self.main.out.truncated || self.overflow;
        (self.main.out.text, truncated, self.pages)
    }
}

/// Line bookkeeping of [`normalize`]: where each original line went.
#[derive(Debug)]
pub(crate) struct LineMap {
    /// `(old_start, old_len, new_start, kept)` per original line.
    lines: Vec<(usize, usize, usize, bool)>,
    emptied: bool,
    identity: bool,
}

impl LineMap {
    /// Maps a byte offset of the original text into the normalised text.
    pub(crate) fn map(&self, offset: usize) -> usize {
        if self.identity {
            return offset;
        }
        if self.emptied {
            return 0;
        }
        let i = self
            .lines
            .partition_point(|l| l.0 <= offset)
            .saturating_sub(1);
        match self.lines.get(i) {
            Some(&(old, len, new, true)) => new + (offset - old).min(len),
            Some(&(old, len, new, false)) => new + usize::from(offset > old + len),
            None => 0,
        }
    }
}

/// The reference's Markdown normalisation: whitespace-only lines become
/// empty, runs of more than two blank lines collapse to two, and
/// whitespace-only content becomes empty.
pub(crate) fn normalize(text: String) -> (String, LineMap) {
    if !needs_normalizing(&text) {
        return (
            text,
            LineMap {
                lines: Vec::new(),
                emptied: false,
                identity: true,
            },
        );
    }
    let mut out = String::with_capacity(text.len());
    let mut lines = Vec::new();
    let mut blanks = 0usize;
    let mut old = 0usize;
    let mut first = true;
    for line in split_lines(&text) {
        let len = line.len();
        let blank = line.trim().is_empty();
        if blank {
            blanks += 1;
        } else {
            blanks = 0;
        }
        if blank && blanks > 2 {
            // Dropped entirely (with its newline).
            lines.push((old, len, out.len(), false));
        } else {
            if !first {
                out.push('\n');
            }
            first = false;
            if blank {
                lines.push((old, len, out.len(), false));
            } else {
                lines.push((old, len, out.len(), true));
                out.push_str(line);
            }
        }
        old += len + 1;
    }
    let emptied = out.trim().is_empty();
    if emptied {
        out.clear();
    }
    (
        out,
        LineMap {
            lines,
            emptied,
            identity: false,
        },
    )
}

/// Lines split on `\n` (memchr-driven; the text can be megabytes).
fn split_lines(text: &str) -> impl Iterator<Item = &str> {
    let mut start = 0;
    let mut ends = memchr::memchr_iter(b'\n', text.as_bytes()).chain(std::iter::once(text.len()));
    std::iter::from_fn(move || {
        let end = ends.next()?;
        let line = &text[start..end];
        start = end + 1;
        Some(line)
    })
}

/// Cheap check so that already-normal text (the common case) is not copied.
fn needs_normalizing(text: &str) -> bool {
    if text.trim().is_empty() {
        return !text.is_empty();
    }
    let mut blanks = 0;
    for line in split_lines(text) {
        if line.is_empty() {
            blanks += 1;
            if blanks > 2 {
                return true;
            }
        } else if line.trim().is_empty() {
            return true;
        } else {
            blanks = 0;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_normalisation() {
        let (s, map) = normalize("# T\n   \n\t\npara\n\n\n\n\n\nend  \n \n".to_owned());
        assert_eq!(s, "# T\n\n\npara\n\n\nend  \n\n");
        // "para" moves from 10 to 6, "end" from 20 to 13.
        assert_eq!(map.map(10), 6);
        assert_eq!(map.map(14), 10);
        assert_eq!(map.map(20), 13);
        assert_eq!(map.map(28), s.len());
        let (s, map) = normalize(" \n\t \n\u{3000}".to_owned());
        assert_eq!(s, "");
        assert_eq!(map.map(3), 0);
        assert_eq!(normalize("a\n\nb".to_owned()).0, "a\n\nb");
        assert_eq!(normalize("".to_owned()).0, "");
    }

    fn done(md: Md) -> String {
        md.finish().0
    }

    #[test]
    fn collapses_and_separates_blocks() {
        let mut md = Md::new(1 << 20);
        md.text("  Hello \n  world ");
        md.end_block(&BlockStyle::PARA);
        md.text("second");
        md.end_block(&BlockStyle::heading(2));
        assert_eq!(done(md), "Hello world\n\n## second");
    }

    #[test]
    fn emphasis_and_links() {
        let mut md = Md::new(1 << 20);
        md.text("a ");
        md.open(Inline::Strong, None);
        md.text(" bold ");
        md.close(Inline::Strong);
        md.text(" and ");
        md.open(Inline::Link, Some("http://x/y z".into()));
        md.text("link");
        md.close(Inline::Link);
        md.open(Inline::Em, None);
        md.text("  ");
        md.close(Inline::Em);
        md.text(" end");
        assert_eq!(done(md), "a **bold** and [link](<http://x/y z>) end");
    }

    #[test]
    fn code_with_backtick() {
        let mut md = Md::new(1 << 20);
        md.open(Inline::Code, None);
        md.text("a`b");
        md.close(Inline::Code);
        assert_eq!(done(md), "`` a`b ``");
    }

    #[test]
    fn table_rendering_and_nesting() {
        let mut md = Md::new(1 << 20);
        md.table_start();
        md.row_start();
        md.cell_start(1);
        md.text("h|1");
        md.cell_start(2);
        md.text("h2");
        md.row_start();
        md.cell_start(1);
        md.table_start();
        md.cell_start(1);
        md.text("in");
        md.cell_start(1);
        md.text("ner");
        md.table_end(&BlockStyle::PARA);
        md.table_end(&BlockStyle::PARA);
        assert_eq!(
            done(md),
            "| h\\|1 | h2 |  |\n| --- | --- | --- |\n| in ner |  |  |"
        );
    }

    #[test]
    fn list_items_are_tight() {
        let mut md = Md::new(1 << 20);
        let s = BlockStyle {
            first: "- ",
            rest: "  ",
            kind: BlockKind::ListItem,
        };
        md.text("one");
        md.line_break();
        md.text("cont");
        md.end_block(&s);
        md.text("two");
        md.end_block(&s);
        md.text("after");
        md.end_block(&BlockStyle::PARA);
        assert_eq!(done(md), "- one\n  cont\n- two\n\nafter");
    }

    #[test]
    fn pages_exclude_separators() {
        let mut md = Md::new(1 << 20);
        md.begin_page(1);
        md.text("abc");
        md.end_block(&BlockStyle::PARA);
        md.begin_page(2);
        md.begin_page(3);
        md.text("de");
        md.end_block(&BlockStyle::PARA);
        let (text, _, pages) = md.finish();
        assert_eq!(text, "abc\n\nde");
        assert_eq!(pages[0].range, 0..3);
        assert_eq!(pages[1].range, 3..3);
        assert_eq!(pages[2].range, 5..7);
    }

    #[test]
    fn cap_truncates() {
        let mut md = Md::new(10);
        for _ in 0..100 {
            md.text("word ");
        }
        assert!(md.is_full());
        let (text, truncated, _) = md.finish();
        assert!(truncated);
        assert!(text.len() <= 10);
    }
}
