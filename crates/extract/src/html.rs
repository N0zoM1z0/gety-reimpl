//! HTML/XHTML to Markdown.
//!
//! A small lenient tokenizer (no DOM, no recursion) feeds an event-driven
//! converter that keeps a bounded stack of the elements that matter for
//! Markdown structure (lists, items, blockquotes, tables, `pre`). Unknown
//! elements are transparent; implied end tags (`<li>`, `<td>`, `<tr>`,
//! `<p>`) are handled the way browsers recover them.

use std::borrow::Cow;
use std::ops::Range;

use encoding_rs::Encoding;

use crate::entities;
use crate::md::{BlockKind, BlockStyle, Inline, Md};
use crate::text;

// ----- decoding ---------------------------------------------------------------

/// Finds a charset declared by `<meta charset>`, `<meta http-equiv>` or the
/// XML declaration in the first bytes of the document.
fn declared_charset(data: &[u8]) -> Option<&'static Encoding> {
    let head = &data[..data.len().min(4096)];
    let lower: Vec<u8> = head.iter().map(u8::to_ascii_lowercase).collect();
    let find_label = |key: &[u8]| -> Option<&'static Encoding> {
        let mut from = 0;
        while let Some(pos) = find(&lower[from..], key) {
            let mut i = from + pos + key.len();
            from = i;
            while i < lower.len() && lower[i].is_ascii_whitespace() {
                i += 1;
            }
            if lower.get(i) != Some(&b'=') {
                continue;
            }
            i += 1;
            while i < lower.len()
                && (lower[i].is_ascii_whitespace() || lower[i] == b'"' || lower[i] == b'\'')
            {
                i += 1;
            }
            let start = i;
            while i < lower.len()
                && (lower[i].is_ascii_alphanumeric()
                    || matches!(lower[i], b'-' | b'_' | b':' | b'.'))
            {
                i += 1;
            }
            if let Some(enc) = Encoding::for_label(&lower[start..i]) {
                return Some(enc);
            }
        }
        None
    };
    let enc = if lower.starts_with(b"<?xml") {
        find_label(b"encoding").or_else(|| find_label(b"charset"))
    } else {
        find_label(b"charset")
    }?;
    // A document that could declare UTF-16 in ASCII is not UTF-16.
    if enc == encoding_rs::UTF_16LE || enc == encoding_rs::UTF_16BE {
        return Some(encoding_rs::UTF_8);
    }
    Some(enc)
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Decodes an HTML document: BOM, declared charset, then detection.
pub(crate) fn decode_bytes(data: &[u8]) -> Cow<'_, str> {
    if text::sniff_bom(data).is_some() {
        return text::decode_lenient(data);
    }
    match declared_charset(data) {
        Some(enc) => text::decode_with(enc, data),
        None => text::decode_lenient(data),
    }
}

// ----- tokenizer --------------------------------------------------------------

#[derive(Debug, PartialEq)]
pub(crate) enum Token<'a> {
    Text(&'a str),
    Start { name: &'a str, self_closing: bool },
    End { name: &'a str },
    Other,
}

pub(crate) struct Tokenizer<'a> {
    src: &'a str,
    pos: usize,
    attrs: Vec<(Range<usize>, Option<Range<usize>>)>,
}

fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0c)
}

impl<'a> Tokenizer<'a> {
    pub(crate) fn new(src: &'a str) -> Self {
        Tokenizer {
            src,
            pos: 0,
            attrs: Vec::new(),
        }
    }

    fn bytes(&self) -> &'a [u8] {
        self.src.as_bytes()
    }

    fn skip_past(&mut self, pat: &str) {
        let hay = &self.bytes()[self.pos..];
        let found = match pat.as_bytes() {
            [b] => memchr::memchr(*b, hay),
            p => memchr::memmem::find(hay, p),
        };
        match found {
            Some(i) => self.pos += i + pat.len(),
            None => self.pos = self.src.len(),
        }
    }

    /// Raw value of an attribute of the last start tag (entities not decoded).
    pub(crate) fn attr(&self, name: &str) -> Option<&'a str> {
        let src = self.src;
        self.attrs.iter().find_map(|(n, v)| {
            if src[n.clone()].eq_ignore_ascii_case(name) {
                Some(v.as_ref().map_or("", |v| &src[v.clone()]))
            } else {
                None
            }
        })
    }

    /// Returns the text up to `</name` and moves past that end tag.
    pub(crate) fn raw_text(&mut self, name: &str) -> &'a str {
        let b = self.bytes();
        let start = self.pos;
        let mut i = start;
        while let Some(off) = memchr::memmem::find(&b[i..], b"</") {
            let at = i + off;
            let n = at + 2;
            let end = n + name.len();
            if end <= b.len()
                && b[n..end].eq_ignore_ascii_case(name.as_bytes())
                && (end == b.len() || is_space(b[end]) || b[end] == b'>' || b[end] == b'/')
            {
                self.pos = end;
                self.skip_past(">");
                return &self.src[start..at];
            }
            i = at + 2;
        }
        self.pos = b.len();
        &self.src[start..]
    }

    pub(crate) fn rest(&mut self) -> &'a str {
        let s = &self.src[self.pos..];
        self.pos = self.src.len();
        s
    }

    pub(crate) fn next_token(&mut self) -> Option<Token<'a>> {
        let b = self.bytes();
        if self.pos >= b.len() {
            return None;
        }
        let start = self.pos;
        if b[start] != b'<' {
            let end = memchr::memchr(b'<', &b[start..]).map_or(b.len(), |i| start + i);
            self.pos = end;
            return Some(Token::Text(&self.src[start..end]));
        }
        let next = b.get(start + 1).copied();
        match next {
            Some(b'!') => {
                if self.src[start..].starts_with("<!--") {
                    self.pos = start + 4;
                    if self.src[self.pos..].starts_with('>') {
                        self.pos += 1;
                    } else if self.src[self.pos..].starts_with("->") {
                        self.pos += 2;
                    } else {
                        self.skip_past("-->");
                    }
                    Some(Token::Other)
                } else if self.src[start..].starts_with("<![CDATA[") {
                    let body = start + 9;
                    let end =
                        memchr::memmem::find(&b[body..], b"]]>").map_or(b.len(), |i| body + i);
                    self.pos = (end + 3).min(b.len());
                    Some(Token::Text(&self.src[body..end]))
                } else {
                    self.pos = start + 2;
                    self.skip_past(">");
                    Some(Token::Other)
                }
            }
            Some(b'?') => {
                self.pos = start + 2;
                self.skip_past(">");
                Some(Token::Other)
            }
            Some(b'/') => {
                let n = start + 2;
                if b.get(n).is_some_and(u8::is_ascii_alphabetic) {
                    let mut e = n;
                    while e < b.len() && !is_space(b[e]) && b[e] != b'/' && b[e] != b'>' {
                        e += 1;
                    }
                    self.pos = e;
                    self.skip_past(">");
                    Some(Token::End {
                        name: &self.src[n..e],
                    })
                } else {
                    self.pos = n;
                    self.skip_past(">");
                    Some(Token::Other)
                }
            }
            Some(c) if c.is_ascii_alphabetic() => {
                let n = start + 1;
                let mut e = n;
                while e < b.len() && !is_space(b[e]) && b[e] != b'/' && b[e] != b'>' {
                    e += 1;
                }
                let name = &self.src[n..e];
                let self_closing = self.parse_attrs(e);
                Some(Token::Start { name, self_closing })
            }
            _ => {
                self.pos = start + 1;
                Some(Token::Text(&self.src[start..start + 1]))
            }
        }
    }

    /// Parses attributes from `i` up to and including `>`; returns whether
    /// the tag was self-closing.
    fn parse_attrs(&mut self, mut i: usize) -> bool {
        let b = self.bytes();
        self.attrs.clear();
        loop {
            while i < b.len() && (is_space(b[i]) || (b[i] == b'/' && b.get(i + 1) != Some(&b'>'))) {
                i += 1;
            }
            if i >= b.len() {
                self.pos = b.len();
                return false;
            }
            if b[i] == b'>' {
                self.pos = i + 1;
                return false;
            }
            if b[i] == b'/' {
                self.pos = i + 2;
                return true;
            }
            let ns = i;
            i += 1;
            while i < b.len() && !is_space(b[i]) && b[i] != b'/' && b[i] != b'>' && b[i] != b'=' {
                i += 1;
            }
            let name = ns..i;
            while i < b.len() && is_space(b[i]) {
                i += 1;
            }
            let mut value = None;
            if b.get(i) == Some(&b'=') {
                i += 1;
                while i < b.len() && is_space(b[i]) {
                    i += 1;
                }
                match b.get(i) {
                    Some(&q @ (b'"' | b'\'')) => {
                        let vs = i + 1;
                        let ve = b[vs..]
                            .iter()
                            .position(|&c| c == q)
                            .map_or(b.len(), |p| vs + p);
                        value = Some(vs..ve);
                        i = (ve + 1).min(b.len());
                    }
                    Some(_) => {
                        let vs = i;
                        while i < b.len() && !is_space(b[i]) && b[i] != b'>' {
                            i += 1;
                        }
                        value = Some(vs..i);
                    }
                    None => {}
                }
            }
            if self.attrs.len() < 64 {
                self.attrs.push((name, value));
            }
        }
    }
}

// ----- tag classification -------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tag {
    A,
    Strong,
    Em,
    Code,
    Strike,
    Block,
    Br,
    Hr,
    Img,
    H(u8),
    Ul,
    Ol,
    Li,
    Dt,
    Dd,
    Blockquote,
    Pre,
    Table,
    Tr,
    Cell,
    Caption,
    Head,
    Body,
    Title,
    SkipRaw,
    TextRaw,
    SkipTree,
    Plaintext,
    Unknown,
}

fn classify(name: &str) -> Tag {
    if name.len() > 12 {
        return Tag::Unknown;
    }
    let mut buf = [0u8; 12];
    let l = &mut buf[..name.len()];
    l.copy_from_slice(name.as_bytes());
    l.make_ascii_lowercase();
    // Strip an XHTML namespace prefix such as `html:p`.
    let l: &[u8] = match l.iter().position(|&c| c == b':') {
        Some(p) => &l[p + 1..],
        None => l,
    };
    match l {
        b"a" => Tag::A,
        b"b" | b"strong" => Tag::Strong,
        b"i" | b"em" | b"cite" | b"dfn" | b"var" => Tag::Em,
        b"code" | b"kbd" | b"samp" | b"tt" => Tag::Code,
        b"s" | b"strike" | b"del" => Tag::Strike,
        b"p" | b"div" | b"section" | b"article" | b"header" | b"footer" | b"nav" | b"aside"
        | b"main" | b"figure" | b"figcaption" | b"address" | b"details" | b"summary"
        | b"center" | b"form" | b"fieldset" | b"legend" | b"hgroup" | b"dl" | b"option" => {
            Tag::Block
        }
        b"br" => Tag::Br,
        b"hr" => Tag::Hr,
        b"img" => Tag::Img,
        b"h1" => Tag::H(1),
        b"h2" => Tag::H(2),
        b"h3" => Tag::H(3),
        b"h4" => Tag::H(4),
        b"h5" => Tag::H(5),
        b"h6" => Tag::H(6),
        b"ul" | b"menu" | b"dir" => Tag::Ul,
        b"ol" => Tag::Ol,
        b"li" => Tag::Li,
        b"dt" => Tag::Dt,
        b"dd" => Tag::Dd,
        b"blockquote" => Tag::Blockquote,
        b"pre" | b"listing" => Tag::Pre,
        b"table" => Tag::Table,
        b"tr" => Tag::Tr,
        b"td" | b"th" => Tag::Cell,
        b"caption" => Tag::Caption,
        b"head" => Tag::Head,
        b"body" | b"html" => Tag::Body,
        b"title" => Tag::Title,
        b"script" | b"style" | b"noscript" | b"iframe" | b"noembed" | b"noframes" => Tag::SkipRaw,
        b"textarea" | b"xmp" => Tag::TextRaw,
        b"svg" | b"math" | b"template" | b"object" | b"select" => Tag::SkipTree,
        b"plaintext" => Tag::Plaintext,
        _ => Tag::Unknown,
    }
}

/// Elements allowed inside `<head>`; anything else implicitly ends it.
fn head_content(name: &str) -> bool {
    [
        "meta", "link", "base", "basefont", "bgsound", "title", "style", "script", "noscript",
        "template",
    ]
    .iter()
    .any(|n| n.eq_ignore_ascii_case(name))
}

// ----- converter ------------------------------------------------------------------

#[derive(Debug)]
enum Open {
    List { ordered: bool, next: u64 },
    Item { marker: String, used: bool },
    Quote,
    Pre,
    Table,
}

const MAX_STACK: usize = 256;

struct Conv<'m> {
    md: &'m mut Md,
    stack: Vec<Open>,
    heading: Option<u8>,
    in_head: bool,
    skip: Option<(String, u32)>,
    pre: String,
    pre_fresh: bool,
    title: Option<String>,
    scratch: String,
}

impl Conv<'_> {
    fn style_parts(&self, upto: usize) -> (String, String, bool) {
        let mut first = String::new();
        let mut rest = String::new();
        let mut list = false;
        for o in &self.stack[..upto] {
            match o {
                Open::Quote => {
                    first.push_str("> ");
                    rest.push_str("> ");
                }
                Open::Item { marker, used } => {
                    list = true;
                    if *used {
                        first.extend(std::iter::repeat_n(' ', marker.len()));
                    } else {
                        first.push_str(marker);
                    }
                    rest.extend(std::iter::repeat_n(' ', marker.len()));
                }
                _ => {}
            }
        }
        (first, rest, list)
    }

    /// Ends the current paragraph with the style of the open containers.
    fn flush(&mut self) {
        self.flush_upto(self.stack.len());
    }

    fn flush_upto(&mut self, upto: usize) {
        if !self.md.has_text() {
            self.md.end_block(&BlockStyle::PARA);
            return;
        }
        let (first, rest, _) = self.style_parts(upto);
        // Only an item's first block is tight with the previous item; later
        // paragraphs of the same item need a blank line.
        let fresh_item = self.stack[..upto]
            .iter()
            .rev()
            .find_map(|o| match o {
                Open::Item { used, .. } => Some(!used),
                _ => None,
            })
            .unwrap_or(false);
        let kind = match self.heading {
            Some(n) => BlockKind::Heading(n),
            None if fresh_item => BlockKind::ListItem,
            None => BlockKind::Para,
        };
        let style = BlockStyle {
            first: &first,
            rest: &rest,
            kind,
        };
        if self.md.end_block(&style) && !self.md.in_table() {
            for o in &mut self.stack[..upto] {
                if let Open::Item { used, .. } = o {
                    *used = true;
                }
            }
        }
    }

    fn push(&mut self, o: Open) -> bool {
        if self.stack.len() >= MAX_STACK {
            return false;
        }
        self.stack.push(o);
        true
    }

    /// Closes stack entries from the top down to and including `idx`.
    fn close_to(&mut self, idx: usize) {
        while self.stack.len() > idx {
            match self.stack.last() {
                Some(Open::Pre) => {
                    self.stack.pop();
                    let code = std::mem::take(&mut self.pre);
                    let (first, rest, _) = self.style_parts(self.stack.len());
                    self.md.code_block(
                        &BlockStyle {
                            first: &first,
                            rest: &rest,
                            kind: BlockKind::Para,
                        },
                        &code,
                    );
                    self.mark_used();
                }
                Some(Open::Table) => {
                    self.flush();
                    self.stack.pop();
                    let (first, rest, _) = self.style_parts(self.stack.len());
                    self.md.table_end(&BlockStyle {
                        first: &first,
                        rest: &rest,
                        kind: BlockKind::Para,
                    });
                    self.mark_used();
                }
                Some(_) => {
                    self.flush();
                    let popped = self.stack.pop();
                    if matches!(popped, Some(Open::List { .. }))
                        && !self.stack.iter().any(|o| matches!(o, Open::List { .. }))
                    {
                        self.md.end_list();
                    }
                }
                None => break,
            }
        }
    }

    fn mark_used(&mut self) {
        if !self.md.in_table() {
            for o in &mut self.stack {
                if let Open::Item { used, .. } = o {
                    *used = true;
                }
            }
        }
    }

    fn in_pre(&self) -> bool {
        self.stack.iter().any(|o| matches!(o, Open::Pre))
    }

    fn table_index(&self) -> Option<usize> {
        self.stack.iter().rposition(|o| matches!(o, Open::Table))
    }

    fn text(&mut self, raw: &str) {
        if self.skip.is_some() {
            return;
        }
        if self.in_head {
            if raw.bytes().all(is_space) {
                return;
            }
            self.in_head = false;
        }
        let decoded;
        let text: &str = if memchr::memchr(b'&', raw.as_bytes()).is_some() {
            self.scratch.clear();
            entities::decode_into(raw, &mut self.scratch);
            decoded = std::mem::take(&mut self.scratch);
            &decoded
        } else {
            decoded = String::new();
            raw
        };
        if self.in_pre() {
            let mut s = text;
            if self.pre_fresh {
                s = s
                    .strip_prefix("\r\n")
                    .or_else(|| s.strip_prefix('\n'))
                    .unwrap_or(s);
            }
            self.pre_fresh = false;
            self.pre.push_str(s);
        } else {
            self.md.text(text);
        }
        if decoded.capacity() > 0 {
            self.scratch = decoded;
        }
    }

    fn start(&mut self, tz: &mut Tokenizer<'_>, name: &str, self_closing: bool) {
        let tag = classify(name);
        if let Some((skip_name, depth)) = &mut self.skip {
            if !self_closing && skip_name.eq_ignore_ascii_case(name) {
                *depth += 1;
            }
            return;
        }
        if self.in_head && !head_content(name) && tag != Tag::Head {
            self.in_head = false;
        }
        if self.in_pre() {
            match tag {
                Tag::Br => self.pre.push('\n'),
                Tag::SkipRaw => {
                    tz.raw_text(name);
                }
                Tag::TextRaw => {
                    let raw = tz.raw_text(name);
                    self.pre.push_str(&entities::decode(raw));
                }
                _ => {}
            }
            return;
        }
        match tag {
            Tag::SkipRaw => {
                if !self_closing {
                    tz.raw_text(name);
                }
            }
            Tag::Title => {
                if !self_closing {
                    let raw = tz.raw_text(name);
                    if self.title.is_none() {
                        let t: Vec<&str> = raw.split_ascii_whitespace().collect();
                        let t = entities::decode(&t.join(" ")).trim().to_owned();
                        if !t.is_empty() {
                            self.title = Some(t);
                        }
                    }
                }
            }
            Tag::TextRaw => {
                if !self_closing {
                    let raw = tz.raw_text(name);
                    self.md.text(&entities::decode(raw));
                }
            }
            Tag::Plaintext => {
                let rest = tz.rest();
                self.md.text_raw(rest);
            }
            Tag::Head => {
                if !self_closing {
                    self.in_head = true;
                }
            }
            Tag::Body => self.in_head = false,
            Tag::SkipTree => {
                if !self_closing {
                    self.skip = Some((name.to_owned(), 1));
                }
            }
            Tag::Br => self.md.line_break(),
            Tag::Img => {
                if let Some(alt) = tz.attr("alt") {
                    let alt = entities::decode(alt);
                    if !alt.trim().is_empty() {
                        self.md.soft_space();
                        self.md.text(&alt);
                        self.md.soft_space();
                    }
                }
            }
            Tag::Hr => {
                self.flush();
                let (first, rest, _) = self.style_parts(self.stack.len());
                self.md.hr(&BlockStyle {
                    first: &first,
                    rest: &rest,
                    kind: BlockKind::Para,
                });
            }
            Tag::Block | Tag::Dt | Tag::Dd => self.flush(),
            Tag::H(n) => {
                self.flush();
                self.heading = Some(n);
            }
            Tag::Ul | Tag::Ol => {
                self.flush();
                if !self_closing {
                    let next = if tag == Tag::Ol {
                        tz.attr("start")
                            .and_then(|s| s.trim().parse::<u64>().ok())
                            .unwrap_or(1)
                    } else {
                        1
                    };
                    self.push(Open::List {
                        ordered: tag == Tag::Ol,
                        next,
                    });
                }
            }
            Tag::Li => {
                // An open item of the current list ends here.
                for i in (0..self.stack.len()).rev() {
                    match self.stack[i] {
                        Open::Item { .. } => {
                            self.close_to(i);
                            break;
                        }
                        Open::List { .. } | Open::Table => break,
                        _ => {}
                    }
                }
                self.flush();
                let marker = match self.stack.iter_mut().rev().find_map(|o| match o {
                    Open::List { ordered, next } => Some((ordered, next)),
                    Open::Item { .. } | Open::Table => None,
                    _ => None,
                }) {
                    Some((true, next)) => {
                        let m = format!("{next}. ");
                        *next = next.saturating_add(1);
                        m
                    }
                    _ => "- ".to_owned(),
                };
                if !self_closing {
                    self.push(Open::Item {
                        marker,
                        used: false,
                    });
                }
            }
            Tag::Blockquote => {
                self.flush();
                if !self_closing {
                    self.push(Open::Quote);
                }
            }
            Tag::Pre => {
                self.flush();
                if !self_closing && self.push(Open::Pre) {
                    self.pre.clear();
                    self.pre_fresh = true;
                }
            }
            Tag::Table => {
                self.flush();
                if !self_closing && self.push(Open::Table) {
                    self.md.table_start();
                }
            }
            Tag::Tr => {
                if let Some(t) = self.table_index() {
                    self.close_to(t + 1);
                    self.md.row_start();
                }
            }
            Tag::Cell => {
                if let Some(t) = self.table_index() {
                    self.close_to(t + 1);
                    let span = tz
                        .attr("colspan")
                        .and_then(|s| s.trim().parse::<u32>().ok())
                        .unwrap_or(1);
                    self.md.cell_start(span);
                } else {
                    self.flush();
                }
            }
            Tag::Caption => {
                if self.table_index().is_some() {
                    self.md.caption_start();
                }
            }
            Tag::A => {
                if self_closing {
                    return;
                }
                let url = tz
                    .attr("href")
                    .map(|h| entities::decode(h).trim().to_owned())
                    .filter(|h| {
                        !h.is_empty()
                            && !h.starts_with('#')
                            && !h.to_ascii_lowercase().starts_with("javascript:")
                    });
                self.md.open(Inline::Link, url);
            }
            Tag::Strong if !self_closing => self.md.open(Inline::Strong, None),
            Tag::Em if !self_closing => self.md.open(Inline::Em, None),
            Tag::Code if !self_closing => self.md.open(Inline::Code, None),
            Tag::Strike if !self_closing => self.md.open(Inline::Strike, None),
            _ => {}
        }
    }

    fn end(&mut self, name: &str) {
        let tag = classify(name);
        if let Some((skip_name, depth)) = &mut self.skip {
            if skip_name.eq_ignore_ascii_case(name) {
                *depth -= 1;
                if *depth == 0 {
                    self.skip = None;
                }
            }
            return;
        }
        if self.in_pre() && tag != Tag::Pre {
            // Only end tags of enclosing containers can end a `pre`.
            let closes_outer = match tag {
                Tag::Table => self.table_index().is_some(),
                Tag::Li => self.stack.iter().any(|o| matches!(o, Open::Item { .. })),
                Tag::Ul | Tag::Ol => self.stack.iter().any(|o| matches!(o, Open::List { .. })),
                Tag::Blockquote => self.stack.iter().any(|o| matches!(o, Open::Quote)),
                Tag::Cell | Tag::Body => true,
                _ => false,
            };
            if !closes_outer {
                return;
            }
        }
        match tag {
            Tag::Block | Tag::Dt | Tag::Dd | Tag::Body => self.flush(),
            Tag::H(_) => {
                self.flush();
                self.heading = None;
            }
            Tag::Head => self.in_head = false,
            Tag::Ul | Tag::Ol => {
                if let Some(i) = self
                    .stack
                    .iter()
                    .rposition(|o| matches!(o, Open::List { .. }))
                {
                    self.close_to(i);
                } else {
                    self.flush();
                }
            }
            Tag::Li => {
                for i in (0..self.stack.len()).rev() {
                    match self.stack[i] {
                        Open::Item { .. } => {
                            self.close_to(i);
                            break;
                        }
                        Open::List { .. } | Open::Table => {
                            self.flush();
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Tag::Blockquote => {
                if let Some(i) = self.stack.iter().rposition(|o| matches!(o, Open::Quote)) {
                    self.close_to(i);
                }
            }
            Tag::Pre => {
                if let Some(i) = self.stack.iter().rposition(|o| matches!(o, Open::Pre)) {
                    self.close_to(i);
                }
            }
            Tag::Table => {
                if let Some(i) = self.table_index() {
                    self.close_to(i);
                }
            }
            Tag::Tr => {
                if let Some(t) = self.table_index() {
                    self.close_to(t + 1);
                    self.md.row_end();
                }
            }
            Tag::Cell => {
                if let Some(t) = self.table_index() {
                    self.close_to(t + 1);
                    self.md.cell_end();
                }
            }
            Tag::Caption => self.md.caption_end(),
            Tag::A => self.md.close(Inline::Link),
            Tag::Strong => self.md.close(Inline::Strong),
            Tag::Em => self.md.close(Inline::Em),
            Tag::Code => self.md.close(Inline::Code),
            Tag::Strike => self.md.close(Inline::Strike),
            _ => {}
        }
    }
}

/// Converts an HTML document into Markdown blocks appended to `md`;
/// returns the document `<title>`.
pub(crate) fn convert(src: &str, md: &mut Md) -> Option<String> {
    let mut conv = Conv {
        md,
        stack: Vec::new(),
        heading: None,
        in_head: false,
        skip: None,
        pre: String::new(),
        pre_fresh: false,
        title: None,
        scratch: String::new(),
    };
    let mut tz = Tokenizer::new(src);
    let mut n = 0u32;
    while let Some(tok) = tz.next_token() {
        match tok {
            Token::Text(t) => conv.text(t),
            Token::Start { name, self_closing } => conv.start(&mut tz, name, self_closing),
            Token::End { name } => conv.end(name),
            Token::Other => {}
        }
        n = n.wrapping_add(1);
        if n % 64 == 0 && conv.md.is_full() {
            break;
        }
    }
    conv.close_to(0);
    conv.flush();
    conv.title
}

#[cfg(test)]
mod tests {
    use super::*;

    fn md(src: &str) -> (String, Option<String>) {
        let mut m = Md::new(1 << 20);
        let title = convert(src, &mut m);
        (m.finish().0, title)
    }

    #[test]
    fn tokenizer_basics() {
        let mut tz = Tokenizer::new("<a href='x>y' b=c d>t</a><!-- c --><br/>");
        assert_eq!(
            tz.next_token(),
            Some(Token::Start {
                name: "a",
                self_closing: false
            })
        );
        assert_eq!(tz.attr("HREF"), Some("x>y"));
        assert_eq!(tz.attr("b"), Some("c"));
        assert_eq!(tz.attr("d"), Some(""));
        assert_eq!(tz.next_token(), Some(Token::Text("t")));
        assert_eq!(tz.next_token(), Some(Token::End { name: "a" }));
        assert_eq!(tz.next_token(), Some(Token::Other));
        assert_eq!(
            tz.next_token(),
            Some(Token::Start {
                name: "br",
                self_closing: true
            })
        );
        assert_eq!(tz.next_token(), None);
    }

    #[test]
    fn structure() {
        let (out, title) = md(
            "<html><head><title> My  &amp; Page </title><style>p{}</style></head><body>\
             <h1>Head</h1><p>Hello <b>bold</b> <i>it</i> <a href=\"https://e.x/\">link</a></p>\
             <ul><li>one<li>two<ol start=3><li>three</ol></ul><blockquote><p>q1<p>q2</blockquote>\
             <pre>\n  code\n   x</pre><script>alert(1)</script><p>a<br>b</p></body></html>",
        );
        assert_eq!(title.as_deref(), Some("My & Page"));
        assert_eq!(
            out,
            "# Head\n\nHello **bold** *it* [link](https://e.x/)\n\n- one\n- two\n  3. three\n\n> q1\n\n> q2\n\n```\n  code\n   x\n```\n\na\nb"
        );
    }

    #[test]
    fn tables() {
        let (out, _) =
            md("<table><caption>Cap</caption><tr><th>A<th>B</tr><tr><td>1<td>x|y</table>");
        assert_eq!(out, "Cap\n\n| A | B |\n| --- | --- |\n| 1 | x\\|y |");
    }

    #[test]
    fn charset_sniffing() {
        let mut doc = b"<meta charset=\"gbk\"><p>".to_vec();
        doc.extend_from_slice(&encoding_rs::GBK.encode("中文").0);
        assert!(decode_bytes(&doc).contains("中文"));
    }
}
