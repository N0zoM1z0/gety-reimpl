//! Rich Text Format to plain text.
//!
//! A byte-level state machine with an explicit group stack: control words
//! switch destinations (text, title, font table, skipped), `\'hh` bytes are
//! buffered and decoded together in the code page of the current font
//! (`\fcharset`/`\cpg` from the font table) or the document's `\ansicpg`, so
//! double-byte code pages work. `\uN` emits a UTF-16 unit (surrogate pairs
//! are joined) and skips `\ucN` fallback characters.

use std::collections::HashMap;

use encoding_rs::{Encoding, WINDOWS_1252};

use crate::error::{Error, Result};
use crate::output::Output;
use crate::text::codepage;
use crate::{ContentFormat, Extracted, Options};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dest {
    Text,
    Title,
    FontTable,
    Skip,
}

#[derive(Clone, Copy, Debug)]
struct Group {
    dest: Dest,
    uc: u32,
    /// `None`: the document default code page.
    enc: Option<&'static Encoding>,
    hidden: bool,
    star: bool,
}

const MAX_DEPTH: usize = 1024;

struct Parser {
    out: Output,
    title: String,
    stack: Vec<Group>,
    overflow: u32,
    cur: Group,
    pending: Vec<u8>,
    skip_chars: u32,
    fonts: HashMap<i32, Option<&'static Encoding>>,
    default_enc: &'static Encoding,
    font_def: Option<i32>,
    high: Option<u16>,
}

/// `\fcharsetN` → code page (`None` = document default).
fn charset_encoding(cs: i32) -> Option<&'static Encoding> {
    let cp = match cs {
        77 => 10000,
        128 => 932,
        129 | 130 => 949,
        134 => 936,
        136 => 950,
        161 => 1253,
        162 => 1254,
        163 => 1258,
        177 => 1255,
        178 => 1256,
        186 => 1257,
        204 => 1251,
        222 => 874,
        238 => 1250,
        _ => return None,
    };
    codepage(cp)
}

/// Destinations whose content is never document text.
fn skipped_destination(word: &[u8]) -> bool {
    matches!(
        word,
        b"colortbl"
            | b"stylesheet"
            | b"pict"
            | b"objdata"
            | b"header"
            | b"headerl"
            | b"headerr"
            | b"headerf"
            | b"footer"
            | b"footerl"
            | b"footerr"
            | b"footerf"
            | b"fldinst"
            | b"themedata"
            | b"colorschememapping"
            | b"datastore"
            | b"latentstyles"
            | b"xmlnstbl"
            | b"listtable"
            | b"listoverridetable"
            | b"revtbl"
            | b"rsidtbl"
            | b"generator"
            | b"pgdsctbl"
            | b"filetbl"
            | b"bkmkstart"
            | b"bkmkend"
            | b"xmlopen"
            | b"docvar"
            | b"nonshppict"
            | b"sp"
            | b"shprslt"
            | b"mmathPr"
            | b"author"
            | b"operator"
            | b"company"
            | b"subject"
            | b"keywords"
            | b"comment"
            | b"doccomm"
            | b"hlinkbase"
            | b"private"
            | b"template"
            | b"listtext"
            | b"pntext"
            | b"pntxta"
            | b"pntxtb"
            | b"info"
            | b"upr"
            | b"fontemb"
            | b"fontfile"
            | b"panose"
            | b"falt"
            | b"atnauthor"
            | b"atnid"
            | b"atndate"
            | b"annotation"
            | b"wgrffmtfilter"
            | b"passwordhash"
            | b"protusertbl"
            | b"userprops"
            | b"objclass"
            | b"objname"
            | b"blipuid"
            | b"defchp"
            | b"defpap"
            | b"tc"
            | b"txe"
            | b"xe"
    )
}

impl Parser {
    fn new(cap: usize) -> Parser {
        let root = Group {
            dest: Dest::Text,
            uc: 1,
            enc: None,
            hidden: false,
            star: false,
        };
        Parser {
            out: Output::new(cap),
            title: String::new(),
            stack: Vec::new(),
            overflow: 0,
            cur: root,
            pending: Vec::new(),
            skip_chars: 0,
            fonts: HashMap::new(),
            default_enc: WINDOWS_1252,
            font_def: None,
            high: None,
        }
    }

    fn accepts_text(&self) -> bool {
        match self.cur.dest {
            Dest::Text => !self.cur.hidden,
            Dest::Title => true,
            _ => false,
        }
    }

    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let enc = self.cur.enc.unwrap_or(self.default_enc);
        let pending = std::mem::take(&mut self.pending);
        let (s, _) = enc.decode_without_bom_handling(&pending);
        self.emit(&s);
        self.pending = pending;
        self.pending.clear();
    }

    fn emit(&mut self, s: &str) {
        match self.cur.dest {
            Dest::Text if !self.cur.hidden => {
                if s.bytes().any(|b| b < 0x20 && b != b'\n' && b != b'\t') {
                    let clean: String = s
                        .chars()
                        .filter(|&c| c >= ' ' || c == '\n' || c == '\t')
                        .collect();
                    self.out.push_str(&clean);
                } else {
                    self.out.push_str(s);
                }
            }
            Dest::Title if self.title.len() < 4096 => self.title.push_str(s),
            _ => {}
        }
    }

    fn emit_char(&mut self, c: char) {
        self.flush();
        self.emit(c.encode_utf8(&mut [0u8; 4]));
    }

    fn byte(&mut self, b: u8) {
        if self.skip_chars > 0 {
            self.skip_chars -= 1;
        } else if self.accepts_text() && self.pending.len() < 1 << 20 {
            self.pending.push(b);
        }
    }

    fn push_group(&mut self) {
        self.flush();
        self.skip_chars = 0;
        if self.stack.len() >= MAX_DEPTH {
            self.overflow += 1;
            return;
        }
        self.stack.push(self.cur);
        self.cur.star = false;
    }

    fn pop_group(&mut self) {
        self.flush();
        self.skip_chars = 0;
        if self.overflow > 0 {
            self.overflow -= 1;
            return;
        }
        if let Some(g) = self.stack.pop() {
            if self.cur.dest == Dest::FontTable && g.dest == Dest::FontTable {
                self.font_def = None;
            }
            self.cur = g;
        }
    }

    fn unicode(&mut self, v: i32) {
        self.flush();
        let unit = (if v < 0 { v + 65_536 } else { v }) as u32 & 0xFFFF;
        let unit = unit as u16;
        let ch = match unit {
            0xD800..=0xDBFF => {
                self.high = Some(unit);
                None
            }
            0xDC00..=0xDFFF => match self.high.take() {
                Some(h) => char::from_u32(
                    0x10000 + ((u32::from(h) - 0xD800) << 10) + (u32::from(unit) - 0xDC00),
                ),
                None => Some('\u{fffd}'),
            },
            u => char::from_u32(u32::from(u)),
        };
        if let Some(c) = ch {
            if self.accepts_text() {
                self.emit(c.encode_utf8(&mut [0u8; 4]));
            }
        }
        self.skip_chars = self.cur.uc;
    }

    fn symbol(&mut self, c: char) {
        if self.skip_chars > 0 {
            self.skip_chars -= 1;
            return;
        }
        if self.accepts_text() {
            self.emit_char(c);
        }
    }

    /// Handles a control word; may advance `j` (for `\bin`).
    fn word(&mut self, word: &[u8], param: Option<i32>, j: &mut usize, len: usize) {
        let star = std::mem::replace(&mut self.cur.star, false);
        match word {
            b"par" | b"line" | b"sect" | b"page" | b"row" | b"lbr" | b"nestrow" => {
                self.symbol('\n')
            }
            b"tab" | b"cell" | b"nestcell" => self.symbol('\t'),
            b"emdash" => self.symbol('\u{2014}'),
            b"endash" => self.symbol('\u{2013}'),
            b"bullet" => self.symbol('\u{2022}'),
            b"lquote" => self.symbol('\u{2018}'),
            b"rquote" => self.symbol('\u{2019}'),
            b"ldblquote" => self.symbol('\u{201c}'),
            b"rdblquote" => self.symbol('\u{201d}'),
            b"emspace" | b"enspace" | b"qmspace" => self.symbol(' '),
            b"u" => self.unicode(param.unwrap_or(0)),
            b"uc" => self.cur.uc = param.unwrap_or(1).clamp(0, 16) as u32,
            b"ansicpg" => {
                self.flush();
                if let Some(enc) = param.and_then(|p| codepage(p as u32)) {
                    self.default_enc = enc;
                }
            }
            b"mac" => self.default_enc = codepage(10000).unwrap_or(WINDOWS_1252),
            b"ansi" | b"pc" | b"pca" => self.default_enc = WINDOWS_1252,
            b"f" => {
                self.flush();
                let n = param.unwrap_or(0);
                if self.cur.dest == Dest::FontTable {
                    self.font_def = Some(n);
                    self.fonts.entry(n).or_insert(None);
                } else {
                    self.cur.enc = self.fonts.get(&n).copied().flatten();
                }
            }
            b"fcharset" => {
                if let (Dest::FontTable, Some(f)) = (self.cur.dest, self.font_def) {
                    let enc = charset_encoding(param.unwrap_or(0));
                    if self.fonts.len() < 10_000 {
                        self.fonts.insert(f, enc);
                    }
                }
            }
            b"cpg" => {
                if let (Dest::FontTable, Some(f)) = (self.cur.dest, self.font_def) {
                    if let Some(enc) = param.and_then(|p| codepage(p as u32)) {
                        self.fonts.insert(f, Some(enc));
                    }
                }
            }
            b"fonttbl" => {
                self.flush();
                self.cur.dest = Dest::FontTable;
            }
            b"title" => {
                self.flush();
                self.cur.dest = Dest::Title;
            }
            b"ud" => {
                self.flush();
                self.cur.dest = Dest::Text;
            }
            b"footnote" => {
                self.flush();
                if self.cur.dest == Dest::Text {
                    self.emit(" ");
                }
            }
            b"bin" => {
                let n = param.unwrap_or(0).max(0) as usize;
                *j = j.saturating_add(n).min(len);
            }
            b"v" => {
                self.flush();
                self.cur.hidden = param != Some(0);
            }
            b"plain" => {
                self.flush();
                self.cur.hidden = false;
            }
            w if skipped_destination(w) => {
                self.flush();
                self.cur.dest = Dest::Skip;
            }
            _ => {
                if star {
                    self.flush();
                    self.cur.dest = Dest::Skip;
                }
            }
        }
    }

    /// Handles the control sequence at `data[i] == b'\\'`; returns the next index.
    fn control(&mut self, data: &[u8], i: usize) -> usize {
        let Some(&c) = data.get(i + 1) else {
            return data.len();
        };
        if c.is_ascii_alphabetic() {
            let s = i + 1;
            let mut j = s;
            while j < data.len() && data[j].is_ascii_alphabetic() && j - s < 32 {
                j += 1;
            }
            let word_end = j;
            let mut param = None;
            if j < data.len() && (data[j] == b'-' || data[j].is_ascii_digit()) {
                let neg = data[j] == b'-';
                if neg {
                    j += 1;
                }
                let mut v: i64 = 0;
                let ds = j;
                while j < data.len() && data[j].is_ascii_digit() && j - ds < 10 {
                    v = v * 10 + i64::from(data[j] - b'0');
                    j += 1;
                }
                let v = if neg { -v } else { v };
                param = Some(v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32);
            }
            if j < data.len() && data[j] == b' ' {
                j += 1;
            }
            if word_end - s == 1 && data[s] == b'u' && param.is_none() {
                // `\u` without a number is not a Unicode escape.
                return j;
            }
            let word = &data[s..word_end];
            self.word(word, param, &mut j, data.len());
            return j;
        }
        match c {
            b'\'' => {
                let hex = data
                    .get(i + 2..i + 4)
                    .and_then(|h| std::str::from_utf8(h).ok())
                    .and_then(|h| u8::from_str_radix(h, 16).ok());
                match hex {
                    Some(v) => {
                        self.byte(v);
                        i + 4
                    }
                    None => i + 2,
                }
            }
            b'*' => {
                self.cur.star = true;
                i + 2
            }
            b'\\' | b'{' | b'}' => {
                self.byte(c);
                i + 2
            }
            b'~' => {
                self.symbol(' ');
                i + 2
            }
            b'_' => {
                self.symbol('-');
                i + 2
            }
            b'\n' | b'\r' => {
                self.symbol('\n');
                i + 2
            }
            _ => i + 2,
        }
    }

    fn run(&mut self, data: &[u8]) {
        let mut i = 0;
        while i < data.len() {
            match data[i] {
                b'{' => {
                    self.push_group();
                    i += 1;
                }
                b'}' => {
                    self.pop_group();
                    i += 1;
                }
                b'\\' => i = self.control(data, i),
                b'\r' | b'\n' => i += 1,
                _ => {
                    let s = i;
                    while i < data.len() && !matches!(data[i], b'{' | b'}' | b'\\' | b'\r' | b'\n')
                    {
                        i += 1;
                    }
                    let mut run = &data[s..i];
                    while self.skip_chars > 0 && !run.is_empty() {
                        self.skip_chars -= 1;
                        run = &run[1..];
                    }
                    if self.accepts_text() && self.pending.len() < 1 << 20 {
                        self.pending.extend_from_slice(run);
                    }
                    if self.pending.len() > 64 * 1024 {
                        // Flushing mid-run could split a double-byte character;
                        // only do it at a safe ASCII byte.
                        if self.pending.last().is_some_and(|&b| b < 0x80) {
                            self.flush();
                        }
                    }
                }
            }
            if self.out.is_full() {
                break;
            }
        }
        self.flush();
    }
}

pub(crate) fn extract(data: &[u8], cut: bool, opts: &Options) -> Result<Extracted> {
    let start = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(data.len());
    let body = &data[start..];
    let body = body.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(body);
    if !body.starts_with(b"{\\rtf") {
        return Err(Error::Malformed("missing {\\rtf header".into()));
    }
    let mut p = Parser::new(opts.max_bytes);
    p.run(body);
    let mut out = p.out;
    if cut {
        out.mark_truncated();
    }
    let truncated = out.truncated;
    let mut text = out.text;
    let trimmed = text.trim_end().len();
    text.truncate(trimmed);
    let title = p.title.split_whitespace().collect::<Vec<_>>().join(" ");
    Ok(Extracted {
        text,
        format: ContentFormat::Plaintext,
        pages: Vec::new(),
        anchors: Vec::new(),
        title: if title.is_empty() { None } else { Some(title) },
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rtf(s: &str) -> Extracted {
        extract(s.as_bytes(), false, &Options::default()).unwrap()
    }

    #[test]
    fn basics() {
        let e = rtf(&r"{\rtf1\ansi\ansicpg1252\deff0{\fonttbl{\f0 Arial;}}{\info{\title My Doc}}{\colortbl;\red0\green0\blue0;}\pard Hello \b bold\b0  caf\'e9\par Line\tab two%u8364?\par{\*\generator x;}end}".replace('%', "\\"));
        assert_eq!(e.text, "Hello bold café\nLine\ttwo€\nend");
        assert_eq!(e.title.as_deref(), Some("My Doc"));
    }

    #[test]
    fn double_byte_fonts() {
        let e = rtf(
            r"{\rtf1\ansi\ansicpg936{\fonttbl{\f0\fnil\fcharset134 SimSun;}{\f1\fcharset0 Arial;}}\f0\'d6\'d0\'ce\'c4\f1  ok}",
        );
        assert_eq!(e.text, "中文 ok");
    }

    #[test]
    fn unicode_and_fields() {
        let e = rtf(&r"{\rtf1\uc1%u-10179\'3f%u-8704\'3f {\field{\*\fldinst HYPERLINK x}{\fldrslt link}} \uc0%u20013 x}".replace('%', "\\"));
        assert_eq!(e.text, "\u{1F600} link 中x");
    }

    #[test]
    fn rejects_non_rtf() {
        assert!(extract(b"hello", false, &Options::default()).is_err());
    }
}
