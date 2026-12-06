//! The search window's view model, independent of the windowing system:
//! search responses become rows, filter choices become search parameters,
//! plus relative times, sizes, the status line, hotkey parsing and the
//! highlighting of query terms in previews. Everything here is unit-tested
//! on every platform; the Windows UI only draws what it gets from here.

#![cfg_attr(not(windows), allow(dead_code))] // used by the Windows UI modules

use crate::i18n::{S, t, tf};
use gy_catalog::FileType;
use gy_host::search::SearchParams;
use serde_json::Value;

/// Results requested per page.
pub const PAGE: usize = 50;
/// Longest preview text laid out at once, in UTF-16 units.
pub const PREVIEW_MAX: usize = 60_000;
/// Most highlighted terms in one preview.
pub const PREVIEW_MAX_HIGHLIGHTS: usize = 2_000;

/// Text with highlighted UTF-16 ranges (`start..end`), as DirectWrite
/// indexes text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Highlighted {
    pub text: String,
    pub ranges: Vec<(u32, u32)>,
}

/// A snippet of a result: one line of text around matches.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snippet {
    pub text: Highlighted,
    /// Position of the snippet in the document, in UTF-16 units.
    pub offset: Option<usize>,
}

/// One search result as the window shows it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hit {
    pub connector_id: String,
    pub doc_id: String,
    pub title: Highlighted,
    pub path: String,
    pub snippets: Vec<Snippet>,
    /// Bit set of matched strategies: 1 title, 2 content, 4 semantic.
    pub strategies: u32,
    /// Last update, Unix seconds.
    pub updated: Option<i64>,
    /// The reference's `doc_type` (`file:pdf`, `fs:folder`, …).
    pub doc_type: String,
    pub score: f64,
}

impl Hit {
    pub fn is_folder(&self) -> bool {
        self.doc_type == "fs:folder"
    }

    /// Lower-case extension of the file name (without the dot).
    pub fn extension(&self) -> String {
        match self.doc_type.strip_prefix("file:") {
            Some(e) => e.to_string(),
            None => extension_of(&self.path),
        }
    }

    /// Where the preview should start: the first snippet's position.
    pub fn focus_offset(&self) -> Option<usize> {
        self.snippets.iter().find_map(|s| s.offset)
    }
}

pub fn extension_of(path: &str) -> String {
    let name = path.rsplit(['\\', '/']).next().unwrap_or(path);
    match name.rfind('.') {
        Some(i) if i > 0 => name[i + 1..].to_ascii_lowercase(),
        _ => String::new(),
    }
}

/// Labels of the matched strategies, in display order.
pub fn strategy_labels(bits: u32) -> Vec<&'static str> {
    let mut out = Vec::new();
    if bits & 1 != 0 {
        out.push(t(S::BadgeTitle));
    }
    if bits & 2 != 0 {
        out.push(t(S::BadgeContent));
    }
    if bits & 4 != 0 {
        out.push(t(S::BadgeSemantic));
    }
    out
}

/// Whether an extension (lower case, no dot) is an image the preview
/// decodes.
pub fn is_image_ext(ext: &str) -> bool {
    FileType::from_extension(ext) == Some(FileType::Image)
}

/// Size to show an image of `w`×`h` pixels in a `box_w`×`box_h` box: the
/// aspect ratio is kept and the image is never enlarged beyond `max_up`
/// times its own size. At least 1×1.
pub fn fit_image(w: u32, h: u32, box_w: f32, box_h: f32, max_up: f32) -> (u32, u32) {
    if w == 0 || h == 0 {
        return (1, 1);
    }
    let k = (box_w.max(1.0) / w as f32).min(box_h.max(1.0) / h as f32).min(max_up);
    (((w as f32 * k).round() as u32).max(1), ((h as f32 * k).round() as u32).max(1))
}

/// The host's `semantic_status` of a response.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SemanticStatus {
    #[default]
    Included,
    NotReady,
    NotRequested,
    Unavailable,
}

impl SemanticStatus {
    fn parse(s: &str) -> SemanticStatus {
        match s {
            "not_ready" => SemanticStatus::NotReady,
            "not_requested" => SemanticStatus::NotRequested,
            "unavailable" => SemanticStatus::Unavailable,
            _ => SemanticStatus::Included,
        }
    }

    /// Notice shown above the results, if any.
    pub fn notice(self) -> Option<&'static str> {
        match self {
            SemanticStatus::NotReady => Some(t(S::NoticeSemanticNotReady)),
            _ => None,
        }
    }
}

/// One page of results.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Page {
    pub hits: Vec<Hit>,
    pub total: usize,
    pub offset: usize,
    pub semantic: SemanticStatus,
}

fn u32_of(v: &Value) -> u32 {
    v.as_u64().unwrap_or(0).min(u32::MAX as u64) as u32
}

/// `{"text": "...", "highlights": [{"utf16_range": {"start": 0, "end": 3}}]}`.
/// Line breaks and tabs become spaces (one UTF-16 unit each, so the ranges
/// stay valid); ranges are clamped to the text.
pub fn parse_highlighted(v: &Value) -> Highlighted {
    let text: String = v["text"].as_str().unwrap_or("").chars().map(|c| if matches!(c, '\n' | '\r' | '\t') { ' ' } else { c }).collect();
    let len = text.encode_utf16().count() as u32;
    let mut ranges: Vec<(u32, u32)> = v["highlights"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|h| {
            let r = &h["utf16_range"];
            let (s, e) = (u32_of(&r["start"]).min(len), u32_of(&r["end"]).min(len));
            (s < e).then_some((s, e))
        })
        .collect();
    ranges.sort_unstable();
    Highlighted { text, ranges }
}

/// A search response (`result` of the `search` method, or the whole
/// `{"ok": true, "result": …}` envelope) as a page of rows.
pub fn parse_page(v: &Value) -> Page {
    let r = if v.get("result").is_some() { &v["result"] } else { v };
    let hits = r["results"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|x| Hit {
            connector_id: x["connector_id"].as_str().unwrap_or("").to_string(),
            doc_id: x["doc_id"].as_str().unwrap_or("").to_string(),
            title: parse_highlighted(&x["title"]),
            path: x["meta_info"]["doc_link"]["data"].as_str().unwrap_or("").to_string(),
            snippets: x["snippets"]
                .as_array()
                .into_iter()
                .flatten()
                .take(2)
                .map(|s| Snippet { text: lead_into(&parse_highlighted(&s["highlighted_text"]), SNIPPET_LEAD), offset: s["utf16_chars_offset"].as_u64().map(|o| o as usize) })
                .collect(),
            strategies: u32_of(&x["matched_strategies"]),
            updated: x["update_time"].as_str().and_then(parse_time),
            doc_type: x["doc_type"].as_str().unwrap_or("").to_string(),
            score: x["match_score"].as_f64().unwrap_or(0.0),
        })
        .collect();
    Page {
        hits,
        total: r["total_count"].as_u64().unwrap_or(0) as usize,
        offset: r["offset"].as_u64().unwrap_or(0) as usize,
        semantic: SemanticStatus::parse(r["semantic_status"].as_str().unwrap_or("")),
    }
}

/// Most UTF-16 units shown before a snippet's first highlight.
pub const SNIPPET_LEAD: usize = 40;

/// Keep the first highlight of a one-line snippet in view: when more than
/// `lead` UTF-16 units precede it, drop the start (at a word boundary when
/// one is near) and put `…` in its place; ranges move along.
pub fn lead_into(h: &Highlighted, lead: usize) -> Highlighted {
    let Some(&(first, _)) = h.ranges.first() else { return h.clone() };
    if (first as usize) <= lead {
        return h.clone();
    }
    let want = first as usize - lead / 2;
    let mut u = 0usize;
    let mut cut = 0usize; // byte index
    for (b, c) in h.text.char_indices() {
        if u >= want {
            cut = b;
            break;
        }
        u += c.len_utf16();
    }
    // Start at the next word if one begins within a few characters.
    if let Some(sp) = h.text[cut..].char_indices().take(12).find(|(_, c)| *c == ' ').map(|(i, _)| cut + i + 1)
        && h.text[..sp].encode_utf16().count() < first as usize
    {
        cut = sp;
    }
    let shift = h.text[..cut].encode_utf16().count() as u32;
    let text = format!("…{}", &h.text[cut..]);
    let ranges = h.ranges.iter().filter(|r| r.1 > shift).map(|&(s, e)| (s.max(shift) - shift + 1, e - shift + 1)).collect();
    Highlighted { text, ranges }
}

/// RFC 3339 → Unix seconds.
pub fn parse_time(s: &str) -> Option<i64> {
    gy_core::time::parse_iso8601(s, 0, false).map(|ft| (ft as i64 - gy_core::time::FILETIME_UNIX_EPOCH as i64).div_euclid(10_000_000))
}

// ---------------------------------------------------------------- filters

/// The type filter of the filter row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TypeFilter {
    #[default]
    All,
    Documents,
    Pdf,
    Word,
    Excel,
    PowerPoint,
    Markdown,
    Text,
    Images,
}

impl TypeFilter {
    pub const ALL: [TypeFilter; 9] = [
        TypeFilter::All,
        TypeFilter::Documents,
        TypeFilter::Pdf,
        TypeFilter::Word,
        TypeFilter::Excel,
        TypeFilter::PowerPoint,
        TypeFilter::Markdown,
        TypeFilter::Text,
        TypeFilter::Images,
    ];

    fn text(self) -> S {
        match self {
            TypeFilter::All => S::TypeAll,
            TypeFilter::Documents => S::TypeDocuments,
            TypeFilter::Pdf => S::TypePdf,
            TypeFilter::Word => S::TypeWord,
            TypeFilter::Excel => S::TypeExcel,
            TypeFilter::PowerPoint => S::TypePowerPoint,
            TypeFilter::Markdown => S::TypeMarkdown,
            TypeFilter::Text => S::TypeText,
            TypeFilter::Images => S::TypeImages,
        }
    }

    /// The label in the current language.
    pub fn label(self) -> &'static str {
        t(self.text())
    }

    /// The English label (a stable name for command-line options).
    pub fn key(self) -> &'static str {
        self.text().get(crate::i18n::Lang::En)
    }

    fn types(self) -> Vec<FileType> {
        match self {
            TypeFilter::All => Vec::new(),
            TypeFilter::Documents => FileType::ALL.into_iter().filter(|t| *t != FileType::Image).collect(),
            TypeFilter::Pdf => vec![FileType::Pdf],
            TypeFilter::Word => vec![FileType::Word],
            TypeFilter::Excel => vec![FileType::Excel],
            TypeFilter::PowerPoint => vec![FileType::PowerPoint],
            TypeFilter::Markdown => vec![FileType::Markdown],
            TypeFilter::Text => vec![FileType::Text],
            TypeFilter::Images => vec![FileType::Image],
        }
    }

    /// Extensions the filter admits (empty = no restriction).
    pub fn extensions(self) -> Vec<String> {
        self.types().into_iter().flat_map(|t| t.extensions().iter().map(|e| e.to_string())).collect()
    }
}

/// The update-time filter of the filter row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimeFilter {
    #[default]
    Any,
    Week,
    Month,
    Year,
}

impl TimeFilter {
    pub const ALL: [TimeFilter; 4] = [TimeFilter::Any, TimeFilter::Week, TimeFilter::Month, TimeFilter::Year];

    pub fn label(self) -> &'static str {
        t(match self {
            TimeFilter::Any => S::TimeAny,
            TimeFilter::Week => S::TimeWeek,
            TimeFilter::Month => S::TimeMonth,
            TimeFilter::Year => S::TimeYear,
        })
    }

    /// Lower bound as ISO 8601 for `update_time_from`, given the current
    /// Unix time and the local UTC offset.
    pub fn from(self, now: i64, offset_secs: i32) -> Option<String> {
        let at = |t: i64| gy_core::time::filetime_to_rfc3339(gy_core::time::unix_to_filetime(t), offset_secs);
        match self {
            TimeFilter::Any => None,
            TimeFilter::Week => Some(at(now - 7 * 86_400)),
            TimeFilter::Month => Some(at(now - 30 * 86_400)),
            TimeFilter::Year => {
                let (y, _, _) = gy_core::time::civil_from_days((now + offset_secs as i64).div_euclid(86_400));
                Some(format!("{y:04}-01-01"))
            }
        }
    }
}

/// Everything the filter row selects.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Filters {
    /// Connector id; `None` = all sources.
    pub source: Option<String>,
    pub ty: TypeFilter,
    pub time: TimeFilter,
}

/// Search parameters for a query, the filters and a page offset.
pub fn params(query: &str, f: &Filters, offset: usize, now: i64, offset_secs: i32) -> SearchParams {
    SearchParams {
        query: query.trim().to_string(),
        limit: Some(PAGE),
        offset,
        connectors: f.source.iter().cloned().collect(),
        extensions: f.ty.extensions(),
        update_time_from: f.time.from(now, offset_secs),
        ..Default::default()
    }
}

// ---------------------------------------------------------------- formatting

/// Unix seconds now.
pub fn now_unix() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/// `just now`, `5 min ago`, `3 h ago`, `yesterday`, `4 days ago`,
/// `Mar 4` (this year), `2025-03-04` (earlier), in local time.
pub fn relative_time(at: i64, now: i64, offset_secs: i32) -> String {
    let diff = now - at;
    let day = |x: i64| (x + offset_secs as i64).div_euclid(86_400);
    let days = day(now) - day(at);
    if diff < 0 {
        return absolute_date(at, now, offset_secs);
    }
    if diff < 60 {
        return t(S::JustNow).into();
    }
    if diff < 3600 {
        return tf(S::MinutesAgo, &[&(diff / 60)]);
    }
    if days == 0 {
        return tf(S::HoursAgo, &[&(diff / 3600)]);
    }
    if days == 1 {
        return t(S::Yesterday).into();
    }
    if days < 7 {
        return tf(S::DaysAgo, &[&days]);
    }
    absolute_date(at, now, offset_secs)
}

fn absolute_date(at: i64, now: i64, offset_secs: i32) -> String {
    let civil = |x: i64| gy_core::time::civil_from_days((x + offset_secs as i64).div_euclid(86_400));
    let (y, m, d) = civil(at);
    let (ny, _, _) = civil(now);
    if y == ny { tf(S::MonthDay, &[&MONTHS[(m - 1) as usize], &m, &d]) } else { format!("{y:04}-{m:02}-{d:02}") }
}

/// Local date and time: `2026-11-03 14:22`.
pub fn date_time(t: i64, offset_secs: i32) -> String {
    let local = t + offset_secs as i64;
    let (y, m, d) = gy_core::time::civil_from_days(local.div_euclid(86_400));
    let sod = local.rem_euclid(86_400);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}", sod / 3600, sod / 60 % 60)
}

/// `0 B`, `812 B`, `12.3 KB`, `4.0 MB`, `1.2 GB`.
pub fn format_size(n: u64) -> String {
    const UNITS: [&str; 4] = ["KB", "MB", "GB", "TB"];
    if n < 1024 {
        return format!("{n} B");
    }
    let mut v = n as f64 / 1024.0;
    let mut i = 0;
    while v >= 1024.0 && i + 1 < UNITS.len() {
        v /= 1024.0;
        i += 1;
    }
    format!("{v:.1} {}", UNITS[i])
}

/// `597164` → `597,164`.
pub fn group_digits(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Human name of a document type: `PDF`, `Word`, `Folder`, `LOG file`.
pub fn type_label(doc_type: &str, path: &str) -> String {
    if doc_type == "fs:folder" {
        return t(S::TypeFolder).into();
    }
    let ext = doc_type.strip_prefix("file:").map(str::to_string).unwrap_or_else(|| extension_of(path));
    match FileType::from_extension(&ext) {
        Some(ty) if ty.label().eq_ignore_ascii_case(&ext) => file_type_label(ty).to_string(),
        Some(ty) => format!("{} ({})", file_type_label(ty), ext.to_ascii_uppercase()),
        None if ext.is_empty() => t(S::TypeFile).into(),
        None => tf(S::TypeExtFile, &[&ext.to_ascii_uppercase()]),
    }
}

/// A file type's name in the current language (brand names stay).
fn file_type_label(ty: FileType) -> &'static str {
    match ty {
        FileType::Text => t(S::TypeText),
        FileType::Image => t(S::TypeImage),
        other => other.label(),
    }
}

/// One line summing up the host status (`gety status` shape).
pub fn status_line(status: &Value) -> String {
    let i = &status["indexing"];
    if i.is_null() {
        return t(S::StatusStarting).into();
    }
    let n = |k: &str| i[k].as_u64().unwrap_or(0);
    let mut parts = vec![tf(S::StatusDocs, &[&group_digits(n("files"))])];
    if i["paused"] == Value::Bool(true) {
        parts.insert(0, t(S::StatusPaused).into());
    }
    if n("pending_extract") > 0 {
        parts.push(tf(S::StatusPending, &[&group_digits(n("pending_extract"))]));
    }
    let (done, pending) = (n("semantic_done"), n("semantic_pending"));
    if pending > 0 {
        parts.push(tf(S::StatusSemantic, &[&group_digits(done), &group_digits(done + pending)]));
    }
    if n("failed") > 0 {
        parts.push(tf(S::StatusFailed, &[&group_digits(n("failed"))]));
    }
    if let Some(e) = status["errors"].as_array().filter(|e| !e.is_empty()) {
        parts.push(if e.len() == 1 { t(S::StatusOneError).into() } else { tf(S::StatusErrors, &[&e.len()]) });
    }
    parts.join(" · ")
}

// ---------------------------------------------------------------- hotkey

pub const MOD_ALT: u32 = 0x1;
pub const MOD_CONTROL: u32 = 0x2;
pub const MOD_SHIFT: u32 = 0x4;
pub const MOD_WIN: u32 = 0x8;

/// Parse a hotkey like `Alt+Space`, `Ctrl+Shift+K` or the Tauri-style
/// `CommandOrControl+Shift+Space` into `RegisterHotKey` modifiers and a
/// virtual-key code. A key without modifiers is only accepted for F-keys.
pub fn parse_hotkey(s: &str) -> Option<(u32, u32)> {
    let mut mods = 0;
    let mut key = None;
    let parts: Vec<&str> = s.split('+').map(str::trim).collect();
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            return None;
        }
        let p = part.to_ascii_lowercase();
        let m = match p.as_str() {
            "ctrl" | "control" | "cmdorctrl" | "commandorcontrol" | "cmd" | "command" => Some(MOD_CONTROL),
            "alt" | "option" | "menu" => Some(MOD_ALT),
            "shift" => Some(MOD_SHIFT),
            "win" | "super" | "meta" | "windows" => Some(MOD_WIN),
            _ => None,
        };
        if let Some(m) = m {
            if i + 1 == parts.len() {
                return None; // a modifier alone
            }
            mods |= m;
            continue;
        }
        if key.is_some() || i + 1 != parts.len() {
            return None; // two keys, or a key before a modifier
        }
        key = Some(vk_of(&p)?);
    }
    let key = key?;
    let is_fkey = (0x70..=0x87).contains(&key);
    (mods != 0 || is_fkey).then_some((mods, key))
}

fn vk_of(p: &str) -> Option<u32> {
    let b = p.as_bytes();
    if b.len() == 1 && b[0].is_ascii_alphanumeric() {
        return Some(b[0].to_ascii_uppercase() as u32);
    }
    if let Some(n) = p.strip_prefix('f').and_then(|n| n.parse::<u32>().ok()).filter(|n| (1..=24).contains(n)) {
        return Some(0x70 + n - 1);
    }
    Some(match p {
        "space" => 0x20,
        "enter" | "return" => 0x0D,
        "tab" => 0x09,
        "esc" | "escape" => 0x1B,
        "backspace" => 0x08,
        "insert" => 0x2D,
        "delete" | "del" => 0x2E,
        "home" => 0x24,
        "end" => 0x23,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        "left" => 0x25,
        "up" => 0x26,
        "right" => 0x27,
        "down" => 0x28,
        "`" | "backquote" => 0xC0,
        "-" | "minus" => 0xBD,
        "=" | "equal" => 0xBB,
        "[" => 0xDB,
        "]" => 0xDD,
        "\\" | "backslash" => 0xDC,
        ";" | "semicolon" => 0xBA,
        "'" | "quote" => 0xDE,
        "," | "comma" => 0xBC,
        "." | "period" => 0xBE,
        "/" | "slash" => 0xBF,
        _ => return None,
    })
}

// ---------------------------------------------------------------- PDF pages

/// A PDF preview: where its pages sit in the scrolling body. Pages are
/// rendered on demand (`render::PdfPageBitmap`) for the ones in view.
#[derive(Clone, Debug)]
pub struct PdfLayout {
    pub path: String,
    /// `(left, top, width, height)` of every page in body pixels.
    pub pages: Vec<(f32, f32, f32, f32)>,
    /// The first page (0-based) holding a query term, scrolled to first.
    pub first_hit: Option<usize>,
    /// The highlighted terms.
    pub terms: Vec<String>,
    /// Page sizes in points, for laying out again at another zoom.
    pub sizes: Vec<(f32, f32)>,
    /// The body width the pages fit at 100 % and the UI scale.
    pub fit_width: f32,
    pub scale: f32,
    /// Zoom factor (1 = pages as wide as the body).
    pub zoom: f32,
}

/// Gap between PDF pages and around them.
pub const PDF_GAP: f32 = 8.0;
/// Tallest page bitmap (pixels); taller pages are drawn narrower.
pub const PDF_MAX_SIDE: f32 = 8192.0;
/// Zoom steps of a PDF preview (1 = pages as wide as the pane).
pub const PDF_ZOOM: [f32; 8] = [0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0];

impl PdfLayout {
    /// Lay pages of `sizes` points out `width` pixels wide (narrower if a
    /// page would exceed [`PDF_MAX_SIDE`]), `s` the UI scale.
    pub fn new(path: String, sizes: &[(f32, f32)], width: f32, s: f32, first_hit: Option<usize>, terms: Vec<String>) -> PdfLayout {
        let mut l = PdfLayout { path, pages: Vec::new(), first_hit, terms, sizes: sizes.to_vec(), fit_width: width, scale: s, zoom: 1.0 };
        l.lay_out();
        l
    }

    /// The same document at zoom `z` (clamped to [`PDF_ZOOM`]).
    pub fn zoomed(&self, z: f32) -> PdfLayout {
        let mut l = PdfLayout { pages: Vec::new(), zoom: z.clamp(PDF_ZOOM[0], PDF_ZOOM[PDF_ZOOM.len() - 1]), ..self.clone() };
        l.lay_out();
        l
    }

    fn lay_out(&mut self) {
        let width = (self.fit_width * self.zoom).floor().max(1.0);
        let gap = (PDF_GAP * self.scale).round();
        let mut top = gap;
        self.pages = self
            .sizes
            .iter()
            .map(|&(pw, ph)| {
                let mut w = width;
                let mut h = (w * ph / pw.max(1.0)).round().max(1.0);
                if h > PDF_MAX_SIDE {
                    w = (w * PDF_MAX_SIDE / h).floor().max(1.0);
                    h = PDF_MAX_SIDE;
                }
                // Narrower pages are centred in the body (or the widest page).
                let r = (((width.max(self.fit_width) - w) / 2.0).max(0.0).round(), top, w, h);
                top += h + gap;
                r
            })
            .collect();
    }

    /// Width of the laid-out pages (at least the body's).
    pub fn content_width(&self) -> f32 {
        self.pages.iter().map(|p| p.0 + p.2).fold(self.fit_width, f32::max)
    }

    /// The page shown at body offset `y` (the last page above it in a gap).
    pub fn page_at(&self, y: f32) -> usize {
        self.pages.partition_point(|&(_, t, _, _)| t <= y).saturating_sub(1)
    }

    /// The zoom step after `z` going `up` or down (see [`PDF_ZOOM`]).
    pub fn next_zoom(z: f32, up: bool) -> f32 {
        if up {
            PDF_ZOOM.iter().copied().find(|&s| s > z + 1e-3).unwrap_or(PDF_ZOOM[PDF_ZOOM.len() - 1])
        } else {
            PDF_ZOOM.iter().rev().copied().find(|&s| s < z - 1e-3).unwrap_or(PDF_ZOOM[0])
        }
    }

    /// Height of the laid-out pages, gaps included.
    pub fn height(&self) -> f32 {
        self.pages.last().map_or(0.0, |&(_, t, _, h)| t + h) + self.pages.first().map_or(0.0, |p| p.1)
    }

    /// Pages intersecting `top..bottom` (body coordinates).
    pub fn visible(&self, top: f32, bottom: f32) -> std::ops::Range<usize> {
        let first = self.pages.partition_point(|&(_, t, _, h)| t + h < top);
        let end = self.pages.partition_point(|&(_, t, _, _)| t <= bottom);
        first..end.max(first)
    }
}

// ---------------------------------------------------------------- preview

/// Terms of a query worth highlighting in a preview: words without
/// quotes, operators and exclusions, lower-cased, longest first.
pub fn query_terms(q: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in q.split_whitespace() {
        if matches!(w, "OR" | "AND" | "NOT") || w.starts_with('-') {
            continue;
        }
        let t: String = w.trim_matches(|c: char| matches!(c, '"' | '\'' | '(' | ')' | '*')).to_lowercase();
        if !t.is_empty() && !out.contains(&t) {
            out.push(t);
        }
    }
    out.sort_by_key(|t| std::cmp::Reverse(t.chars().count()));
    out
}

fn fold(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

/// Scripts written without spaces: a match may start anywhere.
fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0x20000..=0x2FFFF)
}

/// UTF-16 ranges of the terms in `text`, case-insensitive. A match starts
/// at a word start (after a non-alphanumeric character, at a lower-to-upper
/// case change, or anywhere in CJK text) and may end inside a word, like
/// the full-text index's prefix terms. Ranges are sorted and disjoint; at
/// most `max` are returned.
pub fn find_terms(text: &str, terms: &[String], max: usize) -> Vec<(u32, u32)> {
    let terms: Vec<Vec<char>> = terms.iter().map(|t| t.chars().map(fold).collect()).filter(|t: &Vec<char>| !t.is_empty()).collect();
    if terms.is_empty() || max == 0 {
        return Vec::new();
    }
    let chars: Vec<char> = text.chars().collect();
    let folded: Vec<char> = chars.iter().map(|&c| fold(c)).collect();
    let mut out = Vec::new();
    let mut u16pos = 0u32;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let start_ok = i == 0 || {
            let p = chars[i - 1];
            !p.is_alphanumeric() || is_cjk(c) || is_cjk(p) || (p.is_lowercase() && c.is_uppercase())
        };
        let mut matched = 0;
        if start_ok {
            for t in &terms {
                if folded.len() - i >= t.len() && folded[i..i + t.len()] == t[..] {
                    matched = t.len();
                    break; // terms are sorted longest first
                }
            }
        }
        if matched > 0 {
            let len: u32 = chars[i..i + matched].iter().map(|c| c.len_utf16() as u32).sum();
            out.push((u16pos, u16pos + len));
            if out.len() >= max {
                break;
            }
            u16pos += len;
            i += matched;
        } else {
            u16pos += c.len_utf16() as u32;
            i += 1;
        }
    }
    out
}

/// The part of a document the preview lays out: all of it when it is
/// short, otherwise `max` UTF-16 units starting a little before `focus`
/// (at a line start). Returns the UTF-16 offset of the part and the part.
pub fn preview_window(text: &str, focus: usize, max: usize) -> (usize, &str) {
    let total: usize = text.encode_utf16().count();
    if total <= max {
        return (0, text);
    }
    let want = focus.min(total).saturating_sub(max / 5);
    // Byte index of the UTF-16 position `want`, then back to a line start
    // (at most 2000 bytes back).
    let mut u = 0usize;
    let mut start_byte = text.len();
    for (b, c) in text.char_indices() {
        if u >= want {
            start_byte = b;
            break;
        }
        u += c.len_utf16();
    }
    if let Some(nl) = text[..start_byte].rfind('\n').filter(|&nl| start_byte - nl < 2000) {
        start_byte = nl + 1;
    }
    let start_u16 = text[..start_byte].encode_utf16().count();
    let mut end_byte = text.len();
    let mut n = 0usize;
    for (b, c) in text[start_byte..].char_indices() {
        if n + c.len_utf16() > max {
            end_byte = start_byte + b;
            break;
        }
        n += c.len_utf16();
    }
    (start_u16, &text[start_byte..end_byte])
}

/// What the preview pane shows for one result, before layout.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreviewData {
    pub title: String,
    pub path: String,
    /// `PDF · 12.3 KB · Updated 2026-11-03 14:22`.
    pub meta: String,
    /// The laid-out part of the text.
    pub text: String,
    /// Query terms in `text` (UTF-16 ranges).
    pub highlights: Vec<(u32, u32)>,
    /// Where to scroll to (UTF-16 offset in `text`).
    pub focus: Option<u32>,
    /// A line above the text (partial document, no text, file fallback).
    pub note: Option<String>,
}

/// Extensions whose file can be shown as text when the index holds no
/// extracted text for it.
const TEXT_EXTENSIONS: &[&str] = &[
    "txt", "md", "markdown", "html", "htm", "csv", "tsv", "json", "jsonl", "log", "xml", "yaml", "yml", "ini", "toml", "cfg", "conf", "rs",
    "py", "js", "ts", "c", "h", "cpp", "hpp", "cs", "java", "go", "rb", "php", "sh", "ps1", "bat", "css", "sql", "tex", "rst",
];

/// Largest file read for the text fallback.
const FALLBACK_MAX_BYTES: u64 = 8 << 20;

/// The text of a plain-text file (UTF-8, or UTF-16 with a byte-order
/// mark), for previews of documents without extracted text.
pub fn fallback_text(path: &str) -> Option<String> {
    if !TEXT_EXTENSIONS.contains(&extension_of(path).as_str()) {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > FALLBACK_MAX_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    let text = if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        String::from_utf16_lossy(&rest.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>())
    } else if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        String::from_utf16_lossy(&rest.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect::<Vec<_>>())
    } else {
        String::from_utf8_lossy(bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes)).into_owned()
    };
    Some(text.replace("\r\n", "\n"))
}

/// Build the preview of `hit` from its document (`doc.get` result) or,
/// when the index has no text for it, the file's own text.
pub fn preview_data(hit: &Hit, doc: Option<&Value>, file_text: Option<String>, query: &str, offset_secs: i32) -> PreviewData {
    let indexed = doc.and_then(|d| d["content"].as_str()).filter(|c| !c.trim().is_empty());
    let (full, mut note): (String, Option<String>) = match (indexed, file_text) {
        (Some(c), _) => (c.to_string(), None),
        (None, Some(text)) => (text, Some(t(S::OwnText).to_string())),
        (None, None) if is_image_ext(&hit.extension()) => (String::new(), Some(t(S::ImageNoText).to_string())),
        (None, None) => {
            let state = doc.and_then(|d| d["extraction_status"].as_str()).unwrap_or("");
            let why = match state {
                "pending" => S::NoTextPending,
                "failed" => S::NoTextFailed,
                _ => S::NoTextNone,
            };
            (String::new(), Some(t(why).to_string()))
        }
    };
    let title = doc.and_then(|d| d["title"].as_str()).map(str::to_string).unwrap_or_else(|| hit.title.text.clone());
    let path = doc.and_then(|d| d["path"].as_str()).map(str::to_string).unwrap_or_else(|| hit.path.clone());
    let doc_type = doc.and_then(|d| d["doc_type"].as_str()).unwrap_or(&hit.doc_type);
    let mut meta = vec![type_label(doc_type, &path)];
    if let Some(size) = doc.and_then(|d| d["size"].as_u64()) {
        meta.push(format_size(size));
    }
    if let Some(when) = doc.and_then(|d| d["update_time"].as_str()).and_then(parse_time).or(hit.updated) {
        meta.push(tf(S::Updated, &[&date_time(when, offset_secs)]));
    }
    let terms = query_terms(query);
    let focus = hit.focus_offset().or_else(|| find_terms(&full, &terms, 1).first().map(|&(s, _)| s as usize));
    let (start, part) = preview_window(&full, focus.unwrap_or(0), PREVIEW_MAX);
    let total = full.encode_utf16().count();
    let part_len = part.encode_utf16().count();
    if part_len < total {
        note = Some(tf(S::LongDocument, &[&group_digits(start as u64 + 1), &group_digits((start + part_len) as u64), &group_digits(total as u64)]));
    }
    let highlights = find_terms(part, &terms, PREVIEW_MAX_HIGHLIGHTS);
    let focus = focus.and_then(|f| f.checked_sub(start)).filter(|&f| f <= part_len).map(|f| f as u32);
    PreviewData { title, path, meta: meta.join(" · "), text: part.to_string(), highlights, focus, note }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample() -> Value {
        json!({"ok": true, "result": {
            "total_count": 2, "offset": 0, "length": 2, "semantic_status": "not_ready",
            "results": [{
                "connector_id": "folder_1", "doc_id": "1a2b", "doc_type": "file:md",
                "title": {"text": "Budget plan.md", "highlights": [{"utf16_range": {"start": 0, "end": 6}}]},
                "update_time": "2026-11-03T10:00:00+01:00",
                "snippets": [{"highlighted_text": {"text": "the\nbudget", "highlights": [{"utf16_range": {"start": 4, "end": 10}}, {"utf16_range": {"start": 9, "end": 99}}]}, "utf16_chars_offset": 120, "utf16_chars_len": 10}],
                "matched_strategies": 3, "match_score": 3.0,
                "meta_info": {"doc_link": {"type": "file", "data": "C:\\docs\\Budget plan.md"}}
            }, {
                "connector_id": "folder_1", "doc_id": "ff", "doc_type": "fs:folder",
                "title": {"text": "budget", "highlights": []}, "snippets": [], "matched_strategies": 4,
                "meta_info": {"doc_link": {"type": "file", "data": "C:\\docs\\budget"}}
            }]
        }})
    }

    #[test]
    fn parses_a_search_response() {
        let p = parse_page(&sample());
        assert_eq!((p.total, p.offset, p.semantic), (2, 0, SemanticStatus::NotReady));
        let h = &p.hits[0];
        assert_eq!(h.title.ranges, vec![(0, 6)]);
        assert_eq!(h.path, "C:\\docs\\Budget plan.md");
        assert_eq!(h.snippets[0].text.text, "the budget"); // line break → space, same length
        assert_eq!(h.snippets[0].text.ranges, vec![(4, 10), (9, 10)]); // clamped
        assert_eq!(h.focus_offset(), Some(120));
        assert_eq!(h.updated, Some(1_793_696_400)); // 2026-11-03T09:00:00Z
        assert_eq!(h.extension(), "md");
        assert_eq!(strategy_labels(h.strategies), vec!["Title", "Content"]);
        assert!(p.hits[1].is_folder());
        assert_eq!(p.hits[1].updated, None);
        assert_eq!(parse_page(&sample()["result"]), p);
        assert!(p.semantic.notice().is_some());
    }

    #[test]
    fn filters_become_parameters() {
        let f = Filters { source: Some("folder_2".into()), ty: TypeFilter::Word, time: TimeFilter::Week };
        let now = 1_764_892_800; // 2025-12-05T00:00:00Z
        let p = params(" budget ", &f, 50, now, 3600);
        assert_eq!(p.query, "budget");
        assert_eq!((p.limit, p.offset), (Some(PAGE), 50));
        assert_eq!(p.connectors, vec!["folder_2".to_string()]);
        assert_eq!(p.extensions, vec!["docx".to_string(), "doc".to_string()]);
        assert_eq!(p.update_time_from.as_deref(), Some("2025-11-28T01:00:00+01:00"));
        assert_eq!(TimeFilter::Year.from(now, 3600).as_deref(), Some("2025-01-01"));
        assert_eq!(TimeFilter::Year.from(1_767_225_000, 3600).as_deref(), Some("2026-01-01")); // 2025-12-31 23:50Z is 2026 locally
        let all = params("x", &Filters::default(), 0, now, 0);
        assert!(all.connectors.is_empty() && all.extensions.is_empty() && all.update_time_from.is_none());
        let docs = TypeFilter::Documents.extensions();
        assert!(docs.contains(&"pdf".to_string()) && docs.contains(&"md".to_string()) && !docs.contains(&"png".to_string()));
        assert!(TypeFilter::Images.extensions().contains(&"png".to_string()));
        // Every parameter set is accepted by the host's parser.
        for t in TypeFilter::ALL {
            for tf in TimeFilter::ALL {
                let p = params("q", &Filters { source: None, ty: t, time: tf }, 0, now, 0);
                if let Some(from) = &p.update_time_from {
                    assert!(gy_core::time::parse_iso8601(from, 0, false).is_some(), "{from}");
                }
            }
        }
    }

    #[test]
    fn formats() {
        let now = 1_764_936_000; // 2025-12-05T12:00:00Z
        assert_eq!(relative_time(now - 10, now, 0), "just now");
        assert_eq!(relative_time(now - 600, now, 0), "10 min ago");
        assert_eq!(relative_time(now - 3 * 3600, now, 0), "3 h ago");
        assert_eq!(relative_time(now - 13 * 3600, now, 0), "yesterday");
        assert_eq!(relative_time(now - 3 * 86_400, now, 0), "3 days ago");
        assert_eq!(relative_time(now - 40 * 86_400, now, 0), "Oct 26");
        assert_eq!(relative_time(now - 400 * 86_400, now, 0), "2024-10-31");
        assert_eq!(date_time(now, 3600), "2025-12-05 13:00");
        assert_eq!(format_size(0), "0 B");
        assert_eq!(format_size(1536), "1.5 KB");
        assert_eq!(format_size(5 << 20), "5.0 MB");
        assert_eq!(group_digits(1_234_567), "1,234,567");
        assert_eq!(group_digits(12), "12");
        assert_eq!(type_label("file:pdf", ""), "PDF");
        assert_eq!(type_label("file:docx", ""), "Word (DOCX)");
        assert_eq!(type_label("file:log", "a.log"), "LOG file");
        assert_eq!(type_label("fs:folder", ""), "Folder");
    }

    #[test]
    fn status_lines() {
        assert_eq!(status_line(&Value::Null), "Starting…");
        let s = json!({"indexing": {"files": 1234, "pending_extract": 5, "semantic_done": 10, "semantic_pending": 30, "paused": true, "failed": 0}, "errors": []});
        assert_eq!(status_line(&s), "Indexing paused · 1,234 documents indexed · 5 pending · semantic 10/40");
        let s = json!({"indexing": {"files": 3}, "errors": [{"key": "x"}]});
        assert_eq!(status_line(&s), "3 documents indexed · 1 error");
    }

    #[test]
    fn hotkeys() {
        assert_eq!(parse_hotkey("Alt+Space"), Some((MOD_ALT, 0x20)));
        assert_eq!(parse_hotkey("ctrl + shift + k"), Some((MOD_CONTROL | MOD_SHIFT, b'K' as u32)));
        assert_eq!(parse_hotkey("CommandOrControl+Shift+Space"), Some((MOD_CONTROL | MOD_SHIFT, 0x20)));
        assert_eq!(parse_hotkey("Win+F1"), Some((MOD_WIN, 0x70)));
        assert_eq!(parse_hotkey("F9"), Some((0, 0x78)));
        assert_eq!(parse_hotkey("Alt+`"), Some((MOD_ALT, 0xC0)));
        assert_eq!(parse_hotkey("Space"), None);
        assert_eq!(parse_hotkey("Alt"), None);
        assert_eq!(parse_hotkey("Alt+A+B"), None);
        assert_eq!(parse_hotkey("A+Alt"), None);
        assert_eq!(parse_hotkey("Alt+Nope"), None);
        assert_eq!(parse_hotkey(""), None);
        assert_eq!(parse_hotkey("Ctrl++"), None);
    }

    #[test]
    fn preview_highlights() {
        let terms = query_terms("Budget \"report\" -draft OR gal 天文");
        assert_eq!(terms, vec!["budget".to_string(), "report".to_string(), "gal".to_string(), "天文".to_string()]);
        let text = "The BUDGET report; galaxy, regal. getBudget 我爱天文学 Ünïcode";
        let r = find_terms(text, &terms, 100);
        let pieces: Vec<String> = r
            .iter()
            .map(|&(s, e)| String::from_utf16(&text.encode_utf16().collect::<Vec<_>>()[s as usize..e as usize]).unwrap())
            .collect();
        assert_eq!(pieces, vec!["BUDGET", "report", "gal", "Budget", "天文"]); // not "gal" inside "regal"
        assert_eq!(find_terms(text, &terms, 2).len(), 2);
        assert!(find_terms(text, &[], 10).is_empty());
        // Astral characters count two UTF-16 units.
        let r = find_terms("😀 budget", &["budget".to_string()], 10);
        assert_eq!(r, vec![(3, 9)]);
        let r = find_terms("Ünïcode ünï", &["ünï".to_string()], 10);
        assert_eq!(r, vec![(0, 3), (8, 11)]);
    }

    #[test]
    fn preview_windows() {
        assert_eq!(preview_window("short", 3, 100), (0, "short"));
        let text: String = (0..2000).map(|i| format!("line {i:04}\n")).collect(); // 10 chars per line
        let (start, part) = preview_window(&text, 10_000, 1000);
        assert!(part.starts_with("line ") && part.encode_utf16().count() <= 1000);
        assert_eq!(start % 10, 0);
        assert!(start <= 10_000 && start + 1000 > 10_000, "{start}");
        assert_eq!(&text[start..start + part.len()], part);
        let (start, part) = preview_window(&text, 50_000, 1000); // focus beyond the end
        assert!(start + part.len() <= text.len() && !part.is_empty());
        let wide: String = "天".repeat(3000);
        let (s, p) = preview_window(&wide, 1500, 1000);
        assert_eq!(p.chars().count(), 1000);
        assert_eq!(s, 1300);
    }

    #[test]
    fn previews() {
        let page = parse_page(&sample());
        let hit = &page.hits[0];
        let body = format!("{} budget line\nmore text about the Budget", "x".repeat(119));
        let doc = json!({"title": "Budget plan.md", "path": "C:\\docs\\Budget plan.md", "doc_type": "file:md", "size": 2048,
                         "update_time": "2026-11-03T10:00:00+01:00", "content": body, "extraction_status": "fast_complete"});
        let p = preview_data(hit, Some(&doc), None, "budget", 3600);
        assert_eq!(p.meta, "Markdown (MD) · 2.0 KB · Updated 2026-11-03 10:00");
        assert_eq!(p.focus, Some(120));
        assert_eq!(p.highlights, vec![(120, 126), (152, 158)]);
        assert!(p.note.is_none());
        // No indexed text: the file's own text, then a note.
        let empty = json!({"content": "", "extraction_status": "pending"});
        let p = preview_data(hit, Some(&empty), Some("a budget".into()), "budget", 0);
        assert_eq!(p.text, "a budget");
        assert!(p.note.as_deref().unwrap().contains("file's own text"));
        let p = preview_data(hit, Some(&empty), None, "budget", 0);
        assert!(p.text.is_empty() && p.note.as_deref().unwrap().contains("not been extracted"));
        // Long documents: a window around the first snippet.
        let long = format!("{}budget{}", "word ".repeat(20_000), " tail".repeat(20_000));
        let doc = json!({"content": long});
        let mut far = hit.clone();
        far.snippets[0].offset = Some(100_000);
        let p = preview_data(&far, Some(&doc), None, "budget", 0);
        assert!(p.text.encode_utf16().count() <= PREVIEW_MAX);
        assert!(p.note.as_deref().unwrap().starts_with("Showing characters"));
        let f = p.focus.unwrap() as usize;
        assert_eq!(&p.text[f..f + 6], "budget");
        assert!(p.highlights.contains(&(f as u32, f as u32 + 6)));
    }

    #[test]
    fn images_fit() {
        assert!(is_image_ext("png") && is_image_ext("jpeg") && is_image_ext("avif") && !is_image_ext("pdf") && !is_image_ext(""));
        assert_eq!(fit_image(4000, 3000, 400.0, 300.0, 2.0), (400, 300)); // shrink, same aspect
        assert_eq!(fit_image(4000, 1000, 400.0, 300.0, 2.0), (400, 100)); // wide: width limits
        assert_eq!(fit_image(1000, 4000, 400.0, 300.0, 2.0), (75, 300)); // tall: height limits
        assert_eq!(fit_image(16, 16, 400.0, 300.0, 2.0), (32, 32)); // never more than 2x
        assert_eq!(fit_image(120, 90, 400.0, 300.0, 2.0), (240, 180));
        assert_eq!(fit_image(1, 5000, 400.0, 300.0, 2.0), (1, 300)); // at least one pixel
        assert_eq!(fit_image(0, 10, 400.0, 300.0, 2.0), (1, 1));
        // An image without text says so (not "no extracted text").
        let hit = Hit { doc_type: "file:png".into(), path: "C:\\a\\b.png".into(), ..Default::default() };
        let p = preview_data(&hit, Some(&serde_json::json!({"content": ""})), None, "", 0);
        assert_eq!(p.note.as_deref(), Some("No text has been recognised in this image yet."));
        assert!(p.meta.starts_with("Image (PNG)"), "{}", p.meta);
    }

    #[test]
    fn fallback_files() {
        let dir = std::env::temp_dir().join(format!("gy-app-fallback-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let utf16: Vec<u8> = [0xFF, 0xFE].into_iter().chain("hé\r\nllo".encode_utf16().flat_map(|u| u.to_le_bytes())).collect();
        std::fs::write(dir.join("a.txt"), utf16).unwrap();
        std::fs::write(dir.join("b.md"), b"\xEF\xBB\xBF# title\r\n").unwrap();
        std::fs::write(dir.join("c.pdf"), b"%PDF").unwrap();
        let p = |n: &str| dir.join(n).to_string_lossy().into_owned();
        assert_eq!(fallback_text(&p("a.txt")).as_deref(), Some("hé\nllo"));
        assert_eq!(fallback_text(&p("b.md")).as_deref(), Some("# title\n"));
        assert_eq!(fallback_text(&p("c.pdf")), None);
        assert_eq!(fallback_text(&p("missing.txt")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn snippet_leads() {
        let text = "aaaa bbbb cccc dddd eeee ffff gggg hhhh iiii jjjj kkkk budget llll";
        let h = Highlighted { text: text.into(), ranges: vec![(55, 61)] };
        let l = lead_into(&h, 40);
        assert!(l.text.starts_with('…') && l.text.len() < text.len());
        let u: Vec<u16> = l.text.encode_utf16().collect();
        let (s, e) = l.ranges[0];
        assert_eq!(String::from_utf16(&u[s as usize..e as usize]).unwrap(), "budget");
        assert!((s as usize) <= 40);
        assert_eq!(lead_into(&Highlighted { text: "budget".into(), ranges: vec![(0, 6)] }, 40).text, "budget");
        let cjk = Highlighted { text: format!("{}预算", "季".repeat(60)), ranges: vec![(60, 62)] };
        let l = lead_into(&cjk, 40);
        let u: Vec<u16> = l.text.encode_utf16().collect();
        assert_eq!(String::from_utf16(&u[l.ranges[0].0 as usize..l.ranges[0].1 as usize]).unwrap(), "预算");
    }

    #[test]
    fn pdf_pages_layout_and_visibility() {
        // Letter pages 600 px wide at scale 1: 776 px high, 8 px gaps.
        let l = PdfLayout::new("a.pdf".into(), &[(612.0, 792.0); 3], 600.0, 1.0, Some(1), vec!["x".into()]);
        assert_eq!(l.pages[0], (0.0, 8.0, 600.0, 776.0));
        assert_eq!(l.pages[1], (0.0, 792.0, 600.0, 776.0));
        assert_eq!(l.height(), 8.0 + 3.0 * 776.0 + 3.0 * 8.0);
        assert_eq!(l.visible(0.0, 500.0), 0..1);
        assert_eq!(l.visible(700.0, 900.0), 0..2);
        assert_eq!(l.visible(1700.0, 5000.0), 2..3);
        assert_eq!(l.visible(9000.0, 9500.0), 3..3);
        // A very tall page is drawn narrower, centred; a landscape page keeps the width.
        let t = PdfLayout::new("b.pdf".into(), &[(100.0, 10_000.0), (792.0, 612.0)], 600.0, 2.0, None, vec![]);
        let (l0, top0, w0, h0) = t.pages[0];
        assert_eq!((top0, h0), (16.0, PDF_MAX_SIDE));
        assert!(w0 < 100.0 && (l0 - (600.0 - w0) / 2.0).abs() <= 0.5);
        assert_eq!(t.pages[1], (0.0, 16.0 + PDF_MAX_SIDE + 16.0, 600.0, 464.0));
        // Zoom: pages twice as wide, the content wider than the body; half
        // as wide, centred.
        let z = l.zoomed(2.0);
        assert_eq!((z.pages[0].2, z.content_width()), (1200.0, 1200.0));
        assert_eq!(z.pages[1].1, 8.0 + 1553.0 + 8.0);
        let h = l.zoomed(0.5);
        assert_eq!(h.pages[0], (150.0, 8.0, 300.0, 388.0));
        assert_eq!(l.zoomed(9.0).zoom, 2.0);
        assert_eq!((l.page_at(0.0), l.page_at(791.0), l.page_at(792.0), l.page_at(99_999.0)), (0, 0, 1, 2));
        assert_eq!((PdfLayout::next_zoom(1.0, true), PdfLayout::next_zoom(1.0, false), PdfLayout::next_zoom(2.0, true)), (1.25, 0.8, 2.0));
    }

}
