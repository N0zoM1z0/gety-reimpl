//! Direct2D / DirectWrite drawing of the search window (everything but the
//! native edit control). Drawing goes through a plain `ID2D1RenderTarget`,
//! so the same code renders into the window and into an offscreen WIC
//! bitmap (`--screenshot`).
//!
//! ```text
//! ┌──────────────────────────────────────────────────────────────────────────┐
//! │ 🔍 [ query edit ............................................ ]  [◉] [⚙] │ input
//! │ [All sources ▾] [All types ▾] [Any time ▾]                  12 results │ filters
//! │ Semantic search is not ready yet: …                                      │ notice (optional)
//! ├───────────────────────────────────────┬──────────────────────────────────┤
//! │ [ico] Title with highlights  [Title]  │ Title                            │
//! │       C:\path\…\file.md    3 days ago │ C:\path\file.md                  │
//! │       …snippet with highlight…        │ Markdown · 2 KB · Updated …      │
//! │       …second snippet…                │ [Open] [Show in folder]          │
//! │                                       │ ──────────────────────────────── │
//! │                                       │ text with highlighted terms …    │
//! ├───────────────────────────────────────┴──────────────────────────────────┤
//! │ 1,234 documents indexed                   ↑↓ Select · Enter Open · …     │ footer
//! └──────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! All sizes are in device pixels: the render targets run at 96 DPI and
//! every metric is multiplied by the window's DPI scale.

use crate::i18n::{S, t};
use crate::imaging::Pixels;
use crate::model::{self, Hit, PreviewData};
use windows::Foundation::Numerics::Matrix3x2;
use windows::Win32::Graphics::Direct2D::Common::*;
use windows::Win32::Graphics::Direct2D::*;
use windows::Win32::Graphics::DirectWrite::*;
use windows::core::{Interface, PCWSTR, Result, w};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    pub bg: u32,
    pub panel: u32,
    pub text: u32,
    pub subtext: u32,
    pub faint: u32,
    pub selected: u32,
    pub hover: u32,
    pub accent: u32,
    pub border: u32,
    pub mark: u32,
    pub badge_bg: u32,
    pub badge_text: u32,
    pub chip_bg: u32,
    pub chip_active: u32,
    pub notice_bg: u32,
    pub notice_text: u32,
    pub button_bg: u32,
}

pub const LIGHT: Palette = Palette {
    bg: 0xFFFFFF,
    panel: 0xF7F8FA,
    text: 0x1F1F1F,
    subtext: 0x6B7280,
    faint: 0x9CA3AF,
    selected: 0xE6EEFC,
    hover: 0xF2F5FA,
    accent: 0x1A73E8,
    border: 0xE2E5EA,
    mark: 0xFFE59A,
    badge_bg: 0xEEF1F5,
    badge_text: 0x4B5563,
    chip_bg: 0xF1F3F6,
    chip_active: 0xE3ECFD,
    notice_bg: 0xFFF6DC,
    notice_text: 0x7A5B00,
    button_bg: 0xFFFFFF,
};

pub const DARK: Palette = Palette {
    bg: 0x202124,
    panel: 0x26272B,
    text: 0xE8EAED,
    subtext: 0x9AA0A6,
    faint: 0x6E737A,
    selected: 0x2F3E55,
    hover: 0x2A2C31,
    accent: 0x8AB4F8,
    border: 0x3A3D42,
    mark: 0x6B5A1A,
    badge_bg: 0x33363C,
    badge_text: 0xC4C7CC,
    chip_bg: 0x2D2F34,
    chip_active: 0x2F3E55,
    notice_bg: 0x3A3220,
    notice_text: 0xF2D27A,
    button_bg: 0x303237,
};

pub fn color(rgb: u32) -> D2D1_COLOR_F {
    D2D1_COLOR_F { r: ((rgb >> 16) & 0xFF) as f32 / 255.0, g: ((rgb >> 8) & 0xFF) as f32 / 255.0, b: (rgb & 0xFF) as f32 / 255.0, a: 1.0 }
}

pub fn rect(l: f32, t: f32, r: f32, b: f32) -> D2D_RECT_F {
    D2D_RECT_F { left: l, top: t, right: r, bottom: b }
}

pub fn contains(r: &D2D_RECT_F, x: f32, y: f32) -> bool {
    x >= r.left && x < r.right && y >= r.top && y < r.bottom
}

// ---------------------------------------------------------------- geometry

const INPUT_H: f32 = 58.0;
const FILTER_H: f32 = 40.0;
const NOTICE_H: f32 = 30.0;
const FOOTER_H: f32 = 30.0;
const PREVIEW_FRAC: f32 = 0.46;
const PREVIEW_PAD: f32 = 20.0;
/// Title, path, meta, buttons and divider above the preview text.
const PREVIEW_HEADER: f32 = 140.0;
const PREVIEW_NOTE: f32 = 24.0;
/// Share of the pane's height an image preview may take.
const IMAGE_FRAC: f32 = 0.62;
/// Space between an image preview and the text below it.
const IMAGE_GAP: f32 = 12.0;
const ROW_PAD: f32 = 9.0;
const TITLE_LINE: f32 = 22.0;
const PATH_LINE: f32 = 19.0;
const SNIPPET_LINE: f32 = 19.0;
const LIST_GAP: f32 = 6.0;
const BUTTON: f32 = 34.0;

/// Where everything goes for a window size, scale and pane state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geo {
    pub s: f32,
    pub w: f32,
    pub h: f32,
    pub input: D2D_RECT_F,
    pub btn_preview: D2D_RECT_F,
    pub btn_settings: D2D_RECT_F,
    pub filter: D2D_RECT_F,
    pub notice: Option<D2D_RECT_F>,
    pub list: D2D_RECT_F,
    pub preview: Option<D2D_RECT_F>,
    pub footer: D2D_RECT_F,
}

impl Geo {
    pub fn new(w: f32, h: f32, s: f32, preview_open: bool, notice: bool) -> Geo {
        let input = rect(0.0, 0.0, w, INPUT_H * s);
        let by = (INPUT_H - BUTTON) / 2.0 * s;
        let btn_settings = rect(w - (12.0 + BUTTON) * s, by, w - 12.0 * s, by + BUTTON * s);
        let btn_preview = rect(btn_settings.left - (6.0 + BUTTON) * s, by, btn_settings.left - 6.0 * s, by + BUTTON * s);
        let filter = rect(0.0, input.bottom, w, input.bottom + FILTER_H * s);
        let notice = notice.then(|| rect(0.0, filter.bottom, w, filter.bottom + NOTICE_H * s));
        let body_top = notice.map_or(filter.bottom, |n| n.bottom) + s.max(1.0);
        let footer = rect(0.0, h - FOOTER_H * s, w, h);
        let split = if preview_open { (w * (1.0 - PREVIEW_FRAC)).round() } else { w };
        let list = rect(0.0, body_top, split, footer.top);
        let preview = preview_open.then(|| rect(split, body_top, w, footer.top));
        Geo { s, w, h, input, btn_preview, btn_settings, filter, notice, list, preview, footer }
    }

    /// The native edit control: `(x, y, width, height)` in pixels, for a
    /// font of `font_px`.
    pub fn edit(&self, font_px: f32) -> (i32, i32, i32, i32) {
        let x = 52.0 * self.s;
        let h = (font_px * 1.45).round();
        let y = ((self.input.bottom - h) / 2.0).round();
        let right = self.btn_preview.left - 12.0 * self.s;
        (x as i32, y as i32, (right - x).max(10.0) as i32, h as i32)
    }

    /// Height of the query font (also the edit control's font).
    pub fn input_font_px(&self) -> f32 {
        19.0 * self.s
    }

    /// Width the preview text is laid out at.
    pub fn preview_text_width(&self) -> f32 {
        self.preview.map_or(400.0 * self.s, |p| (p.right - p.left) - 2.0 * PREVIEW_PAD * self.s)
    }

    /// The scrolling text area of the preview, below the note line (if
    /// any) and an image of `image_h` pixels (0 without one).
    pub fn preview_body(&self, note: bool, image_h: f32) -> Option<D2D_RECT_F> {
        let p = self.preview?;
        let s = self.s;
        let top = p.top + PREVIEW_HEADER * s + if note { PREVIEW_NOTE * s } else { 0.0 } + image_h;
        Some(rect(p.left + PREVIEW_PAD * s, top.min(p.bottom - 8.0 * s), p.right - PREVIEW_PAD * s, p.bottom - 8.0 * s))
    }

    /// The box an image preview is scaled into: the text width, and most
    /// of the height below the header (the text follows below it).
    pub fn preview_image_box(&self) -> (f32, f32) {
        let s = self.s;
        let h = self.preview.map_or(300.0 * s, |p| (p.bottom - p.top - (PREVIEW_HEADER + PREVIEW_NOTE + 8.0) * s) * IMAGE_FRAC);
        (self.preview_text_width(), h.max(16.0 * s))
    }

    /// Where a system preview handler draws: the pane below its header.
    pub fn preview_system_rect(&self) -> Option<D2D_RECT_F> {
        let p = self.preview?;
        let s = self.s;
        Some(rect(p.left + s.max(1.0), p.top + (PREVIEW_HEADER - 7.0) * s, p.right, p.bottom))
    }

    pub fn row_h(&self, hit: &Hit) -> f32 {
        (2.0 * ROW_PAD + TITLE_LINE + PATH_LINE + hit.snippets.len().min(2) as f32 * SNIPPET_LINE) * self.s
    }

    fn list_top(&self) -> f32 {
        self.list.top + LIST_GAP * self.s
    }

    /// Rows that fit entirely when the list starts at `scroll` (at least 1).
    pub fn rows_fitting(&self, hits: &[Hit], scroll: usize) -> usize {
        let room = self.list.bottom - self.list_top();
        let mut used = 0.0;
        let mut n = 0;
        for h in hits.iter().skip(scroll) {
            used += self.row_h(h);
            if used > room {
                break;
            }
            n += 1;
        }
        n.max(1)
    }

    /// The scroll position that keeps `selected` on screen.
    pub fn ensure_visible(&self, hits: &[Hit], selected: usize, scroll: usize) -> usize {
        if selected < scroll {
            return selected;
        }
        let mut scroll = scroll;
        while scroll < selected && selected >= scroll + self.rows_fitting(hits, scroll) {
            scroll += 1;
        }
        scroll
    }

    /// Largest useful scroll position (the last rows fill the list).
    pub fn max_scroll(&self, hits: &[Hit]) -> usize {
        let room = self.list.bottom - self.list_top();
        let mut used = 0.0;
        for (i, h) in hits.iter().enumerate().rev() {
            used += self.row_h(h);
            if used > room {
                return i + 1;
            }
        }
        0
    }
}

// ---------------------------------------------------------------- fonts

pub struct Fonts {
    pub dw: IDWriteFactory,
    pub scale: f32,
    title: IDWriteTextFormat,
    path: IDWriteTextFormat,
    snippet: IDWriteTextFormat,
    time: IDWriteTextFormat,
    badge: IDWriteTextFormat,
    chip: IDWriteTextFormat,
    glyph: IDWriteTextFormat,
    input: IDWriteTextFormat,
    preview_title: IDWriteTextFormat,
    meta: IDWriteTextFormat,
    button: IDWriteTextFormat,
    footer: IDWriteTextFormat,
    footer_right: IDWriteTextFormat,
    count: IDWriteTextFormat,
    empty_title: IDWriteTextFormat,
    empty_sub: IDWriteTextFormat,
}

/// The shared DirectWrite factory (free-threaded).
pub fn dwrite() -> Result<IDWriteFactory> {
    // SAFETY: plain factory creation.
    unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }
}

fn format(dw: &IDWriteFactory, family: PCWSTR, size: f32, weight: DWRITE_FONT_WEIGHT, align: DWRITE_TEXT_ALIGNMENT) -> Result<IDWriteTextFormat> {
    // SAFETY: valid font family / locale strings; plain format setup.
    unsafe {
        let f = dw.CreateTextFormat(family, None, weight, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, size, w!(""))?;
        f.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP)?;
        let sign = dw.CreateEllipsisTrimmingSign(&f)?;
        let trim = DWRITE_TRIMMING { granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER, delimiter: 0, delimiterCount: 0 };
        f.SetTrimming(&trim, &sign)?;
        f.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER)?;
        f.SetTextAlignment(align)?;
        Ok(f)
    }
}

/// The wrapping format of the preview text.
pub fn body_format(dw: &IDWriteFactory, scale: f32) -> Result<IDWriteTextFormat> {
    // SAFETY: valid font family / locale strings; plain format setup.
    unsafe {
        let f = dw.CreateTextFormat(w!("Segoe UI"), None, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, 13.5 * scale, w!(""))?;
        f.SetWordWrapping(DWRITE_WORD_WRAPPING_WRAP)?;
        f.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_NEAR)?;
        f.SetLineSpacing(DWRITE_LINE_SPACING_METHOD_UNIFORM, 20.0 * scale, 15.0 * scale)?;
        Ok(f)
    }
}

impl Fonts {
    pub fn new(scale: f32) -> Result<Fonts> {
        let dw = dwrite()?;
        let ui = w!("Segoe UI");
        let (lead, trail, center) = (DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING, DWRITE_TEXT_ALIGNMENT_CENTER);
        let (normal, semi) = (DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD);
        let f = |family, size: f32, weight, align| format(&dw, family, size * scale, weight, align);
        Ok(Fonts {
            title: f(ui, 15.0, normal, lead)?,
            path: f(ui, 12.0, normal, lead)?,
            snippet: f(ui, 12.5, normal, lead)?,
            time: f(ui, 11.5, normal, trail)?,
            badge: f(ui, 10.5, semi, center)?,
            chip: f(ui, 12.5, normal, lead)?,
            // Symbol font present on Windows 10 and 11.
            glyph: f(w!("Segoe MDL2 Assets"), 15.0, normal, center)?,
            input: f(ui, 19.0, normal, lead)?,
            preview_title: f(ui, 16.0, semi, lead)?,
            meta: f(ui, 12.0, normal, lead)?,
            button: f(ui, 12.5, normal, center)?,
            footer: f(ui, 11.5, normal, lead)?,
            footer_right: f(ui, 11.5, normal, trail)?,
            count: f(ui, 12.0, normal, trail)?,
            empty_title: f(ui, 17.0, semi, center)?,
            empty_sub: f(ui, 12.5, normal, center)?,
            scale,
            dw,
        })
    }

    /// Width of `t` in `fmt`.
    fn width(&self, fmt: &IDWriteTextFormat, t: &str) -> f32 {
        let w: Vec<u16> = t.encode_utf16().collect();
        // SAFETY: plain DirectWrite layout + metrics query.
        unsafe {
            self.dw
                .CreateTextLayout(&w, fmt, 100_000.0, 100.0)
                .and_then(|l| {
                    let mut m = DWRITE_TEXT_METRICS::default();
                    l.GetMetrics(&mut m).map(|_| m.widthIncludingTrailingWhitespace)
                })
                .unwrap_or(0.0)
        }
    }

    /// Width of a filter chip with `label`.
    pub fn chip_width(&self, label: &str) -> f32 {
        self.width(&self.chip, &chip_text(label)) + 22.0 * self.scale
    }
}

fn chip_text(label: &str) -> String {
    format!("{label}  \u{25BE}")
}

// ---------------------------------------------------------------- preview layout

/// A laid-out preview: the text layout plus the highlight rectangles in
/// layout coordinates.
pub struct PreviewDoc {
    pub title: String,
    pub path: String,
    pub meta: String,
    pub note: Option<String>,
    pub layout: Option<IDWriteTextLayout>,
    pub height: f32,
    pub marks: Vec<D2D_RECT_F>,
    /// Top of the line to scroll to.
    pub focus_y: Option<f32>,
    pub highlights: usize,
    pub text_len: usize,
    pub excerpt: String,
    /// A decoded image (image documents), at display size.
    pub image: Option<Pixels>,
    /// A PDF shown as its pages instead of its text.
    pub pdf: Option<PdfLayout>,
}

pub use crate::model::{PDF_GAP, PdfLayout};

/// A rendered PDF page ready to draw: its bitmap for the target being
/// drawn and its highlight rectangles in page pixels.
pub struct PdfPageBitmap<'a> {
    pub page: usize,
    pub bitmap: &'a ID2D1Bitmap,
    pub marks: &'a [D2D_RECT_F],
}

impl PreviewDoc {
    /// Height the image takes above the text, gap included (0 without one).
    pub fn image_h(&self, s: f32) -> f32 {
        self.image.as_ref().map_or(0.0, |px| px.height as f32 + IMAGE_GAP * s)
    }
}

// SAFETY: the layout is created on the preview worker from the shared
// (free-threaded) DirectWrite factory and then handed over whole: after the
// move only the UI thread touches it.
unsafe impl Send for PreviewDoc {}

/// Lay out a preview at `width` pixels (runs on the preview worker).
pub fn build_preview(dw: &IDWriteFactory, scale: f32, width: f32, data: &PreviewData) -> Result<PreviewDoc> {
    let mut doc = PreviewDoc {
        title: data.title.clone(),
        path: data.path.clone(),
        meta: data.meta.clone(),
        note: data.note.clone(),
        layout: None,
        height: 0.0,
        marks: Vec::new(),
        focus_y: None,
        highlights: data.highlights.len(),
        text_len: data.text.len(),
        excerpt: data.text.chars().take(200).collect(),
        image: None,
        pdf: None,
    };
    if data.text.is_empty() {
        return Ok(doc);
    }
    let text: Vec<u16> = data.text.encode_utf16().collect();
    let fmt = body_format(dw, scale)?;
    // SAFETY: plain DirectWrite layout calls on objects created here.
    unsafe {
        let layout = dw.CreateTextLayout(&text, &fmt, width.max(50.0), 1.0e7)?;
        for &(s, e) in &data.highlights {
            let range = DWRITE_TEXT_RANGE { startPosition: s, length: e - s };
            layout.SetFontWeight(DWRITE_FONT_WEIGHT_SEMI_BOLD, range)?;
        }
        let mut m = DWRITE_TEXT_METRICS::default();
        layout.GetMetrics(&mut m)?;
        doc.height = m.height;
        let mut buf = vec![DWRITE_HIT_TEST_METRICS::default(); 8];
        for &(s, e) in &data.highlights {
            let mut n = 0u32;
            let mut r = layout.HitTestTextRange(s, e - s, 0.0, 0.0, Some(&mut buf), &mut n);
            if r.is_err() && n as usize > buf.len() {
                buf.resize(n as usize, DWRITE_HIT_TEST_METRICS::default());
                r = layout.HitTestTextRange(s, e - s, 0.0, 0.0, Some(&mut buf), &mut n);
            }
            if r.is_ok() {
                for h in &buf[..n as usize] {
                    doc.marks.push(rect(h.left - 1.0, h.top + 1.0, h.left + h.width + 1.0, h.top + h.height - 1.0));
                }
            }
        }
        if let Some(f) = data.focus {
            let (mut x, mut y) = (0.0f32, 0.0f32);
            let mut hm = DWRITE_HIT_TEST_METRICS::default();
            if layout.HitTestTextPosition(f.min(text.len() as u32), false, &mut x, &mut y, &mut hm).is_ok() {
                doc.focus_y = Some(hm.top);
            }
        }
        doc.layout = Some(layout);
    }
    Ok(doc)
}

/// The preview pane's content.
pub enum PreviewState {
    /// Nothing selected.
    Empty,
    Loading,
    Error(String),
    Ready(Box<PreviewDoc>),
}

impl PreviewState {
    pub fn doc(&self) -> Option<&PreviewDoc> {
        match self {
            PreviewState::Ready(d) => Some(d),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------- frame

pub trait IconSource {
    /// Bitmap for a file extension (or a folder), created for `rt`.
    fn icon(&mut self, rt: &ID2D1RenderTarget, ext: &str, is_dir: bool) -> Option<ID2D1Bitmap>;
}

/// What the preview pane shows instead of (or above) the text when the
/// system preview was asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SysView<'a> {
    #[default]
    Off,
    Loading,
    /// A handler draws into its own child window over the body.
    Active,
    /// Not available: the reason replaces the note line.
    Note(&'a str),
}

/// A Direct2D bitmap of decoded preview pixels for `rt`.
pub fn image_bitmap(rt: &ID2D1RenderTarget, px: &Pixels) -> Result<ID2D1Bitmap> {
    let props = D2D1_BITMAP_PROPERTIES {
        pixelFormat: D2D1_PIXEL_FORMAT { format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED },
        dpiX: 96.0,
        dpiY: 96.0,
    };
    // SAFETY: the pixel buffer holds `height` rows of `width * 4` bytes and outlives the call (D2D copies it).
    unsafe { rt.CreateBitmap(D2D_SIZE_U { width: px.width, height: px.height }, Some(px.data.as_ptr() as *const _), px.width * 4, &props) }
}

/// Everything one paint needs.
pub struct Frame<'a> {
    pub palette: Palette,
    pub geo: Geo,
    /// Drawn when set (offscreen rendering has no edit control).
    pub query: Option<&'a str>,
    pub hits: &'a [Hit],
    pub selected: usize,
    /// Rows marked with Ctrl/Shift+click (drawn as selected).
    pub marked: &'a [usize],
    pub scroll: usize,
    pub hover: Option<usize>,
    pub list_focus: bool,
    /// Filter chips: label and whether a filter is active.
    pub chips: [(&'a str, bool); 3],
    pub count: &'a str,
    pub notice: Option<&'a str>,
    /// Title and subtitle shown instead of an empty list.
    pub empty: Option<(&'a str, &'a str)>,
    pub status: &'a str,
    pub hints: &'a str,
    pub preview: Option<(&'a PreviewState, f32)>,
    /// The bitmap of the preview's image, made for the target being drawn.
    pub image: Option<&'a ID2D1Bitmap>,
    /// Rendered pages of a PDF preview (any subset; the rest are drawn as
    /// blank pages).
    pub pdf_pages: &'a [PdfPageBitmap<'a>],
    /// Horizontal scroll of a zoomed PDF preview.
    pub preview_hscroll: f32,
    pub sys: SysView<'a>,
    pub now: i64,
    pub offset_secs: i32,
    /// Draw our own 1-px frame (Windows 10; Windows 11 frames rounded windows).
    pub border: bool,
}

/// Interactive areas of the last frame, for mouse handling.
#[derive(Clone, Debug, Default)]
pub struct HitMap {
    pub rows: Vec<RowHit>,
    pub chips: [D2D_RECT_F; 3],
    pub btn_preview: D2D_RECT_F,
    pub btn_settings: D2D_RECT_F,
    pub open: Option<D2D_RECT_F>,
    pub reveal: Option<D2D_RECT_F>,
    /// The "System preview" / "Text preview" button.
    pub system: Option<D2D_RECT_F>,
    /// Where the preview's image was drawn.
    pub image: Option<D2D_RECT_F>,
    pub body: Option<D2D_RECT_F>,
    pub list: D2D_RECT_F,
    pub preview: Option<D2D_RECT_F>,
    pub preview_max_scroll: f32,
    /// PDF pages (0-based) in view in the last frame.
    pub pdf_visible: std::ops::Range<usize>,
    /// Horizontal scroll range of a PDF wider than the pane.
    pub preview_max_hscroll: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct RowHit {
    pub index: usize,
    pub rect: D2D_RECT_F,
    pub title: D2D_RECT_F,
}

impl HitMap {
    pub fn row_at(&self, x: f32, y: f32) -> Option<RowHit> {
        self.rows.iter().copied().find(|r| contains(&r.rect, x, y))
    }
}

fn brush(rt: &ID2D1RenderTarget, rgb: u32) -> Result<ID2D1SolidColorBrush> {
    // SAFETY: plain resource creation.
    unsafe { rt.CreateSolidColorBrush(&color(rgb), None) }
}

fn utf16(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// Segoe MDL2 Assets code points.
const GLYPH_SEARCH: &str = "\u{E721}";
const GLYPH_PREVIEW: &str = "\u{E8A1}";
const GLYPH_SETTINGS: &str = "\u{E713}";
const GLYPH_FOLDER: &str = "\u{E8B7}";
const GLYPH_PAGE: &str = "\u{E7C3}";
/// Highlight colour over PDF pages (drawn at 42 % opacity).
const PAGE_MARK: u32 = 0xFFC400;

struct Ink {
    text: ID2D1SolidColorBrush,
    sub: ID2D1SolidColorBrush,
    faint: ID2D1SolidColorBrush,
    accent: ID2D1SolidColorBrush,
    selected: ID2D1SolidColorBrush,
    hover: ID2D1SolidColorBrush,
    border: ID2D1SolidColorBrush,
    mark: ID2D1SolidColorBrush,
    badge_bg: ID2D1SolidColorBrush,
    badge_text: ID2D1SolidColorBrush,
    chip_bg: ID2D1SolidColorBrush,
    chip_active: ID2D1SolidColorBrush,
    notice_bg: ID2D1SolidColorBrush,
    notice_text: ID2D1SolidColorBrush,
    panel: ID2D1SolidColorBrush,
    button_bg: ID2D1SolidColorBrush,
    /// Highlights over rendered PDF pages: translucent, the same on both
    /// themes (pages are white).
    page_mark: ID2D1SolidColorBrush,
}

impl Ink {
    fn new(rt: &ID2D1RenderTarget, p: &Palette) -> Result<Ink> {
        Ok(Ink {
            text: brush(rt, p.text)?,
            sub: brush(rt, p.subtext)?,
            faint: brush(rt, p.faint)?,
            accent: brush(rt, p.accent)?,
            selected: brush(rt, p.selected)?,
            hover: brush(rt, p.hover)?,
            border: brush(rt, p.border)?,
            mark: brush(rt, p.mark)?,
            badge_bg: brush(rt, p.badge_bg)?,
            badge_text: brush(rt, p.badge_text)?,
            chip_bg: brush(rt, p.chip_bg)?,
            chip_active: brush(rt, p.chip_active)?,
            notice_bg: brush(rt, p.notice_bg)?,
            notice_text: brush(rt, p.notice_text)?,
            panel: brush(rt, p.panel)?,
            button_bg: brush(rt, p.button_bg)?,
            page_mark: {
                let b = brush(rt, PAGE_MARK)?;
                // SAFETY: plain brush property.
                unsafe { b.SetOpacity(0.42) };
                b
            },
        })
    }
}

struct Painter<'a> {
    rt: &'a ID2D1RenderTarget,
    fonts: &'a Fonts,
    ink: Ink,
    s: f32,
}

impl Painter<'_> {
    fn text(&self, t: &str, fmt: &IDWriteTextFormat, r: D2D_RECT_F, b: &ID2D1SolidColorBrush) {
        let w = utf16(t);
        // SAFETY: drawing between BeginDraw/EndDraw.
        unsafe { self.rt.DrawText(&w, fmt, &r, b, D2D1_DRAW_TEXT_OPTIONS_CLIP, DWRITE_MEASURING_MODE_NATURAL) };
    }

    fn fill(&self, r: D2D_RECT_F, b: &ID2D1SolidColorBrush) {
        // SAFETY: drawing between BeginDraw/EndDraw.
        unsafe { self.rt.FillRectangle(&r, b) };
    }

    fn round(&self, r: D2D_RECT_F, radius: f32, b: &ID2D1SolidColorBrush) {
        // SAFETY: drawing between BeginDraw/EndDraw.
        unsafe { self.rt.FillRoundedRectangle(&D2D1_ROUNDED_RECT { rect: r, radiusX: radius, radiusY: radius }, b) };
    }

    fn outline(&self, r: D2D_RECT_F, radius: f32, b: &ID2D1SolidColorBrush, width: f32) {
        // SAFETY: drawing between BeginDraw/EndDraw.
        unsafe { self.rt.DrawRoundedRectangle(&D2D1_ROUNDED_RECT { rect: r, radiusX: radius, radiusY: radius }, b, width, None) };
    }

    fn hline(&self, x0: f32, x1: f32, y: f32) {
        self.fill(rect(x0, y, x1, y + self.s.max(1.0)), &self.ink.border);
    }

    /// Single-line text with highlighted UTF-16 ranges (accent, semi-bold).
    fn highlighted(&self, t: &str, ranges: &[(u32, u32)], fmt: &IDWriteTextFormat, r: D2D_RECT_F, b: &ID2D1SolidColorBrush) -> Result<()> {
        let w = utf16(t);
        // SAFETY: layout creation and drawing between BeginDraw/EndDraw.
        unsafe {
            let layout = self.fonts.dw.CreateTextLayout(&w, fmt, (r.right - r.left).max(1.0), (r.bottom - r.top).max(1.0))?;
            let effect: windows::core::IUnknown = self.ink.accent.cast()?;
            for &(s, e) in ranges {
                if e > s {
                    let range = DWRITE_TEXT_RANGE { startPosition: s, length: e - s };
                    layout.SetFontWeight(DWRITE_FONT_WEIGHT_SEMI_BOLD, range)?;
                    layout.SetDrawingEffect(&effect, range)?;
                }
            }
            self.rt.DrawTextLayout(D2D_POINT_2F { x: r.left, y: r.top }, &layout, b, D2D1_DRAW_TEXT_OPTIONS_CLIP);
        }
        Ok(())
    }

    /// A rounded button with a centred label; returns its rectangle.
    fn button(&self, label: &str, x: f32, y: f32, h: f32) -> D2D_RECT_F {
        let w = self.fonts.width(&self.fonts.button, label) + 26.0 * self.s;
        let r = rect(x, y, x + w, y + h);
        self.round(r, 6.0 * self.s, &self.ink.button_bg);
        self.outline(r, 6.0 * self.s, &self.ink.border, self.s.max(1.0));
        self.text(label, &self.fonts.button, r, &self.ink.text);
        r
    }
}

/// Shorten a Windows path in the middle so the informative end stays
/// visible: `C:\Users\me\…\project\notes.md`.
fn fit_path(fonts: &Fonts, fmt: &IDWriteTextFormat, path: &str, max_w: f32) -> String {
    if fonts.width(fmt, path) <= max_w {
        return path.to_string();
    }
    let parts: Vec<&str> = path.split('\\').collect();
    if parts.len() < 3 {
        return path.to_string();
    }
    let head = parts[0];
    let mut best = format!("{head}\\…\\{}", parts[parts.len() - 1]);
    for k in (1..parts.len() - 1).rev() {
        let candidate = format!("{head}\\…\\{}", parts[k..].join("\\"));
        if fonts.width(fmt, &candidate) <= max_w {
            best = candidate;
        } else {
            break;
        }
    }
    best
}

/// Draw one frame; returns where the interactive parts ended up.
pub fn draw(rt: &ID2D1RenderTarget, fonts: &Fonts, f: &Frame<'_>, icons: &mut dyn IconSource) -> Result<HitMap> {
    let g = f.geo;
    let s = g.s;
    let p = Painter { rt, fonts, ink: Ink::new(rt, &f.palette)?, s };
    let ink = &p.ink;
    let mut map = HitMap { list: g.list, preview: g.preview, btn_preview: g.btn_preview, btn_settings: g.btn_settings, ..Default::default() };
    // SAFETY: drawing between BeginDraw/EndDraw issued by the caller.
    unsafe { rt.Clear(Some(&color(f.palette.bg))) };

    // Query row: glyph, (offscreen) query, preview and settings buttons.
    p.text(GLYPH_SEARCH, &fonts.glyph, rect(16.0 * s, 0.0, 44.0 * s, g.input.bottom), &ink.sub);
    if let Some(q) = f.query {
        let (x, _, w, _) = g.edit(g.input_font_px());
        let (text, b) = if q.is_empty() { (t(S::QueryCue), &ink.faint) } else { (q, &ink.text) };
        p.text(text, &fonts.input, rect(x as f32 + 1.0, 0.0, (x + w) as f32, g.input.bottom), b);
    }
    let open = f.preview.is_some();
    p.round(g.btn_preview, 6.0 * s, if open { &ink.chip_active } else { &ink.chip_bg });
    p.text(GLYPH_PREVIEW, &fonts.glyph, g.btn_preview, if open { &ink.accent } else { &ink.sub });
    p.round(g.btn_settings, 6.0 * s, &ink.chip_bg);
    p.text(GLYPH_SETTINGS, &fonts.glyph, g.btn_settings, &ink.sub);

    // Filter row: three chips and the result count.
    let ch = 28.0 * s;
    let cy = g.filter.top + (g.filter.bottom - g.filter.top - ch) / 2.0;
    let mut x = 16.0 * s;
    for (i, (label, active)) in f.chips.iter().enumerate() {
        let w = fonts.chip_width(label);
        let r = rect(x, cy, x + w, cy + ch);
        p.round(r, 7.0 * s, if *active { &ink.chip_active } else { &ink.chip_bg });
        p.text(&chip_text(label), &fonts.chip, rect(r.left + 11.0 * s, r.top, r.right, r.bottom), if *active { &ink.accent } else { &ink.text });
        map.chips[i] = r;
        x += w + 8.0 * s;
    }
    p.text(f.count, &fonts.count, rect(x, g.filter.top, g.w - 16.0 * s, g.filter.bottom), &ink.sub);
    if let (Some(n), Some(text)) = (g.notice, f.notice) {
        p.fill(n, &ink.notice_bg);
        p.text(text, &fonts.footer, rect(16.0 * s, n.top, g.w - 16.0 * s, n.bottom), &ink.notice_text);
    }
    p.hline(0.0, g.w, g.list.top - s.max(1.0));

    draw_list(&p, f, &mut map, icons)?;
    if let (Some(pr), Some((state, scroll))) = (g.preview, f.preview) {
        draw_preview(&p, f, pr, state, scroll, &mut map)?;
    }

    // Footer.
    p.hline(0.0, g.w, g.footer.top);
    let fr = rect(16.0 * s, g.footer.top, g.w - 16.0 * s, g.footer.bottom);
    let hints_w = fonts.width(&fonts.footer_right, f.hints).min(g.w * 0.6);
    p.text(f.status, &fonts.footer, rect(fr.left, fr.top, fr.right - hints_w - 16.0 * s, fr.bottom), &ink.sub);
    p.text(f.hints, &fonts.footer_right, fr, &ink.faint);
    if f.border {
        p.outline(rect(0.5, 0.5, g.w - 0.5, g.h - 0.5), 0.0, &ink.border, 1.0);
    }
    Ok(map)
}

fn draw_list(p: &Painter<'_>, f: &Frame<'_>, map: &mut HitMap, icons: &mut dyn IconSource) -> Result<()> {
    let g = f.geo;
    let (s, fonts, ink) = (g.s, p.fonts, &p.ink);
    let l = g.list;
    if f.hits.is_empty() {
        if let Some((title, sub)) = f.empty {
            let cy = l.top + (l.bottom - l.top) * 0.42;
            p.text(title, &fonts.empty_title, rect(l.left + 24.0 * s, cy - 30.0 * s, l.right - 24.0 * s, cy), &ink.text);
            p.text(sub, &fonts.empty_sub, rect(l.left + 24.0 * s, cy + 2.0 * s, l.right - 24.0 * s, cy + 26.0 * s), &ink.sub);
        }
        return Ok(());
    }
    let pad = 8.0 * s;
    let (x0, x1) = (l.left + pad, l.right - pad - 6.0 * s);
    let mut top = l.top + LIST_GAP * s;
    // SAFETY: clip pushed and popped around the rows, between BeginDraw/EndDraw.
    unsafe { p.rt.PushAxisAlignedClip(&l, D2D1_ANTIALIAS_MODE_ALIASED) };
    for (i, hit) in f.hits.iter().enumerate().skip(f.scroll) {
        if top >= l.bottom {
            break;
        }
        let rh = g.row_h(hit);
        let r = rect(x0, top, x1, top + rh - 2.0 * s);
        let selected = i == f.selected;
        if selected || f.marked.binary_search(&i).is_ok() {
            p.round(r, 8.0 * s, &ink.selected);
            if selected && f.list_focus {
                p.outline(r, 8.0 * s, &ink.accent, 1.5 * s);
            }
        } else if f.hover == Some(i) {
            p.round(r, 8.0 * s, &ink.hover);
        }
        // Icon.
        let icon = 32.0 * s;
        let (ix, iy) = (x0 + 12.0 * s, top + ROW_PAD * s + 2.0 * s);
        let ir = rect(ix, iy, ix + icon, iy + icon);
        match icons.icon(p.rt, &hit.extension(), hit.is_folder()) {
            // SAFETY: drawing between BeginDraw/EndDraw.
            Some(bmp) => unsafe { p.rt.DrawBitmap(&bmp, Some(&ir), 1.0, D2D1_BITMAP_INTERPOLATION_MODE_LINEAR, None) },
            None => {
                p.round(ir, 6.0 * s, &ink.chip_bg);
                p.text(if hit.is_folder() { GLYPH_FOLDER } else { GLYPH_PAGE }, &fonts.glyph, ir, &ink.accent);
            }
        }
        let tx = ix + icon + 12.0 * s;
        let tr = x1 - 12.0 * s;
        // Line 1: title with highlights, strategy badges on the right.
        let y1 = top + ROW_PAD * s;
        let mut bx = tr;
        for label in model::strategy_labels(hit.strategies).into_iter().rev() {
            let bw = fonts.width(&fonts.badge, label) + 14.0 * s;
            let bh = 18.0 * s;
            let by = y1 + (TITLE_LINE * s - bh) / 2.0;
            let br = rect(bx - bw, by, bx, by + bh);
            p.round(br, bh / 2.0, &ink.badge_bg);
            p.text(label, &fonts.badge, br, &ink.badge_text);
            bx -= bw + 5.0 * s;
        }
        let title_r = rect(tx, y1, (bx - 6.0 * s).max(tx + 10.0), y1 + TITLE_LINE * s);
        p.highlighted(&hit.title.text, &hit.title.ranges, &fonts.title, title_r, &ink.text)?;
        // Line 2: path, relative update time on the right.
        let y2 = y1 + TITLE_LINE * s;
        let time = hit.updated.map(|t| model::relative_time(t, f.now, f.offset_secs)).unwrap_or_default();
        let tw = if time.is_empty() { 0.0 } else { fonts.width(&fonts.time, &time) + 12.0 * s };
        let path_w = (tr - tw - tx).max(10.0);
        p.text(&fit_path(fonts, &fonts.path, &hit.path, path_w), &fonts.path, rect(tx, y2, tx + path_w, y2 + PATH_LINE * s), &ink.sub);
        if !time.is_empty() {
            p.text(&time, &fonts.time, rect(tr - tw, y2, tr, y2 + PATH_LINE * s), &ink.faint);
        }
        // Lines 3–4: snippets.
        for (k, sn) in hit.snippets.iter().take(2).enumerate() {
            let y = y2 + PATH_LINE * s + k as f32 * SNIPPET_LINE * s;
            p.highlighted(&sn.text.text, &sn.text.ranges, &fonts.snippet, rect(tx, y, tr, y + SNIPPET_LINE * s), &ink.sub)?;
        }
        map.rows.push(RowHit { index: i, rect: rect(x0, top, x1, (top + rh).min(l.bottom)), title: title_r });
        top += rh;
    }
    // SAFETY: matches the push above.
    unsafe { p.rt.PopAxisAlignedClip() };
    // Scroll position when not everything fits.
    let fitting = g.rows_fitting(f.hits, f.scroll);
    if f.hits.len() > fitting {
        let track = rect(l.right - 7.0 * s, l.top + LIST_GAP * s, l.right - 3.0 * s, l.bottom - LIST_GAP * s);
        let th = track.bottom - track.top;
        let thumb_h = (th * fitting as f32 / f.hits.len() as f32).max(24.0 * s);
        let max = g.max_scroll(f.hits).max(1) as f32;
        let y = track.top + (th - thumb_h) * (f.scroll as f32 / max).min(1.0);
        p.round(rect(track.left, y, track.right, y + thumb_h), 2.0 * s, &ink.border);
    }
    Ok(())
}

fn draw_preview(p: &Painter<'_>, f: &Frame<'_>, pr: D2D_RECT_F, state: &PreviewState, scroll: f32, map: &mut HitMap) -> Result<()> {
    let g = f.geo;
    let (s, fonts, ink) = (g.s, p.fonts, &p.ink);
    p.fill(pr, &ink.panel);
    p.fill(rect(pr.left, pr.top, pr.left + s.max(1.0), pr.bottom), &ink.border);
    let px = pr.left + PREVIEW_PAD * s;
    let pw = pr.right - PREVIEW_PAD * s;
    let centered = |t: &str| {
        let cy = pr.top + (pr.bottom - pr.top) * 0.42;
        p.text(t, &fonts.empty_sub, rect(px, cy - 12.0 * s, pw, cy + 12.0 * s), &ink.sub);
    };
    let doc = match state {
        PreviewState::Empty => {
            centered(t(S::SelectToPreview));
            return Ok(());
        }
        PreviewState::Loading => {
            centered(t(S::LoadingPreview));
            return Ok(());
        }
        PreviewState::Error(e) => {
            centered(e);
            return Ok(());
        }
        PreviewState::Ready(d) => d,
    };
    let mut y = pr.top + 14.0 * s;
    p.text(&doc.title, &fonts.preview_title, rect(px, y, pw, y + 26.0 * s), &ink.text);
    y += 28.0 * s;
    p.text(&fit_path(fonts, &fonts.meta, &doc.path, pw - px), &fonts.meta, rect(px, y, pw, y + 19.0 * s), &ink.sub);
    y += 20.0 * s;
    p.text(&doc.meta, &fonts.meta, rect(px, y, pw, y + 19.0 * s), &ink.faint);
    y += 26.0 * s;
    let open = p.button(t(S::Open), px, y, 28.0 * s);
    let reveal = p.button(t(S::ShowInFolder), open.right + 8.0 * s, y, 28.0 * s);
    let sys_on = matches!(f.sys, SysView::Active | SysView::Loading);
    let system = p.button(if sys_on { t(S::BtnTextPreview) } else { t(S::BtnSystemPreview) }, reveal.right + 8.0 * s, y, 28.0 * s);
    map.open = Some(open);
    map.reveal = Some(reveal);
    map.system = Some(system);
    p.hline(px, pw, pr.top + (PREVIEW_HEADER - 8.0) * s);
    match f.sys {
        // The handler's window covers the body.
        SysView::Active => return Ok(()),
        SysView::Loading => {
            let cy = pr.top + PREVIEW_HEADER * s + (pr.bottom - pr.top - PREVIEW_HEADER * s) * 0.4;
            p.text(t(S::SysPreviewLoading), &fonts.empty_sub, rect(px, cy - 12.0 * s, pw, cy + 12.0 * s), &ink.sub);
            return Ok(());
        }
        _ => {}
    }
    let note = match f.sys {
        SysView::Note(n) => Some(n),
        _ => doc.note.as_deref(),
    };
    if let Some(note) = note {
        let ny = pr.top + PREVIEW_HEADER * s;
        p.text(note, &fonts.footer, rect(px, ny, pw, ny + 20.0 * s), &ink.faint);
    }
    if let (Some(px_img), Some(bmp)) = (&doc.image, f.image) {
        let top = (pr.top + PREVIEW_HEADER * s + if note.is_some() { PREVIEW_NOTE * s } else { 0.0 }).round();
        let (iw, ih) = (px_img.width as f32, px_img.height as f32);
        let left = (px + ((pw - px) - iw) / 2.0).max(px).round();
        let r = rect(left, top, left + iw, top + ih);
        // SAFETY: drawing between BeginDraw/EndDraw; the bitmap is at display size.
        unsafe { p.rt.DrawBitmap(bmp, Some(&r), 1.0, D2D1_BITMAP_INTERPOLATION_MODE_LINEAR, None) };
        map.image = Some(r);
    }
    let Some(body) = g.preview_body(note.is_some(), doc.image_h(s)) else { return Ok(()) };
    map.body = Some(body);
    let bh = body.bottom - body.top;
    map.preview_max_scroll = (doc.height - bh).max(0.0);
    let scroll = scroll.clamp(0.0, map.preview_max_scroll);
    if let Some(pdf) = &doc.pdf {
        map.preview_max_hscroll = (pdf.content_width() - (body.right - body.left)).max(0.0);
        let hscroll = f.preview_hscroll.clamp(0.0, map.preview_max_hscroll);
        draw_pdf(p, f, body, pdf, scroll, hscroll, map);
        draw_scrollbar(p, pr, body, doc.height, scroll, map.preview_max_scroll, s);
        return Ok(());
    }
    let Some(layout) = &doc.layout else { return Ok(()) };
    // SAFETY: clip and transform set and restored around the body,
    // between BeginDraw/EndDraw.
    unsafe {
        p.rt.PushAxisAlignedClip(&body, D2D1_ANTIALIAS_MODE_ALIASED);
        let mut old = Matrix3x2::default();
        p.rt.GetTransform(&mut old);
        let shift = Matrix3x2 { M11: 1.0, M12: 0.0, M21: 0.0, M22: 1.0, M31: body.left, M32: body.top - scroll };
        p.rt.SetTransform(&shift);
        for m in doc.marks.iter().filter(|m| m.bottom >= scroll && m.top <= scroll + bh) {
            p.round(*m, 2.0 * s, &ink.mark);
        }
        p.rt.DrawTextLayout(D2D_POINT_2F { x: 0.0, y: 0.0 }, layout, &ink.text, D2D1_DRAW_TEXT_OPTIONS_NONE);
        p.rt.SetTransform(&old);
        p.rt.PopAxisAlignedClip();
    }
    draw_scrollbar(p, pr, body, doc.height, scroll, map.preview_max_scroll, s);
    Ok(())
}

/// The preview body's scroll thumb (nothing when everything fits).
fn draw_scrollbar(p: &Painter<'_>, pr: D2D_RECT_F, body: D2D_RECT_F, height: f32, scroll: f32, max: f32, s: f32) {
    if max <= 0.0 {
        return;
    }
    let bh = body.bottom - body.top;
    let track = rect(pr.right - 8.0 * s, body.top, pr.right - 4.0 * s, body.bottom);
    let th = track.bottom - track.top;
    let thumb_h = (th * bh / height).max(24.0 * s);
    let ty = track.top + (th - thumb_h) * (scroll / max);
    p.round(rect(track.left, ty, track.right, ty + thumb_h), 2.0 * s, &p.ink.border);
}

/// PDF pages in view: rendered ones as bitmaps with their highlights,
/// the others as blank pages until they arrive; a page counter (and the
/// zoom when not 100 %) in the body's corner.
fn draw_pdf(p: &Painter<'_>, f: &Frame<'_>, body: D2D_RECT_F, pdf: &PdfLayout, scroll: f32, hscroll: f32, map: &mut HitMap) {
    let bh = body.bottom - body.top;
    let visible = pdf.visible(scroll, scroll + bh);
    // SAFETY: clip set and restored around the body, between BeginDraw/EndDraw.
    unsafe { p.rt.PushAxisAlignedClip(&body, D2D1_ANTIALIAS_MODE_ALIASED) };
    for i in visible.clone() {
        let (l, t, w, h) = pdf.pages[i];
        let left = body.left + l - hscroll;
        let r = rect(left, body.top + t - scroll, left + w, body.top + t - scroll + h);
        p.fill(rect(r.left - 1.0, r.top - 1.0, r.right + 1.0, r.bottom + 1.0), &p.ink.border);
        match f.pdf_pages.iter().find(|b| b.page == i) {
            Some(b) => {
                // SAFETY: drawing between BeginDraw/EndDraw; the bitmap is at page size.
                unsafe { p.rt.DrawBitmap(b.bitmap, Some(&r), 1.0, D2D1_BITMAP_INTERPOLATION_MODE_LINEAR, None) };
                for m in b.marks {
                    p.fill(rect(r.left + m.left, r.top + m.top, r.left + m.right, r.top + m.bottom), &p.ink.page_mark);
                }
            }
            None => p.fill(r, &p.ink.button_bg),
        }
    }
    // SAFETY: pairs the push above.
    unsafe { p.rt.PopAxisAlignedClip() };
    if !pdf.pages.is_empty() {
        let s = p.s;
        let page = pdf.page_at(scroll + bh / 3.0) + 1;
        let mut label = format!("{page} / {}", pdf.pages.len());
        if (pdf.zoom - 1.0).abs() > 1e-3 {
            label.push_str(&format!("  ·  {:.0} %", pdf.zoom * 100.0));
        }
        let w = p.fonts.width(&p.fonts.footer, &label) + 22.0 * s;
        let r = rect(body.right - w - 14.0 * s, body.top + 6.0 * s, body.right - 14.0 * s, body.top + 28.0 * s);
        p.round(r, 4.0 * s, &p.ink.badge_bg);
        p.text(&label, &p.fonts.footer, rect(r.left + 10.0 * s, r.top + 2.0 * s, r.right - 6.0 * s, r.bottom), &p.ink.badge_text);
    }
    map.pdf_visible = visible;
}

/// Where to scroll a fresh preview: its focus line a quarter down the
/// body, or the top of a PDF's first page holding a query term.
pub fn initial_scroll(geo: &Geo, doc: &PreviewDoc) -> f32 {
    let Some(body) = geo.preview_body(doc.note.is_some(), doc.image_h(geo.s)) else { return 0.0 };
    let bh = body.bottom - body.top;
    let max = (doc.height - bh).max(0.0);
    if let Some(pdf) = &doc.pdf {
        return pdf.first_hit.and_then(|i| pdf.pages.get(i)).map_or(0.0, |&(_, t, _, _)| (t - (PDF_GAP * geo.s).round()).clamp(0.0, max));
    }
    let line = 20.0 * geo.s; // the body's uniform line spacing
    doc.focus_y.map_or(0.0, |y| ((y - bh / 4.0).clamp(0.0, max) / line).floor() * line)
}

/// Shared D2D factory (single-threaded: all drawing happens on one thread).
pub fn factory() -> Result<ID2D1Factory> {
    // SAFETY: plain factory creation.
    unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }
}
