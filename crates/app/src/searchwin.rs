//! The search window: a popup with a native EDIT for the query (IME-safe),
//! drawn with Direct2D around it (filters, results, preview, footer; see
//! [`crate::render`]).
//!
//! Typing restarts an 80 ms timer; when it fires the query and the filters
//! go to the search worker with a new sequence number. The worker only
//! runs the newest request it has and drops its reply if a newer one was
//! made meanwhile; the window ignores replies whose number is not current.
//! The preview works the same way on its own worker, which also lays the
//! text out with DirectWrite so the UI thread only draws.
//!
//! Image results are decoded on the preview worker too (WIC, scaled to the
//! pane); only the current preview's pixels and bitmap are kept. PDF
//! results show their pages: the preview worker lays them out (PDFium page
//! sizes, the first page holding a query term), a page worker renders the
//! pages in view with their highlights, and the window keeps only the
//! pages near the view. A system
//! preview handler (F3 or the pane's button) draws into a child window
//! over the pane's body and is unloaded when the selection changes or the
//! window hides. Dragging a row starts an OLE drag of the file.
//!
//! The state lives in a thread-local `RefCell`; window procedures borrow
//! it with `try_borrow_mut` (re-entrant messages during modal loops are
//! left to the default procedure), and modal UI — menus, drags, the
//! cross-process calls of preview handlers — runs outside any borrow.

use crate::app::Shared;
use crate::i18n::{S, t, tf};
use crate::icons::Icons;
use crate::model::{self, Filters, Hit, Page, SemanticStatus, TimeFilter, TypeFilter};
use crate::render::{self, DARK, Fonts, Frame, Geo, HitMap, LIGHT, Palette, PreviewState, SysView};
use crate::util::{WStr, from_wide, hwnd_of, log, post};
use crate::{actions, imaging, settingswin, syspreview};
use gy_host::Engine;
use gy_host::search::SearchParams;
use std::cell::RefCell;
use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct2D::Common::*;
use windows::Win32::Graphics::Direct2D::*;
use windows::Win32::Graphics::DirectWrite::IDWriteFactory;
use windows::Win32::Graphics::Dwm::{DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DwmSetWindowAttribute};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::{EM_GETCUEBANNER, EM_GETSEL, EM_SETCUEBANNER, EM_SETSEL, WM_MOUSELEAVE};
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, GetDpiForWindow, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::Input::KeyboardAndMouse::*;
use windows::Win32::UI::Shell::{DefSubclassProc, SetWindowSubclass};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

pub const WM_SW_RESULTS: u32 = WM_APP + 20;
pub const WM_SW_PREVIEW: u32 = WM_APP + 21;
/// A key for the window: `wparam` = virtual key, `lparam` = modifiers.
pub const WM_SW_KEY: u32 = WM_APP + 22;
const WM_SW_STATUS: u32 = WM_APP + 23;
/// Unload the system preview handlers queued by `close_system_preview`.
const WM_SW_UNLOAD: u32 = WM_APP + 24;
/// A PDF page was rendered (`wparam` = preview sequence number).
const WM_SW_PAGE: u32 = WM_APP + 25;
/// Pages of a PDF preview scanned for the first query term.
const PDF_SCAN_PAGES: usize = 300;
/// PDF pages kept on either side of the view.
const PDF_KEEP: usize = 1;
pub const KEY_CTRL: isize = 1;
pub const KEY_SHIFT: isize = 2;
pub const KEY_ALT: isize = 4;

const CLASS: PCWSTR = w!("GetyReimplSearch");
const EDIT_ID: usize = 100;
const TIMER_SEARCH: usize = 1;
const TIMER_PREVIEW: usize = 2;
/// Fires a while after the window was hidden: drop the Direct2D factory.
pub const TIMER_RELEASE: usize = 3;
const RELEASE_AFTER_MS: u32 = 5 * 60_000;
const SEARCH_DELAY_MS: u32 = 80;
const PREVIEW_DELAY_MS: u32 = 60;
/// Window size at 96 DPI.
pub const BASE_W: f32 = 1000.0;
pub const BASE_H: f32 = 620.0;

static HWND_SW: AtomicIsize = AtomicIsize::new(0);

// ---------------------------------------------------------------- workers

struct SearchJob {
    seq: u64,
    params: SearchParams,
    append: bool,
}

struct SearchReply {
    seq: u64,
    append: bool,
    page: Result<Page, String>,
    ms: f64,
}

struct PreviewJob {
    seq: u64,
    hit: Hit,
    query: String,
    width: f32,
    scale: f32,
    /// The box an image is scaled into.
    image_box: (f32, f32),
}

/// Render one page of the current PDF preview.
struct PageJob {
    /// `Backend::pages_latest` when asked; older jobs are dropped.
    generation: u64,
    seq: u64,
    path: String,
    page: usize,
    width: u32,
    height: u32,
    terms: Vec<String>,
}

/// A rendered PDF page.
struct PageReply {
    seq: u64,
    page: usize,
    result: Result<(imaging::Pixels, Vec<D2D_RECT_F>), String>,
}

/// A rendered page of the current PDF preview, with its bitmap for the
/// window's render target once drawn (the pixels stay for other targets:
/// `WM_PRINTCLIENT`, magnifiers).
struct CachedPage {
    page: usize,
    pixels: imaging::Pixels,
    marks: Vec<D2D_RECT_F>,
    bitmap: Option<(usize, ID2D1Bitmap)>,
}

struct Backend {
    shared: Arc<Shared>,
    latest: AtomicU64,
    reply: Mutex<Option<SearchReply>>,
    preview_latest: AtomicU64,
    preview: Mutex<Option<(u64, PreviewState)>>,
    /// Bumped whenever the rendered pages are forgotten (new preview,
    /// preview closed, window hidden): queued page jobs are then skipped.
    pages_latest: AtomicU64,
    pages: Mutex<Vec<PageReply>>,
}

fn search_worker(b: Arc<Backend>, rx: Receiver<SearchJob>, hwnd: isize) {
    while let Ok(mut job) = rx.recv() {
        while let Ok(newer) = rx.try_recv() {
            job = newer; // only the newest request matters
        }
        let current = |j: &SearchJob| j.seq == b.latest.load(Ordering::SeqCst);
        if !current(&job) {
            continue;
        }
        let Some(engine) = b.shared.wait_engine(Duration::from_secs(600)) else { continue };
        if !current(&job) {
            continue;
        }
        let t = Instant::now();
        let page = engine.search(&job.params).map(|v| model::parse_page(&v)).map_err(|e| e.message);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if !current(&job) {
            continue;
        }
        *b.reply.lock().unwrap() = Some(SearchReply { seq: job.seq, append: job.append, page, ms });
        post(hwnd_of(hwnd), WM_SW_RESULTS, job.seq as usize, 0);
    }
}

fn preview_worker(b: Arc<Backend>, rx: Receiver<PreviewJob>, hwnd: isize) {
    // SAFETY: COM for WIC on this worker, for its lifetime.
    unsafe {
        let _ = windows::Win32::System::Com::CoInitializeEx(None, windows::Win32::System::Com::COINIT_MULTITHREADED);
    }
    let dw = match render::dwrite() {
        Ok(d) => d,
        Err(e) => {
            log(&format!("preview: no DirectWrite: {e}"));
            return;
        }
    };
    while let Ok(mut job) = rx.recv() {
        while let Ok(newer) = rx.try_recv() {
            job = newer;
        }
        if job.seq != b.preview_latest.load(Ordering::SeqCst) {
            continue;
        }
        let engine = b.shared.engine();
        let state = load_preview(engine.as_ref(), &job.hit, &job.query, job.width, job.scale, &dw, job.image_box);
        if job.seq != b.preview_latest.load(Ordering::SeqCst) {
            continue;
        }
        *b.preview.lock().unwrap() = Some((job.seq, state));
        post(hwnd_of(hwnd), WM_SW_PREVIEW, job.seq as usize, 0);
    }
}

fn page_worker(b: Arc<Backend>, rx: Receiver<PageJob>, hwnd: isize) {
    while let Ok(job) = rx.recv() {
        if job.seq != b.preview_latest.load(Ordering::SeqCst) || job.generation != b.pages_latest.load(Ordering::SeqCst) {
            continue; // a page of a preview that is gone
        }
        let Some(opts) = b.shared.engine().and_then(|e| gy_runtime::pdf_options(&e.paths)) else { continue };
        let terms = job.terms.clone();
        let find = move |text: &str| model::find_terms(text, &terms, model::PREVIEW_MAX_HIGHLIGHTS);
        let result = gy_extract::render_view(std::path::Path::new(&job.path), &opts, job.page as u32, job.width, job.height, &find)
            .map(|v| {
                let marks = v.marks.iter().map(|m| render::rect(m[0], m[1], m[2], m[3])).collect();
                (imaging::Pixels { width: v.width, height: v.height, data: v.bgra }, marks)
            })
            .map_err(|e| e.to_string());
        if let Err(e) = &result {
            log(&format!("PDF page {} of {}: {e}", job.page + 1, job.path));
        }
        b.pages.lock().unwrap().push(PageReply { seq: job.seq, page: job.page, result });
        post(hwnd_of(hwnd), WM_SW_PAGE, job.seq as usize, 0);
    }
}

/// The page layout of a PDF result (`None` when it is no PDF, PDFium is
/// not installed yet or the file cannot be opened: the text is shown).
fn pdf_layout(engine: Option<&Arc<Engine>>, hit: &Hit, query: &str, width: f32, scale: f32) -> Option<render::PdfLayout> {
    if hit.is_folder() || !hit.extension().eq_ignore_ascii_case("pdf") {
        return None;
    }
    let opts = gy_runtime::pdf_options(&engine?.paths)?;
    let terms = model::query_terms(query);
    let hit_test = |text: &str| !model::find_terms(text, &terms, 1).is_empty();
    let outline = gy_extract::pdf_outline(std::path::Path::new(&hit.path), &opts, if terms.is_empty() { 0 } else { PDF_SCAN_PAGES }, &hit_test)
        .map_err(|e| log(&format!("PDF preview of {}: {e}", hit.path)))
        .ok()?;
    if outline.pages.is_empty() {
        return None;
    }
    Some(render::PdfLayout::new(hit.path.clone(), &outline.pages, width, scale, outline.first_hit.map(|p| p as usize), terms))
}

/// Fetch, cut, highlight and lay out the preview of `hit`, and decode it
/// when it is an image or lay its pages out when it is a PDF (worker side;
/// also used by `--screenshot`).
pub fn load_preview(engine: Option<&Arc<Engine>>, hit: &Hit, query: &str, width: f32, scale: f32, dw: &IDWriteFactory, image_box: (f32, f32)) -> PreviewState {
    let doc = engine.and_then(|e| e.get_doc(&hit.connector_id, &hit.doc_id, None, None, None).ok());
    let indexed = doc.as_ref().and_then(|d| d["content"].as_str()).is_some_and(|c| !c.trim().is_empty());
    let file_text = if indexed || hit.is_folder() { None } else { model::fallback_text(&hit.path) };
    let mut data = model::preview_data(hit, doc.as_ref(), file_text, query, gy_host::local_offset_secs(model::now_unix()));
    let pdf = pdf_layout(engine, hit, query, width, scale);
    if let Some(pdf) = &pdf {
        // The pages replace the text: no text layout is built.
        data.text.clear();
        data.highlights.clear();
        let n = pdf.pages.len();
        data.meta = format!("{} · {}", data.meta, if n == 1 { t(S::OnePage).to_string() } else { tf(S::Pages, &[&n]) });
    }
    let image = (!hit.is_folder() && model::is_image_ext(&hit.extension())).then(|| imaging::decode_scaled(&hit.path, image_box.0, image_box.1));
    match &image {
        Some(Ok(d)) => {
            let dims = format!("{}\u{00D7}{}", d.source.0, d.source.1);
            data.meta = match data.meta.split_once(" · ") {
                Some((ty, rest)) => format!("{ty} · {dims} · {rest}"),
                None => format!("{} · {dims}", data.meta),
            };
        }
        Some(Err(e)) => data.note = Some(tf(S::ImageUndecodable, &[&e.message().trim()])),
        None => {}
    }
    match render::build_preview(dw, scale, width, &data) {
        Ok(mut d) => {
            d.image = image.and_then(Result::ok).map(|d| d.pixels);
            if let Some(pdf) = pdf {
                d.height = pdf.height();
                d.pdf = Some(pdf);
            }
            PreviewState::Ready(Box::new(d))
        }
        Err(e) => PreviewState::Error(tf(S::CannotShow, &[&e])),
    }
}

// ---------------------------------------------------------------- state

/// What a mouse click or key asks for, performed outside the state borrow
/// (it may run modal UI or reach the shell).
enum Act {
    Open(String),
    Reveal(String),
    CopyPath(String),
    CopyFile(Vec<String>),
    Menu(Hit, POINT),
    Filter(usize),
    Settings,
    /// Open (or close) the system preview of the selected result.
    SysPreview,
    /// Drag the files out.
    Drag(Vec<String>),
}

/// The system preview of the pane.
enum Sys {
    Off,
    /// Being loaded for the preview of this `(connector_id, doc_id)`.
    Loading((String, String)),
    Active(syspreview::Loaded),
    /// Not available; the reason shows in the pane.
    Note(String),
}

impl Sys {
    fn view(&self) -> SysView<'_> {
        match self {
            Sys::Off => SysView::Off,
            Sys::Loading(_) => SysView::Loading,
            Sys::Active(_) => SysView::Active,
            Sys::Note(n) => SysView::Note(n),
        }
    }
}

/// What loading a system preview needs, taken out of the window state.
struct SysRequest {
    key: (String, String),
    path: String,
    ext: String,
    rect: RECT,
    bg: u32,
    fg: u32,
}

thread_local! {
    /// Handlers waiting to be unloaded outside any state borrow.
    static UNLOAD: RefCell<Vec<syspreview::Loaded>> = const { RefCell::new(Vec::new()) };
}

fn to_rect(r: D2D_RECT_F) -> RECT {
    RECT { left: r.left.round() as i32, top: r.top.round() as i32, right: r.right.round() as i32, bottom: r.bottom.round() as i32 }
}

/// Pixels the mouse may move with the button down before a drag starts.
fn drag_threshold() -> (f32, f32) {
    // SAFETY: plain queries.
    unsafe { (GetSystemMetrics(SM_CXDRAG).max(1) as f32, GetSystemMetrics(SM_CYDRAG).max(1) as f32) }
}

pub struct SearchWin {
    hwnd: HWND,
    edit: HWND,
    shared: Arc<Shared>,
    backend: Arc<Backend>,
    search_tx: Sender<SearchJob>,
    preview_tx: Sender<PreviewJob>,
    page_tx: Sender<PageJob>,
    /// Created on demand and dropped with the render target: the factory
    /// keeps the rendering device (and its memory) alive.
    factory: Option<ID2D1Factory>,
    target: Option<ID2D1HwndRenderTarget>,
    fonts: Fonts,
    icons: Icons,
    scale: f32,
    palette: Palette,
    rounded: bool,
    edit_font: HFONT,
    edit_brush: HBRUSH,
    seq: u64,
    shown_seq: u64,
    query: String,
    filters: Filters,
    hits: Vec<Hit>,
    total: usize,
    semantic: SemanticStatus,
    ms: f64,
    loading_more: bool,
    error: Option<String>,
    selected: usize,
    scroll: usize,
    hover: Option<usize>,
    preview_open: bool,
    preview: PreviewState,
    preview_seq: u64,
    preview_scroll: f32,
    /// `(connector_id, doc_id)` the preview shows (or is loading).
    preview_key: Option<(String, String)>,
    /// The bitmap of the current preview's image: `(render target, preview seq, bitmap)`.
    image_bmp: Option<(usize, u64, ID2D1Bitmap)>,
    /// Rendered pages of the current PDF preview near the view.
    pdf_pages: Vec<CachedPage>,
    /// Pages of the current PDF preview asked of the page worker.
    pdf_requested: Vec<usize>,
    /// Horizontal scroll of a PDF preview zoomed wider than the pane.
    preview_hscroll: f32,
    /// Results marked with Ctrl/Shift+click (sorted; empty: just the
    /// selected one), and where a Shift range starts.
    marked: Vec<usize>,
    anchor: usize,
    sys: Sys,
    /// Row, x and y of a left-button press that may become a drag.
    drag_from: Option<(usize, f32, f32)>,
    map: HitMap,
    visible: bool,
    in_modal: bool,
    /// The software rasterizer, fonts and common icons are loaded.
    warmed: bool,
}

thread_local! {
    static SW: RefCell<Option<SearchWin>> = const { RefCell::new(None) };
}

/// Run `f` with the window state unless it is already borrowed.
fn with<R>(f: impl FnOnce(&mut SearchWin) -> R) -> Option<R> {
    SW.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.as_mut().map(f)))
}

fn key_down(vk: VIRTUAL_KEY) -> bool {
    // SAFETY: plain query.
    unsafe { GetKeyState(vk.0 as i32) < 0 }
}

fn modifiers() -> isize {
    let mut m = 0;
    if key_down(VK_CONTROL) {
        m |= KEY_CTRL;
    }
    if key_down(VK_SHIFT) {
        m |= KEY_SHIFT;
    }
    if key_down(VK_MENU) {
        m |= KEY_ALT;
    }
    m
}

fn lparam_point(lparam: LPARAM) -> (f32, f32) {
    ((lparam.0 & 0xFFFF) as i16 as f32, ((lparam.0 >> 16) & 0xFFFF) as i16 as f32)
}

impl SearchWin {
    fn client(&self) -> (f32, f32) {
        let mut rc = RECT::default();
        // SAFETY: plain query on our window.
        unsafe {
            let _ = GetClientRect(self.hwnd, &mut rc);
        }
        ((rc.right - rc.left).max(1) as f32, (rc.bottom - rc.top).max(1) as f32)
    }

    fn notice(&self) -> Option<&'static str> {
        if self.query.trim().is_empty() { None } else { self.semantic.notice() }
    }

    fn geo(&self) -> Geo {
        let (w, h) = self.client();
        Geo::new(w, h, self.scale, self.preview_open, self.notice().is_some())
    }

    /// Follow the window's DPI (fonts, edit font, render target).
    fn sync_scale(&mut self) {
        // SAFETY: plain query.
        let scale = (unsafe { GetDpiForWindow(self.hwnd) }.max(96)) as f32 / 96.0;
        if (scale - self.scale).abs() > 0.01 {
            self.scale = scale;
            if let Ok(f) = Fonts::new(scale) {
                self.fonts = f;
            }
            self.make_edit_font();
            self.release_target();
            if self.preview_open {
                self.preview_key = None;
                self.request_preview();
            }
        }
        self.layout_edit();
    }

    fn make_edit_font(&mut self) {
        let px = self.geo().input_font_px();
        // SAFETY: GDI font for our edit control; the old one is deleted after the switch.
        unsafe {
            let font = CreateFontW(
                -(px.round() as i32),
                0,
                0,
                0,
                FW_NORMAL.0 as i32,
                0,
                0,
                0,
                DEFAULT_CHARSET.0 as u32,
                OUT_DEFAULT_PRECIS.0 as u32,
                CLIP_DEFAULT_PRECIS.0 as u32,
                CLEARTYPE_QUALITY.0 as u32,
                (FF_SWISS.0 | VARIABLE_PITCH.0) as u32,
                w!("Segoe UI"),
            );
            SendMessageW(self.edit, WM_SETFONT, WPARAM(font.0 as usize), LPARAM(1));
            if !self.edit_font.is_invalid() {
                let _ = DeleteObject(self.edit_font);
            }
            self.edit_font = font;
        }
    }

    fn layout_edit(&self) {
        let g = self.geo();
        let (x, y, w, h) = g.edit(g.input_font_px());
        // SAFETY: moving our own child control.
        unsafe {
            let _ = MoveWindow(self.edit, x, y, w, h, true);
        }
    }

    fn apply_theme(&mut self) {
        let palette = if crate::util::system_dark_mode() { DARK } else { LIGHT };
        if palette == self.palette && !self.edit_brush.is_invalid() {
            return;
        }
        self.palette = palette;
        // SAFETY: replacing our own GDI brush.
        unsafe {
            if !self.edit_brush.is_invalid() {
                let _ = DeleteObject(self.edit_brush);
            }
            self.edit_brush = CreateSolidBrush(crate::util::colorref(self.palette.bg));
            let _ = InvalidateRect(self.edit, None, true);
        }
        self.invalidate();
    }

    fn invalidate(&self) {
        // SAFETY: our own window.
        unsafe {
            let _ = InvalidateRect(self.hwnd, None, false);
        }
    }

    fn query_text(&self) -> String {
        // SAFETY: buffer sized from the control's own length.
        unsafe {
            let n = GetWindowTextLengthW(self.edit).max(0) as usize;
            let mut buf = vec![0u16; n + 1];
            GetWindowTextW(self.edit, &mut buf);
            from_wide(&buf)
        }
    }

    fn set_query(&self, text: &str) {
        let t = WStr::new(text);
        // SAFETY: plain edit control updates (EN_CHANGE follows, re-entrantly ignored).
        unsafe {
            let _ = SetWindowTextW(self.edit, t.pcwstr());
            let len = text.encode_utf16().count();
            SendMessageW(self.edit, EM_SETSEL, WPARAM(len), LPARAM(len as isize));
        }
    }

    fn edit_has_selection(&self) -> bool {
        // SAFETY: plain query.
        let sel = unsafe { SendMessageW(self.edit, EM_GETSEL, WPARAM(0), LPARAM(0)).0 } as usize;
        (sel & 0xFFFF) != ((sel >> 16) & 0xFFFF)
    }

    fn list_focus(&self) -> bool {
        // SAFETY: plain query.
        unsafe { GetFocus() == self.hwnd }
    }

    /// Start a search for the edit's text (or the next page of the current one).
    fn request(&mut self, append: bool) {
        if !append {
            self.seq += 1;
            self.query = self.query_text();
            self.backend.latest.store(self.seq, Ordering::SeqCst);
            self.loading_more = false;
            if self.query.trim().is_empty() {
                self.hits.clear();
                self.total = 0;
                self.error = None;
                self.selected = 0;
                self.scroll = 0;
                self.shown_seq = self.seq;
                self.semantic = SemanticStatus::Included;
                self.preview = PreviewState::Empty;
                self.preview_key = None;
                self.close_system_preview();
                self.invalidate();
                return;
            }
        } else if self.loading_more || self.hits.len() >= self.total || self.shown_seq != self.seq {
            return;
        }
        let now = model::now_unix();
        let offset = if append { self.hits.len() } else { 0 };
        let params = model::params(&self.query, &self.filters, offset, now, gy_host::local_offset_secs(now));
        self.loading_more = append;
        let _ = self.search_tx.send(SearchJob { seq: self.seq, params, append });
        self.invalidate();
    }

    fn take_results(&mut self, seq: u64) {
        let Some(reply) = self.backend.reply.lock().unwrap().take() else { return };
        if reply.seq != seq || reply.seq != self.seq {
            return;
        }
        self.loading_more = false;
        match reply.page {
            Ok(page) if reply.append => {
                if page.offset == self.hits.len() {
                    self.hits.extend(page.hits);
                    self.total = page.total;
                }
            }
            Ok(page) => {
                self.close_system_preview();
                self.hits = page.hits;
                self.total = page.total;
                self.semantic = page.semantic;
                self.ms = reply.ms;
                self.error = None;
                self.marked.clear();
                self.anchor = 0;
                self.selected = 0;
                self.scroll = 0;
                self.shown_seq = reply.seq;
                self.schedule_preview();
                self.layout_edit();
            }
            Err(e) => {
                self.error = Some(e);
                self.hits.clear();
                self.total = 0;
                self.shown_seq = reply.seq;
            }
        }
        self.invalidate();
    }

    fn select(&mut self, i: usize) {
        if self.hits.is_empty() {
            return;
        }
        let i = i.min(self.hits.len() - 1);
        let changed = i != self.selected;
        self.selected = i;
        self.scroll = self.geo().ensure_visible(&self.hits, i, self.scroll);
        if i + 5 >= self.hits.len() {
            self.request(true);
        }
        if changed {
            self.close_system_preview();
            self.schedule_preview();
        }
        self.invalidate();
    }

    fn move_selection(&mut self, delta: isize) {
        if self.hits.is_empty() {
            return;
        }
        let n = self.hits.len() as isize;
        self.unmark();
        self.select((self.selected as isize + delta).clamp(0, n - 1) as usize);
        self.anchor = self.selected;
    }

    /// Forget the Ctrl/Shift+click marks.
    fn unmark(&mut self) {
        if !self.marked.is_empty() {
            self.marked.clear();
            self.invalidate();
        }
    }

    /// Paths of the marked results, or of the selected one.
    fn marked_paths(&self) -> Vec<String> {
        if self.marked.is_empty() {
            return self.selected_hit().map(|h| vec![h.path.clone()]).unwrap_or_default();
        }
        self.marked.iter().filter_map(|&i| self.hits.get(i)).filter(|h| !h.is_folder() || !h.path.is_empty()).map(|h| h.path.clone()).collect()
    }

    fn page_rows(&self) -> isize {
        self.geo().rows_fitting(&self.hits, self.scroll).max(1) as isize
    }

    fn scroll_list(&mut self, rows: isize) {
        let max = self.geo().max_scroll(&self.hits);
        self.scroll = (self.scroll as isize + rows).clamp(0, max as isize) as usize;
        if self.scroll + 10 >= self.hits.len() {
            self.request(true);
        }
        self.invalidate();
    }

    fn selected_hit(&self) -> Option<&Hit> {
        self.hits.get(self.selected)
    }

    fn schedule_preview(&self) {
        if self.preview_open {
            // SAFETY: timer on our own window.
            unsafe {
                SetTimer(self.hwnd, TIMER_PREVIEW, PREVIEW_DELAY_MS, None);
            }
        }
    }

    fn request_preview(&mut self) {
        let Some(hit) = self.selected_hit().cloned() else {
            self.preview = PreviewState::Empty;
            self.preview_key = None;
            self.invalidate();
            return;
        };
        let key = (hit.connector_id.clone(), hit.doc_id.clone());
        if self.preview_key.as_ref() == Some(&key) {
            return;
        }
        self.preview_seq += 1;
        self.backend.preview_latest.store(self.preview_seq, Ordering::SeqCst);
        self.preview = PreviewState::Loading;
        self.preview_key = Some(key);
        self.image_bmp = None;
        self.clear_pdf();
        let g = self.geo();
        let job = PreviewJob { seq: self.preview_seq, hit, query: self.query.clone(), width: g.preview_text_width(), scale: self.scale, image_box: g.preview_image_box() };
        let _ = self.preview_tx.send(job);
        self.invalidate();
    }

    fn take_preview(&mut self, seq: u64) {
        let Some((s, state)) = self.backend.preview.lock().unwrap().take() else { return };
        if s != seq || s != self.preview_seq || !self.preview_open {
            return;
        }
        self.preview_scroll = state.doc().map_or(0.0, |d| render::initial_scroll(&self.geo(), d));
        self.preview_hscroll = 0.0;
        self.preview = state;
        self.invalidate();
    }

    fn toggle_preview(&mut self) {
        self.preview_open = !self.preview_open;
        if self.preview_open {
            self.preview_key = None;
            self.request_preview();
        } else {
            // Drop the layout: a closed preview holds no memory.
            self.preview = PreviewState::Empty;
            self.preview_key = None;
            self.image_bmp = None;
            self.clear_pdf();
            self.close_system_preview();
        }
        self.scroll = self.geo().ensure_visible(&self.hits, self.selected, self.scroll);
        self.layout_edit();
        self.invalidate();
    }

    fn count_text(&self) -> String {
        if self.query.trim().is_empty() {
            return String::new();
        }
        if self.shown_seq != self.seq {
            return t(S::Searching).into();
        }
        let ms = format!("{:.0}", self.ms);
        match self.total {
            0 => t(S::NoResults).into(),
            1 => tf(S::OneResult, &[&ms]),
            n => tf(S::Results, &[&model::group_digits(n as u64), &ms]),
        }
    }

    fn chips(&self) -> [(String, bool); 3] {
        let source = match &self.filters.source {
            None => t(S::AllSources).to_string(),
            Some(id) => {
                let st = self.shared.status.lock().unwrap();
                st.sources.iter().find(|(i, _)| i == id).map(|(_, n)| n.clone()).unwrap_or_else(|| id.clone())
            }
        };
        [
            (source, self.filters.source.is_some()),
            (self.filters.ty.label().to_string(), self.filters.ty != TypeFilter::All),
            (self.filters.time.label().to_string(), self.filters.time != TimeFilter::Any),
        ]
    }

    fn empty_texts(&self) -> (String, String) {
        let status = self.shared.status.lock().unwrap().clone();
        if self.shared.engine().is_none() {
            return (t(S::StatusStarting).into(), t(S::OpeningIndex).into());
        }
        if let Some(e) = &self.error {
            return (t(S::SearchFailed).into(), e.clone());
        }
        if self.query.trim().is_empty() {
            if status.sources.is_empty() {
                return (t(S::SearchYourDocs).into(), t(S::AddFolderHint).into());
            }
            return (t(S::SearchYourDocs).into(), tf(S::StatusWays, &[&status.text]));
        }
        if self.shown_seq != self.seq {
            return (t(S::Searching).into(), String::new());
        }
        (t(S::NoResults).into(), tf(S::NothingMatches, &[&self.query.trim()]))
    }

    fn release_target(&mut self) {
        self.target = None;
        self.image_bmp = None;
        for p in &mut self.pdf_pages {
            p.bitmap = None;
        }
        self.icons.release();
    }

    /// Forget the rendered pages of a PDF preview (and drop the queued
    /// page jobs).
    fn clear_pdf(&mut self) {
        self.pdf_pages = Vec::new();
        self.pdf_requested.clear();
        self.backend.pages_latest.fetch_add(1, Ordering::SeqCst);
        self.backend.pages.lock().unwrap().clear();
    }

    /// Zoom a PDF preview to the next step up or down (`None`: back to
    /// 100 %), keeping the middle of the view where it was.
    fn zoom_pdf(&mut self, up: Option<bool>) {
        let geo = self.geo();
        let PreviewState::Ready(doc) = &mut self.preview else { return };
        let Some(pdf) = &doc.pdf else { return };
        let z = up.map_or(1.0, |u| render::PdfLayout::next_zoom(pdf.zoom, u));
        if (z - pdf.zoom).abs() < 1e-3 {
            return;
        }
        let bh = geo.preview_body(doc.note.is_some(), doc.image_h(geo.s)).map_or(0.0, |b| b.bottom - b.top);
        let bw = pdf.fit_width;
        let (old_h, old_w) = (doc.height.max(1.0), pdf.content_width());
        let new = pdf.zoomed(z);
        let (new_h, new_w) = (new.height(), new.content_width());
        // Keep the point at the middle of the view in the middle.
        let cy = (self.preview_scroll + bh / 2.0) * new_h / old_h;
        let cx = (self.preview_hscroll + bw / 2.0) * new_w / old_w;
        doc.height = new_h;
        doc.pdf = Some(new);
        self.preview_scroll = (cy - bh / 2.0).clamp(0.0, (new_h - bh).max(0.0));
        self.preview_hscroll = (cx - bw / 2.0).clamp(0.0, (new_w - bw).max(0.0));
        // Pages are rendered again at the new size.
        self.clear_pdf();
        self.invalidate();
    }

    /// Show the top of the page `delta` pages from the one in view.
    fn turn_pdf_page(&mut self, delta: isize) {
        let geo = self.geo();
        let Some(doc) = self.preview.doc() else { return };
        let Some(pdf) = &doc.pdf else { return };
        let bh = geo.preview_body(doc.note.is_some(), doc.image_h(geo.s)).map_or(0.0, |b| b.bottom - b.top);
        let cur = pdf.page_at(self.preview_scroll + bh / 3.0);
        let to = (cur as isize + delta).clamp(0, pdf.pages.len() as isize - 1) as usize;
        let gap = (render::PDF_GAP * geo.s).round();
        self.preview_scroll = (pdf.pages[to].1 - gap).clamp(0.0, (doc.height - bh).max(0.0));
        self.invalidate();
    }

    /// Whether the preview shows a PDF's pages.
    fn pdf_shown(&self) -> bool {
        self.preview_open && matches!(self.sys, Sys::Off) && self.preview.doc().is_some_and(|d| d.pdf.is_some())
    }

    /// Bitmaps of the rendered PDF pages for `rt`: made once per page for
    /// the window's own target (`cache`), every time for others.
    fn pdf_bitmaps_for(&mut self, rt: &ID2D1RenderTarget, cache: bool) -> Vec<(usize, ID2D1Bitmap)> {
        if !self.preview_open || self.preview.doc().is_none_or(|d| d.pdf.is_none()) {
            return Vec::new();
        }
        let id = rt.as_raw() as usize;
        let mut out = Vec::new();
        for p in &mut self.pdf_pages {
            if let Some((tid, b)) = &p.bitmap
                && cache
                && *tid == id
            {
                out.push((p.page, b.clone()));
                continue;
            }
            match render::image_bitmap(rt, &p.pixels) {
                Ok(b) => {
                    if cache {
                        p.bitmap = Some((id, b.clone()));
                    }
                    out.push((p.page, b));
                }
                Err(e) => log(&format!("page bitmap: {e}")),
            }
        }
        out
    }

    /// Ask for the PDF pages in view (and the next one) that are not
    /// rendered yet; drop rendered pages far from the view.
    fn request_pdf_pages(&mut self) {
        let Some(pdf) = self.preview.doc().and_then(|d| d.pdf.as_ref()) else { return };
        if !self.preview_open || !matches!(self.sys, Sys::Off) {
            return;
        }
        let vis = self.map.pdf_visible.clone();
        if vis.is_empty() {
            return;
        }
        let want = vis.start..(vis.end + 1).min(pdf.pages.len());
        let keep = vis.start.saturating_sub(PDF_KEEP)..vis.end + PDF_KEEP;
        self.pdf_pages.retain(|p| keep.contains(&p.page));
        self.pdf_requested.retain(|p| keep.contains(p));
        let jobs: Vec<PageJob> = want
            .filter(|i| !self.pdf_requested.contains(i))
            .map(|i| {
                let (_, _, w, h) = pdf.pages[i];
                PageJob {
                    generation: self.backend.pages_latest.load(Ordering::SeqCst),
                    seq: self.preview_seq,
                    path: pdf.path.clone(),
                    page: i,
                    width: w as u32,
                    height: h as u32,
                    terms: pdf.terms.clone(),
                }
            })
            .collect();
        for job in jobs {
            self.pdf_requested.push(job.page);
            let _ = self.page_tx.send(job);
        }
    }

    /// Take rendered pages from the page worker.
    fn take_pages(&mut self) {
        let replies = std::mem::take(&mut *self.backend.pages.lock().unwrap());
        let mut changed = false;
        for r in replies {
            if r.seq != self.preview_seq || !self.pdf_requested.contains(&r.page) {
                continue;
            }
            if let Ok((pixels, marks)) = r.result {
                self.pdf_pages.retain(|p| p.page != r.page);
                self.pdf_pages.push(CachedPage { page: r.page, pixels, marks, bitmap: None });
                changed = true;
            }
        }
        if changed {
            self.invalidate();
        }
    }

    /// The bitmap of the preview's image for `rt`: made once per preview
    /// for the window's own target (`cache`), every time for others.
    fn image_for(&mut self, rt: &ID2D1RenderTarget, cache: bool) -> Option<ID2D1Bitmap> {
        if !self.preview_open {
            return None;
        }
        let px = self.preview.doc()?.image.as_ref()?;
        let id = rt.as_raw() as usize;
        if let Some((tid, seq, b)) = &self.image_bmp
            && cache
            && *tid == id
            && *seq == self.preview_seq
        {
            return Some(b.clone());
        }
        let b = render::image_bitmap(rt, px).map_err(|e| log(&format!("image bitmap: {e}"))).ok()?;
        if cache {
            self.image_bmp = Some((id, self.preview_seq, b.clone()));
        }
        Some(b)
    }

    /// Where a system preview handler draws now.
    fn system_rect(&self) -> Option<RECT> {
        self.geo().preview_system_rect().map(to_rect)
    }

    /// Start a system preview of the selected result (or close the open one).
    fn begin_system_preview(&mut self) -> Option<SysRequest> {
        if !matches!(self.sys, Sys::Off) {
            self.close_system_preview();
            return None;
        }
        let hit = self.selected_hit()?.clone();
        if !self.preview_open {
            self.toggle_preview();
        }
        // The pane must be on this result now, not after the preview delay.
        self.request_preview();
        let ext = hit.extension();
        if hit.is_folder() || syspreview::handler_for(&ext).is_none() {
            let what = if hit.is_folder() || ext.is_empty() { hit.title.text.clone() } else { ext };
            self.sys = Sys::Note(tf(S::SysPreviewNone, &[&what]));
            self.invalidate();
            return None;
        }
        let rect = self.system_rect()?;
        let key = (hit.connector_id.clone(), hit.doc_id.clone());
        self.sys = Sys::Loading(key.clone());
        self.invalidate();
        Some(SysRequest { key, path: hit.path, ext, rect, bg: self.palette.panel, fg: self.palette.text })
    }

    /// The handler for `key` loaded (or not); returns it when it is no
    /// longer wanted (the caller unloads it outside the borrow).
    fn finish_system_preview(&mut self, key: (String, String), ext: String, r: Result<syspreview::Loaded, syspreview::Failure>) -> Option<syspreview::Loaded> {
        let current = matches!(&self.sys, Sys::Loading(k) if *k == key) && self.preview_open && self.visible && self.preview_key.as_ref() == Some(&key);
        let out = match r {
            Ok(l) if current => {
                if let Some(rc) = self.system_rect() {
                    l.set_rect(rc);
                }
                self.sys = Sys::Active(l);
                None
            }
            Err(f) if current => {
                self.sys = Sys::Note(match f {
                    syspreview::Failure::NoHandler => tf(S::SysPreviewNone, &[&ext]),
                    syspreview::Failure::Failed(m) => tf(S::SysPreviewFailed, &[&m]),
                });
                None
            }
            stale => {
                // Not wanted any more: never leave the pane "loading".
                if matches!(&self.sys, Sys::Loading(k) if *k == key) {
                    self.sys = Sys::Off;
                }
                stale.ok()
            }
        };
        self.invalidate();
        out
    }

    /// Back to the text preview: hide the handler's window now, unload it
    /// soon (outside the state borrow).
    fn close_system_preview(&mut self) {
        match std::mem::replace(&mut self.sys, Sys::Off) {
            Sys::Off => return,
            Sys::Active(l) => {
                l.hide();
                UNLOAD.with(|u| u.borrow_mut().push(l));
                post(self.hwnd, WM_SW_UNLOAD, 0, 0);
            }
            _ => {}
        }
        self.invalidate();
    }

    /// Release every rendering resource (the window is hidden).
    fn release_rendering(&mut self) {
        self.release_target();
        if std::env::var_os("GY_APP_KEEP_FACTORY").is_none() {
            self.factory = None;
        }
        // What the window used (result pages, previews, decoded images)
        // is freed by now: give the heap's free pages back.
        gy_host::engine::trim_heap();
    }

    fn ensure_target(&mut self) {
        let (w, h) = self.client();
        let want = D2D_SIZE_U { width: w as u32, height: h as u32 };
        if let Some(t) = &self.target {
            // SAFETY: plain query + resize of our render target.
            unsafe {
                let have = t.GetPixelSize();
                if (have.width, have.height) != (want.width, want.height) && t.Resize(&want).is_err() {
                    self.release_target();
                }
            }
        }
        if self.target.is_none() {
            let props = D2D1_RENDER_TARGET_PROPERTIES {
                r#type: render_type(),
                // Opaque: lets DirectWrite use ClearType.
                pixelFormat: D2D1_PIXEL_FORMAT { format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_IGNORE },
                dpiX: 96.0,
                dpiY: 96.0,
                ..Default::default()
            };
            let hprops = D2D1_HWND_RENDER_TARGET_PROPERTIES { hwnd: self.hwnd, pixelSize: want, presentOptions: D2D1_PRESENT_OPTIONS_NONE };
            if self.factory.is_none() {
                self.factory = render::factory().map_err(|e| log(&format!("Direct2D: {e}"))).ok();
            }
            let Some(factory) = &self.factory else { return };
            // SAFETY: a render target for our own window; the structures live across the call.
            self.target = unsafe { factory.CreateHwndRenderTarget(&props, &hprops) }.map_err(|e| log(&format!("render target: {e}"))).ok();
        }
    }

    fn paint(&mut self) {
        let t = Instant::now();
        let mut ps = PAINTSTRUCT::default();
        // SAFETY: paired with EndPaint below.
        unsafe { BeginPaint(self.hwnd, &mut ps) };
        self.ensure_target();
        let t_target = t.elapsed();
        if let Some(rt) = self.target.clone() {
            let base: ID2D1RenderTarget = rt.cast().expect("an HWND render target is a render target");
            if self.draw_to(&base, true).is_err() {
                self.release_target(); // device lost: recreate next time
            }
        }
        self.request_pdf_pages();
        // SAFETY: paired with BeginPaint.
        unsafe {
            let _ = EndPaint(self.hwnd, &ps);
        }
        crate::util::trace(&format!("paint: target {t_target:.1?}, total {:.1?}, {} rows", t.elapsed(), self.map.rows.len()));
    }

    /// Load the software rasterizer, the fonts and the icons of common
    /// document types once, in idle time after startup, so the first
    /// hotkey press does not pay for it. The factory stays for the release
    /// delay, like after hiding.
    fn warm_up(&mut self) {
        if self.warmed {
            return;
        }
        let t = Instant::now();
        if !self.visible {
            // Draw one frame through the window's own (hidden) render target:
            // the same path the first real paint takes, nothing reaches the screen.
            self.sync_scale();
            self.ensure_target();
            if let Some(rt) = self.target.clone()
                && let Ok(base) = rt.cast::<ID2D1RenderTarget>()
            {
                let _ = self.draw_to(&base, true);
            }
        }
        for ext in ["txt", "md", "pdf", "docx", "doc", "xlsx", "pptx", "html", "png", "jpg"] {
            self.icons.prefetch(ext, false);
        }
        self.icons.prefetch("", true);
        if !self.visible {
            self.release_target();
            // SAFETY: a one-shot timer on our own window.
            unsafe {
                SetTimer(self.hwnd, TIMER_RELEASE, RELEASE_AFTER_MS, None);
            }
        }
        self.warmed = true;
        crate::util::trace(&format!("warm-up: {:.1?}", t.elapsed()));
    }

    /// `WM_PRINTCLIENT` (PrintWindow, magnifiers): draw into the given DC.
    fn print_client(&mut self, hdc: HDC) -> windows::core::Result<()> {
        let (w, h) = self.client();
        let props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
            pixelFormat: D2D1_PIXEL_FORMAT { format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_IGNORE },
            dpiX: 96.0,
            dpiY: 96.0,
            ..Default::default()
        };
        // SAFETY: a DC render target bound to the caller's DC for this one draw.
        let rt = unsafe {
            let dc = render::factory()?.CreateDCRenderTarget(&props)?;
            dc.BindDC(hdc, &RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 })?;
            dc
        };
        self.draw_to(&rt.cast()?, false)
    }

    fn draw_to(&mut self, rt: &ID2D1RenderTarget, cache: bool) -> windows::core::Result<()> {
        {
            let count = self.count_text();
            let chips = self.chips();
            let empty = self.empty_texts();
            let status = self.shared.status_text();
            let now = model::now_unix();
            let geo = self.geo();
            let image = self.image_for(rt, cache);
            let bitmaps = self.pdf_bitmaps_for(rt, cache);
            let pdf_pages: Vec<render::PdfPageBitmap<'_>> = bitmaps
                .iter()
                .filter_map(|(page, bitmap)| {
                    let marks = &self.pdf_pages.iter().find(|p| p.page == *page)?.marks;
                    Some(render::PdfPageBitmap { page: *page, bitmap, marks })
                })
                .collect();
            let frame = Frame {
                palette: self.palette,
                geo,
                query: None,
                hits: &self.hits,
                selected: self.selected,
                scroll: self.scroll,
                hover: self.hover,
                list_focus: self.list_focus(),
                chips: [(&chips[0].0, chips[0].1), (&chips[1].0, chips[1].1), (&chips[2].0, chips[2].1)],
                count: &count,
                notice: self.notice(),
                empty: Some((&empty.0, &empty.1)),
                status: &status,
                hints: t(S::Hints),
                preview: self.preview_open.then_some((&self.preview, self.preview_scroll)),
                image: image.as_ref(),
                pdf_pages: &pdf_pages,
                preview_hscroll: self.preview_hscroll,
                marked: &self.marked,
                sys: self.sys.view(),
                now,
                offset_secs: gy_host::local_offset_secs(now),
                border: !self.rounded,
            };
            // SAFETY: Begin/EndDraw pair on the given render target.
            let (ended, drawn) = unsafe {
                rt.BeginDraw();
                let m = render::draw(rt, &self.fonts, &frame, &mut self.icons);
                (rt.EndDraw(None, None), m)
            };
            ended?;
            match drawn {
                Ok(map) => self.map = map,
                Err(e) => log(&format!("draw: {e}")),
            }
        }
        Ok(())
    }

    /// Place the window on the monitor under the cursor, sized for its DPI.
    fn position(&mut self) {
        // SAFETY: plain queries and placement of our own window.
        unsafe {
            let mut pt = POINT::default();
            let _ = GetCursorPos(&mut pt);
            let mon = MonitorFromPoint(pt, MONITOR_DEFAULTTOPRIMARY);
            let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
            let _ = GetMonitorInfoW(mon, &mut mi);
            let (mut dx, mut dy) = (96u32, 96u32);
            let _ = GetDpiForMonitor(mon, MDT_EFFECTIVE_DPI, &mut dx, &mut dy);
            let s = dx.max(96) as f32 / 96.0;
            let wa = mi.rcWork;
            let (aw, ah) = ((wa.right - wa.left) as f32, (wa.bottom - wa.top) as f32);
            let w = (BASE_W * s).min(aw * 0.94) as i32;
            let h = (BASE_H * s).min(ah * 0.9) as i32;
            let x = wa.left + ((aw as i32 - w) / 2);
            let y = wa.top + ((ah as i32 - h) as f32 * 0.32) as i32;
            let _ = SetWindowPos(self.hwnd, None, x, y, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
        }
        self.sync_scale();
    }

    fn show(&mut self) {
        if self.visible {
            // SAFETY: bringing our own window forward.
            unsafe {
                let _ = SetForegroundWindow(self.hwnd);
            }
            self.focus_edit();
            return;
        }
        let t = Instant::now();
        // SAFETY: cancelling our own timer.
        unsafe {
            let _ = KillTimer(self.hwnd, TIMER_RELEASE);
        }
        self.apply_theme();
        let t_theme = t.elapsed();
        self.position();
        let t_pos = t.elapsed();
        // SAFETY: showing and focusing our own window; select-all so typing
        // replaces the previous query.
        unsafe {
            let _ = ShowWindow(self.hwnd, SW_SHOW);
            let _ = SetForegroundWindow(self.hwnd);
            SendMessageW(self.edit, EM_SETSEL, WPARAM(0), LPARAM(-1));
        }
        crate::util::trace(&format!("show: theme {t_theme:.1?}, position {t_pos:.1?}, shown {:.1?}", t.elapsed()));
        self.visible = true;
        self.focus_edit();
        if !self.query.trim().is_empty() {
            self.request(false); // the index may have changed meanwhile
        }
        self.invalidate();
    }

    fn focus_edit(&self) {
        // SAFETY: focusing our own control.
        unsafe {
            let _ = SetFocus(self.edit);
        }
    }

    fn hide(&mut self) {
        if !self.visible {
            return;
        }
        // SAFETY: hiding our own window; timers on it.
        unsafe {
            let _ = ShowWindow(self.hwnd, SW_HIDE);
            let _ = KillTimer(self.hwnd, TIMER_PREVIEW);
            SetTimer(self.hwnd, TIMER_RELEASE, RELEASE_AFTER_MS, None);
        }
        self.visible = false;
        self.hover = None;
        self.drag_from = None;
        self.close_system_preview();
        // A hidden window holds no render target and no preview layout; the
        // factory (with its software device) goes too unless the window
        // comes back within five minutes: re-creating it costs 30–70 ms of
        // the next show, keeping it ~15 MB.
        self.release_target();
        if self.preview_open {
            self.preview = PreviewState::Empty;
            self.preview_key = None;
        }
        self.clear_pdf();
    }

    /// Screen point below the selected row (for the keyboard context menu).
    fn selected_row_point(&self) -> POINT {
        let r = self.map.rows.iter().find(|r| r.index == self.selected).map(|r| r.rect);
        let mut pt = match r {
            Some(r) => POINT { x: (r.left + 60.0 * self.scale) as i32, y: r.bottom as i32 },
            None => POINT { x: 60, y: 120 },
        };
        // SAFETY: converting our own client coordinates.
        unsafe {
            let _ = ClientToScreen(self.hwnd, &mut pt);
        }
        pt
    }

    fn on_key(&mut self, vk: u16, mods: isize) -> Option<Act> {
        let ctrl = mods & KEY_CTRL != 0;
        let shift = mods & KEY_SHIFT != 0;
        let alt = mods & KEY_ALT != 0;
        let path = |s: &SearchWin| s.selected_hit().map(|h| h.path.clone());
        let pdf = self.pdf_shown();
        match VIRTUAL_KEY(vk) {
            VK_PRIOR if ctrl && pdf => self.turn_pdf_page(-1),
            VK_NEXT if ctrl && pdf => self.turn_pdf_page(1),
            VK_OEM_PLUS | VK_ADD if ctrl && pdf => self.zoom_pdf(Some(true)),
            VK_OEM_MINUS | VK_SUBTRACT if ctrl && pdf => self.zoom_pdf(Some(false)),
            _ if ctrl && pdf && (vk == b'0' as u16 || vk == VK_NUMPAD0.0) => self.zoom_pdf(None),
            VK_UP => self.move_selection(-1),
            VK_DOWN => self.move_selection(1),
            VK_PRIOR => self.move_selection(-self.page_rows()),
            VK_NEXT => self.move_selection(self.page_rows()),
            VK_HOME if self.list_focus() => self.select(0),
            VK_END if self.list_focus() => self.select(self.hits.len().saturating_sub(1)),
            VK_RETURN => {
                let p = path(self)?;
                self.hide();
                return Some(if ctrl { Act::Reveal(p) } else { Act::Open(p) });
            }
            VK_ESCAPE => {
                if self.query_text().is_empty() {
                    self.hide();
                } else {
                    self.set_query("");
                    // SAFETY: killing a pending search timer on our window.
                    unsafe {
                        let _ = KillTimer(self.hwnd, TIMER_SEARCH);
                    }
                    self.request(false);
                    self.focus_edit();
                }
            }
            VK_TAB => {
                if self.list_focus() {
                    self.focus_edit();
                } else {
                    // SAFETY: focusing our own window (the list).
                    unsafe {
                        let _ = SetFocus(self.hwnd);
                    }
                }
                self.invalidate();
            }
            VK_SPACE if self.list_focus() => self.toggle_preview(),
            VK_F5 => self.request(false),
            VK_F3 => return Some(Act::SysPreview),
            VK_APPS => return self.selected_hit().cloned().map(|h| Act::Menu(h, self.selected_row_point())),
            VK_F10 if shift => return self.selected_hit().cloned().map(|h| Act::Menu(h, self.selected_row_point())),
            _ if ctrl && vk == b'C' as u16 => {
                if shift {
                    let paths = self.marked_paths();
                    return (!paths.is_empty()).then_some(Act::CopyFile(paths));
                }
                if self.edit_has_selection() && !self.list_focus() {
                    // SAFETY: plain message to our own edit control.
                    unsafe {
                        SendMessageW(self.edit, WM_COPY, WPARAM(0), LPARAM(0));
                    }
                    return None;
                }
                return path(self).map(Act::CopyPath);
            }
            _ if ctrl && vk == b'P' as u16 => self.toggle_preview(),
            _ if alt && (b'1' as u16..=b'3' as u16).contains(&vk) => return Some(Act::Filter((vk - b'1' as u16) as usize)),
            _ => {}
        }
        None
    }

    fn on_click(&mut self, x: f32, y: f32) -> Option<Act> {
        let map = self.map.clone();
        if let Some(i) = map.chips.iter().position(|r| render::contains(r, x, y)) {
            return Some(Act::Filter(i));
        }
        if render::contains(&map.btn_preview, x, y) {
            self.toggle_preview();
            return None;
        }
        if render::contains(&map.btn_settings, x, y) {
            return Some(Act::Settings);
        }
        if map.open.is_some_and(|r| render::contains(&r, x, y)) {
            let p = self.selected_hit()?.path.clone();
            self.hide();
            return Some(Act::Open(p));
        }
        if map.reveal.is_some_and(|r| render::contains(&r, x, y)) {
            let p = self.selected_hit()?.path.clone();
            self.hide();
            return Some(Act::Reveal(p));
        }
        if map.system.is_some_and(|r| render::contains(&r, x, y)) {
            return Some(Act::SysPreview);
        }
        let row = map.row_at(x, y)?;
        let (ctrl, shift) = (key_down(VK_CONTROL), key_down(VK_SHIFT));
        if ctrl || shift {
            // Marks for several files (drag out, copy): Ctrl toggles a row,
            // Shift marks the range from the anchor.
            if shift {
                let (a, b) = (self.anchor.min(row.index), self.anchor.max(row.index));
                self.marked = (a..=b).collect();
            } else {
                if self.marked.is_empty() {
                    self.marked.push(self.selected);
                }
                match self.marked.binary_search(&row.index) {
                    Ok(k) => {
                        self.marked.remove(k);
                    }
                    Err(k) => self.marked.insert(k, row.index),
                }
                self.anchor = row.index;
            }
            self.select(row.index);
            self.invalidate();
            return None;
        }
        // A press on a marked row may start a drag of all of them: the
        // marks go only when the button is released without a drag.
        if self.marked.binary_search(&row.index).is_err() {
            self.unmark();
        }
        self.anchor = row.index;
        self.select(row.index);
        if render::contains(&row.title, x, y) {
            let action = self.shared.status.lock().unwrap().click_action.clone();
            if action == "open_file" {
                let p = self.selected_hit()?.path.clone();
                self.hide();
                return Some(Act::Open(p));
            }
            if !self.preview_open {
                self.toggle_preview();
            }
        }
        None
    }

    fn on_wheel(&mut self, x: f32, y: f32, delta: i16) {
        let notches = delta as f32 / 120.0;
        if self.map.preview.is_some_and(|r| render::contains(&r, x, y)) {
            let pdf = self.pdf_shown();
            if pdf && key_down(VK_CONTROL) {
                self.zoom_pdf(Some(delta > 0));
                return;
            }
            let step = 60.0 * self.scale;
            if pdf && key_down(VK_SHIFT) {
                self.preview_hscroll = (self.preview_hscroll - notches * step).clamp(0.0, self.map.preview_max_hscroll);
            } else {
                self.preview_scroll = (self.preview_scroll - notches * step).clamp(0.0, self.map.preview_max_scroll);
            }
            self.invalidate();
        } else if render::contains(&self.map.list, x, y) {
            self.scroll_list(if delta > 0 { -2 } else { 2 });
        }
    }
}

/// Direct2D renders in software unless `GY_APP_RENDER=hardware`: a list
/// window draws in a few milliseconds on the CPU, while a GPU device keeps
/// ~30 MB of driver allocations resident after its render target is gone
/// (measured by the self-test: 33 MB vs 66 MB private bytes when idle).
fn render_type() -> D2D1_RENDER_TARGET_TYPE {
    static T: std::sync::OnceLock<D2D1_RENDER_TARGET_TYPE> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        if std::env::var("GY_APP_RENDER").is_ok_and(|v| v.eq_ignore_ascii_case("hardware")) {
            D2D1_RENDER_TARGET_TYPE_DEFAULT
        } else {
            D2D1_RENDER_TARGET_TYPE_SOFTWARE
        }
    })
}

/// Perform an action outside the state borrow.
fn perform(hwnd: HWND, act: Act) {
    match act {
        Act::Open(p) => actions::open(&p),
        Act::Reveal(p) => actions::reveal(&p),
        Act::CopyPath(p) => {
            actions::copy_path(hwnd, &p);
        }
        Act::CopyFile(p) => {
            actions::copy_files(hwnd, &p);
        }
        Act::Settings => settingswin::show(),
        Act::Filter(i) => filter_menu(hwnd, i),
        Act::SysPreview => system_preview(hwnd),
        Act::Drag(p) => {
            with(|s| s.in_modal = true);
            actions::drag_out(hwnd, &p);
            with(|s| s.in_modal = false);
        }
        Act::Menu(hit, pt) => {
            with(|s| s.in_modal = true);
            let extras = [t(S::Open), t(S::ShowInFolder), t(S::CopyPath), t(S::CopyFile), t(S::Preview), t(S::SystemPreview)];
            let picked = actions::context_menu(hwnd, &hit.path, pt, &extras);
            with(|s| s.in_modal = false);
            match picked {
                Some(0) => {
                    with(|s| s.hide());
                    actions::open(&hit.path);
                }
                Some(1) => {
                    with(|s| s.hide());
                    actions::reveal(&hit.path);
                }
                Some(2) => {
                    actions::copy_path(hwnd, &hit.path);
                }
                Some(3) => {
                    actions::copy_files(hwnd, std::slice::from_ref(&hit.path));
                }
                Some(4) => {
                    with(|s| {
                        if !s.preview_open {
                            s.toggle_preview();
                        }
                    });
                }
                Some(5) => {
                    if with(|s| matches!(s.sys, Sys::Off)).unwrap_or(false) {
                        system_preview(hwnd);
                    }
                }
                _ => {}
            }
        }
    }
}

/// F3, the pane's button: load the selected file's preview handler (the
/// cross-process calls run outside the state borrow), or close it.
fn system_preview(hwnd: HWND) {
    let Some(Some(req)) = with(|s| s.begin_system_preview()) else { return };
    // Show "Loading the system preview…" while the handler starts.
    // SAFETY: painting our own window now.
    unsafe {
        let _ = UpdateWindow(hwnd);
    }
    let r = syspreview::load(hwnd, req.rect, &req.path, &req.ext, req.bg, req.fg);
    if let Err(e) = &r {
        log(&format!("system preview {}: {e:?}", req.path));
    }
    // A handler nobody wants any more (the selection moved meanwhile, or
    // the window is gone) is unloaded right away.
    let unwanted = with(|s| s.finish_system_preview(req.key, req.ext, r));
    if let Some(Some(l)) = unwanted {
        l.unload();
    }
}

/// Unload the handlers closed since the last call (outside any borrow).
fn unload_pending() {
    let pending = UNLOAD.with(|u| std::mem::take(&mut *u.borrow_mut()));
    for l in pending {
        l.unload();
    }
}

/// A popup menu of `items` at the screen point `pt`; returns the index picked.
fn pick(hwnd: HWND, items: &[String], checked: usize, pt: POINT) -> Option<usize> {
    // SAFETY: the menu is created, tracked and destroyed here.
    unsafe {
        let menu = CreatePopupMenu().ok()?;
        for (i, t) in items.iter().enumerate() {
            let w = WStr::new(t);
            let flags = if i == checked { MF_STRING | MF_CHECKED } else { MF_STRING };
            let _ = AppendMenuW(menu, flags, i + 1, w.pcwstr());
        }
        let cmd = TrackPopupMenuEx(menu, (TPM_RETURNCMD | TPM_LEFTALIGN | TPM_TOPALIGN).0, pt.x, pt.y, hwnd, None).0 as usize;
        let _ = DestroyMenu(menu);
        (cmd >= 1).then(|| cmd - 1)
    }
}

/// The filter chip menus (modal).
fn filter_menu(hwnd: HWND, which: usize) {
    let Some((filters, chip, sources)) = with(|s| {
        s.in_modal = true;
        (s.filters.clone(), s.map.chips[which], s.shared.status.lock().unwrap().sources.clone())
    }) else {
        return;
    };
    let mut pt = POINT { x: chip.left as i32, y: (chip.bottom + 4.0) as i32 };
    // SAFETY: converting our own client coordinates.
    unsafe {
        let _ = ClientToScreen(hwnd, &mut pt);
    }
    let mut f = filters.clone();
    match which {
        0 => {
            let mut items = vec![t(S::AllSources).to_string()];
            items.extend(sources.iter().map(|(_, n)| n.clone()));
            let cur = filters.source.as_ref().and_then(|id| sources.iter().position(|(i, _)| i == id)).map_or(0, |p| p + 1);
            if let Some(i) = pick(hwnd, &items, cur, pt) {
                f.source = if i == 0 { None } else { Some(sources[i - 1].0.clone()) };
            }
        }
        1 => {
            let items: Vec<String> = TypeFilter::ALL.iter().map(|t| t.label().to_string()).collect();
            let cur = TypeFilter::ALL.iter().position(|t| *t == filters.ty).unwrap_or(0);
            if let Some(i) = pick(hwnd, &items, cur, pt) {
                f.ty = TypeFilter::ALL[i];
            }
        }
        _ => {
            let items: Vec<String> = TimeFilter::ALL.iter().map(|t| t.label().to_string()).collect();
            let cur = TimeFilter::ALL.iter().position(|t| *t == filters.time).unwrap_or(0);
            if let Some(i) = pick(hwnd, &items, cur, pt) {
                f.time = TimeFilter::ALL[i];
            }
        }
    }
    with(|s| s.in_modal = false);
    if f != filters {
        set_filters(f);
    }
}

// ---------------------------------------------------------------- public API (UI thread)

/// Create the (hidden) search window and its workers.
pub fn create(shared: Arc<Shared>) -> windows::core::Result<()> {
    // SAFETY: class registration and creation of our own windows.
    let (hwnd, edit, rounded) = unsafe {
        let instance = GetModuleHandleW(None)?;
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_DROPSHADOW | CS_DBLCLKS,
            lpfnWndProc: Some(wnd_proc),
            hInstance: instance.into(),
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            hIcon: crate::tray::app_icon(),
            lpszClassName: CLASS,
            ..Default::default()
        };
        RegisterClassExW(&wc);
        let hwnd = CreateWindowExW(WS_EX_TOOLWINDOW, CLASS, w!("gety-reimpl"), WS_POPUP | WS_CLIPCHILDREN, 0, 0, BASE_W as i32, BASE_H as i32, None, None, instance, None)?;
        let pref = DWMWCP_ROUND;
        // Fails before Windows 11: then we draw our own frame.
        let rounded = DwmSetWindowAttribute(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, &pref as *const _ as *const _, 4).is_ok();
        let edit = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("EDIT"),
            None,
            WS_CHILD | WS_VISIBLE | WINDOW_STYLE(ES_AUTOHSCROLL as u32),
            0,
            0,
            100,
            30,
            hwnd,
            HMENU(EDIT_ID as *mut _),
            instance,
            None,
        )?;
        set_cue(edit);
        let _ = SetWindowSubclass(edit, Some(edit_proc), 1, 0);
        (hwnd, edit, rounded)
    };
    HWND_SW.store(hwnd.0 as isize, Ordering::SeqCst);
    let backend = Arc::new(Backend {
        shared: shared.clone(),
        latest: AtomicU64::new(0),
        reply: Mutex::new(None),
        preview_latest: AtomicU64::new(0),
        preview: Mutex::new(None),
        pages_latest: AtomicU64::new(0),
        pages: Mutex::new(Vec::new()),
    });
    let (search_tx, rx) = channel();
    {
        let b = backend.clone();
        let h = hwnd.0 as isize;
        std::thread::Builder::new().name("gy-ui-search".into()).spawn(move || search_worker(b, rx, h)).expect("spawn search worker");
    }
    let (preview_tx, rx) = channel();
    {
        let b = backend.clone();
        let h = hwnd.0 as isize;
        std::thread::Builder::new().name("gy-ui-preview".into()).spawn(move || preview_worker(b, rx, h)).expect("spawn preview worker");
    }
    let (page_tx, rx) = channel();
    {
        let b = backend.clone();
        let h = hwnd.0 as isize;
        std::thread::Builder::new().name("gy-ui-pages".into()).spawn(move || page_worker(b, rx, h)).expect("spawn page worker");
    }
    let mut sw = SearchWin {
        hwnd,
        edit,
        shared,
        backend,
        search_tx,
        preview_tx,
        page_tx,
        factory: None,
        target: None,
        fonts: Fonts::new(1.0)?,
        icons: Icons::new(),
        scale: 0.0,
        palette: LIGHT,
        rounded,
        edit_font: HFONT::default(),
        edit_brush: HBRUSH::default(),
        seq: 0,
        shown_seq: 0,
        query: String::new(),
        filters: Filters::default(),
        hits: Vec::new(),
        total: 0,
        semantic: SemanticStatus::Included,
        ms: 0.0,
        loading_more: false,
        error: None,
        selected: 0,
        scroll: 0,
        hover: None,
        preview_open: false,
        preview: PreviewState::Empty,
        preview_seq: 0,
        preview_scroll: 0.0,
        preview_key: None,
        image_bmp: None,
        pdf_pages: Vec::new(),
        pdf_requested: Vec::new(),
        preview_hscroll: 0.0,
        marked: Vec::new(),
        anchor: 0,
        sys: Sys::Off,
        drag_from: None,
        map: HitMap::default(),
        visible: false,
        in_modal: false,
        warmed: false,
    };
    sw.sync_scale();
    sw.apply_theme();
    SW.with(|s| *s.borrow_mut() = Some(sw));
    Ok(())
}

fn set_cue(edit: HWND) {
    let cue = crate::util::wide(t(S::QueryCue));
    // SAFETY: the string outlives the call (the control copies it).
    unsafe {
        SendMessageW(edit, EM_SETCUEBANNER, WPARAM(1), LPARAM(cue.as_ptr() as isize));
    }
}

/// The UI language changed: new cue text, preview texts and a repaint.
pub fn language_changed() {
    with(|s| {
        set_cue(s.edit);
        if s.preview_open {
            s.preview_key = None;
            s.request_preview();
        }
        s.invalidate();
    });
}

pub fn show() {
    with(|s| s.show());
}

/// The hotkey: show, or hide when it is already in front.
/// Startup warm-up (main window timer, idle time).
pub fn warm_up() {
    with(|s| s.warm_up());
}

/// Run the warm-up again (self-test: after measuring the released state).
pub fn warm_up_again() {
    with(|s| {
        s.warmed = false;
        s.warm_up();
    });
}

pub fn toggle() {
    with(|s| {
        // SAFETY: plain query.
        let front = unsafe { GetForegroundWindow() } == s.hwnd;
        if s.visible && front { s.hide() } else { s.show() }
    });
}

pub fn destroy() {
    with(|s| s.close_system_preview());
    unload_pending();
    let hwnd = with(|s| s.hwnd);
    if let Some(h) = hwnd {
        // SAFETY: destroying our own window.
        unsafe {
            let _ = DestroyWindow(h);
        }
    }
    SW.with(|s| {
        if let Ok(mut g) = s.try_borrow_mut() {
            *g = None;
        }
    });
}

pub fn theme_changed() {
    with(|s| {
        s.apply_theme();
        s.invalidate();
    });
}

/// The host status changed (from the status thread).
pub fn notify_status() {
    post(hwnd_of(HWND_SW.load(Ordering::SeqCst)), WM_SW_STATUS, 0, 0);
}

/// Set the filters and search again.
pub fn set_filters(f: Filters) {
    with(|s| {
        s.filters = f;
        s.request(false);
    });
}

pub fn hwnds() -> (HWND, HWND) {
    with(|s| (s.hwnd, s.edit)).unwrap_or_default()
}

/// A read-only view of the window state (self-test).
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub visible: bool,
    pub query: String,
    pub searching: bool,
    pub titles: Vec<String>,
    /// Matched strategies per result (1 title, 2 content, 4 semantic).
    pub strategies: Vec<u32>,
    /// Snippet count per result.
    pub snippets: Vec<usize>,
    pub paths: Vec<String>,
    pub total: usize,
    pub selected: usize,
    pub scroll: usize,
    pub preview_open: bool,
    /// Title, highlight count and the first characters of a loaded preview.
    pub preview: Option<(String, usize, String)>,
    pub list_focus: bool,
    pub rows_drawn: usize,
    pub warmed: bool,
    /// Whether the Direct2D factory (and its device) is alive.
    pub rendering: bool,
    pub filters: Filters,
    /// Size of the preview's decoded image.
    pub preview_image: Option<(u32, u32)>,
    /// Where the last frame drew the preview's image.
    pub image_rect: Option<(f32, f32, f32, f32)>,
    /// A PDF preview: its page count and the first page with a query term.
    pub pdf: Option<(usize, Option<usize>)>,
    /// Rendered PDF pages kept: page, highlight count, pixel width.
    pub pdf_rendered: Vec<(usize, usize, u32)>,
    /// Zoom of a PDF preview.
    pub pdf_zoom: Option<f32>,
    /// Results marked with Ctrl/Shift+click.
    pub marked: Vec<usize>,
    /// PDF pages in view in the last frame.
    pub pdf_visible: Vec<usize>,
    pub preview_scroll: f32,
    /// `off`, `loading`, `active` or `note: <reason>`.
    pub system_preview: String,
    /// Row index with its rectangle and its title's (last frame).
    pub rows: Vec<(usize, [f32; 4], [f32; 4])>,
    /// Texts the window shows: chips, count and the edit's cue.
    pub chips: Vec<String>,
    pub count: String,
    pub cue: String,
}

/// Mark result rows as Ctrl+click does (self-test: mouse messages carry no
/// key state).
pub fn mark_rows(rows: &[usize]) {
    with(|s| {
        s.marked = rows.iter().copied().filter(|&i| i < s.hits.len()).collect();
        s.marked.sort_unstable();
        s.marked.dedup();
        s.invalidate();
    });
}

/// Scroll the preview by `dy` pixels, clamped to its range (self-test).
pub fn scroll_preview(dy: f32) {
    with(|s| {
        s.preview_scroll = (s.preview_scroll + dy).clamp(0.0, s.map.preview_max_scroll);
        s.invalidate();
    });
}

pub fn snapshot() -> Option<Snapshot> {
    with(|s| Snapshot {
        visible: s.visible,
        query: s.query.clone(),
        searching: s.shown_seq != s.seq,
        titles: s.hits.iter().map(|h| h.title.text.clone()).collect(),
        strategies: s.hits.iter().map(|h| h.strategies).collect(),
        snippets: s.hits.iter().map(|h| h.snippets.len()).collect(),
        paths: s.hits.iter().map(|h| h.path.clone()).collect(),
        total: s.total,
        selected: s.selected,
        scroll: s.scroll,
        preview_open: s.preview_open,
        preview: s.preview.doc().map(|d| (d.title.clone(), d.highlights, d.excerpt.clone())),
        list_focus: s.list_focus(),
        rows_drawn: s.map.rows.len(),
        warmed: s.warmed,
        rendering: s.factory.is_some(),
        filters: s.filters.clone(),
        preview_image: s.preview.doc().and_then(|d| d.image.as_ref()).map(|p| (p.width, p.height)),
        image_rect: s.map.image.map(|r| (r.left, r.top, r.right, r.bottom)),
        pdf: s.preview.doc().and_then(|d| d.pdf.as_ref()).map(|p| (p.pages.len(), p.first_hit)),
        pdf_rendered: s.pdf_pages.iter().map(|p| (p.page, p.marks.len(), p.pixels.width)).collect(),
        pdf_zoom: s.preview.doc().and_then(|d| d.pdf.as_ref()).map(|p| p.zoom),
        marked: s.marked.clone(),
        pdf_visible: s.map.pdf_visible.clone().collect(),
        preview_scroll: s.preview_scroll,
        system_preview: match &s.sys {
            Sys::Off => "off".into(),
            Sys::Loading(_) => "loading".into(),
            Sys::Active(_) => "active".into(),
            Sys::Note(n) => format!("note: {n}"),
        },
        rows: s
            .map
            .rows
            .iter()
            .map(|r| (r.index, [r.rect.left, r.rect.top, r.rect.right, r.rect.bottom], [r.title.left, r.title.top, r.title.right, r.title.bottom]))
            .collect(),
        chips: s.chips().into_iter().map(|c| c.0).collect(),
        count: s.count_text(),
        cue: {
            let mut buf = [0u16; 256];
            // SAFETY: the buffer and its length go together.
            unsafe {
                SendMessageW(s.edit, EM_GETCUEBANNER, WPARAM(buf.as_mut_ptr() as usize), LPARAM(buf.len() as isize));
            }
            from_wide(&buf)
        },
    })
}

/// Handler host windows of the system preview that are alive (self-test).
pub fn system_preview_hosts() -> usize {
    syspreview::live_hosts()
}

// ---------------------------------------------------------------- window procedures

unsafe extern "system" fn edit_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM, _id: usize, _data: usize) -> LRESULT {
    // SAFETY: plain query of our own parent.
    let parent = || unsafe { GetParent(hwnd).unwrap_or_default() };
    match msg {
        WM_KEYDOWN | WM_SYSKEYDOWN => {
            let vk = wparam.0 as u16;
            let mods = modifiers();
            let ctrl = mods & KEY_CTRL != 0;
            let alt = mods & KEY_ALT != 0;
            let has_sel = || {
                // SAFETY: plain query of this control.
                let sel = unsafe { SendMessageW(hwnd, EM_GETSEL, WPARAM(0), LPARAM(0)).0 } as usize;
                (sel & 0xFFFF) != ((sel >> 16) & 0xFFFF)
            };
            if ctrl && vk == b'A' as u16 {
                // SAFETY: plain message to this control.
                unsafe { SendMessageW(hwnd, EM_SETSEL, WPARAM(0), LPARAM(-1)) };
                return LRESULT(0);
            }
            let ours = [VK_UP, VK_DOWN, VK_PRIOR, VK_NEXT, VK_RETURN, VK_ESCAPE, VK_TAB, VK_F3, VK_F5, VK_APPS].iter().any(|k| k.0 == vk)
                || (vk == VK_F10.0 && mods & KEY_SHIFT != 0)
                || (ctrl && vk == b'C' as u16 && (mods & KEY_SHIFT != 0 || !has_sel()))
                || (ctrl && vk == b'P' as u16)
                || (ctrl && [VK_OEM_PLUS.0, VK_OEM_MINUS.0, VK_ADD.0, VK_SUBTRACT.0, VK_NUMPAD0.0, b'0' as u16].contains(&vk))
                || (alt && (b'1' as u16..=b'3' as u16).contains(&vk));
            if ours {
                post(parent(), WM_SW_KEY, vk as usize, mods);
                return LRESULT(0);
            }
        }
        WM_CHAR => {
            // Enter, Esc, Tab, Ctrl+A, Ctrl+P: handled above, no beep.
            if matches!(wparam.0 as u32, 0x0D | 0x1B | 0x09 | 0x01 | 0x10) {
                return LRESULT(0);
            }
            if wparam.0 == 0x7F {
                // Ctrl+Backspace deletes the previous word.
                // SAFETY: plain edit control text round trip.
                unsafe {
                    let len = GetWindowTextLengthW(hwnd).max(0) as usize;
                    let mut buf = vec![0u16; len + 1];
                    GetWindowTextW(hwnd, &mut buf);
                    let s = from_wide(&buf);
                    let cut = s.trim_end().rfind([' ', '\\', '/']).map(|i| i + 1).unwrap_or(0);
                    let t = WStr::new(&s[..cut]);
                    let _ = SetWindowTextW(hwnd, t.pcwstr());
                    let n = s[..cut].encode_utf16().count();
                    SendMessageW(hwnd, EM_SETSEL, WPARAM(n), LPARAM(n as isize));
                }
                return LRESULT(0);
            }
        }
        WM_SYSCHAR if (b'1' as usize..=b'3' as usize).contains(&wparam.0) => return LRESULT(0),
        _ => {}
    }
    // SAFETY: default handling for everything else.
    unsafe { DefSubclassProc(hwnd, msg, wparam, lparam) }
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match handle(hwnd, msg, wparam, lparam) {
        Some(r) => r,
        // SAFETY: default handling.
        None => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn handle(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> Option<LRESULT> {
    let mut act = None;
    match msg {
        WM_PAINT => {
            with(|s| s.paint())?;
        }
        WM_ERASEBKGND => return Some(LRESULT(1)),
        WM_PRINTCLIENT => {
            let hdc = HDC(wparam.0 as *mut _);
            match with(|s| s.print_client(hdc)) {
                Some(Err(e)) => log(&format!("print: {e}")),
                r => crate::util::trace(&format!("print: {:?}", r.map(|x| x.is_ok()))),
            }
        }
        WM_SIZE => {
            with(|s| {
                s.ensure_target();
                s.layout_edit();
                if let (Sys::Active(l), Some(rc)) = (&s.sys, s.system_rect()) {
                    l.set_rect(rc);
                }
            });
            return None;
        }
        WM_DPICHANGED => {
            // SAFETY: lparam points to the suggested window rectangle.
            let r = unsafe { *(lparam.0 as *const RECT) };
            // SAFETY: resizing our own window as Windows suggests.
            unsafe {
                let _ = SetWindowPos(hwnd, None, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
            }
            with(|s| {
                s.sync_scale();
                s.invalidate();
            });
        }
        WM_COMMAND => {
            let id = wparam.0 & 0xFFFF;
            let code = (wparam.0 >> 16) as u32;
            if id == EDIT_ID && code == EN_CHANGE {
                with(|s| {
                    let q = s.query_text();
                    if q.trim().is_empty() {
                        // SAFETY: killing our own timer.
                        unsafe {
                            let _ = KillTimer(hwnd, TIMER_SEARCH);
                        }
                        s.request(false);
                    } else {
                        // SAFETY: (re)starting our own debounce timer.
                        unsafe {
                            SetTimer(hwnd, TIMER_SEARCH, SEARCH_DELAY_MS, None);
                        }
                    }
                });
            }
        }
        WM_TIMER => {
            // SAFETY: one-shot timers on our own window.
            unsafe {
                let _ = KillTimer(hwnd, wparam.0);
            }
            match wparam.0 {
                TIMER_SEARCH => {
                    with(|s| s.request(false));
                }
                TIMER_PREVIEW => {
                    with(|s| s.request_preview());
                }
                TIMER_RELEASE => {
                    with(|s| {
                        if !s.visible {
                            s.release_rendering();
                        }
                    });
                }
                _ => {}
            }
        }
        WM_CTLCOLOREDIT => {
            let hdc = HDC(wparam.0 as *mut _);
            let brush = with(|s| {
                // SAFETY: setting colours on the DC handed to us.
                unsafe {
                    SetTextColor(hdc, crate::util::colorref(s.palette.text));
                    SetBkColor(hdc, crate::util::colorref(s.palette.bg));
                }
                s.edit_brush
            })?;
            return Some(LRESULT(brush.0 as isize));
        }
        WM_ACTIVATE => {
            if (wparam.0 & 0xFFFF) as u32 == WA_INACTIVE {
                with(|s| {
                    if !s.in_modal && !s.shared.selftest {
                        s.hide();
                    }
                });
            }
            return None;
        }
        WM_SETFOCUS | WM_KILLFOCUS => {
            with(|s| s.invalidate());
        }
        WM_SW_KEY => {
            act = with(|s| s.on_key(wparam.0 as u16, lparam.0)).flatten();
        }
        WM_KEYDOWN => {
            act = with(|s| s.on_key(wparam.0 as u16, modifiers())).flatten();
        }
        WM_SYSKEYDOWN if (b'1' as usize..=b'3' as usize).contains(&wparam.0) => {
            act = with(|s| s.on_key(wparam.0 as u16, modifiers() | KEY_ALT)).flatten();
        }
        WM_SYSCHAR if (b'1' as usize..=b'3' as usize).contains(&wparam.0) => {}
        WM_CHAR => {
            // Typing while the list has focus continues the query.
            let ch = wparam.0 as u32;
            if ch == 0x08 || (ch > 0x20 && ch != 0x7F) {
                with(|s| {
                    s.focus_edit();
                    // SAFETY: forwarding the character to our own edit control.
                    unsafe {
                        let len = GetWindowTextLengthW(s.edit).max(0) as usize;
                        SendMessageW(s.edit, EM_SETSEL, WPARAM(len), LPARAM(len as isize));
                        SendMessageW(s.edit, WM_CHAR, wparam, lparam);
                    }
                });
            }
        }
        WM_SW_RESULTS => {
            with(|s| s.take_results(wparam.0 as u64));
        }
        WM_SW_PREVIEW => {
            with(|s| s.take_preview(wparam.0 as u64));
        }
        WM_SW_PAGE => {
            with(|s| s.take_pages());
        }
        WM_SW_STATUS => {
            with(|s| s.invalidate());
        }
        WM_SW_UNLOAD => unload_pending(),
        WM_MOUSEMOVE => {
            let (x, y) = lparam_point(lparam);
            let left_down = wparam.0 & 0x0001 != 0; // MK_LBUTTON
            act = with(|s| {
                let h = s.map.row_at(x, y).map(|r| r.index);
                if h != s.hover {
                    s.hover = h;
                    s.invalidate();
                    let mut tme = TRACKMOUSEEVENT { cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32, dwFlags: TME_LEAVE, hwndTrack: s.hwnd, dwHoverTime: 0 };
                    // SAFETY: asking for WM_MOUSELEAVE on our own window.
                    unsafe {
                        let _ = TrackMouseEvent(&mut tme);
                    }
                }
                if !left_down {
                    s.drag_from = None;
                    return None;
                }
                let (i, x0, y0) = s.drag_from?;
                let (cx, cy) = drag_threshold();
                if (x - x0).abs() <= cx && (y - y0).abs() <= cy {
                    return None;
                }
                s.drag_from = None;
                // A marked row drags every marked result.
                let paths = if s.marked.binary_search(&i).is_ok() { s.marked_paths() } else { s.hits.get(i).map(|h| vec![h.path.clone()]).unwrap_or_default() };
                (!paths.is_empty()).then_some(Act::Drag(paths))
            })
            .flatten();
        }
        WM_LBUTTONUP => {
            with(|s| s.drag_from = None);
        }
        WM_MOUSELEAVE => {
            with(|s| {
                if s.hover.take().is_some() {
                    s.invalidate();
                }
            });
        }
        WM_MOUSEWHEEL => {
            let mut pt = POINT { x: (lparam.0 & 0xFFFF) as i16 as i32, y: ((lparam.0 >> 16) & 0xFFFF) as i16 as i32 };
            // SAFETY: converting screen coordinates for our own window.
            unsafe {
                let _ = ScreenToClient(hwnd, &mut pt);
            }
            let delta = (wparam.0 >> 16) as u16 as i16;
            with(|s| s.on_wheel(pt.x as f32, pt.y as f32, delta));
        }
        WM_LBUTTONDOWN => {
            let (x, y) = lparam_point(lparam);
            act = with(|s| {
                s.drag_from = s.map.row_at(x, y).map(|r| (r.index, x, y));
                s.on_click(x, y)
            })
            .flatten();
        }
        WM_LBUTTONDBLCLK => {
            let (x, y) = lparam_point(lparam);
            act = with(|s| {
                let row = s.map.row_at(x, y)?;
                let p = s.hits.get(row.index)?.path.clone();
                s.hide();
                Some(Act::Open(p))
            })
            .flatten();
        }
        WM_RBUTTONUP => {
            let (x, y) = lparam_point(lparam);
            act = with(|s| {
                let row = s.map.row_at(x, y)?;
                s.select(row.index);
                let mut pt = POINT { x: x as i32, y: y as i32 };
                // SAFETY: converting our own client coordinates.
                unsafe {
                    let _ = ClientToScreen(s.hwnd, &mut pt);
                }
                Some(Act::Menu(s.hits[row.index].clone(), pt))
            })
            .flatten();
        }
        _ => return None,
    }
    if let Some(a) = act {
        perform(hwnd, a);
    }
    Some(LRESULT(0))
}
