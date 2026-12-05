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
//! The state lives in a thread-local `RefCell`; window procedures borrow
//! it with `try_borrow_mut` (re-entrant messages during modal loops are
//! left to the default procedure), and modal UI — menus — runs outside
//! any borrow.

use crate::app::Shared;
use crate::icons::Icons;
use crate::model::{self, Filters, Hit, Page, SemanticStatus, TimeFilter, TypeFilter};
use crate::render::{self, DARK, Fonts, Frame, Geo, HitMap, LIGHT, Palette, PreviewState};
use crate::util::{WStr, from_wide, hwnd_of, log, post};
use crate::{actions, settingswin};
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
use windows::Win32::UI::Controls::{EM_GETSEL, EM_SETCUEBANNER, EM_SETSEL, WM_MOUSELEAVE};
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
pub const HINTS: &str = "↑↓ Select   Enter Open   Ctrl+Enter Show in folder   Ctrl+P Preview   Esc Close";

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
}

struct Backend {
    shared: Arc<Shared>,
    latest: AtomicU64,
    reply: Mutex<Option<SearchReply>>,
    preview_latest: AtomicU64,
    preview: Mutex<Option<(u64, PreviewState)>>,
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
        let state = load_preview(engine.as_ref(), &job.hit, &job.query, job.width, job.scale, &dw);
        if job.seq != b.preview_latest.load(Ordering::SeqCst) {
            continue;
        }
        *b.preview.lock().unwrap() = Some((job.seq, state));
        post(hwnd_of(hwnd), WM_SW_PREVIEW, job.seq as usize, 0);
    }
}

/// Fetch, cut, highlight and lay out the preview of `hit` (worker side;
/// also used by `--screenshot`).
pub fn load_preview(engine: Option<&Arc<Engine>>, hit: &Hit, query: &str, width: f32, scale: f32, dw: &IDWriteFactory) -> PreviewState {
    let doc = engine.and_then(|e| e.get_doc(&hit.connector_id, &hit.doc_id, None, None, None).ok());
    let indexed = doc.as_ref().and_then(|d| d["content"].as_str()).is_some_and(|c| !c.trim().is_empty());
    let file_text = if indexed || hit.is_folder() { None } else { model::fallback_text(&hit.path) };
    let data = model::preview_data(hit, doc.as_ref(), file_text, query, gy_host::local_offset_secs(model::now_unix()));
    match render::build_preview(dw, scale, width, &data) {
        Ok(d) => PreviewState::Ready(Box::new(d)),
        Err(e) => PreviewState::Error(format!("Cannot show this document: {e}")),
    }
}

// ---------------------------------------------------------------- state

/// What a mouse click or key asks for, performed outside the state borrow
/// (it may run modal UI or reach the shell).
enum Act {
    Open(String),
    Reveal(String),
    CopyPath(String),
    CopyFile(String),
    Menu(Hit, POINT),
    Filter(usize),
    Settings,
}

pub struct SearchWin {
    hwnd: HWND,
    edit: HWND,
    shared: Arc<Shared>,
    backend: Arc<Backend>,
    search_tx: Sender<SearchJob>,
    preview_tx: Sender<PreviewJob>,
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
                self.hits = page.hits;
                self.total = page.total;
                self.semantic = page.semantic;
                self.ms = reply.ms;
                self.error = None;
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
            self.schedule_preview();
        }
        self.invalidate();
    }

    fn move_selection(&mut self, delta: isize) {
        if self.hits.is_empty() {
            return;
        }
        let n = self.hits.len() as isize;
        self.select((self.selected as isize + delta).clamp(0, n - 1) as usize);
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
        let g = self.geo();
        let _ = self.preview_tx.send(PreviewJob { seq: self.preview_seq, hit, query: self.query.clone(), width: g.preview_text_width(), scale: self.scale });
        self.invalidate();
    }

    fn take_preview(&mut self, seq: u64) {
        let Some((s, state)) = self.backend.preview.lock().unwrap().take() else { return };
        if s != seq || s != self.preview_seq || !self.preview_open {
            return;
        }
        self.preview_scroll = state.doc().map_or(0.0, |d| render::initial_scroll(&self.geo(), d));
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
            return "Searching…".into();
        }
        match self.total {
            0 => "No results".into(),
            1 => format!("1 result · {:.0} ms", self.ms),
            n => format!("{} results · {:.0} ms", model::group_digits(n as u64), self.ms),
        }
    }

    fn chips(&self) -> [(String, bool); 3] {
        let source = match &self.filters.source {
            None => "All sources".to_string(),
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
            return ("Starting…".into(), "Opening the index".into());
        }
        if let Some(e) = &self.error {
            return ("Search failed".into(), e.clone());
        }
        if self.query.trim().is_empty() {
            if status.sources.is_empty() {
                return ("Search your documents".into(), "Add a folder in Settings or from the tray menu to start indexing.".into());
            }
            return ("Search your documents".into(), format!("{} · by name, content or meaning", status.text));
        }
        if self.shown_seq != self.seq {
            return ("Searching…".into(), String::new());
        }
        ("No results".into(), format!("Nothing matches \u{201C}{}\u{201D} with the current filters.", self.query.trim()))
    }

    fn release_target(&mut self) {
        self.target = None;
        self.icons.release();
    }

    /// Release every rendering resource (the window is hidden).
    fn release_rendering(&mut self) {
        self.release_target();
        if std::env::var_os("GY_APP_KEEP_FACTORY").is_none() {
            self.factory = None;
        }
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
            if self.draw_to(&base).is_err() {
                self.release_target(); // device lost: recreate next time
            }
        }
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
                let _ = self.draw_to(&base);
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
        self.draw_to(&rt.cast()?)
    }

    fn draw_to(&mut self, rt: &ID2D1RenderTarget) -> windows::core::Result<()> {
        {
            let count = self.count_text();
            let chips = self.chips();
            let empty = self.empty_texts();
            let status = self.shared.status_text();
            let now = model::now_unix();
            let geo = self.geo();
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
                hints: HINTS,
                preview: self.preview_open.then_some((&self.preview, self.preview_scroll)),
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
        // A hidden window holds no render target and no preview layout; the
        // factory (with its software device) goes too unless the window
        // comes back within five minutes: re-creating it costs 30–70 ms of
        // the next show, keeping it ~15 MB.
        self.release_target();
        if self.preview_open {
            self.preview = PreviewState::Empty;
            self.preview_key = None;
        }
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
        match VIRTUAL_KEY(vk) {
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
            VK_APPS => return self.selected_hit().cloned().map(|h| Act::Menu(h, self.selected_row_point())),
            VK_F10 if shift => return self.selected_hit().cloned().map(|h| Act::Menu(h, self.selected_row_point())),
            _ if ctrl && vk == b'C' as u16 => {
                if shift {
                    return path(self).map(Act::CopyFile);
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
        let row = map.row_at(x, y)?;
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
            let step = 60.0 * self.scale;
            self.preview_scroll = (self.preview_scroll - notches * step).clamp(0.0, self.map.preview_max_scroll);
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
            actions::copy_file(hwnd, &p);
        }
        Act::Settings => settingswin::show(),
        Act::Filter(i) => filter_menu(hwnd, i),
        Act::Menu(hit, pt) => {
            with(|s| s.in_modal = true);
            let extras = ["Open", "Show in folder", "Copy path", "Copy file", "Preview"];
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
                    actions::copy_file(hwnd, &hit.path);
                }
                Some(4) => {
                    with(|s| {
                        if !s.preview_open {
                            s.toggle_preview();
                        }
                    });
                }
                _ => {}
            }
        }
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
            let mut items = vec!["All sources".to_string()];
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
        let cue = crate::util::wide("Search documents by name, content or meaning…");
        SendMessageW(edit, EM_SETCUEBANNER, WPARAM(1), LPARAM(cue.as_ptr() as isize));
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
    let mut sw = SearchWin {
        hwnd,
        edit,
        shared,
        backend,
        search_tx,
        preview_tx,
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
    })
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
            let ours = [VK_UP, VK_DOWN, VK_PRIOR, VK_NEXT, VK_RETURN, VK_ESCAPE, VK_TAB, VK_F5, VK_APPS].iter().any(|k| k.0 == vk)
                || (vk == VK_F10.0 && mods & KEY_SHIFT != 0)
                || (ctrl && vk == b'C' as u16 && (mods & KEY_SHIFT != 0 || !has_sel()))
                || (ctrl && vk == b'P' as u16)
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
        WM_SW_STATUS => {
            with(|s| s.invalidate());
        }
        WM_MOUSEMOVE => {
            let (x, y) = lparam_point(lparam);
            with(|s| {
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
            });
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
            act = with(|s| s.on_click(x, y)).flatten();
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
