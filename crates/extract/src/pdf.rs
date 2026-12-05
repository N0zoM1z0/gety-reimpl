//! PDF text through PDFium, loaded at runtime.
//!
//! No link-time dependency: the library is opened with `libloading`
//! (`LoadLibraryW`/`dlopen`) from [`Options::pdfium`], the `GY_PDFIUM`
//! environment variable or the executable's directory, and the dozen
//! functions used are declared here. PDFium is not thread-safe, so one
//! global mutex guards loading and every call; the library stays loaded
//! for the life of the process. Documents are read through
//! `FPDF_LoadCustomDocument`, pulling blocks from the caller's reader, so
//! large files are never copied into memory.

use std::ffi::{c_char, c_int, c_uchar, c_ulong, c_ushort, c_void};
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Mutex;

use crate::error::{Error, Result};
use crate::output::Output;
use crate::{ContentFormat, Extracted, Options, Page};

type Handle = *mut c_void;

#[repr(C)]
struct FileAccess {
    file_len: c_ulong,
    get_block: Option<unsafe extern "C" fn(*mut c_void, c_ulong, *mut c_uchar, c_ulong) -> c_int>,
    param: *mut c_void,
}

struct Api {
    _lib: libloading::Library,
    load_custom: unsafe extern "system" fn(*mut FileAccess, *const c_char) -> Handle,
    close_doc: unsafe extern "system" fn(Handle),
    last_error: unsafe extern "system" fn() -> c_ulong,
    page_count: unsafe extern "system" fn(Handle) -> c_int,
    load_page: unsafe extern "system" fn(Handle, c_int) -> Handle,
    close_page: unsafe extern "system" fn(Handle),
    text_load: unsafe extern "system" fn(Handle) -> Handle,
    text_close: unsafe extern "system" fn(Handle),
    count_chars: unsafe extern "system" fn(Handle) -> c_int,
    get_text: unsafe extern "system" fn(Handle, c_int, c_int, *mut c_ushort) -> c_int,
    meta_text: unsafe extern "system" fn(Handle, *const c_char, *mut c_void, c_ulong) -> c_ulong,
    /// Page rendering (for OCR of scanned pages); `None` when the build
    /// lacks it.
    render: Option<RenderApi>,
    /// Page sizes and text geometry (for viewers); `None` when the build
    /// lacks them.
    view: Option<ViewApi>,
}

struct ViewApi {
    page_size: unsafe extern "system" fn(Handle, c_int, *mut f64, *mut f64) -> c_int,
    page_to_device: unsafe extern "system" fn(Handle, c_int, c_int, c_int, c_int, c_int, f64, f64, *mut c_int, *mut c_int) -> c_int,
    count_rects: unsafe extern "system" fn(Handle, c_int, c_int) -> c_int,
    get_rect: unsafe extern "system" fn(Handle, c_int, *mut f64, *mut f64, *mut f64, *mut f64) -> c_int,
}

struct RenderApi {
    page_width: unsafe extern "system" fn(Handle) -> f32,
    page_height: unsafe extern "system" fn(Handle) -> f32,
    bitmap_create: unsafe extern "system" fn(c_int, c_int, c_int) -> Handle,
    bitmap_fill: unsafe extern "system" fn(Handle, c_int, c_int, c_int, c_int, c_ulong) -> c_int,
    render_page: unsafe extern "system" fn(Handle, Handle, c_int, c_int, c_int, c_int, c_int, c_int),
    bitmap_buffer: unsafe extern "system" fn(Handle) -> *mut c_void,
    bitmap_stride: unsafe extern "system" fn(Handle) -> c_int,
    bitmap_destroy: unsafe extern "system" fn(Handle),
}

/// The loaded library; `None` until a load succeeds. Holding the lock is
/// what makes PDFium calls safe from several threads.
static PDFIUM: Mutex<Option<&'static Api>> = Mutex::new(None);

fn lib_name() -> &'static str {
    if cfg!(windows) {
        "pdfium.dll"
    } else if cfg!(target_os = "macos") {
        "libpdfium.dylib"
    } else {
        "libpdfium.so"
    }
}

fn candidates(opts: &Options) -> Vec<PathBuf> {
    let mut v = Vec::new();
    let mut add = |p: PathBuf| {
        if p.is_dir() {
            v.push(p.join(lib_name()));
            v.push(p.join("lib").join(lib_name()));
            v.push(p.join("bin").join(lib_name()));
        } else {
            v.push(p);
        }
    };
    if let Some(p) = &opts.pdfium {
        add(p.clone());
    }
    if let Some(p) = std::env::var_os("GY_PDFIUM") {
        add(PathBuf::from(p));
    }
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(PathBuf::from))
    {
        add(dir);
    }
    v
}

fn load(path: &std::path::Path) -> std::result::Result<Api, libloading::Error> {
    // SAFETY: loading PDFium runs its initialisers, which have no
    // preconditions; the path was chosen by the caller as a PDFium build.
    let lib = unsafe { libloading::Library::new(path)? };
    // SAFETY (all `get` calls): each symbol is a PDFium C API function and
    // is given the signature declared in fpdfview.h / fpdf_text.h
    // (FPDF_CALLCONV is stdcall on 32-bit Windows, C elsewhere, which is
    // what `extern "system"` selects).
    unsafe {
        let init: unsafe extern "system" fn() = *lib.get(b"FPDF_InitLibrary\0")?;
        let api = Api {
            load_custom: *lib.get(b"FPDF_LoadCustomDocument\0")?,
            close_doc: *lib.get(b"FPDF_CloseDocument\0")?,
            last_error: *lib.get(b"FPDF_GetLastError\0")?,
            page_count: *lib.get(b"FPDF_GetPageCount\0")?,
            load_page: *lib.get(b"FPDF_LoadPage\0")?,
            close_page: *lib.get(b"FPDF_ClosePage\0")?,
            text_load: *lib.get(b"FPDFText_LoadPage\0")?,
            text_close: *lib.get(b"FPDFText_ClosePage\0")?,
            count_chars: *lib.get(b"FPDFText_CountChars\0")?,
            get_text: *lib.get(b"FPDFText_GetText\0")?,
            meta_text: *lib.get(b"FPDF_GetMetaText\0")?,
            render: (|| -> std::result::Result<RenderApi, libloading::Error> {
                Ok(RenderApi {
                    page_width: *lib.get(b"FPDF_GetPageWidthF\0")?,
                    page_height: *lib.get(b"FPDF_GetPageHeightF\0")?,
                    bitmap_create: *lib.get(b"FPDFBitmap_Create\0")?,
                    bitmap_fill: *lib.get(b"FPDFBitmap_FillRect\0")?,
                    render_page: *lib.get(b"FPDF_RenderPageBitmap\0")?,
                    bitmap_buffer: *lib.get(b"FPDFBitmap_GetBuffer\0")?,
                    bitmap_stride: *lib.get(b"FPDFBitmap_GetStride\0")?,
                    bitmap_destroy: *lib.get(b"FPDFBitmap_Destroy\0")?,
                })
            })()
            .ok(),
            view: (|| -> std::result::Result<ViewApi, libloading::Error> {
                Ok(ViewApi {
                    page_size: *lib.get(b"FPDF_GetPageSizeByIndex\0")?,
                    page_to_device: *lib.get(b"FPDF_PageToDevice\0")?,
                    count_rects: *lib.get(b"FPDFText_CountRects\0")?,
                    get_rect: *lib.get(b"FPDFText_GetRect\0")?,
                })
            })()
            .ok(),
            _lib: lib,
        };
        init();
        Ok(api)
    }
}

/// Whether a PDFium library can be found (and loaded) with these options.
pub fn pdfium_available(opts: &Options) -> bool {
    let mut guard = PDFIUM.lock().unwrap_or_else(|e| e.into_inner());
    ensure_loaded(&mut guard, opts).is_ok()
}

fn ensure_loaded(slot: &mut Option<&'static Api>, opts: &Options) -> Result<&'static Api> {
    if let Some(api) = *slot {
        return Ok(api);
    }
    let mut tried = Vec::new();
    for path in candidates(opts) {
        if !path.is_file() {
            tried.push(format!("{} (missing)", path.display()));
            continue;
        }
        match load(&path) {
            Ok(api) => {
                let api: &'static Api = Box::leak(Box::new(api));
                *slot = Some(api);
                return Ok(api);
            }
            Err(e) => tried.push(format!("{}: {e}", path.display())),
        }
    }
    Err(Error::PdfiumUnavailable(if tried.is_empty() {
        "no candidate path (set Options::pdfium or GY_PDFIUM)".to_owned()
    } else {
        format!("tried {}", tried.join("; "))
    }))
}

trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

struct Source<'a> {
    reader: &'a mut dyn ReadSeek,
}

unsafe extern "C" fn get_block(
    param: *mut c_void,
    pos: c_ulong,
    buf: *mut c_uchar,
    size: c_ulong,
) -> c_int {
    if param.is_null() || buf.is_null() {
        return 0;
    }
    // SAFETY: `param` is the `Source` passed to FPDF_LoadCustomDocument; it
    // outlives the document, and PDFium calls back on the thread that holds
    // the global lock, so this is the only live reference.
    let src = unsafe { &mut *param.cast::<Source<'_>>() };
    // SAFETY: PDFium hands a buffer of at least `size` writable bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(buf, size as usize) };
    // `c_ulong` is 32-bit on Windows and 64-bit elsewhere.
    #[allow(clippy::useless_conversion)]
    let pos = u64::from(pos);
    match src
        .reader
        .seek(SeekFrom::Start(pos))
        .and_then(|_| src.reader.read_exact(out))
    {
        Ok(()) => 1,
        Err(_) => 0,
    }
}

struct DocGuard {
    api: &'static Api,
    doc: Handle,
}

impl Drop for DocGuard {
    fn drop(&mut self) {
        // SAFETY: `doc` came from FPDF_LoadCustomDocument and is closed once.
        unsafe { (self.api.close_doc)(self.doc) }
    }
}

fn meta(api: &Api, doc: Handle, tag: &[u8]) -> Option<String> {
    // SAFETY: `tag` is NUL-terminated; a null buffer asks for the length.
    let need =
        unsafe { (api.meta_text)(doc, tag.as_ptr().cast(), std::ptr::null_mut(), 0) } as usize;
    if !(4..=1 << 16).contains(&need) {
        return None;
    }
    let mut buf = vec![0u16; need.div_ceil(2)];
    // SAFETY: the buffer holds `need` bytes as PDFium requested.
    unsafe {
        (api.meta_text)(
            doc,
            tag.as_ptr().cast(),
            buf.as_mut_ptr().cast(),
            need as c_ulong,
        )
    };
    let s = String::from_utf16_lossy(&buf);
    let s = s
        .trim_matches(char::from(0))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if s.is_empty() { None } else { Some(s) }
}

/// The raw text of a loaded text page, one UTF-16 unit per PDFium
/// character index (lines end in CRLF).
fn raw_text(api: &Api, tp: Handle) -> Vec<u16> {
    // SAFETY: `tp` is a loaded text page.
    let count = unsafe { (api.count_chars)(tp) };
    if count <= 0 {
        return Vec::new();
    }
    let count = count.min(64 << 20);
    let mut units = vec![0u16; count as usize + 1];
    // SAFETY: the buffer holds `count + 1` UTF-16 units as required.
    let written = unsafe { (api.get_text)(tp, 0, count, units.as_mut_ptr()) };
    units.truncate((written.max(1) as usize - 1).min(count as usize));
    units
}

/// The text of one page (PDFium separates lines with CRLF).
fn page_text(api: &Api, doc: Handle, index: c_int) -> String {
    // SAFETY: `doc` is open and `index` is below the page count.
    let page = unsafe { (api.load_page)(doc, index) };
    if page.is_null() {
        return String::new();
    }
    // SAFETY: `page` is a loaded page.
    let tp = unsafe { (api.text_load)(page) };
    let mut units = Vec::new();
    if !tp.is_null() {
        units = raw_text(api, tp);
        // SAFETY: closed once, after its last use.
        unsafe { (api.text_close)(tp) };
    }
    // SAFETY: closed once, after the text page.
    unsafe { (api.close_page)(page) };
    let raw = String::from_utf16_lossy(&units);
    let mut out = String::with_capacity(raw.len());
    for line in raw.split('\n') {
        let line: String = line
            .chars()
            .filter(|&c| {
                (c >= ' ' || c == '\t') && c != '\u{fffe}' && c != '\u{ffff}' && c != '\u{feff}'
            })
            .collect();
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out.trim_end().to_owned()
}

/// An RGB rendering of one PDF page.
#[derive(Clone, Debug)]
pub struct PageImage {
    /// 1-based page number.
    pub page: u32,
    pub width: u32,
    pub height: u32,
    /// `width * height * 3` bytes, rows top to bottom.
    pub rgb: Vec<u8>,
}

/// Open the PDF at `path` and run `f` with the library and the document,
/// holding the PDFium lock.
fn with_document<T>(path: &std::path::Path, opts: &Options, f: impl FnOnce(&'static Api, Handle) -> Result<T>) -> Result<T> {
    let mut r = std::io::BufReader::new(std::fs::File::open(path)?);
    let len = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;
    if len > u64::from(u32::MAX) && std::mem::size_of::<c_ulong>() < 8 {
        return Err(Error::TooLarge("PDF larger than 4 GiB".into()));
    }
    let mut guard = PDFIUM.lock().unwrap_or_else(|e| e.into_inner());
    let api = ensure_loaded(&mut guard, opts)?;
    let mut src = Source { reader: &mut r };
    let mut access = FileAccess { file_len: len as c_ulong, get_block: Some(get_block), param: (&mut src as *mut Source<'_>).cast() };
    // SAFETY: `access` and `src` outlive the document, which `DocGuard`
    // closes before they go out of scope; no password.
    let doc = unsafe { (api.load_custom)(&mut access, std::ptr::null()) };
    if doc.is_null() {
        // SAFETY: plain query of the thread's last error.
        let code = unsafe { (api.last_error)() };
        return Err(match code {
            4 | 5 => Error::Encrypted,
            _ => Error::Malformed(format!("PDFium could not open the document (error {code})")),
        });
    }
    let doc = DocGuard { api, doc };
    f(api, doc.doc)
}

/// 1-based numbers of the pages whose text layer has fewer than
/// `min_chars` non-blank characters (scanned pages), at most `max_pages`.
pub fn textless_pages(path: &std::path::Path, opts: &Options, min_chars: usize, max_pages: usize) -> Result<Vec<u32>> {
    with_document(path, opts, |api, doc| {
        // SAFETY: `doc` is an open document.
        let n = unsafe { (api.page_count)(doc) }.max(0);
        let mut out = Vec::new();
        for i in 0..n {
            if out.len() >= max_pages {
                break;
            }
            if page_text(api, doc, i).chars().filter(|c| !c.is_whitespace()).count() < min_chars {
                out.push(i as u32 + 1);
            }
        }
        Ok(out)
    })
}

/// Render page `page` (1-based) of the PDF at `path` at `dpi`, the longer
/// side capped at `max_side` pixels, white background.
pub fn render_page(path: &std::path::Path, opts: &Options, page: u32, dpi: f32, max_side: u32) -> Result<PageImage> {
    with_document(path, opts, |api, doc| {
        let r = api.render.as_ref().ok_or_else(|| Error::Unsupported("this PDFium build cannot render pages".into()))?;
        // SAFETY: `doc` is open; an out-of-range index returns null.
        let pg = unsafe { (api.load_page)(doc, page as c_int - 1) };
        if pg.is_null() {
            return Err(Error::Malformed(format!("no page {page}")));
        }
        // SAFETY: `pg` is a loaded page.
        let (wpt, hpt) = unsafe { ((r.page_width)(pg), (r.page_height)(pg)) };
        let mut scale = dpi / 72.0;
        let long = wpt.max(hpt).max(1.0) * scale;
        if long > max_side as f32 {
            scale *= max_side as f32 / long;
        }
        let (w, h) = (((wpt * scale).round() as c_int).max(1), ((hpt * scale).round() as c_int).max(1));
        // SAFETY: a w x h BGRx bitmap owned here and destroyed below.
        let bmp = unsafe { (r.bitmap_create)(w, h, 0) };
        if bmp.is_null() {
            // SAFETY: closed once.
            unsafe { (api.close_page)(pg) };
            return Err(Error::TooLarge(format!("cannot allocate a {w}x{h} page bitmap")));
        }
        // SAFETY: `bmp` and `pg` are live; flag 0x01 draws annotations.
        unsafe {
            (r.bitmap_fill)(bmp, 0, 0, w, h, 0xFFFF_FFFF);
            (r.render_page)(bmp, pg, 0, 0, w, h, 0, 0x01);
        }
        // SAFETY: the buffer holds `stride * h` bytes while `bmp` lives.
        let (buf, stride) = unsafe { ((r.bitmap_buffer)(bmp).cast::<u8>(), (r.bitmap_stride)(bmp) as usize) };
        let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
        if !buf.is_null() {
            for y in 0..h as usize {
                // SAFETY: row `y` lies inside the bitmap buffer.
                let row = unsafe { std::slice::from_raw_parts(buf.add(y * stride), w as usize * 4) };
                for px in row.chunks_exact(4) {
                    rgb.extend_from_slice(&[px[2], px[1], px[0]]);
                }
            }
        }
        // SAFETY: destroyed and closed once, after their last use.
        unsafe {
            (r.bitmap_destroy)(bmp);
            (api.close_page)(pg);
        }
        if rgb.is_empty() {
            return Err(Error::Malformed("PDFium returned no bitmap".into()));
        }
        Ok(PageImage { page, width: w as u32, height: h as u32, rgb })
    })
}

/// Page sizes of a PDF for a viewer and the first page worth showing.
#[derive(Clone, Debug, PartialEq)]
pub struct PdfOutline {
    /// Width and height of every page in points, as displayed (page
    /// rotation applied).
    pub pages: Vec<(f32, f32)>,
    /// The first page (0-based) whose text the caller's test accepted.
    pub first_hit: Option<u32>,
}

/// The pages of the PDF at `path` and the first of its first `scan` pages
/// whose raw text `hit` accepts (pages are not scanned when `scan` is 0).
pub fn pdf_outline(path: &std::path::Path, opts: &Options, scan: usize, hit: &dyn Fn(&str) -> bool) -> Result<PdfOutline> {
    with_document(path, opts, |api, doc| {
        let v = api.view.as_ref().ok_or_else(|| Error::Unsupported("this PDFium build has no page geometry".into()))?;
        // SAFETY: `doc` is an open document.
        let n = unsafe { (api.page_count)(doc) }.max(0);
        let mut pages = Vec::with_capacity(n as usize);
        for i in 0..n {
            let (mut w, mut h) = (0f64, 0f64);
            // SAFETY: `i` is below the page count; out-parameters are locals.
            let ok = unsafe { (v.page_size)(doc, i, &mut w, &mut h) } != 0;
            pages.push(if ok && w > 0.0 && h > 0.0 { (w as f32, h as f32) } else { (612.0, 792.0) });
        }
        let mut first_hit = None;
        for i in 0..n.min(scan.min(c_int::MAX as usize) as c_int) {
            // SAFETY: `i` is below the page count.
            let page = unsafe { (api.load_page)(doc, i) };
            if page.is_null() {
                continue;
            }
            // SAFETY: `page` is a loaded page.
            let tp = unsafe { (api.text_load)(page) };
            let found = !tp.is_null() && hit(&String::from_utf16_lossy(&raw_text(api, tp)));
            // SAFETY: each closed once, text page first.
            unsafe {
                if !tp.is_null() {
                    (api.text_close)(tp);
                }
                (api.close_page)(page);
            }
            if found {
                first_hit = Some(i as u32);
                break;
            }
        }
        Ok(PdfOutline { pages, first_hit })
    })
}

/// One PDF page rendered for display.
#[derive(Clone, Debug)]
pub struct PageView {
    /// 0-based page index.
    pub page: u32,
    pub width: u32,
    pub height: u32,
    /// Premultiplied BGRA, opaque, `width * 4` bytes per row, top to bottom.
    pub bgra: Vec<u8>,
    /// Highlight rectangles in pixels (`left, top, right, bottom`).
    pub marks: Vec<[f32; 4]>,
}

/// Most highlight rectangles returned for one page.
const MAX_MARKS: usize = 2000;

/// Render page `page` (0-based) of the PDF at `path` into `width` x
/// `height` pixels on white, with the rectangles of the text ranges `find`
/// returns for the page's raw text (UTF-16 offsets, one unit per PDFium
/// character).
pub fn render_view(path: &std::path::Path, opts: &Options, page: u32, width: u32, height: u32, find: &dyn Fn(&str) -> Vec<(u32, u32)>) -> Result<PageView> {
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(Error::TooLarge(format!("cannot render a {width}x{height} page")));
    }
    with_document(path, opts, |api, doc| {
        let r = api.render.as_ref().ok_or_else(|| Error::Unsupported("this PDFium build cannot render pages".into()))?;
        let v = api.view.as_ref().ok_or_else(|| Error::Unsupported("this PDFium build has no page geometry".into()))?;
        // SAFETY: `doc` is open; an out-of-range index returns null.
        let pg = unsafe { (api.load_page)(doc, page as c_int) };
        if pg.is_null() {
            return Err(Error::Malformed(format!("no page {}", page + 1)));
        }
        let (w, h) = (width as c_int, height as c_int);
        // Highlights first: text page geometry mapped to device pixels.
        let mut marks = Vec::new();
        // SAFETY: `pg` is a loaded page.
        let tp = unsafe { (api.text_load)(pg) };
        if !tp.is_null() {
            let text = String::from_utf16_lossy(&raw_text(api, tp));
            'ranges: for (a, b) in find(&text) {
                if b <= a {
                    continue;
                }
                // SAFETY: `tp` is a loaded text page; PDFium clamps the range.
                let n = unsafe { (v.count_rects)(tp, a as c_int, (b - a) as c_int) };
                for i in 0..n.max(0) {
                    let (mut l, mut t, mut rr, mut bb) = (0f64, 0f64, 0f64, 0f64);
                    // SAFETY: `i` is below the count just computed for `tp`.
                    if unsafe { (v.get_rect)(tp, i, &mut l, &mut t, &mut rr, &mut bb) } == 0 {
                        continue;
                    }
                    let (mut x0, mut y0, mut x1, mut y1) = (0, 0, 0, 0);
                    // SAFETY: `pg` is loaded; out-parameters are locals.
                    unsafe {
                        (v.page_to_device)(pg, 0, 0, w, h, 0, l, t, &mut x0, &mut y0);
                        (v.page_to_device)(pg, 0, 0, w, h, 0, rr, bb, &mut x1, &mut y1);
                    }
                    let (x0, x1) = (x0.min(x1) as f32, x0.max(x1) as f32);
                    let (y0, y1) = (y0.min(y1) as f32, y0.max(y1) as f32);
                    marks.push([x0, y0, x1.max(x0 + 1.0), y1.max(y0 + 1.0)]);
                    if marks.len() >= MAX_MARKS {
                        break 'ranges;
                    }
                }
            }
            // SAFETY: closed once, after its last use.
            unsafe { (api.text_close)(tp) };
        }
        // SAFETY: a w x h BGRA bitmap owned here and destroyed below.
        let bmp = unsafe { (r.bitmap_create)(w, h, 1) };
        if bmp.is_null() {
            // SAFETY: closed once.
            unsafe { (api.close_page)(pg) };
            return Err(Error::TooLarge(format!("cannot allocate a {w}x{h} page bitmap")));
        }
        // SAFETY: `bmp` and `pg` are live; flag 0x01 draws annotations.
        unsafe {
            (r.bitmap_fill)(bmp, 0, 0, w, h, 0xFFFF_FFFF);
            (r.render_page)(bmp, pg, 0, 0, w, h, 0, 0x01);
        }
        // SAFETY: the buffer holds `stride * h` bytes while `bmp` lives.
        let (buf, stride) = unsafe { ((r.bitmap_buffer)(bmp).cast::<u8>(), (r.bitmap_stride)(bmp) as usize) };
        let row = width as usize * 4;
        let mut bgra = Vec::with_capacity(row * height as usize);
        if !buf.is_null() && stride >= row {
            for y in 0..height as usize {
                // SAFETY: row `y` lies inside the bitmap buffer.
                bgra.extend_from_slice(unsafe { std::slice::from_raw_parts(buf.add(y * stride), row) });
            }
            // The page is drawn on an opaque white fill: make every pixel
            // opaque so the buffer is valid premultiplied BGRA.
            bgra.chunks_exact_mut(4).for_each(|px| px[3] = 255);
        }
        // SAFETY: destroyed and closed once, after their last use.
        unsafe {
            (r.bitmap_destroy)(bmp);
            (api.close_page)(pg);
        }
        if bgra.is_empty() {
            return Err(Error::Malformed("PDFium returned no bitmap".into()));
        }
        Ok(PageView { page, width, height, bgra, marks })
    })
}

pub(crate) fn extract<R: Read + Seek>(mut r: R, opts: &Options) -> Result<Extracted> {
    let len = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;
    if len > u64::from(u32::MAX) && std::mem::size_of::<c_ulong>() < 8 {
        return Err(Error::TooLarge("PDF larger than 4 GiB".into()));
    }
    let mut guard = PDFIUM.lock().unwrap_or_else(|e| e.into_inner());
    let api = ensure_loaded(&mut guard, opts)?;
    let mut src = Source { reader: &mut r };
    let mut access = FileAccess {
        file_len: len as c_ulong,
        get_block: Some(get_block),
        param: (&mut src as *mut Source<'_>).cast(),
    };
    // SAFETY: `access` and `src` outlive the document (closed by `DocGuard`
    // below before they go out of scope); no password.
    let doc = unsafe { (api.load_custom)(&mut access, std::ptr::null()) };
    if doc.is_null() {
        // SAFETY: plain query of the thread's last error.
        let code = unsafe { (api.last_error)() };
        return Err(match code {
            4 | 5 => Error::Encrypted,
            _ => Error::Malformed(format!("PDFium could not open the document (error {code})")),
        });
    }
    let doc = DocGuard { api, doc };
    let title = meta(api, doc.doc, b"Title\0");
    // SAFETY: `doc.doc` is an open document.
    let n = unsafe { (api.page_count)(doc.doc) }.max(0);
    let mut out = Output::new(opts.max_bytes);
    let mut pages = Vec::new();
    for i in 0..n {
        let text = page_text(api, doc.doc, i);
        if !text.is_empty() && !out.is_empty() {
            out.push_str("\n\n");
        }
        let start = out.len();
        out.push_str(&text);
        pages.push(Page {
            number: i as u32 + 1,
            range: start..out.len(),
        });
        if out.is_full() {
            break;
        }
    }
    drop(doc);
    drop(guard);
    Ok(Extracted {
        truncated: out.truncated,
        text: out.text,
        format: ContentFormat::Plaintext,
        pages,
        anchors: Vec::new(),
        title,
    })
}
