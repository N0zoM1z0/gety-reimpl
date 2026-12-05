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
        // SAFETY: `tp` is a loaded text page.
        let count = unsafe { (api.count_chars)(tp) };
        if count > 0 {
            let count = count.min(64 << 20);
            units = vec![0u16; count as usize + 1];
            // SAFETY: the buffer holds `count + 1` UTF-16 units as required.
            let written = unsafe { (api.get_text)(tp, 0, count, units.as_mut_ptr()) };
            units.truncate((written.max(1) as usize - 1).min(count as usize));
        }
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
