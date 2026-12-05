//! System preview handlers in the preview pane (what Explorer's preview
//! pane shows: Office documents, PDFs, fonts, media …).
//!
//! The handler registered for the file's extension
//! (`shellex\{8895b1c6-b41f-4c1c-a562-0d564250836f}`, found through
//! `AssocQueryString` like Explorer finds it) is created out of process
//! (`CLSCTX_LOCAL_SERVER`: the system's `prevhost.exe` surrogate runs it,
//! so a handler that crashes or leaks takes nothing of ours with it),
//! initialised with the file (`IInitializeWithFile`, else a stream, else a
//! shell item) and drawn into a child window of the preview pane
//! (`SetWindow` / `SetRect` / `DoPreview`). [`Loaded::unload`] releases it.
//!
//! The calls are cross-process COM calls from the UI thread; COM keeps the
//! thread's messages flowing while it waits, so callers make them outside
//! any window-state borrow.

use crate::util::{WStr, from_wide};
use std::sync::atomic::{AtomicUsize, Ordering};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Gdi::{BeginPaint, CreateSolidBrush, DeleteObject, EndPaint, FillRect, PAINTSTRUCT};
use windows::Win32::System::Com::{CLSCTX_LOCAL_SERVER, CLSIDFromString, CoCreateInstance, STGM_READ, STGM_SHARE_DENY_NONE};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Shell::PropertiesSystem::{IInitializeWithFile, IInitializeWithStream};
use windows::Win32::UI::Shell::{
    ASSOCF_NONE, ASSOCSTR_SHELLEXTENSION, AssocQueryStringW, IInitializeWithItem, IPreviewHandler, IPreviewHandlerVisuals, IShellItem, SHCreateItemFromParsingName,
    SHCreateStreamOnFileEx,
};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{GUID, Interface, PCWSTR, PWSTR, w};

/// `IID_IPreviewHandler`: the shell extension key preview handlers register under.
pub const PREVIEW_HANDLER_KEY: &str = "{8895b1c6-b41f-4c1c-a562-0d564250836f}";
const HOST_CLASS: PCWSTR = w!("GetyReimplPreviewHost");

static LIVE_HOSTS: AtomicUsize = AtomicUsize::new(0);

/// Host windows currently alive (self-test: they go away on unload).
pub fn live_hosts() -> usize {
    LIVE_HOSTS.load(Ordering::SeqCst)
}

/// The CLSID of the preview handler registered for files with extension
/// `ext` (without the dot), if any.
pub fn handler_for(ext: &str) -> Option<GUID> {
    if ext.is_empty() || ext.contains(['\\', '/', '.']) {
        return None;
    }
    let assoc = WStr::new(&format!(".{ext}"));
    let key = WStr::new(PREVIEW_HANDLER_KEY);
    let mut buf = [0u16; 128];
    let mut len = buf.len() as u32;
    // SAFETY: the buffer and its length are passed together; strings outlive the call.
    let hr = unsafe { AssocQueryStringW(ASSOCF_NONE, ASSOCSTR_SHELLEXTENSION, assoc.pcwstr(), key.pcwstr(), PWSTR(buf.as_mut_ptr()), &mut len) };
    if hr.is_err() {
        return None;
    }
    let text = WStr::new(from_wide(&buf).trim());
    // SAFETY: a NUL-terminated string that outlives the call.
    unsafe { CLSIDFromString(text.pcwstr()) }.ok()
}

/// Why a system preview is not shown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    /// No handler is registered for the extension.
    NoHandler,
    /// The handler is registered but could not show the file.
    Failed(String),
}

/// A handler showing a file in its host window.
pub struct Loaded {
    host: HWND,
    handler: IPreviewHandler,
}

impl Loaded {
    /// Move the preview to `rc` (parent client coordinates).
    pub fn set_rect(&self, rc: RECT) {
        // SAFETY: our own child window; the handler call passes a local rectangle.
        unsafe {
            let _ = MoveWindow(self.host, rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top, true);
            let inner = RECT { left: 0, top: 0, right: rc.right - rc.left, bottom: rc.bottom - rc.top };
            let _ = self.handler.SetRect(&inner);
        }
    }

    /// Hide the host window (the handler stays loaded until [`unload`](Self::unload)).
    pub fn hide(&self) {
        // SAFETY: our own child window.
        unsafe {
            let _ = ShowWindow(self.host, SW_HIDE);
        }
    }

    /// Unload the handler and destroy its window.
    pub fn unload(self) {
        // SAFETY: COM calls on the handler we created; then our own window.
        unsafe {
            let _ = self.handler.Unload();
            drop(self.handler);
            let _ = DestroyWindow(self.host);
        }
    }
}

unsafe extern "system" fn host_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_PAINT => {
            // The handler's own window covers us; paint the gap while it loads.
            let mut ps = PAINTSTRUCT::default();
            // SAFETY: paired Begin/EndPaint on our own window; the brush is deleted here.
            unsafe {
                let dc = BeginPaint(hwnd, &mut ps);
                let color = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as u32;
                let brush = CreateSolidBrush(COLORREF(color));
                FillRect(dc, &ps.rcPaint, brush);
                let _ = DeleteObject(brush);
                let _ = EndPaint(hwnd, &ps);
            }
            LRESULT(0)
        }
        WM_ERASEBKGND => LRESULT(1),
        WM_NCDESTROY => {
            LIVE_HOSTS.fetch_sub(1, Ordering::SeqCst);
            // SAFETY: default handling.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        // SAFETY: default handling.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn create_host(parent: HWND, rc: RECT, bg: COLORREF) -> windows::core::Result<HWND> {
    // SAFETY: class registration (repeated registrations fail harmlessly)
    // and creation of our own child window.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(host_proc),
            hInstance: instance.into(),
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            lpszClassName: HOST_CLASS,
            ..Default::default()
        };
        RegisterClassExW(&wc);
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            HOST_CLASS,
            None,
            WS_CHILD | WS_VISIBLE | WS_CLIPCHILDREN | WS_CLIPSIBLINGS,
            rc.left,
            rc.top,
            (rc.right - rc.left).max(1),
            (rc.bottom - rc.top).max(1),
            parent,
            None,
            instance,
            None,
        )?;
        LIVE_HOSTS.fetch_add(1, Ordering::SeqCst);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, bg.0 as isize);
        Ok(hwnd)
    }
}

/// Give the handler the file: by path, else as a stream, else as a shell item.
fn initialise(handler: &IPreviewHandler, path: &str) -> windows::core::Result<()> {
    let p = WStr::new(path);
    // SAFETY: COM calls with strings and objects that outlive them.
    unsafe {
        if let Ok(i) = handler.cast::<IInitializeWithFile>() {
            return i.Initialize(p.pcwstr(), STGM_READ.0);
        }
        if let Ok(i) = handler.cast::<IInitializeWithStream>() {
            let stream = SHCreateStreamOnFileEx(p.pcwstr(), (STGM_READ | STGM_SHARE_DENY_NONE).0, 0, false, None::<&windows::Win32::System::Com::IStream>)?;
            return i.Initialize(&stream, STGM_READ.0);
        }
        let i = handler.cast::<IInitializeWithItem>()?;
        let item: IShellItem = SHCreateItemFromParsingName(p.pcwstr(), None::<&windows::Win32::System::Com::IBindCtx>)?;
        i.Initialize(&item, STGM_READ.0)
    }
}

/// Show `path` with its registered preview handler in a child window of
/// `parent` at `rc`, with the pane's colours (`0x00RRGGBB`). Blocks while
/// the handler starts and renders (COM pumps this thread's messages).
pub fn load(parent: HWND, rc: RECT, path: &str, ext: &str, bg: u32, fg: u32) -> Result<Loaded, Failure> {
    let clsid = handler_for(ext).ok_or(Failure::NoHandler)?;
    let failed = |e: windows::core::Error| Failure::Failed(e.message().trim().to_string()).or_code(e.code());
    // SAFETY: COM creation of a registered class, out of process.
    let handler: IPreviewHandler = unsafe { CoCreateInstance(&clsid, None, CLSCTX_LOCAL_SERVER) }.map_err(failed)?;
    initialise(&handler, path).map_err(failed)?;
    let bgc = crate::util::colorref(bg);
    if let Ok(v) = handler.cast::<IPreviewHandlerVisuals>() {
        // SAFETY: plain COM calls; failures only mean default colours.
        unsafe {
            let _ = v.SetBackgroundColor(bgc);
            let _ = v.SetTextColor(crate::util::colorref(fg));
        }
    }
    let host = create_host(parent, rc, bgc).map_err(failed)?;
    let inner = RECT { left: 0, top: 0, right: rc.right - rc.left, bottom: rc.bottom - rc.top };
    // SAFETY: COM calls on our handler with our own window and a local rectangle.
    let shown = unsafe { handler.SetWindow(host, &inner).and_then(|_| handler.DoPreview()) };
    let loaded = Loaded { host, handler };
    match shown {
        Ok(()) => Ok(loaded),
        Err(e) => {
            loaded.unload();
            Err(failed(e))
        }
    }
}

impl Failure {
    /// An empty system message still says what happened.
    fn or_code(self, code: windows::core::HRESULT) -> Failure {
        match self {
            Failure::Failed(m) if m.is_empty() => Failure::Failed(format!("error 0x{:08X}", code.0 as u32)),
            f => f,
        }
    }
}
