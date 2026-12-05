//! Small Win32 helpers shared by the UI modules.

use std::path::PathBuf;
use std::sync::OnceLock;
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::PostMessageW;
use windows::core::{PCWSTR, w};

/// NUL-terminated UTF-16 copy of `s`.
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

/// Keeps a NUL-terminated buffer alive while handing out a `PCWSTR`.
pub struct WStr(Vec<u16>);

impl WStr {
    pub fn new(s: &str) -> WStr {
        WStr(wide(s))
    }
    pub fn pcwstr(&self) -> PCWSTR {
        PCWSTR(self.0.as_ptr())
    }
}

/// Read a NUL-terminated or full UTF-16 buffer.
pub fn from_wide(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
}

/// The text (title) of a window or control.
pub fn window_text(hwnd: HWND) -> String {
    use windows::Win32::UI::WindowsAndMessaging::{GetWindowTextLengthW, GetWindowTextW};
    // SAFETY: buffer sized from the window's own text length.
    unsafe {
        let n = GetWindowTextLengthW(hwnd).max(0) as usize;
        let mut buf = vec![0u16; n + 1];
        GetWindowTextW(hwnd, &mut buf);
        from_wide(&buf)
    }
}

/// `WM_PRINTCLIENT` of a dialog-like window: its background (the controls
/// print themselves), so captures look like the screen.
pub fn print_background(hwnd: HWND, hdc: windows::Win32::Graphics::Gdi::HDC) {
    use windows::Win32::Graphics::Gdi::{COLOR_WINDOW, FillRect, GetSysColorBrush};
    let mut rc = windows::Win32::Foundation::RECT::default();
    // SAFETY: plain query and fill on the DC handed to us; the stock brush needs no cleanup.
    unsafe {
        let _ = windows::Win32::UI::WindowsAndMessaging::GetClientRect(hwnd, &mut rc);
        FillRect(hdc, &rc, GetSysColorBrush(COLOR_WINDOW));
    }
}

/// Post a message without caring whether the window still exists.
pub fn post(hwnd: HWND, msg: u32, wparam: usize, lparam: isize) {
    // SAFETY: PostMessageW only reads its arguments.
    unsafe {
        let _ = PostMessageW(hwnd, msg, WPARAM(wparam), LPARAM(lparam));
    }
}

/// A window handle as an integer, to cross threads (HWND is not `Send`).
pub fn hwnd_of(v: isize) -> HWND {
    HWND(v as *mut _)
}

/// `0x00RRGGBB` → GDI `COLORREF` (`0x00BBGGRR`).
pub fn colorref(rgb: u32) -> COLORREF {
    COLORREF(((rgb & 0xFF) << 16) | (rgb & 0xFF00) | ((rgb >> 16) & 0xFF))
}

static LOG_FILE: OnceLock<PathBuf> = OnceLock::new();

/// Send log lines to `<base>/logs/app.log` from now on.
pub fn set_log_dir(dir: PathBuf) {
    let _ = std::fs::create_dir_all(&dir);
    let _ = LOG_FILE.set(dir.join("app.log"));
}

/// Append a line to the app log (local only, nothing leaves the machine).
pub fn log(msg: &str) {
    use std::io::Write;
    let Some(p) = LOG_FILE.get() else { return };
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
        let _ = writeln!(f, "[{}] {msg}", gy_host::now_rfc3339());
    }
}

/// Timing lines for the log when `GY_APP_TRACE` is set.
pub fn trace(msg: &str) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("GY_APP_TRACE").is_some()) {
        log(msg);
    }
}

/// Run this thread's message loop for `d`.
pub fn pump_for(d: std::time::Duration) {
    pump_until(d, || false);
}

/// Run this thread's message loop until `done()` or the timeout; returns
/// whether `done()` became true.
pub fn pump_until(d: std::time::Duration, mut done: impl FnMut() -> bool) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, TranslateMessage};
    let end = std::time::Instant::now() + d;
    let mut msg = MSG::default();
    loop {
        // SAFETY: standard message pumping on this thread.
        unsafe {
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        if done() {
            return true;
        }
        if std::time::Instant::now() >= end {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Whether Windows apps use the dark theme.
pub fn system_dark_mode() -> bool {
    use windows::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW};
    let mut v: u32 = 1;
    let mut size = 4u32;
    // SAFETY: reading a DWORD into a local of that size.
    let ok = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            w!(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"),
            w!("AppsUseLightTheme"),
            RRF_RT_REG_DWORD,
            None,
            Some(&mut v as *mut u32 as *mut _),
            Some(&mut size),
        )
    };
    ok.is_ok() && v == 0
}

/// The GDI font of the native-control windows (settings, wizard) at
/// `points` for a monitor of `dpi`: Segoe UI, or Microsoft YaHei UI when
/// the UI is in Chinese.
pub fn ui_font(dpi: u32, points: i32, weight: i32) -> windows::Win32::Graphics::Gdi::HFONT {
    use windows::Win32::Graphics::Gdi::*;
    let face = if crate::i18n::current() == crate::i18n::Lang::ZhCn { w!("Microsoft YaHei UI") } else { w!("Segoe UI") };
    // SAFETY: plain GDI font creation.
    unsafe {
        CreateFontW(
            -(points * dpi as i32 / 72),
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET.0 as u32,
            OUT_DEFAULT_PRECIS.0 as u32,
            CLIP_DEFAULT_PRECIS.0 as u32,
            CLEARTYPE_QUALITY.0 as u32,
            (FF_SWISS.0 | VARIABLE_PITCH.0) as u32,
            face,
        )
    }
}

/// The UI language from the `general.language` setting value (`auto`
/// follows the Windows display language).
pub fn resolve_language(setting: &str) -> crate::i18n::Lang {
    // SAFETY: plain query.
    let ui = unsafe { windows::Win32::Globalization::GetUserDefaultUILanguage() };
    crate::i18n::Lang::resolve(setting, ui)
}

/// Monitor DPI and work area of the monitor under the cursor.
pub fn cursor_monitor() -> (u32, windows::Win32::Foundation::RECT) {
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromPoint};
    use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
    // SAFETY: plain queries.
    unsafe {
        let mut pt = windows::Win32::Foundation::POINT::default();
        let _ = windows::Win32::UI::WindowsAndMessaging::GetCursorPos(&mut pt);
        let mon = MonitorFromPoint(pt, MONITOR_DEFAULTTOPRIMARY);
        let (mut dpi, mut dy) = (96u32, 96u32);
        let _ = GetDpiForMonitor(mon, MDT_EFFECTIVE_DPI, &mut dpi, &mut dy);
        let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
        let _ = GetMonitorInfoW(mon, &mut mi);
        (dpi.max(96), mi.rcWork)
    }
}

/// Private bytes (commit charge) and working set of this process.
pub fn memory() -> (u64, u64) {
    use windows::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use windows::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS_EX { cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32, ..Default::default() };
    // SAFETY: the EX structure starts with the basic one; cb names its full size.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut _ as *mut PROCESS_MEMORY_COUNTERS, c.cb) };
    if ok.as_bool() { (c.PrivateUsage as u64, c.WorkingSetSize as u64) } else { (0, 0) }
}

/// Use the console of the process that started us (if any) for
/// `--screenshot` / `--selftest` output, unless the standard handles were
/// already redirected (pipes from WSL or a test harness).
pub fn attach_console() {
    use windows::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_OUTPUT_HANDLE};
    // SAFETY: plain queries; attaching fails harmlessly without a parent console.
    unsafe {
        let have = GetStdHandle(STD_OUTPUT_HANDLE).is_ok_and(|h| !h.is_invalid() && !h.0.is_null());
        if !have {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

/// Stable short id of a profile (part of the single-instance names).
pub fn profile_id(paths: &gy_host::Paths) -> String {
    let h = gy_host::keys::sha256(paths.base.to_string_lossy().to_lowercase().as_bytes());
    h[..6].iter().map(|b| format!("{b:02x}")).collect()
}

/// Name of the single-instance mutex of a profile.
pub fn instance_mutex_name(paths: &gy_host::Paths) -> String {
    format!("Local\\gety-reimpl-{}", profile_id(paths))
}

/// Whether an app instance currently owns `paths`.
pub fn profile_in_use(paths: &gy_host::Paths) -> bool {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{OpenMutexW, SYNCHRONIZATION_SYNCHRONIZE};
    let name = WStr::new(&instance_mutex_name(paths));
    // SAFETY: opening (not creating) a named mutex; the handle is closed at once.
    match unsafe { OpenMutexW(SYNCHRONIZATION_SYNCHRONIZE, false, name.pcwstr()) } {
        Ok(h) => {
            // SAFETY: our own handle.
            unsafe {
                let _ = CloseHandle(h);
            }
            true
        }
        Err(_) => false,
    }
}
