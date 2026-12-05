//! Notification-area icon and its menu.
//!
//! ```text
//! Open search            (default: left click)
//! 1,234 documents indexed · 5 pending      (status, disabled)
//! ─────────
//! Pause indexing / Resume indexing
//! Add folder…
//! Choose what to index…  (the scope wizard)
//! Settings…
//! Open data folder
//! ─────────
//! Quit gety-reimpl
//! ```

use crate::app::{self, WM_APP_TRAY};
use crate::i18n::{S, t};
use crate::util::{WStr, post};
use crate::{actions, searchwin, settingswin, wizard};
use windows::Win32::Foundation::{HWND, POINT};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Shell::{NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW, Shell_NotifyIconW};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::PCWSTR;

pub const CMD_OPEN: u32 = 1001;
pub const CMD_STATUS: u32 = 1002;
pub const CMD_PAUSE: u32 = 1003;
pub const CMD_ADD_FOLDER: u32 = 1004;
pub const CMD_SETTINGS: u32 = 1005;
pub const CMD_DATA_FOLDER: u32 = 1006;
pub const CMD_QUIT: u32 = 1007;
pub const CMD_WIZARD: u32 = 1008;

/// The application icon (resource 1), or the stock one.
pub fn app_icon() -> HICON {
    // SAFETY: resource 1 is the app icon when the resource script was
    // linked; fall back to the stock application icon.
    unsafe {
        let inst = GetModuleHandleW(None).unwrap_or_default();
        // MAKEINTRESOURCE(1): an integer resource id, not a real pointer.
        #[allow(clippy::manual_dangling_ptr)]
        let id = PCWSTR(1 as *const u16);
        LoadIconW(inst, id).or_else(|_| LoadIconW(None, IDI_APPLICATION)).unwrap_or_default()
    }
}

fn data(hwnd: HWND) -> NOTIFYICONDATAW {
    let mut nid = NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: 1,
        uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
        uCallbackMessage: WM_APP_TRAY,
        hIcon: app_icon(),
        ..Default::default()
    };
    for (d, s) in nid.szTip.iter_mut().zip("gety-reimpl".encode_utf16()) {
        *d = s;
    }
    nid
}

/// Add the icon (normal runs only; never in self-tests).
pub fn add(hwnd: HWND) {
    if app::shared().selftest {
        return;
    }
    // SAFETY: plain shell call with a filled structure.
    unsafe {
        let _ = Shell_NotifyIconW(NIM_ADD, &data(hwnd));
    }
}

pub fn remove(hwnd: HWND) {
    if app::shared().selftest {
        return;
    }
    // SAFETY: as above.
    unsafe {
        let _ = Shell_NotifyIconW(NIM_DELETE, &data(hwnd));
    }
}

pub fn on_event(hwnd: HWND, ev: u32) {
    match ev {
        WM_LBUTTONUP => searchwin::show(),
        WM_RBUTTONUP | WM_CONTEXTMENU => show_menu(hwnd),
        _ => {}
    }
}

/// The menu entries: `(command, label, enabled)`; `None` = separator.
pub fn entries() -> Vec<Option<(u32, String, bool)>> {
    let shared = app::shared();
    let status = shared.status.lock().unwrap().clone();
    let pause = if status.paused { t(S::TrayResume) } else { t(S::TrayPause) };
    vec![
        Some((CMD_OPEN, t(S::TrayOpen).into(), true)),
        Some((CMD_STATUS, status.text.clone(), false)),
        None,
        Some((CMD_PAUSE, pause.into(), shared.engine().is_some())),
        Some((CMD_ADD_FOLDER, t(S::TrayAddFolder).into(), true)),
        Some((CMD_WIZARD, t(S::TrayWizard).into(), true)),
        Some((CMD_SETTINGS, t(S::TraySettings).into(), true)),
        Some((CMD_DATA_FOLDER, t(S::TrayDataFolder).into(), true)),
        None,
        Some((CMD_QUIT, t(S::TrayQuit).into(), true)),
    ]
}

fn show_menu(hwnd: HWND) {
    // SAFETY: the menu is created, tracked and destroyed here; the owner
    // goes to the foreground first so the menu closes on outside clicks.
    unsafe {
        let Ok(menu) = CreatePopupMenu() else { return };
        for e in entries() {
            match e {
                None => {
                    let _ = AppendMenuW(menu, MF_SEPARATOR, 0, None);
                }
                Some((id, label, enabled)) => {
                    let t = WStr::new(&label);
                    let flags = if enabled { MF_STRING } else { MF_STRING | MF_GRAYED };
                    let _ = AppendMenuW(menu, flags, id as usize, t.pcwstr());
                }
            }
        }
        let _ = SetMenuDefaultItem(menu, CMD_OPEN, 0);
        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
        let cmd = TrackPopupMenuEx(menu, (TPM_RETURNCMD | TPM_RIGHTBUTTON).0, pt.x, pt.y, hwnd, None).0 as u32;
        post(hwnd, WM_NULL, 0, 0);
        let _ = DestroyMenu(menu);
        if cmd != 0 {
            on_command(hwnd, cmd);
        }
    }
}

pub fn on_command(hwnd: HWND, id: u32) {
    match id {
        CMD_OPEN => searchwin::show(),
        CMD_PAUSE => {
            let paused = app::shared().status.lock().unwrap().paused;
            app::dispatch(if paused { "index.resume" } else { "index.pause" }, serde_json::json!({}), |_| app::refresh_status());
        }
        CMD_ADD_FOLDER => {
            if let Some(path) = actions::pick_folder(hwnd, t(S::PickFolderTitle)) {
                app::add_folder(hwnd, path, |_| settingswin::refresh());
            }
        }
        CMD_WIZARD => wizard::show(),
        CMD_SETTINGS => settingswin::show(),
        CMD_DATA_FOLDER => app::open_data_folder(),
        CMD_QUIT => app::quit(),
        _ => {}
    }
}
