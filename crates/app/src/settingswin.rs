//! The settings window: native controls over the host's settings.
//!
//! ```text
//! Sources            [list: name | folder | documents]   [Add folder…] [Remove] [Rebuild]
//! Indexing           [x] OCR   [x] semantic search   [ ] pause indexing
//! Search window      hotkey [Alt+Space] [Apply]    title click [Show preview ▾]
//! API and MCP keys   [list: kind | name | key | created]  [Remove]
//!                    name [....] [Create MCP key] [Create API key]
//!                    new key (shown once) [..............] [Copy]
//! Connect AI apps    Claude Desktop / Cursor / VS Code: status  [Connect] [Remove]
//! [Open data folder]  message                                      [Close]
//! ```
//!
//! Every read and change goes through the engine on the engine-ops worker
//! ([`app::engine_op`]); the window only fills controls with the results.

use crate::app;
use crate::integrations::{self, Client, Dirs, Server, Status};
use crate::util::{WStr, from_wide, hwnd_of, post};
use gy_host::keys::Group;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicIsize, Ordering};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::*;
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::Input::KeyboardAndMouse::EnableWindow;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{PCWSTR, w};

const CLASS: PCWSTR = w!("GetyReimplSettings");
const WM_ST_STATUS: u32 = WM_APP + 40;

pub const ID_SOURCES: usize = 200;
pub const ID_ADD: usize = 201;
pub const ID_REMOVE: usize = 202;
pub const ID_REBUILD: usize = 203;
pub const ID_OCR: usize = 210;
pub const ID_SEMANTIC: usize = 211;
pub const ID_PAUSE: usize = 212;
pub const ID_HOTKEY: usize = 220;
pub const ID_HOTKEY_APPLY: usize = 221;
pub const ID_HOTKEY_STATUS: usize = 222;
pub const ID_CLICK: usize = 225;
pub const ID_KEYS: usize = 230;
pub const ID_KEY_REMOVE: usize = 231;
pub const ID_KEY_NAME: usize = 232;
pub const ID_KEY_MCP: usize = 233;
pub const ID_KEY_API: usize = 234;
pub const ID_SECRET: usize = 235;
pub const ID_SECRET_COPY: usize = 236;
pub const ID_ENDPOINT: usize = 237;
/// Per client `i`: status text `ID_CLIENT + 3i`, Connect `+1`, Remove `+2`.
pub const ID_CLIENT: usize = 240;
pub const ID_DATA: usize = 260;
pub const ID_MESSAGE: usize = 261;
pub const ID_CLOSE: usize = 262;

const CLICK_ACTIONS: [(&str, &str); 2] = [("show_preview", "Show the preview"), ("open_file", "Open the file")];

/// What the window shows, read on the engine-ops worker.
#[derive(Clone, Debug, Default)]
pub struct Data {
    /// `(id, name, path, documents)`.
    pub sources: Vec<(String, String, String, u64)>,
    pub ocr: bool,
    pub semantic: bool,
    pub paused: bool,
    pub hotkey: String,
    pub click: String,
    /// `(group, name, hint, created)`.
    pub keys: Vec<(String, String, String, String)>,
    pub endpoint: String,
    pub clients: Vec<Status>,
}

struct State {
    hwnd: HWND,
    font: HFONT,
    bold: HFONT,
    controls: HashMap<usize, HWND>,
    data: Data,
    /// Filling controls: ignore their change notifications.
    filling: bool,
}

thread_local! {
    static ST: RefCell<Option<State>> = const { RefCell::new(None) };
}

static HWND_ST: AtomicIsize = AtomicIsize::new(0);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    ST.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.as_mut().map(f)))
}

fn text_of(h: HWND) -> String {
    // SAFETY: buffer sized from the control's own length.
    unsafe {
        let n = GetWindowTextLengthW(h).max(0) as usize;
        let mut buf = vec![0u16; n + 1];
        GetWindowTextW(h, &mut buf);
        from_wide(&buf)
    }
}

fn set_text(h: HWND, t: &str) {
    let w = WStr::new(t);
    // SAFETY: plain control update.
    unsafe {
        let _ = SetWindowTextW(h, w.pcwstr());
    }
}

fn checked(h: HWND) -> bool {
    // SAFETY: plain query.
    unsafe { SendMessageW(h, BM_GETCHECK, WPARAM(0), LPARAM(0)).0 == BST_CHECKED.0 as isize }
}

fn set_checked(h: HWND, on: bool) {
    // SAFETY: plain update.
    unsafe {
        SendMessageW(h, BM_SETCHECK, WPARAM(on as usize), LPARAM(0));
    }
}

fn selected_row(list: HWND) -> Option<usize> {
    // SAFETY: plain list-view query.
    let i = unsafe { SendMessageW(list, LVM_GETNEXTITEM, WPARAM(usize::MAX), LPARAM(LVNI_SELECTED as isize)).0 };
    (i >= 0).then_some(i as usize)
}

fn fill_list(list: HWND, rows: &[Vec<String>]) {
    // SAFETY: list-view updates; every string buffer outlives its call.
    unsafe {
        SendMessageW(list, LVM_DELETEALLITEMS, WPARAM(0), LPARAM(0));
        for (r, cols) in rows.iter().enumerate() {
            for (c, text) in cols.iter().enumerate() {
                let mut t = crate::util::wide(text);
                let item = LVITEMW { mask: LVIF_TEXT, iItem: r as i32, iSubItem: c as i32, pszText: windows::core::PWSTR(t.as_mut_ptr()), ..Default::default() };
                let msg = if c == 0 { LVM_INSERTITEMW } else { LVM_SETITEMTEXTW };
                let wp = if c == 0 { 0 } else { r };
                SendMessageW(list, msg, WPARAM(wp), LPARAM(&item as *const _ as isize));
            }
        }
    }
}

fn add_columns(list: HWND, cols: &[(&str, i32)], scale: f32) {
    // SAFETY: list-view setup; the strings outlive each call.
    unsafe {
        SendMessageW(list, LVM_SETEXTENDEDLISTVIEWSTYLE, WPARAM(0), LPARAM((LVS_EX_FULLROWSELECT | LVS_EX_DOUBLEBUFFER) as isize));
        for (i, (name, width)) in cols.iter().enumerate() {
            let mut t = crate::util::wide(name);
            let col = LVCOLUMNW { mask: LVCF_TEXT | LVCF_WIDTH, cx: (*width as f32 * scale) as i32, pszText: windows::core::PWSTR(t.as_mut_ptr()), ..Default::default() };
            SendMessageW(list, LVM_INSERTCOLUMNW, WPARAM(i), LPARAM(&col as *const _ as isize));
        }
    }
}

impl State {
    fn ctl(&self, id: usize) -> HWND {
        self.controls.get(&id).copied().unwrap_or_default()
    }

    fn message(&self, text: &str) {
        set_text(self.ctl(ID_MESSAGE), text);
    }

    fn fill(&mut self, d: Data) {
        self.filling = true;
        let rows: Vec<Vec<String>> = d.sources.iter().map(|(_, n, p, docs)| vec![n.clone(), p.clone(), crate::model::group_digits(*docs)]).collect();
        fill_list(self.ctl(ID_SOURCES), &rows);
        set_checked(self.ctl(ID_OCR), d.ocr);
        set_checked(self.ctl(ID_SEMANTIC), d.semantic);
        set_checked(self.ctl(ID_PAUSE), d.paused);
        if text_of(self.ctl(ID_HOTKEY)).is_empty() {
            set_text(self.ctl(ID_HOTKEY), &d.hotkey);
        }
        let hk = app::shared().hotkey_error.lock().unwrap().clone();
        let hk_text = if app::shared().selftest { "not registered (self-test)".to_string() } else { hk.unwrap_or_else(|| "active".into()) };
        set_text(self.ctl(ID_HOTKEY_STATUS), &hk_text);
        let ci = CLICK_ACTIONS.iter().position(|(k, _)| *k == d.click).unwrap_or(0);
        // SAFETY: plain combo-box update.
        unsafe {
            SendMessageW(self.ctl(ID_CLICK), CB_SETCURSEL, WPARAM(ci), LPARAM(0));
        }
        let rows: Vec<Vec<String>> = d.keys.iter().map(|(g, n, h, c)| vec![g.to_uppercase(), n.clone(), format!("{h}…"), c.clone()]).collect();
        fill_list(self.ctl(ID_KEYS), &rows);
        set_text(self.ctl(ID_ENDPOINT), &format!("Endpoint: {}   MCP: {}", d.endpoint, integrations::mcp_url(&d.endpoint)));
        for (i, st) in d.clients.iter().enumerate() {
            set_text(self.ctl(ID_CLIENT + 3 * i), &st.describe());
            // SAFETY: plain control state updates.
            unsafe {
                let _ = EnableWindow(self.ctl(ID_CLIENT + 3 * i + 1), *st != Status::AppMissing && *st != Status::Foreign);
                let _ = EnableWindow(self.ctl(ID_CLIENT + 3 * i + 2), *st == Status::Connected);
            }
        }
        self.data = d;
        self.filling = false;
    }
}

fn gy_exe() -> std::path::PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("gy.exe"))).unwrap_or_else(|| "gy.exe".into())
}

/// Read everything the window shows (engine-ops worker).
fn load(e: &std::sync::Arc<gy_host::Engine>) -> Data {
    let dirs = Dirs::from_env();
    let sources = match e.dispatch(&json!({"method": "connector.list"}))["result"].as_array() {
        Some(list) => list
            .iter()
            .map(|c| {
                let s = |k: &str| c[k].as_str().unwrap_or("").to_string();
                (s("id"), s("name"), s("path"), c["documents"].as_u64().unwrap_or(0))
            })
            .collect(),
        None => Vec::new(),
    };
    let mut keys = Vec::new();
    for g in [Group::Mcp, Group::Api] {
        for k in e.keys.list(g) {
            keys.push((if g == Group::Mcp { "mcp" } else { "api" }.to_string(), k.name, k.hint, k.created_at));
        }
    }
    Data {
        sources,
        ocr: e.settings.bool("general.ocr.enabled"),
        semantic: e.settings.bool("general.semantic.enabled"),
        paused: e.paused.load(Ordering::SeqCst),
        hotkey: e.settings.str("general.hotkey"),
        click: e.settings.str("general.search_result_title_click_action"),
        keys,
        endpoint: e.api_endpoint(),
        clients: Client::ALL.iter().map(|c| c.config_path(&dirs).map_or(Status::AppMissing, |p| integrations::status(*c, &p))).collect(),
    }
}

/// Reload the window's data (no-op when it is closed).
pub fn refresh() {
    if with(|_| ()).is_none() {
        return;
    }
    app::engine_op(load, |d| {
        with(|s| s.fill(d));
    });
}

/// The host status changed (from the status thread).
pub fn notify_status() {
    post(hwnd_of(HWND_ST.load(Ordering::SeqCst)), WM_ST_STATUS, 0, 0);
}

fn after(msg: String) {
    with(|s| s.message(&msg));
    app::refresh_status();
    refresh();
}

fn connect(i: usize) {
    let client = Client::ALL[i];
    with(|s| s.message(&format!("Connecting {}…", client.label())));
    app::engine_op(
        move |e| -> Result<String, String> {
            let path = client.config_path(&Dirs::from_env()).ok_or("the configuration folder is unknown")?;
            match integrations::status(client, &path) {
                Status::AppMissing => return Err(format!("{} is not installed", client.label())),
                Status::Foreign => return Err(format!("{} already has a \"gety\" server that gety-reimpl did not write", client.label())),
                Status::Unreadable(err) => return Err(format!("cannot read {}: {err}", path.display())),
                _ => {}
            }
            let exe = gy_exe();
            if client == Client::ClaudeDesktop && !exe.exists() {
                return Err(format!("{} is missing (Claude Desktop starts it as the MCP bridge)", exe.display()));
            }
            let _ = e.keys.remove(Group::Mcp, client.id());
            let key = e.keys.add(Group::Mcp, client.id(), gy_host::now_rfc3339()).map_err(|e| e.to_string())?;
            let server = Server {
                gy_exe: exe,
                mcp_url: integrations::mcp_url(&e.api_endpoint()),
                key,
                gy_home: std::env::var("GY_HOME").ok().filter(|v| !v.is_empty()),
            };
            if let Err(err) = integrations::connect(client, &path, &server) {
                let _ = e.keys.remove(Group::Mcp, client.id());
                return Err(err);
            }
            Ok(format!("{} connected (key \"{}\"). Restart it to load the gety server.", client.label(), client.id()))
        },
        |r| after(r.unwrap_or_else(|e| format!("Not connected: {e}"))),
    );
}

fn disconnect(i: usize) {
    let client = Client::ALL[i];
    app::engine_op(
        move |e| -> Result<String, String> {
            let path = client.config_path(&Dirs::from_env()).ok_or("the configuration folder is unknown")?;
            let removed = integrations::disconnect(client, &path)?;
            let _ = e.keys.remove(Group::Mcp, client.id());
            Ok(if removed { format!("Removed the gety server from {}.", client.label()) } else { format!("{} had no gety server.", client.label()) })
        },
        |r| after(r.unwrap_or_else(|e| format!("Not removed: {e}"))),
    );
}

fn result_message(v: &Value, ok: &str) -> String {
    app::error_of(v).map_or_else(|| ok.to_string(), |e| format!("Failed: {e}"))
}

fn on_command(hwnd: HWND, id: usize, code: u32) {
    let Some((filling, data)) = with(|s| (s.filling, s.data.clone())) else { return };
    if filling {
        return;
    }
    let ctl = |id: usize| with(|s| s.ctl(id)).unwrap_or_default();
    let selected_source = || selected_row(ctl(ID_SOURCES)).and_then(|i| data.sources.get(i).cloned());
    match id {
        ID_ADD => {
            if let Some(path) = crate::actions::pick_folder(hwnd, "Add a folder to search") {
                with(|s| s.message("Adding the folder…"));
                app::add_folder(hwnd, path, |r| after(r.map_or_else(|e| format!("Not added: {e}"), |id| format!("Added source {id}; indexing in the background."))));
            }
        }
        ID_REMOVE => {
            let Some((sid, name, ..)) = selected_source() else {
                with(|s| s.message("Select a source first."));
                return;
            };
            if !app::shared().selftest {
                let t = WStr::new(&format!("Remove \"{name}\" from the index? The files stay on disk."));
                // SAFETY: modal confirmation owned by this window.
                if unsafe { MessageBoxW(hwnd, t.pcwstr(), w!("gety-reimpl"), MB_OKCANCEL | MB_ICONQUESTION) } != IDOK {
                    return;
                }
            }
            app::dispatch("connector.remove", json!({"id": sid}), move |v| after(result_message(&v, &format!("Removed {name}."))));
        }
        ID_REBUILD => {
            let Some((sid, name, ..)) = selected_source() else {
                with(|s| s.message("Select a source first."));
                return;
            };
            with(|s| s.message(&format!("Rebuilding {name}…")));
            app::dispatch("connector.rebuild", json!({"id": sid}), move |v| after(result_message(&v, &format!("Rebuilt {name}."))));
        }
        ID_OCR | ID_SEMANTIC if code == BN_CLICKED => {
            let key = if id == ID_OCR { "general.ocr.enabled" } else { "general.semantic.enabled" };
            let on = checked(ctl(id));
            app::dispatch("config.set", json!({"key": key, "value": on.to_string()}), move |v| after(result_message(&v, &format!("{key} = {on}"))));
        }
        ID_PAUSE if code == BN_CLICKED => {
            let on = checked(ctl(id));
            app::dispatch(if on { "index.pause" } else { "index.resume" }, json!({}), move |v| {
                after(result_message(&v, if on { "Indexing paused." } else { "Indexing resumed." }))
            });
        }
        ID_HOTKEY_APPLY => {
            let text = text_of(ctl(ID_HOTKEY)).trim().to_string();
            if crate::model::parse_hotkey(&text).is_none() {
                set_text(ctl(ID_HOTKEY_STATUS), "not a hotkey (try Alt+Space)");
                return;
            }
            app::dispatch("config.set", json!({"key": "general.hotkey", "value": text}), move |v| {
                if let Some(e) = app::error_of(&v) {
                    after(format!("Failed: {e}"));
                    return;
                }
                let status = if app::shared().selftest {
                    "saved (not registered in self-test)".to_string()
                } else {
                    match app::register_hotkey(&text) {
                        Ok(()) => "active".into(),
                        Err(e) => e,
                    }
                };
                with(|s| set_text(s.ctl(ID_HOTKEY_STATUS), &status));
                after(format!("Hotkey set to {text}."));
            });
        }
        ID_CLICK if code == CBN_SELCHANGE => {
            // SAFETY: plain combo-box query.
            let i = unsafe { SendMessageW(ctl(ID_CLICK), CB_GETCURSEL, WPARAM(0), LPARAM(0)).0 };
            let Some((value, label)) = CLICK_ACTIONS.get(i.max(0) as usize).copied() else { return };
            app::engine_op(
                move |e| e.settings.set_value("general.search_result_title_click_action", json!(value)),
                move |r| after(r.map_or_else(|e| format!("Failed: {e}"), |_| format!("Clicking a result title: {label}."))),
            );
        }
        ID_KEY_MCP | ID_KEY_API => {
            let name = text_of(ctl(ID_KEY_NAME)).trim().to_string();
            let name = if name.is_empty() { "default".to_string() } else { name };
            let method = if id == ID_KEY_MCP { "mcp.add" } else { "api.add" };
            app::dispatch(method, json!({"name": name}), move |v| {
                if let Some(secret) = v["result"]["key"].as_str() {
                    with(|s| set_text(s.ctl(ID_SECRET), secret));
                }
                after(result_message(&v, "Key created. Copy it now: it is shown only once."));
            });
        }
        ID_KEY_REMOVE => {
            let Some((group, name, ..)) = selected_row(ctl(ID_KEYS)).and_then(|i| data.keys.get(i).cloned()) else {
                with(|s| s.message("Select a key first."));
                return;
            };
            let method = if group == "mcp" { "mcp.remove" } else { "api.remove" };
            app::dispatch(method, json!({"name": name}), move |v| after(result_message(&v, &format!("Removed the {group} key \"{name}\"."))));
        }
        ID_SECRET_COPY => {
            let secret = text_of(ctl(ID_SECRET));
            if !secret.is_empty() {
                crate::actions::copy_text(hwnd, &secret);
                with(|s| s.message("Key copied to the clipboard."));
            }
        }
        ID_DATA => app::open_data_folder(),
        ID_CLOSE => close(),
        _ if (ID_CLIENT..ID_CLIENT + 9).contains(&id) => {
            let (i, which) = ((id - ID_CLIENT) / 3, (id - ID_CLIENT) % 3);
            match which {
                1 => connect(i),
                2 => disconnect(i),
                _ => {}
            }
        }
        _ => {}
    }
}

unsafe extern "system" fn proc_(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_COMMAND => {
            on_command(hwnd, wparam.0 & 0xFFFF, (wparam.0 >> 16) as u32);
            LRESULT(0)
        }
        WM_ST_STATUS => {
            refresh();
            LRESULT(0)
        }
        WM_CTLCOLORSTATIC => {
            // Static labels and check boxes on the window background.
            // SAFETY: the DC handed to us; the stock brush needs no cleanup.
            unsafe {
                SetBkMode(HDC(wparam.0 as *mut _), TRANSPARENT);
                LRESULT(GetSysColorBrush(COLOR_WINDOW).0 as isize)
            }
        }
        WM_CLOSE => {
            close();
            LRESULT(0)
        }
        WM_DESTROY => {
            HWND_ST.store(0, Ordering::SeqCst);
            ST.with(|s| {
                if let Ok(mut g) = s.try_borrow_mut()
                    && let Some(st) = g.take()
                {
                    // SAFETY: our own fonts, no longer selected anywhere.
                    unsafe {
                        let _ = DeleteObject(st.font);
                        let _ = DeleteObject(st.bold);
                    }
                }
            });
            LRESULT(0)
        }
        // SAFETY: default handling.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn make_font(dpi: u32, points: i32, weight: i32) -> HFONT {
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
            w!("Segoe UI"),
        )
    }
}

/// Open the window (or bring it forward).
pub fn show() {
    let existing = hwnd_of(HWND_ST.load(Ordering::SeqCst));
    // SAFETY: plain queries / activation of our own window.
    unsafe {
        if !existing.0.is_null() && IsWindow(existing).as_bool() {
            let _ = ShowWindow(existing, SW_SHOWNORMAL);
            let _ = SetForegroundWindow(existing);
            return;
        }
    }
    if let Err(e) = create() {
        app::report_error(HWND::default(), &format!("Cannot open the settings: {e}"));
        return;
    }
    refresh();
}

fn create() -> windows::core::Result<()> {
    // SAFETY: class registration, window and control creation for this
    // module's procedure; every string buffer outlives its call.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(proc_),
            hInstance: instance.into(),
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            hIcon: crate::tray::app_icon(),
            hbrBackground: HBRUSH((COLOR_WINDOW.0 + 1) as isize as *mut _),
            lpszClassName: CLASS,
            ..Default::default()
        };
        RegisterClassExW(&wc);
        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let mon = MonitorFromPoint(pt, MONITOR_DEFAULTTOPRIMARY);
        let (mut dpi, mut dy) = (96u32, 96u32);
        let _ = GetDpiForMonitor(mon, MDT_EFFECTIVE_DPI, &mut dpi, &mut dy);
        let scale = dpi.max(96) as f32 / 96.0;
        let s = |v: i32| (v as f32 * scale) as i32;
        let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
        let _ = GetMonitorInfoW(mon, &mut mi);
        let (w, h) = (s(660), s(760));
        let x = mi.rcWork.left + ((mi.rcWork.right - mi.rcWork.left - w) / 2).max(0);
        let y = mi.rcWork.top + ((mi.rcWork.bottom - mi.rcWork.top - h) / 2).max(0);
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("gety-reimpl settings"),
            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
            x,
            y,
            w,
            h,
            None,
            None,
            instance,
            None,
        )?;
        HWND_ST.store(hwnd.0 as isize, Ordering::SeqCst);
        let font = make_font(dpi, 9, FW_NORMAL.0 as i32);
        let bold = make_font(dpi, 10, FW_SEMIBOLD.0 as i32);
        let mut controls = HashMap::new();
        let button = w!("BUTTON");
        let stat = w!("STATIC");
        let edit = w!("EDIT");
        let mut add = |class: PCWSTR, text: &str, style: u32, x: i32, y: i32, cw: i32, ch: i32, id: usize, heading: bool| -> HWND {
            let t = WStr::new(text);
            let framed = class.0 == WC_LISTVIEWW.0 || class.0 == edit.0;
            let ex = if framed { WS_EX_CLIENTEDGE } else { WINDOW_EX_STYLE(0) };
            let c = CreateWindowExW(ex, class, t.pcwstr(), WS_CHILD | WS_VISIBLE | WINDOW_STYLE(style), s(x), s(y), s(cw), s(ch), hwnd, HMENU(id as *mut _), instance, None)
                .unwrap_or_default();
            SendMessageW(c, WM_SETFONT, WPARAM(if heading { bold.0 } else { font.0 } as usize), LPARAM(1));
            if id != 0 {
                controls.insert(id, c);
            }
            c
        };
        let push = (WS_TABSTOP.0) | BS_PUSHBUTTON as u32;
        let check = (WS_TABSTOP.0) | BS_AUTOCHECKBOX as u32;
        let lv_style = WS_TABSTOP.0 | LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS | LVS_NOSORTHEADER;

        add(stat, "Sources", 0, 16, 12, 300, 20, 0, true);
        let sources = add(WC_LISTVIEWW, "", lv_style, 16, 36, 480, 112, ID_SOURCES, false);
        add_columns(sources, &[("Name", 120), ("Folder", 270), ("Documents", 80)], scale);
        add(button, "Add folder…", push, 508, 36, 128, 28, ID_ADD, false);
        add(button, "Remove", push, 508, 70, 128, 28, ID_REMOVE, false);
        add(button, "Rebuild", push, 508, 104, 128, 28, ID_REBUILD, false);

        add(stat, "Indexing", 0, 16, 160, 300, 20, 0, true);
        add(button, "Recognise text in images and scanned pages (OCR)", check, 16, 184, 480, 22, ID_OCR, false);
        add(button, "Semantic search (find documents by meaning)", check, 16, 208, 480, 22, ID_SEMANTIC, false);
        add(button, "Pause indexing", check, 16, 232, 480, 22, ID_PAUSE, false);

        add(stat, "Search window", 0, 16, 266, 300, 20, 0, true);
        add(stat, "Hotkey:", 0, 16, 293, 150, 20, 0, false);
        add(edit, "", WS_TABSTOP.0 | ES_AUTOHSCROLL as u32, 170, 290, 170, 24, ID_HOTKEY, false);
        add(button, "Apply", push, 348, 289, 80, 26, ID_HOTKEY_APPLY, false);
        add(stat, "", 0, 436, 293, 200, 20, ID_HOTKEY_STATUS, false);
        add(stat, "Clicking a result title:", 0, 16, 325, 150, 20, 0, false);
        let combo = add(w!("COMBOBOX"), "", WS_TABSTOP.0 | CBS_DROPDOWNLIST as u32, 170, 321, 258, 200, ID_CLICK, false);
        for (_, label) in CLICK_ACTIONS {
            let t = WStr::new(label);
            SendMessageW(combo, CB_ADDSTRING, WPARAM(0), LPARAM(t.pcwstr().0 as isize));
        }

        add(stat, "API and MCP keys", 0, 16, 360, 300, 20, 0, true);
        add(stat, "", 0, 16, 382, 620, 18, ID_ENDPOINT, false);
        let keys = add(WC_LISTVIEWW, "", lv_style, 16, 402, 480, 96, ID_KEYS, false);
        add_columns(keys, &[("Kind", 50), ("Name", 140), ("Key", 110), ("Created", 170)], scale);
        add(button, "Remove key", push, 508, 402, 128, 28, ID_KEY_REMOVE, false);
        add(stat, "Name:", 0, 16, 511, 50, 20, 0, false);
        add(edit, "", WS_TABSTOP.0 | ES_AUTOHSCROLL as u32, 70, 508, 166, 24, ID_KEY_NAME, false);
        add(button, "Create MCP key", push, 244, 507, 124, 26, ID_KEY_MCP, false);
        add(button, "Create API key", push, 372, 507, 124, 26, ID_KEY_API, false);
        add(stat, "A new key is shown here once:", 0, 16, 540, 300, 18, 0, false);
        add(edit, "", WS_TABSTOP.0 | (ES_AUTOHSCROLL | ES_READONLY) as u32, 16, 560, 480, 24, ID_SECRET, false);
        add(button, "Copy", push, 508, 559, 128, 26, ID_SECRET_COPY, false);

        add(stat, "Connect AI apps", 0, 16, 596, 300, 20, 0, true);
        for (i, c) in Client::ALL.iter().enumerate() {
            let y = 620 + i as i32 * 30;
            add(stat, c.label(), 0, 16, y + 4, 120, 20, 0, false);
            add(stat, "…", 0, 140, y + 4, 356, 20, ID_CLIENT + 3 * i, false);
            add(button, "Connect", push, 508, y, 62, 26, ID_CLIENT + 3 * i + 1, false);
            add(button, "Remove", push, 574, y, 62, 26, ID_CLIENT + 3 * i + 2, false);
        }

        add(button, "Open data folder", push, 16, 716 - 4, 140, 28, ID_DATA, false);
        add(stat, "", 0, 164, 718 - 4, 380, 36, ID_MESSAGE, false);
        add(button, "Close", push, 556, 716 - 4, 80, 28, ID_CLOSE, false);

        // The client area must hold the last row: grow the window if needed.
        let mut rc = RECT { left: 0, top: 0, right: s(652), bottom: s(752) };
        let _ = AdjustWindowRectEx(&mut rc, WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX, false, WINDOW_EX_STYLE(0));
        let _ = SetWindowPos(hwnd, None, 0, 0, rc.right - rc.left, rc.bottom - rc.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);

        ST.with(|st| *st.borrow_mut() = Some(State { hwnd, font, bold, controls, data: Data::default(), filling: false }));
        let _ = ShowWindow(hwnd, SW_SHOWNORMAL);
        let _ = SetForegroundWindow(hwnd);
    }
    Ok(())
}

/// Close the window (if open).
pub fn close() {
    let h = with(|s| s.hwnd);
    if let Some(h) = h {
        // SAFETY: destroying our own window.
        unsafe {
            let _ = DestroyWindow(h);
        }
    }
}

/// The settings window and its controls (self-test).
pub fn control(id: usize) -> Option<HWND> {
    with(|s| s.ctl(id))
}

pub fn hwnd() -> Option<HWND> {
    with(|s| s.hwnd)
}

/// The data on display (self-test).
pub fn data() -> Option<Data> {
    with(|s| s.data.clone())
}

/// Text of a control (self-test).
pub fn control_text(id: usize) -> String {
    control(id).map(text_of).unwrap_or_default()
}
