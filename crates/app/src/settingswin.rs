//! The settings window: native controls over the host's settings.
//!
//! ```text
//! Sources            [list: name | folder | documents]   [Add folder…] [Remove] [Rebuild]
//! Indexing           [x] OCR   [x] semantic search   [ ] pause indexing
//! General            hotkey [Alt+Space] [Apply]    title click [Show preview ▾]
//!                    language [Automatic ▾]    data sharing [Always allow ▾]
//! API and MCP keys   [list: kind | name | key | created]  [Remove]
//!                    name [....] [Create MCP key] [Create API key]
//!                    new key (shown once) [..............] [Copy]
//! Connect AI apps    Claude Desktop / Cursor / VS Code: status  [Connect] [Remove]
//! [Open data folder]  message                                      [Close]
//! ```
//!
//! Every read and change goes through the engine on the engine-ops worker
//! ([`app::engine_op`]); the window only fills controls with the results.
//! Its texts are in the UI language; changing the language reopens it.

use crate::app;
use crate::i18n::{S, t, tf};
use gy_integrate::{self as integrations, Client, Dirs, Outcome, Server, Status};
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
pub const ID_LANGUAGE: usize = 226;
pub const ID_SHARING: usize = 227;
pub const ID_KEYS: usize = 230;
pub const ID_KEY_REMOVE: usize = 231;
pub const ID_KEY_NAME: usize = 232;
pub const ID_KEY_MCP: usize = 233;
pub const ID_KEY_API: usize = 234;
pub const ID_SECRET: usize = 235;
pub const ID_SECRET_COPY: usize = 236;
pub const ID_ENDPOINT: usize = 237;
/// The list of AI apps (one row per `Client::ALL` entry) and the buttons
/// acting on its selected row.
pub const ID_CLIENTS: usize = 240;
pub const ID_CLIENT_CONNECT: usize = 241;
pub const ID_CLIENT_REMOVE: usize = 242;
pub const ID_DATA: usize = 260;
pub const ID_MESSAGE: usize = 261;
pub const ID_CLOSE: usize = 262;

const CLICK_ACTIONS: [(&str, S); 2] = [("show_preview", S::ClickPreview), ("open_file", S::ClickOpen)];
/// `general.language` values and their labels.
pub const LANGUAGES: [(&str, S); 3] = [("auto", S::LangAuto), ("en", S::LangEnglish), ("zh-CN", S::LangChinese)];
/// `general.data_sharing_control` values and their labels.
pub const SHARING: [(&str, S); 2] = [("always_allow", S::ShareAlways), ("ask_every_time", S::ShareAskEveryTime)];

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
    pub language: String,
    pub sharing: String,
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

fn select_row(list: HWND, i: usize) {
    let flags = LIST_VIEW_ITEM_STATE_FLAGS(LVIS_SELECTED.0 | LVIS_FOCUSED.0);
    let item = LVITEMW { stateMask: flags, state: flags, ..Default::default() };
    // SAFETY: plain list-view update with a local item.
    unsafe {
        SendMessageW(list, LVM_SETITEMSTATE, WPARAM(i), LPARAM(&item as *const _ as isize));
    }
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
        let hk_text = if app::shared().selftest { t(S::HotkeySelftest).to_string() } else { hk.unwrap_or_else(|| t(S::HotkeyActive).into()) };
        set_text(self.ctl(ID_HOTKEY_STATUS), &hk_text);
        let ci = CLICK_ACTIONS.iter().position(|(k, _)| *k == d.click).unwrap_or(0);
        let li = LANGUAGES.iter().position(|(k, _)| k.eq_ignore_ascii_case(&d.language)).unwrap_or(0);
        let si = SHARING.iter().position(|(k, _)| *k == d.sharing).unwrap_or(0);
        // SAFETY: plain combo-box updates.
        unsafe {
            SendMessageW(self.ctl(ID_CLICK), CB_SETCURSEL, WPARAM(ci), LPARAM(0));
            SendMessageW(self.ctl(ID_LANGUAGE), CB_SETCURSEL, WPARAM(li), LPARAM(0));
            SendMessageW(self.ctl(ID_SHARING), CB_SETCURSEL, WPARAM(si), LPARAM(0));
        }
        let rows: Vec<Vec<String>> = d.keys.iter().map(|(g, n, h, c)| vec![g.to_uppercase(), n.clone(), format!("{h}…"), c.clone()]).collect();
        fill_list(self.ctl(ID_KEYS), &rows);
        set_text(self.ctl(ID_ENDPOINT), &tf(S::Endpoint, &[&d.endpoint, &integrations::mcp_url(&d.endpoint)]));
        let selected = selected_row(self.ctl(ID_CLIENTS));
        let rows: Vec<Vec<String>> = Client::ALL.iter().zip(&d.clients).map(|(c, st)| vec![c.label().to_string(), describe(st)]).collect();
        fill_list(self.ctl(ID_CLIENTS), &rows);
        if let Some(i) = selected {
            select_row(self.ctl(ID_CLIENTS), i);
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
        language: e.settings.str("general.language"),
        sharing: e.settings.str("general.data_sharing_control"),
        keys,
        endpoint: e.api_endpoint(),
        clients: Client::ALL.iter().map(|c| integrations::status(*c, &dirs)).collect(),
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

/// A client's state in the UI's language.
fn describe(st: &Status) -> String {
    match st {
        Status::AppMissing => t(S::ClientMissing).into(),
        Status::NotConnected => t(S::ClientNotConnected).into(),
        Status::Connected => t(S::ClientConnected).into(),
        Status::Foreign => t(S::ClientForeign).into(),
        Status::Unreadable(e) => tf(S::ClientUnreadable, &[e]),
        Status::ByLink => t(S::ClientByLink).into(),
    }
}

fn connect(i: usize) {
    let client = Client::ALL[i];
    with(|s| s.message(&tf(S::MsgConnecting, &[&client.label()])));
    app::engine_op(
        move |e| -> Result<String, String> {
            let dirs = Dirs::from_env();
            match integrations::status(client, &dirs) {
                Status::AppMissing => return Err(tf(S::MsgAppMissing, &[&client.label()])),
                Status::Foreign => return Err(tf(S::MsgForeignEntry, &[&client.label()])),
                Status::Unreadable(err) => {
                    let path = client.config_path(&dirs).map(|p| p.display().to_string()).unwrap_or_default();
                    return Err(tf(S::MsgCannotRead, &[&path, &err]));
                }
                _ => {}
            }
            let exe = gy_exe();
            if client == Client::ClaudeDesktop && !exe.exists() {
                return Err(tf(S::MsgGyMissing, &[&exe.display()]));
            }
            let _ = e.keys.remove(Group::Mcp, client.id());
            let key = e.keys.add(Group::Mcp, client.id(), gy_host::now_rfc3339()).map_err(|e| e.to_string())?;
            let server = Server {
                gy_exe: exe,
                mcp_url: integrations::mcp_url(&e.api_endpoint()),
                key,
                gy_home: std::env::var("GY_HOME").ok().filter(|v| !v.is_empty()),
            };
            match integrations::connect(client, &dirs, &server) {
                Ok(Outcome::Written(_)) => Ok(tf(S::MsgConnected, &[&client.label(), &client.id()])),
                Ok(Outcome::OpenLink(link)) => {
                    crate::actions::open(&link);
                    Ok(tf(S::MsgLinkOpened, &[&client.label()]))
                }
                Err(err) => {
                    let _ = e.keys.remove(Group::Mcp, client.id());
                    Err(err)
                }
            }
        },
        |r| after(r.unwrap_or_else(|e| tf(S::MsgNotConnected, &[&e]))),
    );
}

fn disconnect(i: usize) {
    let client = Client::ALL[i];
    app::engine_op(
        move |e| -> Result<String, String> {
            let removed = integrations::disconnect(client, &Dirs::from_env())?;
            let _ = e.keys.remove(Group::Mcp, client.id());
            Ok(if removed { tf(S::MsgServerRemoved, &[&client.label()]) } else { tf(S::MsgNoServer, &[&client.label()]) })
        },
        |r| after(r.unwrap_or_else(|e| tf(S::MsgNotRemoved, &[&e]))),
    );
}

fn result_message(v: &Value, ok: &str) -> String {
    app::error_of(v).map_or_else(|| ok.to_string(), |e| tf(S::MsgFailed, &[&e]))
}

/// The value picked in a combo box of `(value, label)` choices.
fn combo_choice<'a>(combo: HWND, choices: &[(&'a str, S)]) -> Option<(&'a str, S)> {
    // SAFETY: plain combo-box query.
    let i = unsafe { SendMessageW(combo, CB_GETCURSEL, WPARAM(0), LPARAM(0)).0 };
    choices.get(usize::try_from(i).ok()?).copied()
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
            if let Some(path) = crate::actions::pick_folder(hwnd, t(S::PickFolderTitle)) {
                with(|s| s.message(t(S::MsgAdding)));
                app::add_folder(hwnd, path, |r| after(r.map_or_else(|e| tf(S::MsgNotAdded, &[&e]), |id| tf(S::MsgAdded, &[&id]))));
            }
        }
        ID_REMOVE => {
            let Some((sid, name, ..)) = selected_source() else {
                with(|s| s.message(t(S::MsgSelectSource)));
                return;
            };
            if !app::shared().selftest {
                let q = WStr::new(&tf(S::MsgConfirmRemove, &[&name]));
                // SAFETY: modal confirmation owned by this window.
                if unsafe { MessageBoxW(hwnd, q.pcwstr(), w!("gety-reimpl"), MB_OKCANCEL | MB_ICONQUESTION) } != IDOK {
                    return;
                }
            }
            app::dispatch("connector.remove", json!({"id": sid}), move |v| after(result_message(&v, &tf(S::MsgRemoved, &[&name]))));
        }
        ID_REBUILD => {
            let Some((sid, name, ..)) = selected_source() else {
                with(|s| s.message(t(S::MsgSelectSource)));
                return;
            };
            with(|s| s.message(&tf(S::MsgRebuilding, &[&name])));
            app::dispatch("connector.rebuild", json!({"id": sid}), move |v| after(result_message(&v, &tf(S::MsgRebuilt, &[&name]))));
        }
        ID_OCR | ID_SEMANTIC if code == BN_CLICKED => {
            let key = if id == ID_OCR { "general.ocr.enabled" } else { "general.semantic.enabled" };
            let on = checked(ctl(id));
            app::dispatch("config.set", json!({"key": key, "value": on.to_string()}), move |v| after(result_message(&v, &tf(S::MsgSaved, &[&key, &on]))));
        }
        ID_PAUSE if code == BN_CLICKED => {
            let on = checked(ctl(id));
            app::dispatch(if on { "index.pause" } else { "index.resume" }, json!({}), move |v| {
                after(result_message(&v, if on { t(S::MsgPaused) } else { t(S::MsgResumed) }))
            });
        }
        ID_HOTKEY_APPLY => {
            let text = text_of(ctl(ID_HOTKEY)).trim().to_string();
            if crate::model::parse_hotkey(&text).is_none() {
                set_text(ctl(ID_HOTKEY_STATUS), t(S::HotkeyNotAKey));
                return;
            }
            app::dispatch("config.set", json!({"key": "general.hotkey", "value": text}), move |v| {
                if let Some(e) = app::error_of(&v) {
                    after(tf(S::MsgFailed, &[&e]));
                    return;
                }
                let status = if app::shared().selftest {
                    t(S::HotkeySavedSelftest).to_string()
                } else {
                    match app::register_hotkey(&text) {
                        Ok(()) => t(S::HotkeyActive).into(),
                        Err(e) => e,
                    }
                };
                with(|s| set_text(s.ctl(ID_HOTKEY_STATUS), &status));
                after(tf(S::MsgHotkeySet, &[&text]));
            });
        }
        ID_CLICK if code == CBN_SELCHANGE => {
            let Some((value, label)) = combo_choice(ctl(ID_CLICK), &CLICK_ACTIONS) else { return };
            app::engine_op(
                move |e| e.settings.set_value("general.search_result_title_click_action", json!(value)),
                move |r| after(r.map_or_else(|e| tf(S::MsgFailed, &[&e]), |_| tf(S::MsgClickSet, &[&t(label)]))),
            );
        }
        ID_LANGUAGE if code == CBN_SELCHANGE => {
            let Some((value, label)) = combo_choice(ctl(ID_LANGUAGE), &LANGUAGES) else { return };
            if value.eq_ignore_ascii_case(&data.language) {
                return;
            }
            app::dispatch("config.set", json!({"key": "general.language", "value": value}), move |v| {
                if let Some(e) = app::error_of(&v) {
                    after(tf(S::MsgFailed, &[&e]));
                    return;
                }
                // Reopens this window in the new language (queued); the
                // message goes to the new window.
                app::apply_language(value);
                app::on_ui(move || after(tf(S::MsgLanguageSet, &[&t(label)])));
            });
        }
        ID_SHARING if code == CBN_SELCHANGE => {
            let Some((value, label)) = combo_choice(ctl(ID_SHARING), &SHARING) else { return };
            app::dispatch("config.set", json!({"key": "general.data_sharing_control", "value": value}), move |v| {
                after(result_message(&v, &tf(S::MsgSharingSet, &[&t(label)])))
            });
        }
        ID_KEY_MCP | ID_KEY_API => {
            let name = text_of(ctl(ID_KEY_NAME)).trim().to_string();
            let name = if name.is_empty() { "default".to_string() } else { name };
            let method = if id == ID_KEY_MCP { "mcp.add" } else { "api.add" };
            app::dispatch(method, json!({"name": name}), move |v| {
                if let Some(secret) = v["result"]["key"].as_str() {
                    with(|s| set_text(s.ctl(ID_SECRET), secret));
                }
                after(result_message(&v, t(S::MsgKeyCreated)));
            });
        }
        ID_KEY_REMOVE => {
            let Some((group, name, ..)) = selected_row(ctl(ID_KEYS)).and_then(|i| data.keys.get(i).cloned()) else {
                with(|s| s.message(t(S::MsgSelectKey)));
                return;
            };
            let method = if group == "mcp" { "mcp.remove" } else { "api.remove" };
            app::dispatch(method, json!({"name": name}), move |v| after(result_message(&v, &tf(S::MsgKeyRemoved, &[&group.to_uppercase(), &name]))));
        }
        ID_SECRET_COPY => {
            let secret = text_of(ctl(ID_SECRET));
            if !secret.is_empty() {
                crate::actions::copy_text(hwnd, &secret);
                with(|s| s.message(t(S::MsgKeyCopied)));
            }
        }
        ID_DATA => app::open_data_folder(),
        ID_CLOSE => close(),
        ID_CLIENT_CONNECT | ID_CLIENT_REMOVE => {
            let Some(i) = selected_row(ctl(ID_CLIENTS)).filter(|&i| i < Client::ALL.len()) else {
                with(|s| s.message(t(S::MsgSelectApp)));
                return;
            };
            if id == ID_CLIENT_CONNECT { connect(i) } else { disconnect(i) }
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
        WM_PRINTCLIENT => {
            crate::util::print_background(hwnd, HDC(wparam.0 as *mut _));
            LRESULT(0)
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
        app::report_error(HWND::default(), &tf(S::CannotOpenSettings, &[&e]));
        return;
    }
    refresh();
}

/// Close and open the window again (in a new language); no-op when closed.
pub fn reopen() {
    if hwnd().is_some() {
        close();
        show();
    }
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
        let (dpi, work) = crate::util::cursor_monitor();
        let scale = dpi as f32 / 96.0;
        let s = |v: i32| (v as f32 * scale) as i32;
        let (w, h) = (s(660), s(760));
        let x = work.left + ((work.right - work.left - w) / 2).max(0);
        let y = work.top + ((work.bottom - work.top - h) / 2).max(0);
        let title = WStr::new(t(S::SettingsTitle));
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            title.pcwstr(),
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
        let font = crate::util::ui_font(dpi, 9, FW_NORMAL.0 as i32);
        let bold = crate::util::ui_font(dpi, 10, FW_SEMIBOLD.0 as i32);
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

        let combo_style = WS_TABSTOP.0 | WS_VSCROLL.0 | CBS_DROPDOWNLIST as u32;
        let fill_combo = |combo: HWND, choices: &[(&str, S)]| {
            for (_, label) in choices {
                let l = WStr::new(t(*label));
                SendMessageW(combo, CB_ADDSTRING, WPARAM(0), LPARAM(l.pcwstr().0 as isize));
            }
        };

        // Compact enough for a 768-pixel-high work area at 100 % (and its
        // equivalent at higher scales): 724 px of client area.
        add(stat, t(S::SecSources), 0, 16, 12, 300, 20, 0, true);
        let sources = add(WC_LISTVIEWW, "", lv_style, 16, 36, 480, 90, ID_SOURCES, false);
        add_columns(sources, &[(t(S::ColName), 120), (t(S::ColFolder), 270), (t(S::ColDocuments), 80)], scale);
        add(button, t(S::BtnAddFolder), push, 508, 36, 128, 26, ID_ADD, false);
        add(button, t(S::BtnRemove), push, 508, 66, 128, 26, ID_REMOVE, false);
        add(button, t(S::BtnRebuild), push, 508, 96, 128, 26, ID_REBUILD, false);

        add(stat, t(S::SecIndexing), 0, 16, 136, 300, 20, 0, true);
        add(button, t(S::ChkOcr), check, 16, 158, 480, 22, ID_OCR, false);
        add(button, t(S::ChkSemantic), check, 16, 180, 480, 22, ID_SEMANTIC, false);
        add(button, t(S::ChkPause), check, 16, 202, 480, 22, ID_PAUSE, false);

        // Search window and app-wide choices: one label column.
        add(stat, t(S::SecGeneral), 0, 16, 232, 300, 20, 0, true);
        add(stat, t(S::LblHotkey), 0, 16, 259, 160, 20, 0, false);
        add(edit, "", WS_TABSTOP.0 | ES_AUTOHSCROLL as u32, 180, 256, 170, 24, ID_HOTKEY, false);
        add(button, t(S::BtnApply), push, 358, 255, 80, 26, ID_HOTKEY_APPLY, false);
        add(stat, "", 0, 446, 259, 190, 20, ID_HOTKEY_STATUS, false);
        add(stat, t(S::LblClick), 0, 16, 291, 160, 20, 0, false);
        let combo = add(w!("COMBOBOX"), "", combo_style, 180, 287, 258, 200, ID_CLICK, false);
        fill_combo(combo, &CLICK_ACTIONS);
        add(stat, t(S::LblLanguage), 0, 16, 322, 160, 20, 0, false);
        let combo = add(w!("COMBOBOX"), "", combo_style, 180, 318, 258, 200, ID_LANGUAGE, false);
        fill_combo(combo, &LANGUAGES);
        add(stat, t(S::LblSharing), 0, 16, 353, 160, 20, 0, false);
        let combo = add(w!("COMBOBOX"), "", combo_style, 180, 349, 258, 200, ID_SHARING, false);
        fill_combo(combo, &SHARING);

        add(stat, t(S::SecKeys), 0, 16, 384, 300, 20, 0, true);
        add(stat, "", 0, 16, 406, 620, 18, ID_ENDPOINT, false);
        let keys = add(WC_LISTVIEWW, "", lv_style, 16, 426, 480, 64, ID_KEYS, false);
        add_columns(keys, &[(t(S::ColKind), 50), (t(S::ColName), 140), (t(S::ColKey), 110), (t(S::ColCreated), 170)], scale);
        add(button, t(S::BtnRemoveKey), push, 508, 426, 128, 26, ID_KEY_REMOVE, false);
        add(stat, t(S::LblKeyName), 0, 16, 503, 50, 20, 0, false);
        add(edit, "", WS_TABSTOP.0 | ES_AUTOHSCROLL as u32, 70, 500, 166, 24, ID_KEY_NAME, false);
        add(button, t(S::BtnCreateMcp), push, 244, 499, 124, 26, ID_KEY_MCP, false);
        add(button, t(S::BtnCreateApi), push, 372, 499, 124, 26, ID_KEY_API, false);
        add(stat, t(S::LblNewKey), 0, 16, 535, 160, 20, 0, false);
        add(edit, "", WS_TABSTOP.0 | (ES_AUTOHSCROLL | ES_READONLY) as u32, 180, 532, 316, 24, ID_SECRET, false);
        add(button, t(S::BtnCopy), push, 508, 531, 128, 26, ID_SECRET_COPY, false);

        add(stat, t(S::SecConnect), 0, 16, 568, 300, 20, 0, true);
        let apps = add(WC_LISTVIEWW, "", lv_style, 16, 590, 480, 88, ID_CLIENTS, false);
        add_columns(apps, &[(t(S::ColApp), 150), (t(S::ColState), 300)], scale);
        add(button, t(S::BtnConnect), push, 508, 590, 128, 26, ID_CLIENT_CONNECT, false);
        add(button, t(S::BtnRemove), push, 508, 620, 128, 26, ID_CLIENT_REMOVE, false);

        add(button, t(S::BtnDataFolder), push, 16, 686, 140, 28, ID_DATA, false);
        add(stat, "", 0, 164, 688, 380, 34, ID_MESSAGE, false);
        add(button, t(S::BtnClose), push, 556, 686, 80, 28, ID_CLOSE, false);

        // The client area must hold the last row: grow the window if needed.
        let mut rc = RECT { left: 0, top: 0, right: s(652), bottom: s(724) };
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
/// Select the row of an AI app in the list (self-test).
pub fn select_client(client: Client) {
    if let (Some(list), Some(i)) = (control(ID_CLIENTS), Client::ALL.iter().position(|c| *c == client)) {
        select_row(list, i);
    }
}

pub fn data() -> Option<Data> {
    with(|s| s.data.clone())
}

/// Text of a control (self-test).
pub fn control_text(id: usize) -> String {
    control(id).map(text_of).unwrap_or_default()
}
