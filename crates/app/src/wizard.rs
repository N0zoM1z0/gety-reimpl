//! The scope wizard, "Choose what to index": offered on the first launch
//! of a profile without sources and from the tray menu.
//!
//! ```text
//! Choose what to index
//! gety-reimpl finds documents in the places you pick …
//! Folders                                              [Add folder…]
//! [x] Documents   C:\Users\me\Documents
//! [x] Desktop     C:\Users\me\Desktop
//! [x] Downloads   C:\Users\me\Downloads
//! [ ] Pictures    C:\Users\me\Pictures
//! Whole drives (everything on the drive; …)
//! [ ] Windows (C:) · 476 GB   C:\
//! message                                              [Skip] [Index]
//! ```
//!
//! "Index" adds the ticked places through the engine (`connector.add`, one
//! after the other) without overlaps (a folder on a ticked drive is left
//! to the drive). Index, Skip or closing the window answers the wizard for
//! good (`app-state.json`); the tray entry opens it again any time. The
//! candidate places are the user's known folders (`SHGetKnownFolderPath`)
//! and fixed drives; self-tests and screenshots supply their own.

use crate::app;
use crate::i18n::{S, t, tf};
use crate::scope::{self, Candidate, Kind};
use crate::util::{self, WStr, hwnd_of};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicIsize, Ordering};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::*;
use windows::Win32::UI::Input::KeyboardAndMouse::EnableWindow;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{PCWSTR, w};

const CLASS: PCWSTR = w!("GetyReimplWizard");
pub const ID_HEADING: usize = 300;
pub const ID_FOLDERS: usize = 301;
pub const ID_DRIVES: usize = 302;
pub const ID_ADD: usize = 303;
pub const ID_SKIP: usize = 304;
pub const ID_INDEX: usize = 305;
pub const ID_MESSAGE: usize = 306;

struct State {
    hwnd: HWND,
    fonts: Vec<HFONT>,
    controls: HashMap<usize, HWND>,
    cands: Vec<Candidate>,
    /// Paths that are sources already: listed, never added again.
    existing: Vec<String>,
    /// Candidate index of each row of the two lists.
    folder_rows: Vec<usize>,
    drive_rows: Vec<usize>,
    busy: bool,
    /// A window for a screenshot: answers nothing, adds nothing.
    offline: bool,
}

thread_local! {
    static WZ: RefCell<Option<State>> = const { RefCell::new(None) };
}

static HWND_WZ: AtomicIsize = AtomicIsize::new(0);
static OVERRIDE: Mutex<Option<Vec<Candidate>>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    WZ.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.as_mut().map(f)))
}

/// Use these candidates instead of the user's folders and drives (self-test).
pub fn set_candidates_override(c: Option<Vec<Candidate>>) {
    *OVERRIDE.lock().unwrap() = c;
}

// ---------------------------------------------------------------- candidates

fn known_folder(id: &windows::core::GUID) -> Option<String> {
    use windows::Win32::UI::Shell::{KF_FLAG_DEFAULT, SHGetKnownFolderPath};
    // SAFETY: the returned string is freed with CoTaskMemFree.
    unsafe {
        let p = SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, None).ok()?;
        let s = p.to_string().ok();
        windows::Win32::System::Com::CoTaskMemFree(Some(p.0 as *const _));
        s.filter(|s| std::path::Path::new(s).is_dir())
    }
}

fn fixed_drives() -> Vec<Candidate> {
    use windows::Win32::Storage::FileSystem::{GetDiskFreeSpaceExW, GetDriveTypeW, GetLogicalDrives, GetVolumeInformationW};
    const DRIVE_FIXED: u32 = 3;
    let mut out = Vec::new();
    // SAFETY: plain queries with local buffers.
    let mask = unsafe { GetLogicalDrives() };
    for i in 0..26u32 {
        if mask & (1 << i) == 0 {
            continue;
        }
        let root = format!("{}:\\", (b'A' + i as u8) as char);
        let r = WStr::new(&root);
        // SAFETY: as above.
        if unsafe { GetDriveTypeW(r.pcwstr()) } != DRIVE_FIXED {
            continue;
        }
        let mut name = [0u16; 64];
        // SAFETY: as above.
        let label = unsafe { GetVolumeInformationW(r.pcwstr(), Some(&mut name), None, None, None, None) }
            .ok()
            .map(|_| util::from_wide(&name))
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| t(S::DriveLocal).to_string());
        let mut total = 0u64;
        // SAFETY: as above.
        let size = unsafe { GetDiskFreeSpaceExW(r.pcwstr(), None, Some(&mut total), None) }.ok().map(|_| scope::drive_size(total));
        let letter = &root[..2];
        let text = match size {
            Some(s) => format!("{label} ({letter}) \u{00B7} {s}"),
            None => format!("{label} ({letter})"),
        };
        out.push(Candidate::new(Kind::Drive, text, root, false));
    }
    out
}

/// The user's known folders (ticked, except Pictures) and fixed drives.
pub fn discover() -> Vec<Candidate> {
    use windows::Win32::UI::Shell::{FOLDERID_Desktop, FOLDERID_Documents, FOLDERID_Downloads, FOLDERID_Pictures};
    // Runs on a worker: the shell may want COM there (a no-op when it is on).
    // SAFETY: per-thread COM initialisation, kept for the thread's life.
    unsafe {
        let _ = windows::Win32::System::Com::CoInitializeEx(None, windows::Win32::System::Com::COINIT_MULTITHREADED);
    }
    let mut out = Vec::new();
    for (id, name, on) in [
        (&FOLDERID_Documents, S::KnownDocuments, true),
        (&FOLDERID_Desktop, S::KnownDesktop, true),
        (&FOLDERID_Downloads, S::KnownDownloads, true),
        (&FOLDERID_Pictures, S::KnownPictures, false),
    ] {
        if let Some(p) = known_folder(id)
            && !scope::listed(&out, &p)
        {
            out.push(Candidate::new(Kind::Known, t(name), p, on));
        }
    }
    out.extend(fixed_drives());
    out
}

fn candidates() -> Vec<Candidate> {
    OVERRIDE.lock().unwrap().clone().unwrap_or_else(discover)
}

// ---------------------------------------------------------------- list views

fn list_insert(list: HWND, row: usize, cols: &[&str], checked: bool) {
    // SAFETY: list-view updates; every string buffer outlives its call.
    unsafe {
        for (c, text) in cols.iter().enumerate() {
            let mut w = util::wide(text);
            let item = LVITEMW { mask: LVIF_TEXT, iItem: row as i32, iSubItem: c as i32, pszText: windows::core::PWSTR(w.as_mut_ptr()), ..Default::default() };
            let msg = if c == 0 { LVM_INSERTITEMW } else { LVM_SETITEMTEXTW };
            SendMessageW(list, msg, WPARAM(if c == 0 { 0 } else { row }), LPARAM(&item as *const _ as isize));
        }
    }
    set_check(list, row, checked);
}

fn set_check(list: HWND, row: usize, on: bool) {
    let item = LVITEMW { stateMask: LVIS_STATEIMAGEMASK, state: LIST_VIEW_ITEM_STATE_FLAGS(if on { 2 } else { 1 } << 12), ..Default::default() };
    // SAFETY: plain list-view update with a local structure.
    unsafe {
        SendMessageW(list, LVM_SETITEMSTATE, WPARAM(row), LPARAM(&item as *const _ as isize));
    }
}

fn is_checked(list: HWND, row: usize) -> bool {
    // SAFETY: plain list-view query.
    let st = unsafe { SendMessageW(list, LVM_GETITEMSTATE, WPARAM(row), LPARAM(LVIS_STATEIMAGEMASK.0 as isize)).0 } as u32;
    (st >> 12) == 2
}

fn add_columns(list: HWND, cols: &[(S, i32)], scale: f32) {
    // SAFETY: list-view setup; the strings outlive each call.
    unsafe {
        SendMessageW(list, LVM_SETEXTENDEDLISTVIEWSTYLE, WPARAM(0), LPARAM((LVS_EX_FULLROWSELECT | LVS_EX_DOUBLEBUFFER | LVS_EX_CHECKBOXES) as isize));
        for (i, (name, width)) in cols.iter().enumerate() {
            let mut w = util::wide(t(*name));
            let col = LVCOLUMNW { mask: LVCF_TEXT | LVCF_WIDTH, cx: (*width as f32 * scale) as i32, pszText: windows::core::PWSTR(w.as_mut_ptr()), ..Default::default() };
            SendMessageW(list, LVM_INSERTCOLUMNW, WPARAM(i), LPARAM(&col as *const _ as isize));
        }
    }
}

impl State {
    fn ctl(&self, id: usize) -> HWND {
        self.controls.get(&id).copied().unwrap_or_default()
    }

    fn message(&self, text: &str) {
        let w = WStr::new(text);
        // SAFETY: plain control update.
        unsafe {
            let _ = SetWindowTextW(self.ctl(ID_MESSAGE), w.pcwstr());
        }
    }

    /// Whether a source already covers the candidate.
    fn covered(&self, c: &Candidate) -> bool {
        self.existing.iter().any(|e| scope::is_within(&c.path, e))
    }

    fn label_of(&self, c: &Candidate) -> String {
        if self.covered(c) { format!("{} \u{2014} {}", c.label, t(S::WizardAlreadyIndexed)) } else { c.label.clone() }
    }

    fn fill(&mut self) {
        let (folders, drives) = (self.ctl(ID_FOLDERS), self.ctl(ID_DRIVES));
        let (mut fr, mut dr) = (Vec::new(), Vec::new());
        for (i, c) in self.cands.iter().enumerate() {
            let (list, rows) = if c.is_drive() { (drives, &mut dr) } else { (folders, &mut fr) };
            list_insert(list, rows.len(), &[&self.label_of(c), &c.path], c.checked && !self.covered(c));
            rows.push(i);
        }
        self.folder_rows = fr;
        self.drive_rows = dr;
    }

    /// Read the tick boxes back into the candidates.
    fn read_checks(&mut self) {
        let (folders, drives) = (self.ctl(ID_FOLDERS), self.ctl(ID_DRIVES));
        for (row, &i) in self.folder_rows.iter().enumerate() {
            self.cands[i].checked = is_checked(folders, row);
        }
        for (row, &i) in self.drive_rows.iter().enumerate() {
            self.cands[i].checked = is_checked(drives, row);
        }
    }

    fn set_busy(&mut self, busy: bool) {
        self.busy = busy;
        for id in [ID_ADD, ID_INDEX, ID_FOLDERS, ID_DRIVES] {
            // SAFETY: plain control state update.
            unsafe {
                let _ = EnableWindow(self.ctl(id), !busy);
            }
        }
    }
}

// ---------------------------------------------------------------- actions

fn mark_answered() {
    let offline = with(|s| s.offline).unwrap_or(true);
    if offline {
        return;
    }
    let path = scope::state_path(&app::shared().paths.base);
    let mut st = scope::load_state(&path);
    st.wizard_done = true;
    if let Err(e) = scope::save_state(&path, &st) {
        util::log(&format!("wizard: cannot save {}: {e}", path.display()));
    }
}

/// Add a folder to the list, ticked ("Add folder…"; the self-test calls
/// it in place of the folder picker). False when it is listed already.
pub fn add_candidate(path: &str) -> bool {
    with(|s| {
        if scope::listed(&s.cands, path) {
            s.message(&tf(S::WizardListed, &[&path]));
            return false;
        }
        let c = Candidate::new(Kind::Added, scope::leaf(path), path, true);
        list_insert(s.ctl(ID_FOLDERS), s.folder_rows.len(), &[&c.label, &c.path], true);
        s.folder_rows.push(s.cands.len());
        s.cands.push(c);
        true
    })
    .unwrap_or(false)
}

fn index_clicked() {
    let Some(Some(plan)) = with(|s| {
        if s.busy || s.offline {
            return None;
        }
        s.read_checks();
        let plan: Vec<String> = scope::plan(&s.cands).into_iter().filter(|p| !s.existing.iter().any(|e| scope::is_within(p, e))).collect();
        if plan.is_empty() {
            s.message(t(S::WizardNothing));
            return None;
        }
        s.set_busy(true);
        Some(plan)
    }) else {
        return;
    };
    add_next(plan, 0, Vec::new());
}

/// Add `plan[i..]` one after the other, then finish.
fn add_next(plan: Vec<String>, i: usize, mut errors: Vec<String>) {
    if i == plan.len() {
        finish(plan.len(), errors);
        return;
    }
    with(|s| s.message(&tf(S::WizardAdding, &[&(i + 1), &plan.len()])));
    let path = plan[i].clone();
    app::dispatch("connector.add", serde_json::json!({"path": path}), move |v| {
        if let Some(e) = app::error_of(&v) {
            util::log(&format!("wizard: {path}: {e}"));
            errors.push(format!("{path}: {e}"));
        }
        add_next(plan, i + 1, errors);
    });
}

fn finish(total: usize, errors: Vec<String>) {
    mark_answered();
    app::refresh_status();
    crate::settingswin::refresh();
    if errors.is_empty() {
        close();
        return;
    }
    with(|s| {
        s.set_busy(false);
        s.message(&tf(S::WizardSomeFailed, &[&(total - errors.len()), &total, &errors.join("; ")]));
    });
}

fn skip() {
    mark_answered();
    close();
}

unsafe extern "system" fn proc_(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_COMMAND => {
            match wparam.0 & 0xFFFF {
                ID_ADD => {
                    if let Some(p) = crate::actions::pick_folder(hwnd, t(S::PickFolderTitle)) {
                        add_candidate(&p);
                    }
                }
                ID_SKIP => skip(),
                ID_INDEX => index_clicked(),
                _ => {}
            }
            LRESULT(0)
        }
        WM_CTLCOLORSTATIC => {
            // SAFETY: the DC handed to us; the stock brush needs no cleanup.
            unsafe {
                SetBkMode(HDC(wparam.0 as *mut _), TRANSPARENT);
                LRESULT(GetSysColorBrush(COLOR_WINDOW).0 as isize)
            }
        }
        WM_PRINTCLIENT => {
            util::print_background(hwnd, HDC(wparam.0 as *mut _));
            LRESULT(0)
        }
        WM_CLOSE => {
            skip();
            LRESULT(0)
        }
        WM_DESTROY => {
            if HWND_WZ.load(Ordering::SeqCst) == hwnd.0 as isize {
                HWND_WZ.store(0, Ordering::SeqCst);
            }
            WZ.with(|s| {
                if let Ok(mut g) = s.try_borrow_mut()
                    && let Some(st) = g.take()
                {
                    for f in st.fonts {
                        // SAFETY: our own fonts, no longer used by any control.
                        unsafe {
                            let _ = DeleteObject(f);
                        }
                    }
                }
            });
            LRESULT(0)
        }
        // SAFETY: default handling.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

/// Create the window with `cands`; `existing` are the current sources'
/// paths. `offline` windows (screenshots) never save or add anything.
pub fn create(cands: Vec<Candidate>, existing: Vec<String>, offline: bool) -> windows::core::Result<HWND> {
    let (dpi, work) = util::cursor_monitor();
    let scale = dpi as f32 / 96.0;
    let s = |v: i32| (v as f32 * scale) as i32;
    let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU;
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
        let mut rc = RECT { left: 0, top: 0, right: s(616), bottom: s(516) };
        let _ = AdjustWindowRectEx(&mut rc, style, false, WINDOW_EX_STYLE(0));
        let (w, h) = (rc.right - rc.left, rc.bottom - rc.top);
        let x = work.left + ((work.right - work.left - w) / 2).max(0);
        let y = work.top + ((work.bottom - work.top - h) / 2).max(0);
        let title = WStr::new(t(S::WizardTitle));
        let hwnd = CreateWindowExW(WINDOW_EX_STYLE(0), CLASS, title.pcwstr(), style, x, y, w, h, None, None, instance, None)?;
        HWND_WZ.store(hwnd.0 as isize, Ordering::SeqCst);
        let fonts = vec![util::ui_font(dpi, 9, FW_NORMAL.0 as i32), util::ui_font(dpi, 10, FW_SEMIBOLD.0 as i32), util::ui_font(dpi, 14, FW_SEMIBOLD.0 as i32)];
        let mut controls = HashMap::new();
        let (button, stat) = (w!("BUTTON"), w!("STATIC"));
        let mut add = |class: PCWSTR, text: &str, style: u32, x: i32, y: i32, cw: i32, ch: i32, id: usize, font: usize| -> HWND {
            let tx = WStr::new(text);
            let ex = if class.0 == WC_LISTVIEWW.0 { WS_EX_CLIENTEDGE } else { WINDOW_EX_STYLE(0) };
            let c = CreateWindowExW(ex, class, tx.pcwstr(), WS_CHILD | WS_VISIBLE | WINDOW_STYLE(style), s(x), s(y), s(cw), s(ch), hwnd, HMENU(id as *mut _), instance, None)
                .unwrap_or_default();
            SendMessageW(c, WM_SETFONT, WPARAM(fonts[font].0 as usize), LPARAM(1));
            if id != 0 {
                controls.insert(id, c);
            }
            c
        };
        let push = WS_TABSTOP.0 | BS_PUSHBUTTON as u32;
        let lv_style = WS_TABSTOP.0 | LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS | LVS_NOSORTHEADER;
        add(stat, t(S::WizardHeading), 0, 20, 14, 576, 30, ID_HEADING, 2);
        add(stat, t(S::WizardIntro), 0, 20, 50, 576, 52, 0, 0);
        add(stat, t(S::WizardFolders), 0, 20, 114, 300, 22, 0, 1);
        add(button, t(S::BtnAddFolder), push, 456, 108, 140, 28, ID_ADD, 0);
        let folders = add(WC_LISTVIEWW, "", lv_style, 20, 142, 576, 150, ID_FOLDERS, 0);
        add_columns(folders, &[(S::ColName, 170), (S::ColLocation, 380)], scale);
        add(stat, t(S::WizardDrives), 0, 20, 304, 576, 22, 0, 1);
        let drives = add(WC_LISTVIEWW, "", lv_style, 20, 330, 576, 96, ID_DRIVES, 0);
        add_columns(drives, &[(S::ColName, 260), (S::ColLocation, 290)], scale);
        add(stat, "", 0, 20, 436, 576, 36, ID_MESSAGE, 0);
        add(button, t(S::WizardSkip), push, 380, 476, 104, 30, ID_SKIP, 0);
        add(button, t(S::WizardIndex), push | BS_DEFPUSHBUTTON as u32, 492, 476, 104, 30, ID_INDEX, 0);
        let mut st = State { hwnd, fonts, controls, cands, existing, folder_rows: Vec::new(), drive_rows: Vec::new(), busy: false, offline };
        st.fill();
        WZ.with(|w| *w.borrow_mut() = Some(st));
        let _ = ShowWindow(hwnd, SW_SHOWNORMAL);
        let _ = SetForegroundWindow(hwnd);
        Ok(hwnd)
    }
}

/// Open the wizard (or bring it forward).
pub fn show() {
    let existing = hwnd_of(HWND_WZ.load(Ordering::SeqCst));
    // SAFETY: plain queries / activation of our own window.
    unsafe {
        if !existing.0.is_null() && IsWindow(existing).as_bool() {
            let _ = ShowWindow(existing, SW_SHOWNORMAL);
            let _ = SetForegroundWindow(existing);
            return;
        }
    }
    // Drive and folder lookups can wait on disks: not on the UI thread.
    app::engine_op(
        |e| (e.sources().into_iter().map(|s| s.path).filter(|p| !p.is_empty()).collect::<Vec<_>>(), candidates()),
        |(existing, cands)| {
            if with(|_| ()).is_some() {
                return;
            }
            if let Err(e) = create(cands, existing, false) {
                app::report_error(HWND::default(), &format!("{e}"));
            }
        },
    );
}

/// At startup: offer the wizard when the profile has no source and the
/// wizard was never answered.
pub fn offer_if_needed() {
    app::engine_op(
        |e| e.sources().len(),
        |n| {
            let st = scope::load_state(&scope::state_path(&app::shared().paths.base));
            if scope::should_offer(n, &st) {
                show();
            }
        },
    );
}

/// Close the window (if open).
pub fn close() {
    if let Some(h) = with(|s| s.hwnd) {
        // SAFETY: destroying our own window.
        unsafe {
            let _ = DestroyWindow(h);
        }
    }
}

pub fn hwnd() -> Option<HWND> {
    with(|s| s.hwnd)
}

pub fn control(id: usize) -> Option<HWND> {
    with(|s| s.ctl(id))
}

/// `(label, path, ticked)` of each row of a list, as the control shows it (self-test).
pub fn rows(list_id: usize) -> Vec<(String, String, bool)> {
    with(|s| {
        let list = s.ctl(list_id);
        let rows = if list_id == ID_DRIVES { &s.drive_rows } else { &s.folder_rows };
        rows.iter().enumerate().map(|(row, &i)| (s.label_of(&s.cands[i]), s.cands[i].path.clone(), is_checked(list, row))).collect()
    })
    .unwrap_or_default()
}

/// Tick or untick a row like a click on its box (self-test).
pub fn set_row_checked(list_id: usize, row: usize, on: bool) {
    if let Some(list) = control(list_id) {
        set_check(list, row, on);
    }
}

/// The message line (self-test).
pub fn message() -> String {
    control(ID_MESSAGE)
        .map(|h| {
            // SAFETY: buffer sized from the control's own length.
            unsafe {
                let n = GetWindowTextLengthW(h).max(0) as usize;
                let mut buf = vec![0u16; n + 1];
                GetWindowTextW(h, &mut buf);
                util::from_wide(&buf)
            }
        })
        .unwrap_or_default()
}
