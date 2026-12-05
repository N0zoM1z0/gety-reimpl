//! What the user does with a result: open it, reveal it in Explorer, copy
//! its path or the file itself, and the Explorer context menu.
//!
//! In `--selftest` runs every effect that would leave the process (start
//! a program, open Explorer, write the shared clipboard) is recorded
//! instead of performed, so the test can check it without touching the
//! user's session.

use crate::util::{WStr, log, wide};
use std::sync::Mutex;
use windows::Win32::Foundation::{HANDLE, HGLOBAL, HWND, POINT};
use windows::Win32::System::Com::{CoTaskMemFree, IDataObject};
use windows::Win32::System::DataExchange::{CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData};
use windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};
use windows::Win32::UI::Shell::Common::ITEMIDLIST;
use windows::Win32::UI::Shell::{
    CMF_NORMAL, CMIC_MASK_PTINVOKE, CMINVOKECOMMANDINFO, CMINVOKECOMMANDINFOEX, IContextMenu, IShellFolder, SEE_MASK_NOASYNC, SHBindToParent,
    SHELLEXECUTEINFOW, SHOpenFolderAndSelectItems, SHParseDisplayName, ShellExecuteExW,
};
use windows::Win32::UI::WindowsAndMessaging::{AppendMenuW, CreatePopupMenu, DestroyMenu, MF_SEPARATOR, MF_STRING, SW_SHOWNORMAL, TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenuEx};
use windows::core::{PCSTR, PCWSTR};

/// `CMINVOKECOMMANDINFOEX` carries UTF-16 verbs (not exported by windows-rs).
const CMIC_MASK_UNICODE: u32 = 0x0000_4000;

static RECORDED: Mutex<Option<Vec<String>>> = Mutex::new(None);

/// Record effects instead of performing them (self-test).
pub fn start_recording() {
    *RECORDED.lock().unwrap() = Some(Vec::new());
}

/// Effects recorded so far (`open <path>`, `reveal <path>`, …).
pub fn recorded() -> Vec<String> {
    RECORDED.lock().unwrap().clone().unwrap_or_default()
}

/// Returns true when the effect was recorded and must not be performed.
fn record(what: &str, arg: &str) -> bool {
    match RECORDED.lock().unwrap().as_mut() {
        Some(r) => {
            r.push(format!("{what} {arg}"));
            true
        }
        None => false,
    }
}

/// `ShellExecuteExW` with an optional verb.
fn shell_execute(hwnd: HWND, target: &str, verb: Option<&str>, dir: Option<&str>) -> bool {
    let file = WStr::new(target);
    let verb_w = verb.map(WStr::new);
    let dir_w = dir.map(WStr::new);
    let mut info = SHELLEXECUTEINFOW {
        cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOASYNC,
        hwnd,
        lpVerb: verb_w.as_ref().map_or(PCWSTR::null(), WStr::pcwstr),
        lpFile: file.pcwstr(),
        lpDirectory: dir_w.as_ref().map_or(PCWSTR::null(), WStr::pcwstr),
        nShow: SW_SHOWNORMAL.0,
        ..Default::default()
    };
    // SAFETY: all strings outlive the call.
    match unsafe { ShellExecuteExW(&mut info) } {
        Ok(()) => true,
        Err(e) => {
            log(&format!("open {target}: {e}"));
            false
        }
    }
}

/// Open a file (or folder) with its default program, on the launch thread.
pub fn open(path: &str) {
    if record("open", path) {
        return;
    }
    let p = path.to_string();
    in_background(move || {
        let dir = std::path::Path::new(&p).parent().map(|d| d.to_string_lossy().into_owned()).filter(|d| !d.is_empty());
        shell_execute(HWND::default(), &p, None, dir.as_deref());
    });
}

/// Open a folder in Explorer.
pub fn open_folder(path: &str) {
    if record("open-folder", path) {
        return;
    }
    let p = path.to_string();
    in_background(move || {
        shell_execute(HWND::default(), &p, Some("open"), None);
    });
}

/// Parse a path into an absolute PIDL (free with `CoTaskMemFree`).
fn pidl(path: &str) -> Option<*mut ITEMIDLIST> {
    let p = WStr::new(path);
    let mut out: *mut ITEMIDLIST = std::ptr::null_mut();
    // SAFETY: out-param receives a CoTaskMem allocation on success.
    unsafe { SHParseDisplayName(p.pcwstr(), None, &mut out, 0, None).ok()? };
    (!out.is_null()).then_some(out)
}

/// Open the containing folder with the item selected, on the launch thread.
pub fn reveal(path: &str) {
    if record("reveal", path) {
        return;
    }
    let p = path.to_string();
    in_background(move || {
        let Some(id) = pidl(&p) else {
            log(&format!("reveal {p}: cannot parse the path"));
            return;
        };
        // SAFETY: valid absolute PIDL, freed right after.
        unsafe {
            if let Err(e) = SHOpenFolderAndSelectItems(id, None, 0) {
                log(&format!("reveal {p}: {e}"));
            }
            CoTaskMemFree(Some(id as *const _));
        }
    });
}

/// Put text on the clipboard.
pub fn copy_text(hwnd: HWND, text: &str) -> bool {
    if record("copy-text", text) {
        return true;
    }
    let w = wide(text);
    // SAFETY: standard clipboard sequence; the HGLOBAL is owned by the
    // clipboard after SetClipboardData succeeds.
    unsafe {
        if OpenClipboard(hwnd).is_err() {
            return false;
        }
        let _ = EmptyClipboard();
        let ok = (|| -> windows::core::Result<()> {
            let h: HGLOBAL = GlobalAlloc(GMEM_MOVEABLE, w.len() * 2)?;
            let dst = GlobalLock(h) as *mut u16;
            std::ptr::copy_nonoverlapping(w.as_ptr(), dst, w.len());
            let _ = GlobalUnlock(h);
            SetClipboardData(13 /* CF_UNICODETEXT */, HANDLE(h.0))?;
            Ok(())
        })()
        .is_ok();
        let _ = CloseClipboard();
        ok
    }
}

/// Copy a result's path.
pub fn copy_path(hwnd: HWND, path: &str) -> bool {
    if record("copy-path", path) {
        return true;
    }
    copy_text(hwnd, path)
}

/// Put files on the clipboard like Explorer's Copy (`CF_HDROP` plus
/// "Preferred DropEffect"), ready to paste into a folder or a mail.
pub fn copy_files(hwnd: HWND, paths: &[String]) -> bool {
    use windows::Win32::System::DataExchange::RegisterClipboardFormatW;
    use windows::Win32::UI::Shell::DROPFILES;
    if paths.is_empty() || record("copy-file", &paths.join("|")) {
        return !paths.is_empty();
    }
    // NUL-separated paths, a second NUL at the end.
    let mut list: Vec<u16> = Vec::new();
    for p in paths {
        list.extend(p.encode_utf16());
        list.push(0);
    }
    list.push(0);
    let header = std::mem::size_of::<DROPFILES>();
    // SAFETY: standard clipboard sequence; each HGLOBAL belongs to the
    // clipboard once SetClipboardData succeeds.
    unsafe {
        if OpenClipboard(hwnd).is_err() {
            return false;
        }
        let _ = EmptyClipboard();
        let ok = (|| -> windows::core::Result<()> {
            let h: HGLOBAL = GlobalAlloc(GMEM_MOVEABLE, header + list.len() * 2)?;
            let base = GlobalLock(h) as *mut u8;
            let df = DROPFILES { pFiles: header as u32, fWide: true.into(), ..Default::default() };
            std::ptr::write_unaligned(base as *mut DROPFILES, df);
            std::ptr::copy_nonoverlapping(list.as_ptr(), base.add(header) as *mut u16, list.len());
            let _ = GlobalUnlock(h);
            SetClipboardData(15 /* CF_HDROP */, HANDLE(h.0))?;
            let fmt = RegisterClipboardFormatW(windows::core::w!("Preferred DropEffect"));
            let e: HGLOBAL = GlobalAlloc(GMEM_MOVEABLE, 4)?;
            *(GlobalLock(e) as *mut u32) = 5; // DROPEFFECT_COPY | DROPEFFECT_LINK
            let _ = GlobalUnlock(e);
            SetClipboardData(fmt, HANDLE(e.0))?;
            Ok(())
        })()
        .is_ok();
        let _ = CloseClipboard();
        ok
    }
}

/// The shell's data object for several files. Files of one folder get the
/// folder's own data object (as Explorer's selection does); files from
/// several folders a shell item array's.
pub fn data_object_many(hwnd: HWND, paths: &[String]) -> windows::core::Result<IDataObject> {
    use windows::Win32::UI::Shell::{BHID_DataObject, ILFindLastID, IShellItemArray, SHCreateShellItemArrayFromIDLists};
    let bad = || windows::core::Error::new(windows::Win32::Foundation::E_INVALIDARG, "bad path");
    match paths {
        [] => return Err(bad()),
        [one] => return data_object(hwnd, one),
        _ => {}
    }
    let pidls: Vec<*mut ITEMIDLIST> = paths.iter().filter_map(|p| pidl(p)).collect();
    let parent = |p: &String| std::path::Path::new(p).parent().map(|d| d.to_string_lossy().to_lowercase());
    let same_folder = paths.iter().all(|p| parent(p) == parent(&paths[0]));
    // SAFETY: COM calls on interfaces obtained here; every PIDL is ours
    // and freed below (the data objects keep their own copies).
    let r = unsafe {
        if pidls.len() != paths.len() {
            Err(bad())
        } else if same_folder {
            let mut first: *mut ITEMIDLIST = std::ptr::null_mut();
            SHBindToParent(pidls[0], Some(&mut first)).and_then(|folder: IShellFolder| {
                let children: Vec<*const ITEMIDLIST> = pidls.iter().map(|&p| ILFindLastID(p) as *const ITEMIDLIST).collect();
                folder.GetUIObjectOf::<_, IDataObject>(hwnd, &children, None)
            })
        } else {
            let list: Vec<*const ITEMIDLIST> = pidls.iter().map(|&p| p as *const ITEMIDLIST).collect();
            SHCreateShellItemArrayFromIDLists(&list).and_then(|items: IShellItemArray| items.BindToHandler::<_, IDataObject>(None, &BHID_DataObject))
        }
    };
    for p in pidls {
        // SAFETY: allocated by SHParseDisplayName.
        unsafe { CoTaskMemFree(Some(p as *const _)) };
    }
    r
}

/// The shell's data object for a file, as Explorer builds it for a drag:
/// `CF_HDROP`, the shell ID list, file descriptors and contents, so the
/// drop target (a folder, a mail, a chat window) picks what it reads.
pub fn data_object(hwnd: HWND, path: &str) -> windows::core::Result<IDataObject> {
    let abs = pidl(path).ok_or_else(|| windows::core::Error::new(windows::Win32::Foundation::E_INVALIDARG, "bad path"))?;
    // SAFETY: COM calls on interfaces obtained here; the PIDL is freed below
    // (the data object keeps its own copy).
    let r = unsafe {
        let mut child: *mut ITEMIDLIST = std::ptr::null_mut();
        SHBindToParent(abs, Some(&mut child)).and_then(|folder: IShellFolder| {
            let children = [child as *const ITEMIDLIST];
            folder.GetUIObjectOf::<_, IDataObject>(hwnd, &children, None)
        })
    };
    // SAFETY: allocated by SHParseDisplayName.
    unsafe { CoTaskMemFree(Some(abs as *const _)) };
    r
}

/// The file paths a data object carries as `CF_HDROP`.
pub fn hdrop_paths(obj: &IDataObject) -> windows::core::Result<Vec<String>> {
    use windows::Win32::System::Com::{DVASPECT_CONTENT, FORMATETC, TYMED_HGLOBAL};
    use windows::Win32::System::Ole::{CF_HDROP, ReleaseStgMedium};
    use windows::Win32::UI::Shell::{DragQueryFileW, HDROP};
    let fmt = FORMATETC { cfFormat: CF_HDROP.0, ptd: std::ptr::null_mut(), dwAspect: DVASPECT_CONTENT.0, lindex: -1, tymed: TYMED_HGLOBAL.0 as u32 };
    // SAFETY: the medium is released after reading; buffers are sized by the counts returned.
    unsafe {
        let mut medium = obj.GetData(&fmt)?;
        let drop = HDROP(medium.u.hGlobal.0);
        let n = DragQueryFileW(drop, u32::MAX, None);
        let mut out = Vec::with_capacity(n as usize);
        for i in 0..n {
            let len = DragQueryFileW(drop, i, None) as usize;
            let mut buf = vec![0u16; len + 1];
            DragQueryFileW(drop, i, Some(&mut buf));
            out.push(crate::util::from_wide(&buf));
        }
        ReleaseStgMedium(&mut medium);
        Ok(out)
    }
}

/// Drag a file out of the window (Explorer, mail, chat apps): copy or
/// link, never move. Modal until the drop; call without UI borrows held.
/// Self-tests build and check the data object but never start the drag:
/// `drag <path>` and `drag-hdrop <paths>` are recorded instead.
pub fn drag_out(hwnd: HWND, paths: &[String]) -> bool {
    use windows::Win32::System::Ole::{DROPEFFECT_COPY, DROPEFFECT_LINK};
    let path = paths.join("|");
    let obj = match data_object_many(hwnd, paths) {
        Ok(o) => o,
        Err(e) => {
            log(&format!("drag {path}: {e}"));
            return false;
        }
    };
    if record("drag", &path) {
        let paths = hdrop_paths(&obj).map(|p| p.join("|")).unwrap_or_else(|e| format!("error {e}"));
        record("drag-hdrop", &paths);
        return true;
    }
    // SAFETY: OLE is initialised on this (UI) thread; the shell supplies
    // the drop source and the drag image.
    match unsafe { windows::Win32::UI::Shell::SHDoDragDrop(hwnd, &obj, None::<&windows::Win32::System::Ole::IDropSource>, DROPEFFECT_COPY | DROPEFFECT_LINK) } {
        Ok(_) => true,
        Err(e) => {
            log(&format!("drag {path}: {e}"));
            false
        }
    }
}

/// The shell's `IContextMenu` for `path` (loads its shell extensions).
fn shell_context_menu(hwnd: HWND, path: &str) -> windows::core::Result<IContextMenu> {
    let abs = pidl(path).ok_or_else(|| windows::core::Error::new(windows::Win32::Foundation::E_INVALIDARG, "bad path"))?;
    // SAFETY: COM calls on interfaces obtained here; the PIDL is freed below.
    let r = unsafe {
        let mut child: *mut ITEMIDLIST = std::ptr::null_mut();
        SHBindToParent(abs, Some(&mut child)).and_then(|folder: IShellFolder| {
            let children = [child as *const ITEMIDLIST];
            folder.GetUIObjectOf::<_, IContextMenu>(hwnd, &children, None)
        })
    };
    // SAFETY: allocated by SHParseDisplayName.
    unsafe { CoTaskMemFree(Some(abs as *const _)) };
    r
}

/// Native popup menu at the screen point `pt`: our `extras` first, then
/// the Explorer context menu of `path`. Shell commands run here; the index
/// of a chosen extra is returned. Modal: call without UI borrows held.
pub fn context_menu(hwnd: HWND, path: &str, pt: POINT, extras: &[&str]) -> Option<usize> {
    const FIRST_SHELL: u32 = 1000;
    let cm = shell_context_menu(hwnd, path).map_err(|e| log(&format!("context menu {path}: {e}"))).ok();
    // SAFETY: the menu is created, tracked and destroyed here.
    unsafe {
        let menu = CreatePopupMenu().ok()?;
        for (i, t) in extras.iter().enumerate() {
            let w = WStr::new(t);
            let _ = AppendMenuW(menu, MF_STRING, i + 1, w.pcwstr());
        }
        if let Some(cm) = &cm {
            if !extras.is_empty() {
                let _ = AppendMenuW(menu, MF_SEPARATOR, 0, None);
            }
            let _ = cm.QueryContextMenu(menu, extras.len() as u32 + 1, FIRST_SHELL, 0x7FFF, CMF_NORMAL);
        }
        let cmd = TrackPopupMenuEx(menu, (TPM_RETURNCMD | TPM_RIGHTBUTTON).0, pt.x, pt.y, hwnd, None).0 as u32;
        let mut picked = None;
        if cmd >= 1 && (cmd as usize) <= extras.len() {
            picked = Some(cmd as usize - 1);
        } else if cmd >= FIRST_SHELL
            && let Some(cm) = &cm
        {
            let verb = (cmd - FIRST_SHELL) as usize;
            let info = CMINVOKECOMMANDINFOEX {
                cbSize: std::mem::size_of::<CMINVOKECOMMANDINFOEX>() as u32,
                fMask: CMIC_MASK_UNICODE | CMIC_MASK_PTINVOKE,
                hwnd,
                lpVerb: PCSTR(verb as *const u8),
                lpVerbW: PCWSTR(verb as *const u16),
                nShow: SW_SHOWNORMAL.0,
                ptInvoke: pt,
                ..Default::default()
            };
            if let Err(e) = cm.InvokeCommand(&info as *const CMINVOKECOMMANDINFOEX as *const CMINVOKECOMMANDINFO) {
                log(&format!("context menu command: {e}"));
            }
        }
        let _ = DestroyMenu(menu);
        picked
    }
}

type Task = Box<dyn FnOnce() + Send>;

static LAUNCHER: std::sync::OnceLock<Mutex<std::sync::mpsc::Sender<Task>>> = std::sync::OnceLock::new();

/// Run `f` on the launch thread (STA): starting programs and opening
/// Explorer must not hold up the UI while the shell works.
pub fn in_background(f: impl FnOnce() + Send + 'static) {
    let tx = LAUNCHER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Task>();
        std::thread::Builder::new()
            .name("gy-launch".into())
            .spawn(move || {
                // SAFETY: per-thread COM initialisation for ShellExecuteEx & co.
                unsafe {
                    let _ = windows::Win32::System::Com::CoInitializeEx(
                        None,
                        windows::Win32::System::Com::COINIT_APARTMENTTHREADED | windows::Win32::System::Com::COINIT_DISABLE_OLE1DDE,
                    );
                }
                while let Ok(task) = rx.recv() {
                    task();
                }
            })
            .expect("spawn launch thread");
        Mutex::new(tx)
    });
    let _ = tx.lock().unwrap().send(Box::new(f));
}

/// The folder picker (`IFileOpenDialog` with `FOS_PICKFOLDERS`). Modal.
pub fn pick_folder(owner: HWND, title: &str) -> Option<String> {
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
    use windows::Win32::UI::Shell::{FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog, SIGDN_FILESYSPATH};
    let t = WStr::new(title);
    // SAFETY: COM objects created and used on this (STA) thread; the
    // returned name is freed with CoTaskMemFree.
    unsafe {
        let dlg: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER).ok()?;
        let opts = dlg.GetOptions().ok()?;
        dlg.SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST).ok()?;
        let _ = dlg.SetTitle(t.pcwstr());
        dlg.Show(owner).ok()?; // cancelled → Err
        let item = dlg.GetResult().ok()?;
        let name = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
        let s = name.to_string().ok();
        CoTaskMemFree(Some(name.0 as *const _));
        s
    }
}
