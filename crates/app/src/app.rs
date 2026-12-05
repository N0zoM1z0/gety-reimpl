//! Startup, single instance, the hidden main window (tray, hotkey,
//! wake-up messages, UI callbacks) and the state shared with the workers.

use crate::i18n::{S, t, tf};
use crate::util::{WStr, hwnd_of, log, post};
use crate::{actions, i18n, model, searchwin, settingswin, tray, util, wizard};
use gy_host::{Engine, Paths};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::*;
use windows::Win32::System::Com::{COINIT_APARTMENTTHREADED, CoInitializeEx};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::CreateMutexW;
use windows::Win32::UI::Controls::{ICC_LISTVIEW_CLASSES, ICC_STANDARD_CLASSES, INITCOMMONCONTROLSEX, InitCommonControlsEx};
use windows::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext};
use windows::Win32::UI::Input::KeyboardAndMouse::{HOT_KEY_MODIFIERS, MOD_NOREPEAT, RegisterHotKey, UnregisterHotKey};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::w;

/// Show the search window (second instance, tray click, `--show`).
pub const WM_APP_SHOW: u32 = WM_APP + 1;
pub const WM_APP_TRAY: u32 = WM_APP + 2;
/// Run the closures queued by [`on_ui`].
const WM_APP_RUN: u32 = WM_APP + 3;
/// The engine started (`wparam` 1) or failed (0).
const WM_APP_ENGINE: u32 = WM_APP + 4;
/// The host was asked to stop (`gy stop`).
const WM_APP_QUIT: u32 = WM_APP + 5;
const HOTKEY_ID: i32 = 1;
const TIMER_WARM_UP: usize = 1;

/// The latest host status and what the UI derives from it.
#[derive(Clone, Debug, Default)]
pub struct StatusCache {
    pub value: Value,
    pub text: String,
    /// `(id, name)` of every source.
    pub sources: Vec<(String, String)>,
    pub paused: bool,
    /// `general.search_result_title_click_action`.
    pub click_action: String,
}

pub struct Shared {
    pub paths: Paths,
    engine: Mutex<Option<Arc<Engine>>>,
    engine_cv: Condvar,
    failed: Mutex<Option<String>>,
    pub status: Mutex<StatusCache>,
    /// Self-test run: no hotkey, no tray icon, no hiding on focus loss,
    /// effects recorded instead of performed.
    pub selftest: bool,
    pub hotkey_error: Mutex<Option<String>>,
}

impl Shared {
    pub fn new(paths: Paths, selftest: bool) -> Arc<Shared> {
        Arc::new(Shared {
            paths,
            engine: Mutex::new(None),
            engine_cv: Condvar::new(),
            failed: Mutex::new(None),
            status: Mutex::new(StatusCache { text: t(S::StatusStarting).into(), click_action: "show_preview".into(), ..Default::default() }),
            selftest,
            hotkey_error: Mutex::new(None),
        })
    }

    pub fn engine(&self) -> Option<Arc<Engine>> {
        self.engine.lock().unwrap().clone()
    }

    /// The engine, waiting up to `limit` for it to start.
    pub fn wait_engine(&self, limit: Duration) -> Option<Arc<Engine>> {
        let g = self.engine.lock().unwrap();
        let (g, _) = self.engine_cv.wait_timeout_while(g, limit, |e| e.is_none() && self.failed.lock().unwrap().is_none()).unwrap();
        g.clone()
    }

    pub fn set_engine(&self, e: Arc<Engine>) {
        *self.engine.lock().unwrap() = Some(e);
        self.engine_cv.notify_all();
    }

    fn set_failed(&self, msg: String) {
        *self.failed.lock().unwrap() = Some(msg);
        self.engine_cv.notify_all();
    }

    pub fn status_text(&self) -> String {
        self.status.lock().unwrap().text.clone()
    }
}

static SHARED: OnceLock<Arc<Shared>> = OnceLock::new();
static MAIN: AtomicIsize = AtomicIsize::new(0);

/// The process-wide shared state (set once at startup).
pub fn shared() -> Arc<Shared> {
    SHARED.get().expect("shared state initialised at startup").clone()
}

pub fn main_hwnd() -> HWND {
    hwnd_of(MAIN.load(Ordering::SeqCst))
}

// ---------------------------------------------------------------- UI callbacks and engine ops

type Job = Box<dyn FnOnce() + Send>;
static UI_QUEUE: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());
static OPS: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();

/// Run `f` on the UI thread (from any thread).
pub fn on_ui(f: impl FnOnce() + Send + 'static) {
    UI_QUEUE.lock().unwrap().push_back(Box::new(f));
    post(main_hwnd(), WM_APP_RUN, 0, 0);
}

fn run_ui_queue() {
    loop {
        let job = UI_QUEUE.lock().unwrap().pop_front();
        match job {
            Some(j) => j(),
            None => return,
        }
    }
}

/// Run `op` with the engine on the engine-ops worker, then `then(result)`
/// on the UI thread. Operations run one at a time, in order.
pub fn engine_op<R: Send + 'static>(op: impl FnOnce(&Arc<Engine>) -> R + Send + 'static, then: impl FnOnce(R) + Send + 'static) {
    let tx = OPS.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new()
            .name("gy-ui-ops".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                }
            })
            .expect("spawn engine-ops worker");
        Mutex::new(tx)
    });
    let job: Job = Box::new(move || {
        let Some(e) = shared().wait_engine(Duration::from_secs(600)) else { return };
        let r = op(&e);
        on_ui(move || then(r));
    });
    let _ = tx.lock().unwrap().send(job);
}

/// Shorthand: `engine.dispatch({"method": m, "params": p})` on the worker.
pub fn dispatch(method: &'static str, params: Value, then: impl FnOnce(Value) + Send + 'static) {
    engine_op(move |e| e.dispatch(&serde_json::json!({"method": method, "params": params})), then);
}

/// Report a failed operation: a message box in normal runs, the log in
/// self-tests (never a dialog there).
pub fn report_error(owner: HWND, msg: &str) {
    log(msg);
    if shared().selftest {
        return;
    }
    let t = WStr::new(msg);
    // SAFETY: modal message box owned by our window.
    unsafe {
        MessageBoxW(owner, t.pcwstr(), w!("gety-reimpl"), MB_OK | MB_ICONWARNING);
    }
}

/// The error text of a dispatch response, if it failed.
pub fn error_of(v: &Value) -> Option<String> {
    (v["ok"] != Value::Bool(true)).then(|| v["error"]["message"].as_str().unwrap_or(t(S::OperationFailed)).to_string())
}

/// Switch the UI language to the `general.language` value `setting`:
/// the search window repaints in it, the settings window reopens in it,
/// windows opened later use it.
pub fn apply_language(setting: &str) {
    let lang = util::resolve_language(setting);
    if lang == i18n::current() {
        return;
    }
    i18n::set(lang);
    searchwin::language_changed();
    refresh_status();
    on_ui(settingswin::reopen);
}

/// Add a folder source (after the folder picker), then refresh.
pub fn add_folder(owner: HWND, path: String, then: impl FnOnce(Result<String, String>) + Send + 'static) {
    let owner = owner.0 as isize;
    dispatch("connector.add", serde_json::json!({"path": path}), move |v| {
        let r = match error_of(&v) {
            Some(e) => {
                report_error(hwnd_of(owner), &tf(S::CannotAddFolder, &[&e]));
                Err(e)
            }
            None => Ok(v["result"]["id"].as_str().unwrap_or("").to_string()),
        };
        refresh_status();
        then(r);
    });
}

/// Ask the status thread for a fresh status now.
pub fn refresh_status() {
    STATUS_POKE.store(1, Ordering::SeqCst);
}

static STATUS_POKE: AtomicIsize = AtomicIsize::new(0);

/// Keep [`Shared::status`] current: recomputed when the index generation
/// or the pause state changes (or every 10 s), so idle costs nothing.
fn status_thread(shared: Arc<Shared>) {
    let mut last_gen = u64::MAX;
    let mut last_paused = None;
    let mut last = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(400));
        let Some(e) = shared.engine() else { continue };
        if e.stopping.load(Ordering::SeqCst) {
            post(main_hwnd(), WM_APP_QUIT, 0, 0);
            return;
        }
        let generation = e.generation.load(Ordering::SeqCst);
        let paused = e.paused.load(Ordering::SeqCst);
        let poked = STATUS_POKE.swap(0, Ordering::SeqCst) != 0;
        if !poked && generation == last_gen && Some(paused) == last_paused && last.elapsed() < Duration::from_secs(10) {
            continue;
        }
        (last_gen, last_paused, last) = (generation, Some(paused), Instant::now());
        let value = e.status();
        let cache = StatusCache {
            text: model::status_line(&value),
            sources: e.sources().into_iter().map(|s| (s.id, s.name)).collect(),
            paused,
            click_action: e.settings.str("general.search_result_title_click_action"),
            value,
        };
        let changed = {
            let mut s = shared.status.lock().unwrap();
            let changed = s.text != cache.text || s.sources != cache.sources || s.click_action != cache.click_action;
            *s = cache;
            changed
        };
        if changed {
            searchwin::notify_status();
            settingswin::notify_status();
        }
    }
}

// ---------------------------------------------------------------- hotkey

/// (Re)register the global hotkey. Never called in self-tests.
pub fn register_hotkey(text: &str) -> Result<(), String> {
    let hwnd = main_hwnd();
    // SAFETY: (un)registering a hotkey on our own window.
    unsafe {
        let _ = UnregisterHotKey(hwnd, HOTKEY_ID);
    }
    let r = match model::parse_hotkey(text) {
        None => Err(tf(S::HotkeyInvalid, &[&text])),
        // SAFETY: plain registration on our window.
        Some((mods, vk)) => unsafe { RegisterHotKey(hwnd, HOTKEY_ID, HOT_KEY_MODIFIERS(mods) | MOD_NOREPEAT, vk) }.map_err(|e| tf(S::HotkeyTaken, &[&text, &e])),
    };
    if let Err(e) = &r {
        log(&format!("hotkey: {e}"));
    }
    *shared().hotkey_error.lock().unwrap() = r.as_ref().err().cloned();
    r
}

// ---------------------------------------------------------------- main window

/// Class name of the main window of a profile (what a second instance looks for).
pub fn main_class_name(paths: &Paths) -> String {
    format!("GetyReimplMain-{}", util::profile_id(paths))
}

fn main_class(paths: &Paths) -> WStr {
    WStr::new(&main_class_name(paths))
}

unsafe extern "system" fn main_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    static TASKBAR_CREATED: OnceLock<u32> = OnceLock::new();
    // SAFETY: registering (or looking up) a well-known message name.
    let taskbar_created = *TASKBAR_CREATED.get_or_init(|| unsafe { RegisterWindowMessageW(w!("TaskbarCreated")) });
    match msg {
        WM_APP_SHOW => searchwin::show(),
        WM_HOTKEY => searchwin::toggle(),
        WM_APP_TRAY => tray::on_event(hwnd, lparam.0 as u32 & 0xFFFF),
        WM_COMMAND => tray::on_command(hwnd, (wparam.0 & 0xFFFF) as u32),
        WM_APP_RUN => run_ui_queue(),
        WM_TIMER if wparam.0 == TIMER_WARM_UP => {
            // SAFETY: one-shot timer on our own window.
            unsafe {
                let _ = KillTimer(hwnd, TIMER_WARM_UP);
            }
            searchwin::warm_up();
        }
        WM_APP_ENGINE => {
            if wparam.0 == 0 {
                let msg = shared().failed.lock().unwrap().clone().unwrap_or_default();
                report_error(hwnd, &tf(S::CannotStartHost, &[&msg]));
                // SAFETY: closing our own window ends the app.
                unsafe {
                    let _ = DestroyWindow(hwnd);
                }
            } else {
                refresh_status();
                if !shared().selftest {
                    wizard::offer_if_needed();
                }
            }
        }
        WM_APP_QUIT => {
            // SAFETY: closing our own window ends the app.
            unsafe {
                let _ = DestroyWindow(hwnd);
            }
        }
        WM_SETTINGCHANGE => searchwin::theme_changed(),
        WM_ENDSESSION if wparam.0 != 0 => {
            if let Some(e) = shared().engine() {
                e.stop();
            }
        }
        WM_DESTROY => {
            settingswin::close();
            wizard::close();
            searchwin::destroy();
            tray::remove(hwnd);
            // SAFETY: ends the message loop.
            unsafe { PostQuitMessage(0) };
        }
        m if m == taskbar_created && m != 0 => {
            if !shared().selftest {
                tray::add(hwnd);
            }
        }
        // SAFETY: default handling.
        _ => return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
    LRESULT(0)
}

/// Create the hidden main window and the search window; start the status
/// thread. Shared by normal runs and the self-test.
pub fn create_ui(shared: &Arc<Shared>) -> windows::core::Result<HWND> {
    let _ = SHARED.set(shared.clone());
    let class = main_class(&shared.paths);
    // SAFETY: class registration and creation of our own window.
    let hwnd = unsafe {
        let instance = GetModuleHandleW(None)?;
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(main_proc),
            hInstance: instance.into(),
            lpszClassName: class.pcwstr(),
            ..Default::default()
        };
        RegisterClassExW(&wc);
        // A hidden top-level window (not message-only: FindWindow must see it).
        CreateWindowExW(WINDOW_EX_STYLE(0), class.pcwstr(), w!("gety-reimpl"), WS_POPUP, 0, 0, 0, 0, None, None, instance, None)?
    };
    MAIN.store(hwnd.0 as isize, Ordering::SeqCst);
    // SAFETY: a one-shot timer on our own window.
    unsafe {
        SetTimer(hwnd, TIMER_WARM_UP, 1500, None);
    }
    searchwin::create(shared.clone())?;
    let s = shared.clone();
    std::thread::Builder::new().name("gy-ui-status".into()).spawn(move || status_thread(s)).ok();
    Ok(hwnd)
}

/// Wake the instance that owns this profile: it shows its search window.
pub fn wake_running(paths: &Paths) {
    let class = main_class(paths);
    // SAFETY: plain lookup and posting to the other instance's window.
    unsafe {
        if let Ok(other) = FindWindowW(class.pcwstr(), None) {
            let mut pid = 0u32;
            GetWindowThreadProcessId(other, Some(&mut pid));
            let _ = AllowSetForegroundWindow(pid);
            post(other, WM_APP_SHOW, 0, 0);
        }
    }
}

/// Process-wide initialisation shared by every mode.
fn init_process() -> windows::core::Result<()> {
    // SAFETY: process-wide initialisation on the main thread.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
        // Drag and drop needs OLE on the UI thread.
        windows::Win32::System::Ole::OleInitialize(None)?;
        let icc = INITCOMMONCONTROLSEX { dwSize: std::mem::size_of::<INITCOMMONCONTROLSEX>() as u32, dwICC: ICC_LISTVIEW_CLASSES | ICC_STANDARD_CLASSES };
        let _ = InitCommonControlsEx(&icc);
    }
    Ok(())
}

pub fn run() -> windows::core::Result<i32> {
    init_process()?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--screenshot") {
        util::attach_console();
        return crate::screenshot::run(&args);
    }
    if args.iter().any(|a| a == "--selftest") {
        util::attach_console();
        return crate::selftest::run(&args);
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        util::attach_console();
        println!("gety-reimpl [--show] | --screenshot <out.png> [options] | --selftest <report> (private desktop only)");
        return Ok(0);
    }

    let paths = Paths::default_location();
    util::set_log_dir(paths.logs());
    // Single instance per profile: wake the running one instead.
    let name = WStr::new(&util::instance_mutex_name(&paths));
    // SAFETY: a named mutex kept for the lifetime of the process.
    let _mutex = unsafe { CreateMutexW(None, true, name.pcwstr())? };
    // SAFETY: plain query right after the call above.
    if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
        wake_running(&paths);
        return Ok(0);
    }

    // The settings as stored at startup: the UI language and the hotkey.
    let settings = gy_host::settings::Settings::open(&paths.settings());
    i18n::set(util::resolve_language(&settings.str("general.language")));
    let shared = Shared::new(paths.clone(), false);
    let main = create_ui(&shared)?;
    {
        let s = shared.clone();
        let h = main.0 as isize;
        std::thread::Builder::new()
            .name("gy-host-start".into())
            .spawn(move || match gy_runtime::start(s.paths.clone(), None, false) {
                Ok(e) => {
                    e.set_sharing_gate(Some(Arc::new(crate::sharing::Prompt::default())));
                    s.set_engine(e);
                    post(hwnd_of(h), WM_APP_ENGINE, 1, 0);
                }
                Err(e) => {
                    s.set_failed(e.to_string());
                    post(hwnd_of(h), WM_APP_ENGINE, 0, 0);
                }
            })
            .ok();
    }
    tray::add(main);
    let hotkey = settings.str("general.hotkey");
    let _ = register_hotkey(if hotkey.is_empty() { "Alt+Space" } else { &hotkey });
    if args.iter().any(|a| a == "--show") {
        post(main, WM_APP_SHOW, 0, 0);
    }
    message_loop();
    shutdown(&shared);
    Ok(0)
}

pub fn message_loop() {
    let mut msg = MSG::default();
    // SAFETY: standard message loop.
    unsafe {
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

/// After the UI is gone: stop the host (saves the catalog) and remove its
/// record.
pub fn shutdown(shared: &Arc<Shared>) {
    if let Some(e) = shared.wait_engine(Duration::from_secs(30)) {
        e.stop();
        let _ = std::fs::remove_file(e.paths.host_record());
    }
}

/// Quit the app (tray menu).
pub fn quit() {
    // SAFETY: destroying our own main window ends the message loop.
    unsafe {
        let _ = DestroyWindow(main_hwnd());
    }
}

/// Open the profile folder in Explorer.
pub fn open_data_folder() {
    actions::open_folder(&shared().paths.base.to_string_lossy());
}
