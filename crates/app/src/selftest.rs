//! `--selftest <report> [--capture <png>]`: drives the real windows by
//! posting messages and checks what they do, then writes a report and exits
//! (0 = every check passed).
//!
//! It must run on a private desktop (`tests/hidden_selftest.rs` creates
//! one) and refuses to start on the interactive desktop. It registers no hotkey and no tray icon, never hides on focus
//! loss, and records file opens, Explorer and clipboard effects instead of
//! performing them. The profile is `GY_HOME`; a small corpus is written
//! into it. MCP client files are read from `APPDATA` / `USERPROFILE`, which
//! the launcher points at temporary folders.

use crate::app::{self, Shared};
use crate::model::{Filters, TypeFilter};
use crate::searchwin::{self, KEY_CTRL, KEY_SHIFT, WM_SW_KEY};
use crate::settingswin as st;
use crate::util::{self, WStr, post, pump_for, pump_until};
use crate::{actions, integrations, tray};
use gy_host::Paths;
use gy_host::keys::Group;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use windows::Win32::Foundation::*;
use windows::Win32::System::StationsAndDesktops::{GetThreadDesktop, GetUserObjectInformationW, UOI_NAME};
use windows::Win32::System::Threading::{CreateMutexW, GetCurrentThreadId};
use windows::Win32::UI::Controls::{LVM_GETITEMCOUNT};
use windows::Win32::UI::Input::KeyboardAndMouse::*;
use windows::Win32::UI::WindowsAndMessaging::*;

const WAIT: Duration = Duration::from_secs(15);

/// The report, rewritten after every line so a hung run still tells
/// where it stopped.
#[derive(Default)]
struct Report {
    path: String,
    text: String,
    failed: usize,
    passed: usize,
}

impl Report {
    fn check(&mut self, name: &str, ok: bool, detail: impl std::fmt::Display) {
        if ok {
            self.passed += 1;
            let _ = writeln!(self.text, "PASS {name}");
        } else {
            self.failed += 1;
            let _ = writeln!(self.text, "FAIL {name}: {detail}");
        }
        self.flush();
    }

    fn info(&mut self, line: impl std::fmt::Display) {
        let _ = writeln!(self.text, "INFO {line}");
        self.flush();
    }

    fn flush(&self) {
        let _ = std::fs::write(&self.path, &self.text);
    }
}

fn arg<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// Name of the desktop this thread runs on.
fn desktop_name() -> String {
    // SAFETY: the desktop handle is not owned (no close); the buffer is sized as passed.
    unsafe {
        let Ok(desk) = GetThreadDesktop(GetCurrentThreadId()) else { return String::new() };
        let mut buf = [0u16; 256];
        let mut needed = 0u32;
        if GetUserObjectInformationW(HANDLE(desk.0), UOI_NAME, Some(buf.as_mut_ptr() as *mut _), (buf.len() * 2) as u32, Some(&mut needed)).is_err() {
            return String::new();
        }
        util::from_wide(&buf)
    }
}

/// The corpus the test searches (written into the profile).
fn write_corpus(dir: &std::path::Path) -> std::io::Result<()> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir.join("items"))?;
    std::fs::create_dir_all(dir.join("travel"))?;
    let mut report = String::from("# Quarterly budget report\n\n");
    for i in 0..120 {
        let _ = writeln!(report, "Line {i}: the observatory reviews spending, staffing and telescope time for the quarter.");
    }
    report.push_str("\nThe budget grows by four percent; the budget committee meets in March.\n");
    std::fs::write(dir.join("Quarterly budget report.md"), report)?;
    std::fs::write(dir.join("budget-2026.txt"), "Budget planning for 2026: travel, hardware, salaries.\n")?;
    std::fs::write(dir.join("Meeting notes.txt"), "Agenda: hiring, the new budget, office move.\n")?;
    std::fs::write(dir.join("travel").join("Itinerary Tokyo.md"), "# Tokyo\nFlight, hotel and museum visits.\n")?;
    std::fs::write(dir.join("图书馆 计划.txt"), "图书馆的预算计划。\n")?;
    for i in 0..64 {
        std::fs::write(dir.join("items").join(format!("Budget item {i:02}.txt")), format!("Budget line item {i}: {} euros.\n", i * 100))?;
    }
    Ok(())
}

pub fn run(args: &[String]) -> windows::core::Result<i32> {
    let report_path = arg(args, "--selftest").unwrap_or("selftest-report.txt").to_string();
    let desk = desktop_name();
    if desk.eq_ignore_ascii_case("Default") || desk.eq_ignore_ascii_case("Winlogon") || desk.is_empty() {
        eprintln!("--selftest runs only on a private desktop (this is {desk:?}); use tests/hidden_selftest.rs");
        return Ok(2);
    }
    let paths = Paths::default_location();
    util::set_log_dir(paths.logs());
    actions::start_recording();
    let mut r = Report { path: report_path.clone(), ..Default::default() };
    r.info(format!("desktop {desk}, profile {}", paths.base.display()));
    let result = drive(&paths, args, &mut r);
    if let Err(e) = result {
        r.check("selftest ran to the end", false, e);
    }
    let _ = writeln!(r.text, "RESULT {} ({} passed, {} failed)", if r.failed == 0 { "PASS" } else { "FAIL" }, r.passed, r.failed);
    r.flush();
    print!("{}", r.text);
    Ok(if r.failed == 0 { 0 } else { 1 })
}

fn snap() -> searchwin::Snapshot {
    searchwin::snapshot().unwrap_or_default()
}

fn key(edit: HWND, vk: VIRTUAL_KEY) {
    post(edit, WM_KEYDOWN, vk.0 as usize, 0);
}

fn type_text(edit: HWND, text: &str) {
    for u in text.encode_utf16() {
        post(edit, WM_CHAR, u as usize, 0);
    }
}

fn memory(r: &mut Report, when: &str) -> u64 {
    let (p, w) = util::memory();
    r.info(format!("memory, {when}: private {}, working set {}", mb(p), mb(w)));
    p
}

fn mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

fn drive(paths: &Paths, args: &[String], r: &mut Report) -> Result<(), String> {
    let corpus = paths.base.join("selftest-corpus");
    write_corpus(&corpus).map_err(|e| format!("corpus: {e}"))?;

    // The host, as the app runs it (random API port: never clash with a real one).
    let engine = gy_runtime::start(paths.clone(), Some(0), false).map_err(|e| format!("host: {e}"))?;
    let shared = Shared::new(paths.clone(), true);
    shared.set_engine(engine.clone());
    let main = app::create_ui(&shared).map_err(|e| format!("windows: {e}"))?;
    let mutex_name = WStr::new(&util::instance_mutex_name(paths));
    // SAFETY: the single-instance mutex, held like a normal run holds it.
    let _mutex = unsafe { CreateMutexW(None, true, mutex_name.pcwstr()) }.map_err(|e| e.to_string())?;
    r.check("no hotkey registered", shared.hotkey_error.lock().unwrap().is_none(), "unexpected hotkey state");
    let (sw, edit) = searchwin::hwnds();

    // Add the corpus the way the folder picker does.
    let added = Arc::new(AtomicBool::new(false));
    let a = added.clone();
    app::add_folder(main, corpus.to_string_lossy().into_owned(), move |res| {
        a.store(res.is_ok(), Ordering::SeqCst);
    });
    pump_until(WAIT, || added.load(Ordering::SeqCst));
    r.check("add folder (connector.add)", added.load(Ordering::SeqCst), "the source was not added");
    engine.wait_idle(Duration::from_secs(60));
    pump_until(WAIT, || {
        let s = shared.status.lock().unwrap();
        !s.sources.is_empty() && s.value["indexing"]["pending_extract"] == 0 && s.value["indexing"]["files"].as_u64().unwrap_or(0) >= 60
    });
    let status = shared.status.lock().unwrap().clone();
    r.check("status line", status.value["indexing"]["files"].as_u64().unwrap_or(0) >= 60, &status.text);
    r.info(format!("status: {}", status.text));
    pump_until(WAIT, || snap().warmed);
    r.check("startup warm-up ran", snap().warmed && snap().rendering, format!("{:?}", (snap().warmed, snap().rendering)));
    pump_for(Duration::from_millis(500));
    memory(r, "before the window was first shown (warmed renderer kept)");
    post(sw, WM_TIMER, searchwin::TIMER_RELEASE, 0);
    pump_until(WAIT, || !snap().rendering);
    pump_for(Duration::from_millis(500));
    memory(r, "before the window was first shown (renderer released after the delay)");
    searchwin::warm_up_again();
    pump_for(Duration::from_millis(300));

    // Second instance: the mutex exists and FindWindow reaches our main window.
    // SAFETY: probing the named mutex like a second process would.
    let second = unsafe { CreateMutexW(None, false, mutex_name.pcwstr()) };
    // SAFETY: plain query right after the call.
    let exists = unsafe { GetLastError() } == ERROR_ALREADY_EXISTS;
    if let Ok(h) = second {
        // SAFETY: our own extra handle.
        unsafe {
            let _ = CloseHandle(h);
        }
    }
    r.check("single instance: mutex already exists", exists, "a second instance would not notice the first");
    let class = WStr::new(&app::main_class_name(paths));
    // SAFETY: plain lookup.
    let found = unsafe { FindWindowW(class.pcwstr(), None) }.ok();
    r.check("single instance: FindWindow finds the main window", found == Some(main), format!("{found:?} vs {main:?}"));
    let t = std::time::Instant::now();
    app::wake_running(paths);
    pump_until(WAIT, || snap().visible);
    // SAFETY: forcing the pending paint of our own window now.
    unsafe {
        let _ = windows::Win32::Graphics::Gdi::UpdateWindow(sw);
    }
    r.info(format!("first show (wake-up message → window visible and painted): {:.1} ms", t.elapsed().as_secs_f64() * 1e3));
    r.check("wake-up message shows the search window", snap().visible, "window not visible");
    // SAFETY: plain query.
    r.check("search window is visible to Windows", unsafe { IsWindowVisible(sw) }.as_bool(), "IsWindowVisible = false");

    // Typing searches (debounced), results arrive by sequence number.
    type_text(edit, "budget");
    pump_until(WAIT, || {
        let s = snap();
        s.query == "budget" && !s.searching && !s.titles.is_empty()
    });
    let s = snap();
    r.check("typing runs the search", s.query == "budget" && s.total >= 66, format!("query {:?}, total {}", s.query, s.total));
    let matches = s.titles.iter().zip(&s.strategies).all(|(t, &m)| (m & 1 != 0 && t.to_lowercase().contains("budget")) || m & 2 != 0);
    r.check("every result matches by title or content", matches, format!("{:?}", s.titles.iter().zip(&s.strategies).take(8).collect::<Vec<_>>()));
    let content = s.strategies.iter().zip(&s.snippets).filter(|(m, _)| **m & 2 != 0).collect::<Vec<_>>();
    r.check("content matches carry snippets", !content.is_empty() && content.iter().all(|(_, n)| **n > 0), format!("{content:?}"));
    r.check("first page has 50 rows", s.titles.len() == crate::model::PAGE, s.titles.len());
    pump_for(Duration::from_millis(200));
    r.check("rows are drawn", snap().rows_drawn > 3, snap().rows_drawn);
    memory(r, "window shown with 50 results");
    // A quick second query replaces the first (stale replies dropped).
    type_text(edit, " report");
    pump_until(WAIT, || {
        let s = snap();
        s.query == "budget report" && !s.searching
    });
    let s = snap();
    r.check("refined query ranks the matching title first", s.titles.first().is_some_and(|t| t == "Quarterly budget report.md"), format!("{} {:?}", s.total, &s.titles[..s.titles.len().min(5)]));
    for _ in 0..7 {
        post(edit, WM_CHAR, 0x08, 0); // Backspace × 7
    }
    pump_until(WAIT, || {
        let s = snap();
        s.query == "budget" && !s.searching
    });

    // Keyboard navigation.
    key(edit, VK_DOWN);
    pump_until(WAIT, || snap().selected == 1);
    r.check("Down selects the next row", snap().selected == 1, snap().selected);
    key(edit, VK_UP);
    pump_until(WAIT, || snap().selected == 0);
    r.check("Up selects the previous row", snap().selected == 0, snap().selected);
    key(edit, VK_NEXT);
    pump_until(WAIT, || snap().selected > 1);
    let after_pgdn = snap();
    r.check("PgDn moves a page", after_pgdn.selected > 1, after_pgdn.selected);
    // Paging: walking to the end loads the next page.
    for _ in 0..30 {
        key(edit, VK_NEXT);
    }
    pump_until(WAIT, || {
        let s = snap();
        s.titles.len() == s.total
    });
    let s = snap();
    r.check("scrolling to the end loads more results", s.titles.len() == s.total && s.total > crate::model::PAGE, format!("{} of {}", s.titles.len(), s.total));
    r.check("selection stays visible", s.scroll <= s.selected, format!("scroll {} selected {}", s.scroll, s.selected));
    key(edit, VK_PRIOR);
    for _ in 0..30 {
        key(edit, VK_PRIOR);
    }
    pump_until(WAIT, || snap().selected == 0);

    // Preview: Ctrl+P, loads the selected document with highlights.
    post(sw, WM_SW_KEY, b'P' as usize, KEY_CTRL);
    pump_until(WAIT, || snap().preview.is_some());
    let s = snap();
    let first = s.titles.first().cloned().unwrap_or_default();
    match &s.preview {
        Some((title, highlights, excerpt)) => {
            r.check("preview opens for the selected result", s.preview_open && *title == first, format!("{title} vs {first}"));
            r.check("preview highlights the query", *highlights >= 1, format!("{highlights} highlights; {excerpt:?}"));
        }
        None => r.check("preview opens for the selected result", false, "no preview loaded"),
    }
    key(edit, VK_DOWN);
    pump_until(WAIT, || snap().preview.as_ref().is_some_and(|p| Some(&p.0) == snap().titles.get(1)));
    let s = snap();
    r.check("preview follows the selection", s.preview.as_ref().map(|p| &p.0) == s.titles.get(1), format!("{:?}", s.preview.as_ref().map(|p| &p.0)));
    let report_title = "Quarterly budget report.md";
    if let Some(i) = s.titles.iter().position(|t| t == report_title) {
        for _ in 0..(i as isize - s.selected as isize).max(0) {
            key(edit, VK_DOWN);
        }
        pump_until(WAIT, || snap().preview.as_ref().is_some_and(|p| p.0 == report_title));
        let s = snap();
        r.check(
            "long preview highlights every occurrence",
            s.preview.as_ref().is_some_and(|p| p.0 == report_title && p.1 >= 3),
            format!("{:?}", s.preview.as_ref().map(|p| (&p.0, p.1))),
        );
    }
    if let Some(png) = arg(args, "--capture") {
        pump_for(Duration::from_millis(300));
        match capture(sw, png) {
            Ok(()) => r.info(format!("captured the live search window to {png}")),
            Err(e) => r.info(format!("window capture not available here: {e}")),
        }
    }

    // Actions (recorded, not performed).
    let selected_path = || {
        let s = snap();
        s.paths.get(s.selected).cloned().unwrap_or_default()
    };
    let path = selected_path();
    post(sw, WM_SW_KEY, b'C' as usize, KEY_CTRL);
    pump_until(WAIT, || actions::recorded().iter().any(|e| e.starts_with("copy-path")));
    r.check("Ctrl+C copies the path", actions::recorded().contains(&format!("copy-path {path}")), format!("{:?}", actions::recorded()));
    post(sw, WM_SW_KEY, b'C' as usize, KEY_CTRL | KEY_SHIFT);
    pump_until(WAIT, || actions::recorded().iter().any(|e| e.starts_with("copy-file")));
    r.check("Ctrl+Shift+C copies the file", actions::recorded().contains(&format!("copy-file {path}")), format!("{:?}", actions::recorded()));
    key(edit, VK_RETURN);
    pump_until(WAIT, || !snap().visible);
    r.check("Enter opens the file and hides", actions::recorded().contains(&format!("open {path}")) && !snap().visible, format!("{:?}", actions::recorded()));
    let t = std::time::Instant::now();
    // SAFETY: the hotkey path: the main window's show message, then the paint.
    unsafe {
        SendMessageW(main, app::WM_APP_SHOW, WPARAM(0), LPARAM(0));
        let _ = windows::Win32::Graphics::Gdi::UpdateWindow(sw);
    }
    r.info(format!("show again (hotkey path: show message → window visible and painted): {:.1} ms", t.elapsed().as_secs_f64() * 1e3));
    pump_until(WAIT, || snap().visible && !snap().searching);
    let path = selected_path();
    post(sw, WM_SW_KEY, VK_RETURN.0 as usize, KEY_CTRL);
    pump_until(WAIT, || !snap().visible);
    r.check("Ctrl+Enter reveals in Explorer", actions::recorded().contains(&format!("reveal {path}")), format!("{:?}", actions::recorded()));
    post(main, app::WM_APP_SHOW, 0, 0);
    pump_until(WAIT, || snap().visible && !snap().searching);

    // Filters.
    let before = snap().total;
    searchwin::set_filters(Filters { ty: TypeFilter::Markdown, ..Default::default() });
    pump_until(WAIT, || {
        let s = snap();
        !s.searching && s.filters.ty == TypeFilter::Markdown
    });
    let s = snap();
    r.check(
        "type filter (Markdown)",
        s.total >= 1 && s.total < before && s.paths.iter().all(|p| p.ends_with(".md")),
        format!("{} results: {:?}", s.total, s.paths),
    );
    let source = shared.status.lock().unwrap().sources.first().map(|(id, _)| id.clone());
    searchwin::set_filters(Filters { source: Some("no-such-source".into()), ..Default::default() });
    pump_until(WAIT, || !snap().searching && snap().filters.source.is_some());
    r.check("source filter (unknown source → nothing)", snap().total == 0, snap().total);
    searchwin::set_filters(Filters { source, ..Default::default() });
    pump_until(WAIT, || !snap().searching && snap().total > 0);
    r.check("source filter (the corpus)", snap().total == before, format!("{} vs {before}", snap().total));
    searchwin::set_filters(Filters::default());
    pump_until(WAIT, || !snap().searching);

    // Focus: Tab moves to the list, Space there toggles the preview.
    key(edit, VK_TAB);
    pump_until(Duration::from_secs(2), || snap().list_focus);
    if snap().list_focus {
        post(sw, WM_KEYDOWN, VK_SPACE.0 as usize, 0);
        pump_until(WAIT, || !snap().preview_open);
        r.check("Space in the list toggles the preview", !snap().preview_open, "preview still open");
        // Typing in the list continues the query.
        post(sw, WM_CHAR, 's' as usize, 0);
        pump_until(WAIT, || snap().query == "budgets" || !snap().list_focus);
        r.check("typing in the list goes to the query", !snap().list_focus, "focus stayed in the list");
        post(edit, WM_CHAR, 0x08, 0);
    } else {
        r.info("keyboard focus is not available on this desktop; Tab/Space checks skipped");
        post(sw, WM_SW_KEY, b'P' as usize, KEY_CTRL);
    }
    pump_until(WAIT, || !snap().preview_open);

    // Esc clears, then hides.
    key(edit, VK_ESCAPE);
    pump_until(WAIT, || snap().query.is_empty());
    r.check("Esc clears the query", snap().query.is_empty() && snap().titles.is_empty(), format!("{:?}", snap().query));
    key(edit, VK_ESCAPE);
    pump_until(WAIT, || !snap().visible);
    r.check("second Esc hides the window", !snap().visible, "still visible");

    let hidden = memory(r, "window hidden after search and preview");
    r.check("private memory < 60 MB right after hiding", hidden < 60 << 20, mb(hidden));
    post(sw, WM_TIMER, searchwin::TIMER_RELEASE, 0);
    pump_until(WAIT, || !snap().rendering);
    r.check("the renderer is released a while after hiding", !snap().rendering, "factory still alive");
    memory(r, "five minutes after hiding (renderer released)");
    settings(&engine, r, arg(args, "--capture").map(|p| p.replace(".png", "-settings.png")));
    memory(r, "settings window closed");

    // Tray menu: status entry, pause / resume.
    let entries = tray::entries();
    let status_entry = entries.iter().flatten().find(|(id, ..)| *id == tray::CMD_STATUS).map(|(_, t, _)| t.clone()).unwrap_or_default();
    r.check("tray menu shows the status", status_entry.contains("documents indexed"), &status_entry);
    tray::on_command(main, tray::CMD_PAUSE);
    pump_until(WAIT, || engine.paused.load(Ordering::SeqCst) && shared.status.lock().unwrap().paused);
    r.check("tray: pause indexing", engine.paused.load(Ordering::SeqCst), "not paused");
    tray::on_command(main, tray::CMD_PAUSE);
    pump_until(WAIT, || !engine.paused.load(Ordering::SeqCst));
    r.check("tray: resume indexing", !engine.paused.load(Ordering::SeqCst), "still paused");
    tray::on_command(main, tray::CMD_DATA_FOLDER);
    r.check("tray: open data folder", actions::recorded().iter().any(|e| e.starts_with("open-folder")), format!("{:?}", actions::recorded()));

    // The CLI socket answers while the app runs.
    let endpoint = paths.endpoint();
    let cli = std::thread::spawn(move || gy_host::ipc::call(&endpoint, &serde_json::json!({"method": "status"})));
    let reply = cli.join().map_err(|_| "cli thread panicked")?;
    r.check("CLI socket answers (gy status)", reply.as_ref().is_ok_and(|v| v["ok"] == true), format!("{reply:?}"));
    r.check("REST/MCP server is listening", engine.api_url.lock().unwrap().is_some(), "no API address");

    // Idle with every window hidden, after the release timer.
    post(sw, WM_TIMER, searchwin::TIMER_RELEASE, 0);
    pump_for(Duration::from_secs(3));
    let (p1, w1) = util::memory();
    r.info(format!("memory idle, window hidden (after use): private {}, working set {}", mb(p1), mb(w1)));
    r.check("idle private memory < 60 MB", p1 < 60 << 20, mb(p1));

    // Quit through the tray command: the loop ends, the host stops.
    tray::on_command(main, tray::CMD_QUIT);
    pump_for(Duration::from_millis(300));
    app::shutdown(&shared);
    r.check("quit stops the host and removes its record", !paths.host_record().exists(), "host record still present");
    Ok(())
}

/// The settings window: sources, switches, keys and "Connect AI apps".
fn settings(engine: &Arc<gy_host::Engine>, r: &mut Report, capture_to: Option<String>) {
    let command = |id: usize| {
        if let (Some(h), Some(c)) = (st::hwnd(), st::control(id)) {
            post(h, WM_COMMAND, id | ((BN_CLICKED as usize) << 16), c.0 as isize);
        }
    };
    st::show();
    pump_until(WAIT, || st::data().is_some_and(|d| !d.sources.is_empty()));
    let d = st::data().unwrap_or_default();
    // SAFETY: plain list-view query.
    let rows = st::control(st::ID_SOURCES).map(|l| unsafe { SendMessageW(l, LVM_GETITEMCOUNT, WPARAM(0), LPARAM(0)).0 }).unwrap_or(-1);
    r.check("settings: sources listed", d.sources.len() == 1 && rows == 1, format!("{} sources, {rows} rows", d.sources.len()));
    r.check("settings: switches reflect the settings", d.ocr && d.semantic && !d.paused, format!("{d:?}"));

    // OCR switch.
    if let Some(c) = st::control(st::ID_OCR) {
        // SAFETY: clicking our own check box (as the user would).
        unsafe {
            SendMessageW(c, BM_CLICK, WPARAM(0), LPARAM(0));
        }
    }
    pump_until(WAIT, || !engine.settings.bool("general.ocr.enabled"));
    r.check("settings: OCR switch", !engine.settings.bool("general.ocr.enabled"), "still on");
    if let Some(c) = st::control(st::ID_OCR) {
        // SAFETY: as above.
        unsafe {
            SendMessageW(c, BM_CLICK, WPARAM(0), LPARAM(0));
        }
    }
    pump_until(WAIT, || engine.settings.bool("general.ocr.enabled"));

    // Hotkey (saved; not registered in a self-test).
    if let Some(c) = st::control(st::ID_HOTKEY) {
        let t = WStr::new("Ctrl+Alt+G");
        // SAFETY: setting our own edit control's text.
        unsafe {
            let _ = SetWindowTextW(c, t.pcwstr());
        }
    }
    command(st::ID_HOTKEY_APPLY);
    pump_until(WAIT, || engine.settings.str("general.hotkey") == "Ctrl+Alt+G");
    r.check("settings: hotkey saved", engine.settings.str("general.hotkey") == "Ctrl+Alt+G", engine.settings.str("general.hotkey"));

    // Keys: create shows the secret once.
    if let Some(c) = st::control(st::ID_KEY_NAME) {
        let t = WStr::new("selftest");
        // SAFETY: setting our own edit control's text.
        unsafe {
            let _ = SetWindowTextW(c, t.pcwstr());
        }
    }
    command(st::ID_KEY_MCP);
    pump_until(WAIT, || st::control_text(st::ID_SECRET).starts_with("gy_mcp_"));
    let secret = st::control_text(st::ID_SECRET);
    r.check("settings: MCP key created and shown", engine.keys.verify(&secret) == Some(Group::Mcp), &secret);
    pump_until(WAIT, || st::data().is_some_and(|d| d.keys.iter().any(|k| k.1 == "selftest")));
    r.check("settings: key listed", st::data().is_some_and(|d| d.keys.iter().any(|k| k.1 == "selftest")), "not listed");

    // Connect AI apps: Cursor (HTTP entry), VS Code (a user's entry is kept), Claude (not installed here).
    let dirs = integrations::Dirs::from_env();
    let cursor = integrations::Client::Cursor.config_path(&dirs);
    let d = st::data().unwrap_or_default();
    r.check("settings: client states", d.clients.first() == Some(&integrations::Status::AppMissing) && d.clients.get(2) == Some(&integrations::Status::Foreign), format!("{:?}", d.clients));
    command(st::ID_CLIENT + 3 + 1);
    let cursor_entry = || -> Option<serde_json::Value> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(cursor.as_ref()?).ok()?).ok()?;
        v["mcpServers"].get("gety").cloned()
    };
    pump_until(WAIT, || cursor_entry().is_some());
    let entry = cursor_entry().unwrap_or_default();
    let bearer = entry["headers"]["Authorization"].as_str().unwrap_or("").trim_start_matches("Bearer ").to_string();
    r.check(
        "connect Cursor writes a working MCP entry",
        entry[integrations::MARKER_KEY] == integrations::MARKER
            && entry["url"].as_str().is_some_and(|u| u.ends_with("/mcp"))
            && engine.keys.verify(&bearer) == Some(Group::Mcp),
        format!("{entry}"),
    );
    let vscode = integrations::Client::VsCode.config_path(&dirs);
    let before = vscode.as_ref().and_then(|p| std::fs::read(p).ok());
    command(st::ID_CLIENT + 6 + 1);
    pump_for(Duration::from_millis(800));
    let after = vscode.as_ref().and_then(|p| std::fs::read(p).ok());
    r.check("connect VS Code leaves the user's own entry alone", before.is_some() && before == after, "the file changed");
    command(st::ID_CLIENT + 3 + 2);
    pump_until(WAIT, || cursor_entry().is_none());
    r.check("remove Cursor entry and its key", cursor_entry().is_none() && !engine.keys.list(Group::Mcp).iter().any(|k| k.name == "cursor"), "entry or key left");
    r.info(format!("settings message: {}", st::control_text(st::ID_MESSAGE)));
    if let (Some(png), Some(h)) = (capture_to, st::hwnd()) {
        pump_for(Duration::from_millis(300));
        match capture(h, &png) {
            Ok(()) => r.info(format!("captured the settings window to {png}")),
            Err(e) => r.info(format!("settings capture not available here: {e}")),
        }
    }
    st::close();
    pump_for(Duration::from_millis(200));
    r.check("settings window closes", st::hwnd().is_none(), "still open");
}

/// Copy the live window into a PNG: the window draws itself into a memory
/// DC (`WM_PRINTCLIENT`, our Direct2D path), its child controls through
/// `WM_PRINT` at their positions.
fn capture(hwnd: HWND, out: &str) -> windows::core::Result<()> {
    use windows::Win32::Graphics::Gdi::*;
    use windows::Win32::Graphics::Imaging::*;
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, IStream};
    use windows::core::{HSTRING, Interface};
    const PRF_CHECKVISIBLE: isize = 0x1;
    const PRF_NONCLIENT: isize = 0x2;
    const PRF_CLIENT: isize = 0x4;
    const PRF_ERASEBKGND: isize = 0x8;
    const PRF_CHILDREN: isize = 0x10;
    // SAFETY: GDI objects created, used and released here; the windows are
    // ours (this thread); COM objects are local.
    unsafe {
        let mut rc = RECT::default();
        GetClientRect(hwnd, &mut rc)?;
        let (w, h) = ((rc.right - rc.left).max(1), (rc.bottom - rc.top).max(1));
        let screen = GetDC(None);
        let mem = CreateCompatibleDC(screen);
        let bmp = CreateCompatibleBitmap(screen, w, h);
        let old = SelectObject(mem, bmp);
        SendMessageW(hwnd, WM_PRINTCLIENT, WPARAM(mem.0 as usize), LPARAM(PRF_CLIENT | PRF_ERASEBKGND));
        let mut child = GetWindow(hwnd, GW_CHILD).unwrap_or_default();
        while !child.0.is_null() {
            if IsWindowVisible(child).as_bool() {
                let mut cr = RECT::default();
                let _ = GetWindowRect(child, &mut cr);
                let mut pt = POINT { x: cr.left, y: cr.top };
                let _ = ScreenToClient(hwnd, &mut pt);
                let mut prev = POINT::default();
                let _ = SetViewportOrgEx(mem, pt.x, pt.y, Some(&mut prev));
                SendMessageW(child, WM_PRINT, WPARAM(mem.0 as usize), LPARAM(PRF_CHECKVISIBLE | PRF_NONCLIENT | PRF_CLIENT | PRF_ERASEBKGND | PRF_CHILDREN));
                let _ = SetViewportOrgEx(mem, prev.x, prev.y, None);
            }
            child = GetWindow(child, GW_HWNDNEXT).unwrap_or_default();
        }
        SelectObject(mem, old);
        let _ = DeleteDC(mem);
        ReleaseDC(None, screen);
        let wic: IWICImagingFactory = CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)?;
        let bitmap = wic.CreateBitmapFromHBITMAP(bmp, None, WICBitmapIgnoreAlpha);
        let _ = DeleteObject(bmp);
        let bitmap = bitmap?;
        let stream = wic.CreateStream()?;
        stream.InitializeFromFilename(&HSTRING::from(out), 0x4000_0000)?;
        let encoder = wic.CreateEncoder(&GUID_ContainerFormatPng, std::ptr::null())?;
        encoder.Initialize(&stream.cast::<IStream>()?, WICBitmapEncoderNoCache)?;
        let mut frame: Option<IWICBitmapFrameEncode> = None;
        encoder.CreateNewFrame(&mut frame, std::ptr::null_mut())?;
        let frame = frame.ok_or_else(|| windows::core::Error::from(E_FAIL))?;
        frame.Initialize(None)?;
        frame.SetSize(w as u32, h as u32)?;
        let mut fmt = GUID_WICPixelFormat32bppBGR;
        frame.SetPixelFormat(&mut fmt)?;
        frame.WriteSource(&bitmap.cast::<IWICBitmapSource>()?, std::ptr::null())?;
        frame.Commit()?;
        encoder.Commit()
    }
}
