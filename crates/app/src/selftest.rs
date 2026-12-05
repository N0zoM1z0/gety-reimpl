//! `--selftest <report> [--capture <png>]`: drives the real windows by
//! posting messages and checks what they do, then writes a report and exits
//! (0 = every check passed).
//!
//! It must run on a private desktop (`tests/hidden_selftest.rs` creates
//! one) and refuses to start on the interactive desktop. It registers no hotkey and no tray icon, never hides on focus
//! loss, and records file opens, Explorer and clipboard effects instead of
//! performing them. The profile is `GY_HOME`; a small corpus is written
//! into it (text, a PNG made here, a file type without a preview handler).
//! The launcher points `APPDATA` / `USERPROFILE` at temporary folders. The
//! scope wizard gets temporary folders as its candidates (never the user's
//! real known folders), drags
//! are checked on their data object (no drag loop starts), and the UI runs
//! in English except for the language checks.

use crate::app::{self, Shared};
use crate::i18n::{self, Lang, S};
use crate::model::{Filters, TypeFilter};
use crate::scope::{self, Candidate, Kind};
use crate::searchwin::{self, KEY_CTRL, KEY_SHIFT, WM_SW_KEY};
use crate::settingswin as st;
use crate::util::{self, WStr, post, pump_for, pump_until};
use crate::{actions, imaging, syspreview, tray, wizard};
use gy_host::Paths;
use gy_host::keys::Group;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use windows::Win32::Foundation::*;
use windows::Win32::System::StationsAndDesktops::{GetThreadDesktop, GetUserObjectInformationW, UOI_NAME};
use windows::Win32::System::Threading::{CreateMutexW, GetCurrentThreadId};
use windows::Win32::UI::Controls::LVM_GETITEMCOUNT;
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
    // A type no preview handler is registered for (and no valid content).
    std::fs::write(dir.join("Observatory memo.hwpx"), b"not a real HWPX document")?;
    let png = dir.join(IMAGE_NAME);
    imaging::write_png(&png.to_string_lossy(), &test_image()).map_err(std::io::Error::other)?;
    // A PDF only when PDFium is provided: the host would download it otherwise.
    if pdf_enabled() {
        std::fs::write(dir.join(PDF_NAME), test_pdf())?;
    }
    Ok(())
}

const PDF_NAME: &str = "Observatory review.pdf";

/// PDF checks run when `GY_PDFIUM` names a PDFium build.
fn pdf_enabled() -> bool {
    std::env::var_os("GY_PDFIUM").is_some_and(|p| !p.is_empty())
}

/// Three letter pages of Helvetica text; "spectrograph" first appears on
/// page 2.
fn test_pdf() -> Vec<u8> {
    let pages: [&[&str]; 3] = [
        &["Observatory annual review", "Dome repairs and staffing."],
        &["Instruments", "The new spectrograph arrives in May.", "Spectrograph calibration follows."],
        &["Appendix", "Budget tables for the spectrograph."],
    ];
    let mut objs: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        format!("<< /Type /Pages /Kids [{}] /Count {} >>", (0..pages.len()).map(|i| format!("{} 0 R", 4 + 2 * i)).collect::<Vec<_>>().join(" "), pages.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
    ];
    for (i, lines) in pages.iter().enumerate() {
        objs.push(format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>", 5 + 2 * i));
        let mut content = String::from("BT /F1 20 Tf 72 700 Td 30 TL\n");
        for l in *lines {
            let _ = writeln!(content, "({l}) Tj T*");
        }
        content.push_str("ET\n");
        objs.push(format!("<< /Length {} >>\nstream\n{content}endstream", content.len()));
    }
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).as_bytes());
    out
}

const IMAGE_NAME: &str = "Nebula photo.png";
const IMAGE_W: u32 = 320;
const IMAGE_H: u32 = 200;

/// Left half red, right half blue.
fn test_image() -> imaging::Pixels {
    let mut data = Vec::with_capacity((IMAGE_W * IMAGE_H * 4) as usize);
    for _ in 0..IMAGE_H {
        for x in 0..IMAGE_W {
            data.extend_from_slice(if x < IMAGE_W / 2 { &[0, 0, 255, 255] } else { &[255, 0, 0, 255] });
        }
    }
    imaging::Pixels { width: IMAGE_W, height: IMAGE_H, data }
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
    // No model downloads in a self-test: the test image is not sent to OCR,
    // and semantic search (on) points at an empty model folder, so it stays
    // "not ready" instead of fetching and loading the embedding model in
    // the middle of the memory measurements.
    let profile_settings = gy_host::settings::Settings::open(&paths.settings());
    profile_settings.set_value("file_type_policies.image", serde_json::json!({"ocr": false}))?;
    let no_model = paths.base.join("no-model");
    let _ = std::fs::create_dir_all(&no_model);
    profile_settings.set_value("general.semantic.model_dir", serde_json::json!(no_model.to_string_lossy()))?;

    // The host, as the app runs it (random API port: never clash with a real one).
    let engine = gy_runtime::start(paths.clone(), Some(0), false).map_err(|e| format!("host: {e}"))?;
    let shared = Shared::new(paths.clone(), true);
    shared.set_engine(engine.clone());
    // English, whatever the machine's display language (the language
    // checks below switch on purpose).
    // SAFETY: plain query.
    let ui_lang = unsafe { windows::Win32::Globalization::GetUserDefaultUILanguage() };
    r.info(format!("general.language = {:?}; `auto` here means {:?} (Windows display language {ui_lang:#06x})", engine.settings.str("general.language"), Lang::resolve("auto", ui_lang)));
    // (`GY_SELFTEST_LANG=zh-CN` runs it in Chinese to measure memory; the
    // checks that read English texts then fail.)
    i18n::set(std::env::var("GY_SELFTEST_LANG").map_or(Lang::En, |l| Lang::resolve(&l, ui_lang)));
    let main = app::create_ui(&shared).map_err(|e| format!("windows: {e}"))?;
    let mutex_name = WStr::new(&util::instance_mutex_name(paths));
    // SAFETY: the single-instance mutex, held like a normal run holds it.
    let _mutex = unsafe { CreateMutexW(None, true, mutex_name.pcwstr()) }.map_err(|e| e.to_string())?;
    r.check("no hotkey registered", shared.hotkey_error.lock().unwrap().is_none(), "unexpected hotkey state");
    let (sw, edit) = searchwin::hwnds();

    if skipped("wizard") {
        r.info("wizard checks skipped (GY_SELFTEST_SKIP)");
    } else {
        wizard_checks(&engine, r, main, &paths.base, arg(args, "--capture").map(|p| p.replace(".png", "-wizard.png")));
    }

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

    if skipped("preview") {
        r.info("image, drag and system preview checks skipped (GY_SELFTEST_SKIP)");
    } else {
        preview_checks(sw, edit, r, &corpus, arg(args, "--capture").map(|p| p.replace(".png", "-image.png")));
    }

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
    // Before the tray checks: they read the English status line, and the
    // idle measurement at the end then comes as long after the last use
    // of the window as without these checks.
    if skipped("language") {
        r.info("language checks skipped (GY_SELFTEST_SKIP)");
    } else {
        language_checks(&engine, r, main, sw, edit, arg(args, "--capture").map(|p| p.replace(".png", "-zh.png")));
        memory(r, "after the language checks (windows hidden or closed)");
    }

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
    // A few seconds later: background work after the last use has settled.
    pump_for(Duration::from_secs(5));
    memory(r, "idle, 8 s after the release (after use)");

    // Quit through the tray command: the loop ends, the host stops.
    tray::on_command(main, tray::CMD_QUIT);
    pump_for(Duration::from_millis(300));
    app::shutdown(&shared);
    r.check("quit stops the host and removes its record", !paths.host_record().exists(), "host record still present");
    Ok(())
}

/// Whether `GY_SELFTEST_SKIP` (comma list: wizard, preview, image, drag,
/// system, pdf, language) names a group of checks (for measuring their cost).
fn skipped(what: &str) -> bool {
    std::env::var("GY_SELFTEST_SKIP").is_ok_and(|v| v.split(',').any(|s| s.trim().eq_ignore_ascii_case(what)))
}

fn click(hwnd: Option<HWND>, id: usize) {
    if let Some(h) = hwnd {
        post(h, WM_COMMAND, id | ((BN_CLICKED as usize) << 16), 0);
    }
}

/// The scope wizard on the empty profile: offered, adds what is ticked,
/// remembered; the tray entry opens it again; Skip adds nothing.
fn wizard_checks(engine: &Arc<gy_host::Engine>, r: &mut Report, main: HWND, base: &std::path::Path, capture_to: Option<String>) {
    let dir = base.join("wizard");
    let mk = |n: &str| {
        let p = dir.join(n);
        let _ = std::fs::create_dir_all(&p);
        p.to_string_lossy().into_owned()
    };
    let (docs, desk, down, extra, drive) = (mk("Documents"), mk("Desktop"), mk("Downloads"), mk("Extra"), mk("Drive"));
    wizard::set_candidates_override(Some(vec![
        Candidate::new(Kind::Known, "Documents", &docs, true),
        Candidate::new(Kind::Known, "Desktop", &desk, true),
        Candidate::new(Kind::Known, "Downloads", &down, false),
        Candidate::new(Kind::Drive, "Test drive", &drive, false),
    ]));
    let state = scope::state_path(base);
    r.check("wizard: due on an empty profile", scope::should_offer(engine.sources().len(), &scope::load_state(&state)), format!("{} sources", engine.sources().len()));
    wizard::offer_if_needed();
    pump_until(WAIT, || wizard::hwnd().is_some());
    // SAFETY: plain query.
    let visible = wizard::hwnd().is_some_and(|h| unsafe { IsWindowVisible(h) }.as_bool());
    r.check("wizard: appears on an empty profile", visible, "no wizard window");
    let (folders, drives) = (wizard::rows(wizard::ID_FOLDERS), wizard::rows(wizard::ID_DRIVES));
    r.check(
        "wizard: lists the folders and drives, known folders ticked",
        folders.len() == 3 && drives.len() == 1 && folders[0].2 && folders[1].2 && !folders[2].2 && !drives[0].2,
        format!("{folders:?} {drives:?}"),
    );
    if let (Some(png), Some(h)) = (&capture_to, wizard::hwnd()) {
        match imaging::capture_window(h, png) {
            Ok(()) => r.info(format!("captured the wizard to {png}")),
            Err(e) => r.info(format!("wizard capture not available here: {e}")),
        }
    }
    // Untick Desktop, tick Downloads, add a folder as the picker would.
    wizard::set_row_checked(wizard::ID_FOLDERS, 1, false);
    wizard::set_row_checked(wizard::ID_FOLDERS, 2, true);
    let added = wizard::add_candidate(&extra);
    let again = wizard::add_candidate(&docs.to_uppercase());
    let rows = wizard::rows(wizard::ID_FOLDERS);
    r.check("wizard: Add folder lists a folder once, ticked", added && !again && rows.len() == 4 && rows[3].2, format!("{rows:?}"));
    click(wizard::hwnd(), wizard::ID_INDEX);
    pump_until(WAIT, || wizard::hwnd().is_none());
    let paths: Vec<String> = engine.sources().iter().map(|s| s.path.clone()).collect();
    let want = [&docs, &down, &extra];
    r.check(
        "wizard: Index adds the ticked places (connector.add)",
        wizard::hwnd().is_none() && paths.len() == 3 && want.iter().all(|w| paths.iter().any(|p| p.eq_ignore_ascii_case(w))),
        format!("{paths:?}; message {:?}", wizard::message()),
    );
    r.check("wizard: the answer is remembered", scope::load_state(&state).wizard_done, "app-state.json not written");
    wizard::offer_if_needed();
    pump_for(Duration::from_millis(800));
    r.check("wizard: not offered again", wizard::hwnd().is_none(), "offered a second time");
    // The tray entry opens it any time; indexed places are marked; Skip adds nothing.
    tray::on_command(main, tray::CMD_WIZARD);
    pump_until(WAIT, || wizard::hwnd().is_some());
    let rows = wizard::rows(wizard::ID_FOLDERS);
    let marked: Vec<&(String, String, bool)> = rows.iter().filter(|r| r.0.contains("already indexed")).collect();
    r.check("wizard: tray entry opens it, indexed places marked and unticked", marked.len() == 2 && marked.iter().all(|r| !r.2), format!("{rows:?}"));
    click(wizard::hwnd(), wizard::ID_SKIP);
    pump_until(WAIT, || wizard::hwnd().is_none());
    r.check("wizard: Skip closes it and adds nothing", wizard::hwnd().is_none() && engine.sources().len() == 3, format!("{} sources", engine.sources().len()));
    // Back to an empty profile for the rest of the run.
    for s in engine.sources() {
        let _ = engine.remove_source(&s.id);
    }
    app::refresh_status();
    pump_until(WAIT, || engine.sources().is_empty());
}

/// Image preview, drag out and the system preview, on the search window.
fn preview_checks(sw: HWND, edit: HWND, r: &mut Report, corpus: &std::path::Path, capture_to: Option<String>) {
    let search = |q: &str, title: &str| {
        let t = WStr::new(q);
        // SAFETY: setting our own edit control's text (EN_CHANGE starts the search).
        unsafe {
            let _ = SetWindowTextW(edit, t.pcwstr());
        }
        pump_until(WAIT, || {
            let s = snap();
            s.query == q && !s.searching && s.titles.iter().any(|x| x == title)
        });
        let s = snap();
        if let Some(i) = s.titles.iter().position(|x| x == title) {
            for _ in s.selected..i {
                key(edit, VK_DOWN);
            }
            pump_until(WAIT, || snap().selected == i);
        }
        snap().titles.get(snap().selected).is_some_and(|x| x == title)
    };
    if !snap().preview_open {
        post(sw, WM_SW_KEY, b'P' as usize, KEY_CTRL);
        pump_until(WAIT, || snap().preview_open);
    }

    // An image result: decoded on the worker, drawn in the pane.
    let found = search("nebula", IMAGE_NAME);
    if !skipped("image") {
        image_checks(sw, r, found, capture_to.clone());
    }
    if !skipped("drag") {
        drag_checks(sw, r, corpus);
    }
    if !skipped("system") {
        system_preview_checks(sw, r, &search);
    }
    if !skipped("drag") {
        let found = search("budget", "budget-2026.txt");
        multi_drag_checks(sw, r, corpus, found);
    }
    if !skipped("pdf") {
        if pdf_enabled() {
            let found = search("spectrograph", PDF_NAME);
            pdf_checks(sw, r, found, capture_to.as_ref().map(|p| p.replace("-image.png", "-pdf.png")));
        } else {
            r.info("PDF preview checks skipped (GY_PDFIUM not set)");
        }
    }
    // Back to the state the following checks expect.
    let t = WStr::new("budget");
    // SAFETY: setting our own edit control's text.
    unsafe {
        let _ = SetWindowTextW(edit, t.pcwstr());
    }
    pump_until(WAIT, || {
        let s = snap();
        s.query == "budget" && !s.searching && s.preview.is_some()
    });
}

fn image_checks(sw: HWND, r: &mut Report, found: bool, capture_to: Option<String>) {
    pump_until(WAIT, || snap().preview_image.is_some());
    pump_for(Duration::from_millis(200));
    // SAFETY: forcing the pending paint of our own window now.
    unsafe {
        let _ = windows::Win32::Graphics::Gdi::UpdateWindow(sw);
    }
    let s = snap();
    let aspect = s.preview_image.map_or(0.0, |(w, h)| w as f32 / h.max(1) as f32);
    r.check(
        "image preview: the PNG is decoded, scaled with its aspect, at most 2x",
        found && s.preview_image.is_some_and(|(w, h)| w <= 2 * IMAGE_W && h <= 2 * IMAGE_H) && (aspect - 1.6).abs() < 0.02,
        format!("found {found}, image {:?}, preview {:?}", s.preview_image, s.preview.as_ref().map(|p| &p.0)),
    );
    let sample = s.image_rect.and_then(|(l, t, rt, b)| {
        let px = imaging::window_pixels(sw).ok()?;
        let y = ((t + b) / 2.0) as u32;
        Some((px.at((l + (rt - l) * 0.25) as u32, y)?, px.at((l + (rt - l) * 0.75) as u32, y)?))
    });
    let red = |p: [u8; 4]| p[2] > 200 && p[1] < 60 && p[0] < 60;
    let blue = |p: [u8; 4]| p[0] > 200 && p[1] < 60 && p[2] < 60;
    r.check("image preview: drawn in the pane (red left, blue right)", sample.is_some_and(|(a, b)| red(a) && blue(b)), format!("rect {:?}, pixels {sample:?}", s.image_rect));
    if let Some(png) = &capture_to {
        match imaging::capture_window(sw, png) {
            Ok(()) => r.info(format!("captured the image preview to {png}")),
            Err(e) => r.info(format!("image preview capture not available here: {e}")),
        }
    }
    memory(r, "image preview shown");
}

/// A PDF result: its pages laid out, the view on the first page holding
/// the query, that page rendered with highlights over the text.
fn pdf_checks(sw: HWND, r: &mut Report, found: bool, capture_to: Option<String>) {
    pump_until(WAIT, || snap().pdf.is_some());
    let s = snap();
    r.check("pdf preview: three pages laid out, the first hit on page 2", found && s.pdf == Some((3, Some(1))), format!("found {found}, {:?}", s.pdf));
    pump_until(WAIT, || snap().pdf_rendered.iter().any(|&(p, m, _)| p == 1 && m > 0));
    pump_for(Duration::from_millis(200));
    // SAFETY: forcing the pending paint of our own window now.
    unsafe {
        let _ = windows::Win32::Graphics::Gdi::UpdateWindow(sw);
    }
    let s = snap();
    let page2 = s.pdf_rendered.iter().find(|p| p.0 == 1).map(|p| p.1);
    let width100 = s.pdf_rendered.iter().find(|p| p.0 == 1).map_or(0, |p| p.2);
    r.check(
        "pdf preview: scrolled to page 2, rendered with the term highlighted",
        s.preview_scroll > 0.0 && s.pdf_visible.contains(&1) && page2.is_some_and(|m| m >= 2),
        format!("scroll {}, visible {:?}, rendered {:?}", s.preview_scroll, s.pdf_visible, s.pdf_rendered),
    );
    if let Some(png) = &capture_to {
        match imaging::capture_window(sw, png) {
            Ok(()) => r.info(format!("captured the PDF preview to {png}")),
            Err(e) => r.info(format!("PDF preview capture not available here: {e}")),
        }
    }
    memory(r, "PDF preview shown");
    // Zoom in (Ctrl+plus): pages laid out and rendered 25 % wider; Ctrl+0 back.
    post(sw, WM_SW_KEY, VK_OEM_PLUS.0 as usize, KEY_CTRL);
    pump_until(WAIT, || snap().pdf_zoom == Some(1.25) && snap().pdf_rendered.iter().any(|p| p.2 > width100));
    let s = snap();
    let wide = s.pdf_rendered.iter().map(|p| p.2).max().unwrap_or(0);
    r.check(
        "pdf preview: Ctrl+plus zooms to 125 % and renders the pages wider",
        s.pdf_zoom == Some(1.25) && width100 > 0 && (wide as f32 / width100 as f32 - 1.25).abs() < 0.02,
        format!("zoom {:?}, widths {width100} -> {wide}", s.pdf_zoom),
    );
    post(sw, WM_SW_KEY, b'0' as usize, KEY_CTRL);
    pump_until(WAIT, || snap().pdf_zoom == Some(1.0));
    // Ctrl+PgDn: the next page's top.
    let before = snap().preview_scroll;
    post(sw, WM_SW_KEY, VK_NEXT.0 as usize, KEY_CTRL);
    pump_until(WAIT, || snap().preview_scroll > before);
    let s = snap();
    r.check("pdf preview: Ctrl+0 resets the zoom, Ctrl+PgDn turns the page", s.pdf_zoom == Some(1.0) && s.preview_scroll > before && s.pdf_visible.contains(&2), format!("zoom {:?}, scroll {before} -> {}, visible {:?}", s.pdf_zoom, s.preview_scroll, s.pdf_visible));
    // Scroll to the end: the last page is rendered, far pages are dropped.
    searchwin::scroll_preview(f32::MAX);
    pump_until(WAIT, || snap().pdf_rendered.iter().any(|p| p.0 == 2));
    let s = snap();
    r.check("pdf preview: pages render as they scroll into view", s.pdf_visible.contains(&2) && s.pdf_rendered.iter().any(|p| p.0 == 2), format!("visible {:?}, rendered {:?}", s.pdf_visible, s.pdf_rendered));
}

/// Several marked results drag out (and copy) together, from one folder
/// or several.
fn multi_drag_checks(sw: HWND, r: &mut Report, corpus: &std::path::Path, found: bool) {
    let root = corpus.join("budget-2026.txt").to_string_lossy().into_owned();
    let item = |i: u32| corpus.join("items").join(format!("Budget item {i:02}.txt")).to_string_lossy().into_owned();
    let mixed = vec![root.clone(), item(1)];
    let same = vec![item(1), item(2)];
    let sorted = |mut v: Vec<String>| {
        v.sort();
        v
    };
    let direct = |paths: &Vec<String>| actions::data_object_many(sw, paths).and_then(|o| actions::hdrop_paths(&o)).map(sorted);
    let (a, b) = (direct(&mixed), direct(&same));
    r.check(
        "drag out: a data object for files of several folders and of one",
        a.as_ref().is_ok_and(|p| *p == sorted(mixed.clone())) && b.as_ref().is_ok_and(|p| *p == sorted(same.clone())),
        format!("{a:?} / {b:?}"),
    );
    // Through the window: two marked rows from different folders, a drag
    // from one of them.
    let s = snap();
    let in_dir = |d: &std::path::Path| s.paths.iter().position(|p| std::path::Path::new(p).parent() == Some(d));
    let rows: Vec<usize> = [in_dir(corpus), in_dir(&corpus.join("items"))].into_iter().flatten().collect();
    let want: Vec<String> = rows.iter().map(|&i| s.paths[i].clone()).collect();
    searchwin::mark_rows(&rows);
    let s = snap();
    if let Some((_, row, title)) = s.rows.iter().find(|x| Some(&x.0) == rows.first()).copied() {
        let (x, y) = ((title[0] + 10.0) as i32, (title[3] + 4.0).min(row[3] - 2.0) as i32);
        let at = |x: i32, y: i32| ((y as isize & 0xFFFF) << 16) | (x as isize & 0xFFFF);
        post(sw, WM_LBUTTONDOWN, 0x0001, at(x, y));
        post(sw, WM_MOUSEMOVE, 0x0001, at(x + 40, y + 30));
        post(sw, WM_LBUTTONUP, 0, at(x + 40, y + 30));
        pump_until(WAIT, || actions::recorded().iter().any(|e| e.starts_with("drag ") && e.contains('|')));
    }
    let rec: Vec<String> = actions::recorded().into_iter().filter(|e| e.starts_with("drag ") && e.contains('|')).collect();
    let dragged = rec.last().map(|e| sorted(e["drag ".len()..].split('|').map(String::from).collect()));
    r.check(
        "drag out: marked results drag out together",
        found && rows.len() == 2 && s.marked.len() == 2 && dragged.as_ref().is_some_and(|d| *d == sorted(want.clone())),
        format!("found {found}, rows {rows:?} of {}, marked {:?}, dragged {dragged:?}", s.paths.len(), s.marked),
    );
}

/// Drag out: a press on a row and a move beyond the drag threshold build
/// the shell's data object (checked, not dropped anywhere).
fn drag_checks(sw: HWND, r: &mut Report, corpus: &std::path::Path) {
    let s = snap();
    let image_path = corpus.join(IMAGE_NAME).to_string_lossy().into_owned();
    if let Some((_, row, title)) = s.rows.iter().find(|x| x.0 == s.selected).copied() {
        let (x, y) = ((title[0] + 10.0) as i32, (title[3] + 4.0).min(row[3] - 2.0) as i32);
        let at = |x: i32, y: i32| ((y as isize & 0xFFFF) << 16) | (x as isize & 0xFFFF);
        post(sw, WM_LBUTTONDOWN, 0x0001, at(x, y));
        post(sw, WM_MOUSEMOVE, 0x0001, at(x + 2, y + 1)); // within the threshold: no drag yet
        post(sw, WM_MOUSEMOVE, 0x0001, at(x + 40, y + 30));
        post(sw, WM_LBUTTONUP, 0, at(x + 40, y + 30));
        pump_until(WAIT, || actions::recorded().iter().any(|e| e.starts_with("drag-hdrop")));
    }
    let rec = actions::recorded();
    r.check(
        "drag out: a row drag builds a CF_HDROP data object with the file",
        rec.iter().filter(|e| e.starts_with("drag ")).count() == 1 && rec.contains(&format!("drag {image_path}")) && rec.contains(&format!("drag-hdrop {image_path}")),
        format!("{:?}", rec.iter().filter(|e| e.starts_with("drag")).collect::<Vec<_>>()),
    );
    let cn = corpus.join("图书馆 计划.txt").to_string_lossy().into_owned();
    let direct = actions::data_object(sw, &cn).and_then(|o| actions::hdrop_paths(&o));
    r.check("drag out: the data object carries non-ASCII paths", direct.as_ref().is_ok_and(|p| *p == vec![cn.clone()]), format!("{direct:?}"));
    memory(r, "after the drag checks");
}

fn system_preview_checks(sw: HWND, r: &mut Report, search: &dyn Fn(&str, &str) -> bool) {
    // No handler registered: the pane says so.
    if syspreview::handler_for("hwpx").is_some() {
        r.info("a preview handler is registered for .hwpx here; the no-handler check is skipped");
    } else {
        let found = search("memo", "Observatory memo.hwpx");
        post(sw, WM_SW_KEY, VK_F3.0 as usize, 0);
        pump_until(WAIT, || snap().system_preview.starts_with("note:"));
        let sp = snap().system_preview;
        r.check("system preview: no handler registered is said in the pane", found && sp.starts_with("note:") && sp.contains(".hwpx"), &sp);
        post(sw, WM_SW_KEY, VK_F3.0 as usize, 0);
        pump_until(WAIT, || snap().system_preview == "off");
        r.check("system preview: F3 again returns to the text preview", snap().system_preview == "off", snap().system_preview);
    }

    // System preview with the .txt handler, when the machine has one.
    match syspreview::handler_for("txt") {
        None => r.info("no preview handler is registered for .txt here; the handler check is skipped"),
        Some(clsid) => {
            let found = search("planning", "budget-2026.txt");
            let t0 = std::time::Instant::now();
            post(sw, WM_SW_KEY, VK_F3.0 as usize, 0);
            pump_until(Duration::from_secs(60), || {
                let s = snap().system_preview;
                s == "active" || s.starts_with("note:")
            });
            let sp = snap().system_preview;
            r.info(format!("system preview of a .txt ({clsid:?}): {sp} after {:.0} ms", t0.elapsed().as_secs_f64() * 1e3));
            let ok = (sp == "active" && searchwin::system_preview_hosts() == 1) || sp.starts_with("note: The system preview failed");
            r.check("system preview: the .txt handler loads (or says why not)", found && ok, format!("{sp}, {} host windows", searchwin::system_preview_hosts()));
            // A new search changes the selection: the handler is unloaded.
            search("budget", "Quarterly budget report.md");
            pump_until(WAIT, || snap().system_preview == "off" && searchwin::system_preview_hosts() == 0);
            r.check(
                "system preview: unloaded when the selection changes",
                snap().system_preview == "off" && searchwin::system_preview_hosts() == 0,
                format!("{}, {} host windows", snap().system_preview, searchwin::system_preview_hosts()),
            );
        }
    }
    memory(r, "after the system preview checks");
}

/// Switching to Simplified Chinese and back through the settings window;
/// the data-sharing control.
fn language_checks(engine: &Arc<gy_host::Engine>, r: &mut Report, main: HWND, sw: HWND, edit: HWND, capture_to: Option<String>) {
    let pick = |id: usize, index: usize| {
        if let (Some(h), Some(c)) = (st::hwnd(), st::control(id)) {
            // SAFETY: selecting in our own combo box, then telling its parent like a user's pick does.
            unsafe {
                SendMessageW(c, CB_SETCURSEL, WPARAM(index), LPARAM(0));
            }
            post(h, WM_COMMAND, id | ((CBN_SELCHANGE as usize) << 16), c.0 as isize);
        }
    };
    let index_of = |list: &[(&str, S)], v: &str| list.iter().position(|(k, _)| *k == v).unwrap_or(0);
    st::show();
    pump_until(WAIT, || st::data().is_some_and(|d| !d.sources.is_empty()));
    let title = || st::hwnd().map(util::window_text).unwrap_or_default();
    pick(st::ID_LANGUAGE, index_of(&st::LANGUAGES, "zh-CN"));
    pump_until(WAIT, || i18n::current() == Lang::ZhCn && title() == S::SettingsTitle.get(Lang::ZhCn) && st::data().is_some());
    r.check(
        "language: zh-CN saved and applied",
        engine.settings.str("general.language") == "zh-CN" && i18n::current() == Lang::ZhCn,
        format!("{:?} {:?}", engine.settings.str("general.language"), i18n::current()),
    );
    r.check("language: the settings window reopens in Chinese", title() == "gety-reimpl 设置", title());
    pump_until(WAIT, || st::control_text(st::ID_MESSAGE).starts_with("语言"));
    r.check("language: settings messages in Chinese", st::control_text(st::ID_MESSAGE).starts_with("语言"), st::control_text(st::ID_MESSAGE));

    // Data sharing: ask every time, then back.
    pick(st::ID_SHARING, index_of(&st::SHARING, "ask_every_time"));
    pump_until(WAIT, || engine.settings.str("general.data_sharing_control") == "ask_every_time");
    r.check("settings: data sharing \"Ask every time\"", engine.settings.str("general.data_sharing_control") == "ask_every_time", engine.settings.str("general.data_sharing_control"));
    pick(st::ID_SHARING, index_of(&st::SHARING, "always_allow"));
    pump_until(WAIT, || engine.settings.str("general.data_sharing_control") == "always_allow");
    r.check("settings: data sharing \"Always allow\"", engine.settings.str("general.data_sharing_control") == "always_allow", engine.settings.str("general.data_sharing_control"));

    // The search window, the tray menu and the wizard follow.
    post(main, app::WM_APP_SHOW, 0, 0);
    let t = WStr::new("budget");
    // SAFETY: setting our own edit control's text.
    unsafe {
        let _ = SetWindowTextW(edit, t.pcwstr());
    }
    searchwin::set_filters(Filters { ty: TypeFilter::Markdown, ..Default::default() });
    pump_until(WAIT, || {
        let s = snap();
        s.visible && !s.searching && s.count.contains("个结果")
    });
    pump_for(Duration::from_millis(200));
    let s = snap();
    r.check(
        "language: the search window in Chinese",
        s.cue == "按名称、内容或含义搜索文档…" && s.count.contains("个结果") && s.chips == ["所有来源", "Markdown", "任意时间"],
        format!("cue {:?}, count {:?}, chips {:?}", s.cue, s.count, s.chips),
    );
    if let Some(png) = &capture_to {
        match imaging::capture_window(sw, png) {
            Ok(()) => r.info(format!("captured the zh-CN search window to {png}")),
            Err(e) => r.info(format!("zh-CN capture not available here: {e}")),
        }
    }
    let entries = || -> Vec<String> { tray::entries().into_iter().flatten().map(|(_, t, _)| t).collect() };
    pump_until(WAIT, || entries().iter().any(|e| e.contains("已索引")));
    let entries = entries();
    r.check("language: the tray menu in Chinese", entries.iter().any(|e| e == "打开搜索") && entries.iter().any(|e| e.contains("已索引")), format!("{entries:?}"));
    tray::on_command(main, tray::CMD_WIZARD);
    pump_until(WAIT, || wizard::hwnd().is_some());
    let heading = wizard::control(wizard::ID_HEADING).map(util::window_text).unwrap_or_default();
    r.check("language: the wizard in Chinese", heading == "选择要索引的内容", &heading);
    wizard::close();

    // Back to English.
    searchwin::set_filters(Filters::default());
    pick(st::ID_LANGUAGE, index_of(&st::LANGUAGES, "en"));
    pump_until(WAIT, || i18n::current() == Lang::En && title() == "gety-reimpl settings");
    pump_until(WAIT, || !snap().searching && snap().count.contains("results"));
    let s = snap();
    r.check(
        "language: back to English everywhere",
        engine.settings.str("general.language") == "en" && title() == "gety-reimpl settings" && s.cue.starts_with("Search documents") && s.count.contains("results"),
        format!("{:?} {:?} {:?} {:?}", engine.settings.str("general.language"), title(), s.cue, s.count),
    );
    st::close();
    key(edit, VK_ESCAPE);
    pump_until(WAIT, || snap().query.is_empty());
    key(edit, VK_ESCAPE);
    pump_until(WAIT, || !snap().visible);
    // The status line follows within one status-thread round.
    pump_until(WAIT, || tray::entries().into_iter().flatten().any(|(_, t, _)| t.contains("documents indexed")));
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

/// Copy the live window into a PNG (see [`imaging::window_pixels`]).
fn capture(hwnd: HWND, out: &str) -> windows::core::Result<()> {
    imaging::capture_window(hwnd, out)
}
