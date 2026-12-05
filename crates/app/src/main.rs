#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]
//! `gety-reimpl` — the desktop shell (Windows first).
//!
//! The app embeds the host in-process ([`gy_runtime::start`]): the CLI
//! socket, the REST/MCP server, the watchers and the extraction workers run
//! while the app runs, so `gy …` commands and MCP clients work against it.
//!
//! ```text
//! gety-reimpl.exe                       run in the tray (hotkey from `general.hotkey`, default Alt+Space)
//! gety-reimpl.exe --show                run and open the search window
//! gety-reimpl.exe --screenshot <out.png> [--query q] [--dark] [--width w --height h]
//!                 [--scale s] [--no-preview] [--select n] [--type T] [--results fixture.json]
//!                 [--lang auto|en|zh-CN]
//!                                       render the search window offscreen to a PNG (no window)
//! gety-reimpl.exe --screenshot <out.png> --wizard [--lang l]
//!                                       capture the scope wizard (on a desktop of its own)
//! gety-reimpl.exe --selftest <report> [--corpus dir]
//!                                       drive the real windows by messages and write a report;
//!                                       registers no hotkey and no tray icon; run it only on a
//!                                       private desktop (see tests/hidden_selftest.rs)
//! ```
//!
//! # UI structure
//!
//! ```text
//! main window (hidden, class per profile) ── tray icon + menu, global hotkey,
//! │                                           single-instance wake-up, UI callbacks
//! ├── search window (popup, Direct2D) ── native EDIT for the query (IME-safe),
//! │     filter row (source / type / time menus), results list (drag out),
//! │     preview pane (text, images, system preview handler child window),
//! │     status footer
//! ├── settings window (native controls) ── sources, OCR / semantic switches,
//! │     hotkey, result click action, language, data sharing, API/MCP keys,
//! │     "Connect AI apps"
//! └── scope wizard (native controls) ── first launch / tray: known folders,
//!       fixed drives, "Add folder…", Index / Skip
//! ```
//!
//! Every text comes from the English / Simplified Chinese table in
//! [`i18n`] (`general.language`).
//!
//! # Threading
//!
//! All windows live on the main (UI) thread, which never calls the engine.
//! Work goes to background threads and comes back as posted messages:
//!
//! * the **search worker** runs `Engine::search` for the latest request
//!   only (requests carry a sequence number; stale ones are skipped and
//!   stale replies dropped);
//! * the **preview worker** fetches the document (`Engine::get_doc`), cuts
//!   the window around the first snippet, finds the query terms and lays
//!   the text out with DirectWrite (free-threaded); image results are
//!   decoded and scaled there with WIC;
//! * the **engine-ops worker** runs everything else (`Engine::dispatch`:
//!   sources, settings, keys, pause/resume) and hands results back to a
//!   closure on the UI thread;
//! * the **status thread** refreshes the cached `status` when the index
//!   generation changes;
//! * opening and revealing files run on a separate STA thread, so a slow
//!   shell never blocks the UI.
//!
//! The portable parts — the view model ([`model`]), the string table
//! ([`i18n`]) and the wizard's planning and state ([`scope`]) — build and
//! test on every platform (the MCP client configuration writer is the
//! portable `gy-integrate` crate, shared with the `gy` CLI); the Win32 modules are compiled on Windows only. System preview
//! handlers run out of process (`prevhost.exe`) and are called from the UI
//! thread outside any window-state borrow.

mod i18n;
mod model;
mod scope;

#[cfg(windows)]
mod actions;
#[cfg(windows)]
mod app;
#[cfg(windows)]
mod icons;
#[cfg(windows)]
mod imaging;
#[cfg(windows)]
mod render;
#[cfg(windows)]
mod screenshot;
#[cfg(windows)]
mod searchwin;
#[cfg(windows)]
mod selftest;
#[cfg(windows)]
mod settingswin;
#[cfg(windows)]
mod sharing;
#[cfg(windows)]
mod syspreview;
#[cfg(windows)]
mod tray;
#[cfg(windows)]
mod util;
#[cfg(windows)]
mod wizard;

#[cfg(not(windows))]
fn main() {
    eprintln!("gety-reimpl: the desktop shell is Windows-only for now; run the host with `gy serve` and use the `gy` command line.");
    std::process::exit(2);
}

#[cfg(windows)]
fn main() {
    let code = match app::run() {
        Ok(code) => code,
        Err(e) => {
            util::log(&format!("fatal: {e}"));
            eprintln!("gety-reimpl: {e}");
            1
        }
    };
    std::process::exit(code);
}
