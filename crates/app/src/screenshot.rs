//! `--screenshot <out.png> [--query q] [--dark] [--width w] [--height h]
//! [--scale s] [--no-preview] [--select n] [--type T] [--results fixture.json]
//! [--lang auto|en|zh-CN] [--wizard]`
//!
//! Renders the search window offscreen into a WIC bitmap and writes a PNG.
//! No window is created. The profile comes from `GY_HOME` (the default
//! location otherwise); the engine is opened in-process without its front
//! doors, indexes the profile's sources, runs the query through the same
//! model and preview code as the window and draws with the same renderer
//! (image results show their decoded image). `--results` draws a recorded
//! search response instead of running the query (rendering checks for
//! snippets and badges). `--lang` picks the UI language (default: the
//! profile's `general.language`).
//!
//! `--wizard` captures the scope wizard instead, with sample places (no
//! profile is opened): its native controls need a real window, so it is
//! created on a desktop of its own, made for the capture and never shown
//! on the user's screen.

use crate::i18n::{self, S, t, tf};
use crate::model::{self, Filters, TypeFilter};
use crate::render::{self, DARK, Fonts, Frame, Geo, LIGHT, PreviewState, SysView};
use crate::searchwin::{BASE_H, BASE_W};
use crate::{imaging, util};
use gy_host::{Engine, Paths};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::E_FAIL;
use windows::Win32::Graphics::Direct2D::Common::*;
use windows::Win32::Graphics::Direct2D::*;
use windows::Win32::Graphics::Imaging::*;
use windows::core::{Error, Interface, Result};

fn fail(msg: impl std::fmt::Display) -> Error {
    Error::new(E_FAIL, msg.to_string())
}

fn arg<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(String::as_str)
}

pub fn run(args: &[String]) -> Result<i32> {
    let out = arg(args, "--screenshot").ok_or_else(|| fail("--screenshot needs an output path"))?;
    let paths = Paths::default_location();
    let lang = match arg(args, "--lang") {
        Some(l) if !i18n::SETTING_VALUES.iter().any(|v| v.eq_ignore_ascii_case(l)) => return Err(fail(format!("unknown language {l} (auto, en, zh-CN)"))),
        Some(l) => l.to_string(),
        None => gy_host::settings::Settings::open(&paths.settings()).str("general.language"),
    };
    i18n::set(util::resolve_language(&lang));
    if args.iter().any(|a| a == "--wizard") {
        wizard_shot(out)?;
        println!("wrote {out}: the scope wizard ({:?})", i18n::current());
        return Ok(0);
    }
    let query = arg(args, "--query").unwrap_or("");
    let dark = args.iter().any(|a| a == "--dark");
    let scale: f32 = arg(args, "--scale").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let width: f32 = arg(args, "--width").and_then(|v| v.parse().ok()).unwrap_or(BASE_W);
    let height: f32 = arg(args, "--height").and_then(|v| v.parse().ok()).unwrap_or(BASE_H);
    let preview = !args.iter().any(|a| a == "--no-preview");
    let select: usize = arg(args, "--select").and_then(|v| v.parse().ok()).unwrap_or(0);
    let ty = match arg(args, "--type") {
        None => TypeFilter::All,
        Some(ty) => *TypeFilter::ALL.iter().find(|f| f.key().eq_ignore_ascii_case(ty)).ok_or_else(|| fail(format!("unknown type filter {ty}")))?,
    };

    if util::profile_in_use(&paths) {
        return Err(fail(format!("gety-reimpl is running on {}; use another GY_HOME for screenshots", paths.base.display())));
    }
    let t0 = Instant::now();
    let parts = gy_runtime::parts(&paths).map_err(fail)?;
    let engine = Engine::open(paths.clone(), parts).map_err(fail)?;
    engine.start_workers(2);
    engine.wait_idle(Duration::from_secs(120));
    let index_ms = t0.elapsed().as_secs_f64() * 1e3;

    let filters = Filters { ty, ..Default::default() };
    let now = model::now_unix();
    let offset = gy_host::local_offset_secs(now);
    let t1 = Instant::now();
    let page = match arg(args, "--results") {
        Some(f) => {
            let bytes = std::fs::read(f).map_err(|e| fail(format!("{f}: {e}")))?;
            model::parse_page(&serde_json::from_slice(&bytes).map_err(|e| fail(format!("{f}: {e}")))?)
        }
        None if query.trim().is_empty() => model::Page::default(),
        None => model::parse_page(&engine.search(&model::params(query, &filters, 0, now, offset)).map_err(|e| fail(e.message))?),
    };
    let search_ms = t1.elapsed().as_secs_f64() * 1e3;

    let notice = if query.trim().is_empty() { None } else { page.semantic.notice() };
    let (w, h) = ((width * scale).round(), (height * scale).round());
    let geo = Geo::new(w, h, scale, preview, notice.is_some());
    let fonts = Fonts::new(scale)?;
    let selected = select.min(page.hits.len().saturating_sub(1));
    let scroll = geo.ensure_visible(&page.hits, selected, 0);
    let state = match page.hits.get(selected) {
        Some(hit) if preview => searchwin_preview(&engine, hit, query, &geo, &fonts),
        _ => PreviewState::Empty,
    };
    let preview_scroll = state.doc().map_or(0.0, |d| render::initial_scroll(&geo, d));
    let status = model::status_line(&engine.status());
    let ms = format!("{search_ms:.0}");
    let count = match page.total {
        _ if query.trim().is_empty() => String::new(),
        0 => t(S::NoResults).to_string(),
        1 => tf(S::OneResult, &[&ms]),
        n => tf(S::Results, &[&model::group_digits(n as u64), &ms]),
    };
    let empty = if query.trim().is_empty() {
        (t(S::SearchYourDocs).to_string(), tf(S::StatusWays, &[&status]))
    } else {
        (t(S::NoResults).to_string(), tf(S::NothingMatches, &[&query.trim()]))
    };
    let frame = Frame {
        palette: if dark { DARK } else { LIGHT },
        geo,
        query: Some(query),
        hits: &page.hits,
        selected,
        marked: &[],
        scroll,
        hover: None,
        list_focus: false,
        chips: [(t(S::AllSources), false), (filters.ty.label(), filters.ty != TypeFilter::All), (t(S::TimeAny), false)],
        count: &count,
        notice,
        empty: Some((&empty.0, &empty.1)),
        status: &status,
        hints: t(S::Hints),
        preview: preview.then_some((&state, preview_scroll)),
        image: None,
        pdf_pages: &[],
        preview_hscroll: 0.0,
        sys: SysView::Off,
        now,
        offset_secs: offset,
        border: true,
    };
    let factory = render::factory()?;
    let mut icons = crate::icons::Icons::new();
    let mut frame = frame;
    // SAFETY: COM objects created and used locally on this thread; the
    // drawing calls sit between BeginDraw and EndDraw.
    unsafe {
        let wic = imaging::wic()?;
        let bitmap = wic.CreateBitmap(w as u32, h as u32, &GUID_WICPixelFormat32bppPBGRA, WICBitmapCacheOnLoad)?;
        let props = D2D1_RENDER_TARGET_PROPERTIES {
            pixelFormat: D2D1_PIXEL_FORMAT { format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED },
            dpiX: 96.0,
            dpiY: 96.0,
            ..Default::default()
        };
        let rt = factory.CreateWicBitmapRenderTarget(&bitmap, &props)?;
        let image = match state.doc().and_then(|d| d.image.as_ref()) {
            Some(px) => Some(render::image_bitmap(&rt, px)?),
            None => None,
        };
        frame.image = image.as_ref();
        rt.BeginDraw();
        let drawn = render::draw(&rt, &fonts, &frame, &mut icons);
        rt.EndDraw(None, None)?;
        let map = drawn?;
        imaging::save_png(&wic, &bitmap.cast()?, out)?;
        let p = state.doc().map(|d| {
            let img = d.image.as_ref().map(|i| format!(", image {}x{}", i.width, i.height)).unwrap_or_default();
            format!("{} chars, {} highlights, scrolled to {:.0}px{img}", d.text_len, d.highlights, preview_scroll)
        });
        println!(
            "wrote {out} ({}x{} px, scale {scale}): query {query:?}, {} results (total {}, semantic {:?}), {} rows drawn, preview: {}; index {index_ms:.0} ms, search {search_ms:.1} ms",
            w as u32,
            h as u32,
            page.hits.len(),
            page.total,
            page.semantic,
            map.rows.len(),
            p.unwrap_or_else(|| "none".into()),
        );
    }
    Ok(0)
}

fn searchwin_preview(engine: &std::sync::Arc<Engine>, hit: &model::Hit, query: &str, geo: &Geo, fonts: &Fonts) -> PreviewState {
    crate::searchwin::load_preview(Some(engine), hit, query, geo.preview_text_width(), geo.s, &fonts.dw, geo.preview_image_box())
}

/// Capture the scope wizard with sample places. The window is created on
/// a thread that moved to a desktop made for this capture: nothing can
/// reach the user's screen, whatever the window does.
fn wizard_shot(out: &str) -> Result<()> {
    use windows::Win32::System::StationsAndDesktops::{CloseDesktop, CreateDesktopW, DESKTOP_CONTROL_FLAGS, SetThreadDesktop};
    use windows::Win32::UI::WindowsAndMessaging::DestroyWindow;
    let out = out.to_string();
    let lang = i18n::current();
    let worker = std::thread::spawn(move || -> Result<()> {
        i18n::set(lang);
        let name = util::WStr::new(&format!("gy-app-shot-{}", std::process::id()));
        // SAFETY: a new desktop for this thread only (it has no windows
        // yet, so it may switch); closed below.
        let desk = unsafe { CreateDesktopW(name.pcwstr(), windows::core::PCWSTR::null(), None, DESKTOP_CONTROL_FLAGS(0), 0x1000_0000 /* GENERIC_ALL */, None)? };
        let result = (|| -> Result<()> {
            // SAFETY: as above; COM for the common controls and WIC on this thread.
            unsafe {
                SetThreadDesktop(desk)?;
                windows::Win32::System::Com::CoInitializeEx(None, windows::Win32::System::Com::COINIT_APARTMENTTHREADED).ok()?;
            }
            let hwnd = crate::wizard::create(crate::scope::sample_candidates(), Vec::new(), true)?;
            util::pump_for(Duration::from_millis(400));
            let r = imaging::capture_window(hwnd, &out);
            // SAFETY: our own window, on this thread.
            unsafe {
                let _ = DestroyWindow(hwnd);
            }
            util::pump_for(Duration::from_millis(50));
            r
        })();
        // SAFETY: the desktop opened above; this thread's windows are gone.
        unsafe {
            let _ = CloseDesktop(desk);
        }
        result
    });
    worker.join().map_err(|_| fail("the capture thread panicked"))?
}
