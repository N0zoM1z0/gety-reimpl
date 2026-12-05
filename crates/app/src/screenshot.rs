//! `--screenshot <out.png> [--query q] [--dark] [--width w] [--height h]
//! [--scale s] [--no-preview] [--select n] [--type T] [--results fixture.json]`
//!
//! Renders the search window offscreen into a WIC bitmap and writes a PNG.
//! No window is created. The profile comes from `GY_HOME` (the default
//! location otherwise); the engine is opened in-process without its front
//! doors, indexes the profile's sources, runs the query through the same
//! model and preview code as the window and draws with the same renderer.
//! `--results` draws a recorded search response instead of running the
//! query (rendering checks for snippets and badges).

use crate::model::{self, Filters, TypeFilter};
use crate::render::{self, DARK, Fonts, Frame, Geo, LIGHT, PreviewState};
use crate::searchwin::{BASE_H, BASE_W, HINTS};
use crate::util;
use gy_host::{Engine, Paths};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::E_FAIL;
use windows::Win32::Graphics::Direct2D::Common::*;
use windows::Win32::Graphics::Direct2D::*;
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, IStream};
use windows::core::{Error, HSTRING, Interface, Result};

fn fail(msg: impl std::fmt::Display) -> Error {
    Error::new(E_FAIL, msg.to_string())
}

fn arg<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(String::as_str)
}

pub fn run(args: &[String]) -> Result<i32> {
    let out = arg(args, "--screenshot").ok_or_else(|| fail("--screenshot needs an output path"))?;
    let query = arg(args, "--query").unwrap_or("");
    let dark = args.iter().any(|a| a == "--dark");
    let scale: f32 = arg(args, "--scale").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let width: f32 = arg(args, "--width").and_then(|v| v.parse().ok()).unwrap_or(BASE_W);
    let height: f32 = arg(args, "--height").and_then(|v| v.parse().ok()).unwrap_or(BASE_H);
    let preview = !args.iter().any(|a| a == "--no-preview");
    let select: usize = arg(args, "--select").and_then(|v| v.parse().ok()).unwrap_or(0);
    let ty = match arg(args, "--type") {
        None => TypeFilter::All,
        Some(t) => *TypeFilter::ALL.iter().find(|f| f.label().eq_ignore_ascii_case(t)).ok_or_else(|| fail(format!("unknown type filter {t}")))?,
    };

    let paths = Paths::default_location();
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
    let count = match page.total {
        _ if query.trim().is_empty() => String::new(),
        0 => "No results".to_string(),
        1 => format!("1 result · {search_ms:.0} ms"),
        n => format!("{} results · {search_ms:.0} ms", model::group_digits(n as u64)),
    };
    let empty = if query.trim().is_empty() {
        ("Search your documents".to_string(), format!("{status} · by name, content or meaning"))
    } else {
        ("No results".to_string(), format!("Nothing matches \u{201C}{}\u{201D} with the current filters.", query.trim()))
    };
    let frame = Frame {
        palette: if dark { DARK } else { LIGHT },
        geo,
        query: Some(query),
        hits: &page.hits,
        selected,
        scroll,
        hover: None,
        list_focus: false,
        chips: [("All sources", false), (filters.ty.label(), filters.ty != TypeFilter::All), ("Any time", false)],
        count: &count,
        notice,
        empty: Some((&empty.0, &empty.1)),
        status: &status,
        hints: HINTS,
        preview: preview.then_some((&state, preview_scroll)),
        now,
        offset_secs: offset,
        border: true,
    };
    let factory = render::factory()?;
    let mut icons = crate::icons::Icons::new();
    // SAFETY: COM objects created and used locally on this thread; the
    // drawing calls sit between BeginDraw and EndDraw.
    unsafe {
        let wic: IWICImagingFactory = CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)?;
        let bitmap = wic.CreateBitmap(w as u32, h as u32, &GUID_WICPixelFormat32bppPBGRA, WICBitmapCacheOnLoad)?;
        let props = D2D1_RENDER_TARGET_PROPERTIES {
            pixelFormat: D2D1_PIXEL_FORMAT { format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED },
            dpiX: 96.0,
            dpiY: 96.0,
            ..Default::default()
        };
        let rt = factory.CreateWicBitmapRenderTarget(&bitmap, &props)?;
        rt.BeginDraw();
        let drawn = render::draw(&rt, &fonts, &frame, &mut icons);
        rt.EndDraw(None, None)?;
        let map = drawn?;
        save_png(&wic, &bitmap.cast()?, w as u32, h as u32, out)?;
        let p = state.doc().map(|d| format!("{} chars, {} highlights, scrolled to {:.0}px", d.text_len, d.highlights, preview_scroll));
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
    crate::searchwin::load_preview(Some(engine), hit, query, geo.preview_text_width(), geo.s, &fonts.dw)
}

/// Encode a WIC bitmap source as PNG.
fn save_png(wic: &IWICImagingFactory, source: &IWICBitmapSource, w: u32, h: u32, out: &str) -> Result<()> {
    // SAFETY: COM objects created and used locally on this thread.
    unsafe {
        let stream: IWICStream = wic.CreateStream()?;
        stream.InitializeFromFilename(&HSTRING::from(out), 0x4000_0000 /* GENERIC_WRITE */)?;
        let encoder = wic.CreateEncoder(&GUID_ContainerFormatPng, std::ptr::null())?;
        encoder.Initialize(&stream.cast::<IStream>()?, WICBitmapEncoderNoCache)?;
        let mut frame: Option<IWICBitmapFrameEncode> = None;
        encoder.CreateNewFrame(&mut frame, std::ptr::null_mut())?;
        let frame = frame.ok_or_else(|| fail("no PNG frame"))?;
        frame.Initialize(None)?;
        frame.SetSize(w, h)?;
        let mut fmt = GUID_WICPixelFormat32bppPBGRA;
        frame.SetPixelFormat(&mut fmt)?;
        frame.WriteSource(source, std::ptr::null())?;
        frame.Commit()?;
        encoder.Commit()
    }
}
