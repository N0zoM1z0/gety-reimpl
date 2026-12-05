//! Assembling a host from the engine crates.
//!
//! [`parts`] picks the extraction, full-text and semantic engines this
//! build has; [`start`] opens a profile and brings up every front door
//! (workers, watchers, CLI socket, REST/MCP server, host record). Both the
//! desktop app and `gy serve` go through here.

use gy_host::plug::{Extracted, Extractor};
use gy_host::{Engine, Parts, Paths};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Plain-text extraction for text and Markdown files (used until a richer
/// extractor is wired in).
struct PlainText;

impl Extractor for PlainText {
    fn extract(&self, path: &Path, ty: gy_catalog::FileType) -> Result<Extracted, String> {
        use gy_catalog::FileType as T;
        match ty {
            T::Text | T::Markdown | T::Html => {
                let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
                let text = String::from_utf8_lossy(&bytes).replace("\r\n", "\n");
                Ok(Extracted { text, markdown: ty != T::Text, pages: Vec::new() })
            }
            _ => Err(format!("no extractor for {ty}")),
        }
    }
}

/// The engines available in this build.
pub fn parts(_paths: &Paths) -> std::io::Result<Parts> {
    Ok(Parts { extractor: Some(Arc::new(PlainText)), content: None, semantic: None })
}

/// Open the default profile and run every front door until `gy stop`.
pub fn start(paths: Paths, api_port: Option<u16>, lan: bool) -> std::io::Result<Arc<Engine>> {
    let parts = parts(&paths)?;
    let engine = Engine::open(paths, parts)?;
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).clamp(1, 4);
    engine.start_workers(workers);
    let endpoint = engine.paths.endpoint();
    gy_host::ipc::serve(engine.clone(), &endpoint)?;
    let port = api_port.unwrap_or_else(|| engine.settings.get("general.api_port").and_then(|v| v.as_u64()).unwrap_or(31226) as u16);
    let lan = lan || engine.settings.bool("general.api_lan_access_enabled");
    let addr = gy_host::http::serve(engine.clone(), port, lan)?;
    let api = format!("http://127.0.0.1:{}/api/v1", addr.port());
    *engine.api_url.lock().unwrap() = Some(api.clone());
    gy_host::ipc::write_host_record(&engine, &endpoint, &api)?;
    // Watchers last: setting them up walks the folders (inotify needs a
    // watch per directory), the front doors must not wait for that.
    let e = engine.clone();
    std::thread::Builder::new().name("gy-watch-setup".into()).spawn(move || e.start_watchers())?;
    gy_host::engine::log(&format!("host ready: cli {endpoint}, api {api}, data {}", engine.paths.data.display()));
    Ok(engine)
}

/// Block until a `host.shutdown` request (or `request_stop`), then save
/// and remove the host record.
pub fn run_until_stopped(engine: &Arc<Engine>) {
    while !engine.stopping.load(Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    engine.stop();
    let _ = std::fs::remove_file(engine.paths.host_record());
}
