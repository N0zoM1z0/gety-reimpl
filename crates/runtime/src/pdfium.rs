//! PDFium, the PDF text engine, fetched on first use.
//!
//! gy-extract loads PDFium at run time (no link-time dependency). When no
//! library is configured (`GY_PDFIUM`) or installed under
//! `<data>/runtime/pdfium`, the host downloads the pinned prebuilt release
//! for this platform from `bblanchon/pdfium-binaries` (PDFium is
//! BSD-licensed; the package carries its licences), checks its size and
//! SHA-256, and unpacks it there. Until then PDFs fail to extract and are
//! retried once the library is present.

use std::path::{Path, PathBuf};

/// Pinned release (Chromium build number).
pub const RELEASE: &str = "chromium/8193";

/// (asset, size, sha256) for this platform, if a build is published.
fn asset() -> Option<(&'static str, u64, &'static str)> {
    let a = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => ("pdfium-win-x64.tgz", 4_052_362, "7af887b8d1644395b5b2f536c67e58c8901e6cd5d3ae78b6d1aa94e6cb92017f"),
        ("windows", "aarch64") => ("pdfium-win-arm64.tgz", 3_739_616, "dc7a249524db527c22bf31158e9ff02374396ed2da6783d85dae7073e92d198e"),
        ("linux", "x86_64") => ("pdfium-linux-x64.tgz", 3_959_400, "36c4e0662cd8189e43a67632dc39ed895ff80d68d51213058f17cc2d186845d3"),
        ("linux", "aarch64") => ("pdfium-linux-arm64.tgz", 3_820_225, "b1277515589da87eff56325f56cbd2cf1c7e5a0cf9ab5ef82af46f3690d36792"),
        ("macos", "x86_64") => ("pdfium-mac-x64.tgz", 3_876_449, "01d8ffa1fb48a26ce0a397a10f2e2190be2dafeac66342521e57c9752a4e7cf0"),
        ("macos", "aarch64") => ("pdfium-mac-arm64.tgz", 3_642_213, "c300f2e27aa33b08d68ca0170491a0d99197eea932f63b817d57745d0ab22ca0"),
        _ => return None,
    };
    Some(a)
}

/// The library file inside an unpacked package.
pub fn library_in(dir: &Path) -> PathBuf {
    match std::env::consts::OS {
        "windows" => dir.join("bin").join("pdfium.dll"),
        "macos" => dir.join("lib").join("libpdfium.dylib"),
        _ => dir.join("lib").join("libpdfium.so"),
    }
}

/// Download and unpack the pinned PDFium into `dir` (no-op when present).
pub fn install(dir: &Path) -> Result<PathBuf, String> {
    let lib = library_in(dir);
    if lib.is_file() {
        return Ok(lib);
    }
    let (name, size, sha) = asset().ok_or("no prebuilt PDFium for this platform")?;
    let url = format!("https://github.com/bblanchon/pdfium-binaries/releases/download/{RELEASE}/{name}");
    let parent = dir.parent().ok_or("bad PDFium directory")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let archive = parent.join(name);
    let expect = gy_net::Expect { size: Some(size), sha256: crate::models::parse_hex32(sha), sha512: None, max_size: Some(size) };
    gy_host::engine::log(&format!("downloading {url}"));
    gy_net::Client::new().download(&url, &archive, &expect, &mut |_| {}).map_err(|e| format!("download of {url} failed: {e}"))?;
    let staging = parent.join("pdfium.partial");
    let _ = std::fs::remove_dir_all(&staging);
    let limits = gy_connect::archive::Limits { max_entries: 1000, max_unpacked: 64 << 20 };
    let unpacked = gy_connect::archive::extract_tgz(&archive, &staging, limits);
    let _ = std::fs::remove_file(&archive);
    unpacked?;
    if !library_in(&staging).is_file() {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(format!("{name} has no PDFium library"));
    }
    let _ = std::fs::remove_dir_all(dir);
    std::fs::rename(&staging, dir).map_err(|e| e.to_string())?;
    Ok(lib)
}

#[cfg(test)]
mod tests {
    #[test]
    fn this_platform_is_pinned() {
        if let Some((name, size, sha)) = super::asset() {
            assert!(name.ends_with(".tgz") && size > 1_000_000 && sha.len() == 64);
        }
        assert!(super::library_in(std::path::Path::new("x")).starts_with("x"));
    }
}
