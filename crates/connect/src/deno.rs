//! The Deno runtime: the pinned release downloaded on first use, and the
//! runner, SDK and import map this crate ships, written next to it.
//!
//! ```text
//! <root>/<version>/deno[.exe]          the binary (root: <data>/runtime/deno)
//! <root>/host-<hash>/runner.ts         our runner (wire protocol 0.2.0)
//! <root>/host-<hash>/sdk/mod.ts        our SDK ("@gety-ai/connector-sdk")
//! <root>/host-<hash>/import_map.json
//! ```

use gy_net::{Client, Expect, Progress, hash};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The Deno release connectors run on (the one the reference's sandbox
/// conformance targets).
pub const DENO_VERSION: &str = "2.8.1";

/// SHA-256 of `deno-<target>.zip` of [`DENO_VERSION`], from the release.
const ASSETS: &[(&str, &str)] = &[
    ("x86_64-unknown-linux-gnu", "2d7bb6195226ac832e0bf7109a115f0af65ee69ac797a4bbde5b27a06cc242d9"),
    ("aarch64-unknown-linux-gnu", "67e9df91870fd0af700df924173e3009ea7ff6956e2c3c3bb86065d6070d0fd6"),
    ("x86_64-pc-windows-msvc", "5fb5bac71f609fb91ec8960fb290885aadc27eeb22f07a8eca0c3db6be38b11a"),
    ("aarch64-pc-windows-msvc", "b0e2ae0e695e9460b62cebf32d0ca4698e914fe2c224cfc034b68a89c793d1d4"),
    ("x86_64-apple-darwin", "47473845e0522ba11dd279e3dd318e2d84ee200c56b8280594e0ae0b0f827460"),
    ("aarch64-apple-darwin", "8154e2de0ee8c1cae31fa88e078724aaef0295fab9fd2ad6f8520389cee908f6"),
];

const RUNNER: &str = include_str!("../deno/runner.ts");
const SDK: &str = include_str!("../deno/sdk/mod.ts");

/// The release asset target of this build, if Deno ships one.
pub fn target() -> Option<&'static str> {
    let t = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
        ("windows", "x86_64") => "x86_64-pc-windows-msvc",
        ("windows", "aarch64") => "aarch64-pc-windows-msvc",
        ("macos", "x86_64") => "x86_64-apple-darwin",
        ("macos", "aarch64") => "aarch64-apple-darwin",
        _ => return None,
    };
    Some(t)
}

fn binary_name() -> &'static str {
    if cfg!(windows) { "deno.exe" } else { "deno" }
}

/// Where the pinned binary lives under `root`.
pub fn deno_path(root: &Path) -> PathBuf {
    root.join(DENO_VERSION).join(binary_name())
}

/// Download URL of the pinned release for `target`.
pub fn release_url(target: &str) -> String {
    format!("https://github.com/denoland/deno/releases/download/v{DENO_VERSION}/deno-{target}.zip")
}

static INSTALL: Mutex<()> = Mutex::new(());

/// The Deno binary to use: `GY_DENO` if set, else the pinned release under
/// `root`, downloaded (resumably) and verified when missing.
pub fn ensure_deno(root: &Path, client: &Client, progress: &mut dyn FnMut(Progress)) -> Result<PathBuf, String> {
    if let Some(p) = std::env::var_os("GY_DENO").filter(|p| !p.is_empty()) {
        let p = PathBuf::from(p);
        return if p.is_file() { Ok(p) } else { Err(format!("GY_DENO points at {}, which does not exist", p.display())) };
    }
    let bin = deno_path(root);
    if bin.is_file() {
        return Ok(bin);
    }
    let _guard = INSTALL.lock().unwrap_or_else(|e| e.into_inner());
    if bin.is_file() {
        return Ok(bin);
    }
    let target = target().ok_or_else(|| format!("Deno has no release for {}-{}", std::env::consts::OS, std::env::consts::ARCH))?;
    let sha = ASSETS.iter().find(|(t, _)| *t == target).and_then(|(_, h)| hash::from_hex(h)).ok_or("no pinned digest for this platform")?;
    let dir = root.join(DENO_VERSION);
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let zip = dir.join(format!("deno-{target}.zip"));
    let expect = Expect { sha256: Some(sha.try_into().map_err(|_| "bad digest")?), max_size: Some(400 << 20), ..Default::default() };
    client.download(&release_url(target), &zip, &expect, progress).map_err(|e| format!("downloading Deno {DENO_VERSION}: {e}"))?;
    let tmp = dir.join(format!("{}.tmp", binary_name()));
    {
        let f = std::fs::File::open(&zip).map_err(|e| e.to_string())?;
        let mut z = zip::ZipArchive::new(f).map_err(|e| format!("Deno archive: {e}"))?;
        let mut entry = z.by_name(binary_name()).map_err(|e| format!("Deno archive has no {}: {e}", binary_name()))?;
        let mut out = std::fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        std::io::copy(&mut entry, &mut out).map_err(|e| format!("unpack Deno: {e}"))?;
        out.sync_all().map_err(|e| e.to_string())?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    }
    std::fs::rename(&tmp, &bin).map_err(|e| format!("install {}: {e}", bin.display()))?;
    let _ = std::fs::remove_file(&zip);
    Ok(bin)
}

/// The import map that sends the SDK specifier to our SDK.
fn import_map() -> String {
    let m = serde_json::json!({
        "imports": {
            "@gety-ai/connector-sdk": "./sdk/mod.ts",
            "@gety-ai/connector-sdk/": "./sdk/",
            "npm:@gety-ai/connector-sdk": "./sdk/mod.ts",
            "jsr:@gety-ai/connector-sdk": "./sdk/mod.ts",
        }
    });
    serde_json::to_string_pretty(&m).unwrap_or_default()
}

/// Paths of the host scripts.
#[derive(Clone, Debug)]
pub struct HostFiles {
    pub dir: PathBuf,
    pub runner: PathBuf,
    pub import_map: PathBuf,
}

/// Write the runner, SDK and import map under `root` (once per content
/// version) and return their paths.
pub fn ensure_host_files(root: &Path) -> Result<HostFiles, String> {
    let map = import_map();
    let mut h = hash::Sha256::new();
    for part in [RUNNER, SDK, map.as_str()] {
        h.update(part.as_bytes());
        h.update(&[0]);
    }
    let tag = hash::hex(&h.finish()[..6]);
    let dir = root.join(format!("host-{tag}"));
    let files = HostFiles { runner: dir.join("runner.ts"), import_map: dir.join("import_map.json"), dir: dir.clone() };
    if files.runner.is_file() && files.import_map.is_file() && dir.join("sdk").join("mod.ts").is_file() {
        return Ok(files);
    }
    let _guard = INSTALL.lock().unwrap_or_else(|e| e.into_inner());
    let staging = root.join(format!(".host-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&staging);
    let write = |rel: &str, text: &str| -> Result<(), String> {
        let p = staging.join(rel);
        std::fs::create_dir_all(p.parent().unwrap_or(&staging)).map_err(|e| e.to_string())?;
        std::fs::write(&p, text).map_err(|e| format!("write {}: {e}", p.display()))
    };
    write("runner.ts", RUNNER)?;
    write("sdk/mod.ts", SDK)?;
    write("import_map.json", &map)?;
    if dir.exists() {
        let _ = std::fs::remove_dir_all(&dir);
    }
    std::fs::rename(&staging, &dir).map_err(|e| format!("install {}: {e}", dir.display()))?;
    // Older host script versions are no longer referenced.
    if let Ok(rd) = std::fs::read_dir(root) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with("host-") && e.path() != dir {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_assets() {
        for (t, h) in ASSETS {
            assert_eq!(hash::from_hex(h).map(|b| b.len()), Some(32), "{t}");
        }
        if let Some(t) = target() {
            assert!(ASSETS.iter().any(|(x, _)| *x == t));
            assert!(release_url(t).ends_with(&format!("v{DENO_VERSION}/deno-{t}.zip")));
        }
    }

    #[test]
    fn host_files_are_written_once() {
        let root = std::env::temp_dir().join(format!("gy-deno-host-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("host-old")).unwrap();
        let f = ensure_host_files(&root).unwrap();
        assert!(std::fs::read_to_string(&f.runner).unwrap().contains("0.2.0"));
        let map: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f.import_map).unwrap()).unwrap();
        assert_eq!(map["imports"]["@gety-ai/connector-sdk"], "./sdk/mod.ts");
        assert!(!root.join("host-old").exists());
        assert_eq!(ensure_host_files(&root).unwrap().dir, f.dir);
        let _ = std::fs::remove_dir_all(root);
    }
}
