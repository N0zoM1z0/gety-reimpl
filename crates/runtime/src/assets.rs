//! Offline asset packages: the downloaded models and runtimes of one
//! machine, packed so that a machine without internet access can use them.
//!
//! ```text
//! gy assets export <file.tar.gz>   models/** and runtime/** of the data folder
//! gy assets import <file.tar.gz>   verify, then move into the data folder
//! ```
//!
//! A package is a gzip-compressed tarball holding `assets.json` (format
//! name, version and every file's size and SHA-256) and the files under
//! `models/` and `runtime/`. Import unpacks into a staging folder with the
//! usual archive limits, checks every file against the manifest and every
//! known pinned asset against its pinned hash, and only then moves the
//! files into place; nothing else in the data folder is touched.

use gy_host::Paths;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const FORMAT: &str = "gety-reimpl-assets";
const MANIFEST: &str = "assets.json";
/// Top-level folders of the data folder a package may carry.
const ROOTS: [&str; 2] = ["models", "runtime"];

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Every regular file under `dir`, relative to `base`; partial downloads
/// (`*.part`) are skipped.
fn files_under(base: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        let ty = e.file_type()?;
        if ty.is_dir() {
            files_under(base, &p, out)?;
        } else if ty.is_file() && p.extension().is_none_or(|x| x != "part") {
            out.push(p.strip_prefix(base).map_err(std::io::Error::other)?.to_path_buf());
        }
    }
    Ok(())
}

/// Pack the models and runtimes of `paths` into `dest`. Returns the
/// number of files and bytes packed.
pub fn export(paths: &Paths, dest: &Path) -> Result<(usize, u64), String> {
    let mut files = Vec::new();
    for r in ROOTS {
        files_under(&paths.data, &paths.data.join(r), &mut files).map_err(|e| e.to_string())?;
    }
    files.sort();
    if files.is_empty() {
        return Err("nothing to export: no models or runtimes have been downloaded".into());
    }
    let mut list = Vec::new();
    let mut total = 0u64;
    for rel in &files {
        let (size, sha, _) = gy_net::digest_file(&paths.data.join(rel)).map_err(|e| format!("{}: {e}", rel.display()))?;
        total += size;
        list.push(json!({"path": rel.to_string_lossy().replace('\\', "/"), "size": size, "sha256": hex(&sha)}));
    }
    // The manifest goes in first, from a temporary folder.
    let tmp = paths.data.join("assets-export.tmp");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let manifest = json!({"format": FORMAT, "version": 1, "created_by": env!("CARGO_PKG_VERSION"), "files": list});
    std::fs::write(tmp.join(MANIFEST), serde_json::to_vec_pretty(&manifest).unwrap_or_default()).map_err(|e| e.to_string())?;
    // Stage hard links (or copies) so the archive has one root.
    let staged = (|| -> Result<(), String> {
        for rel in &files {
            let to = tmp.join(rel);
            std::fs::create_dir_all(to.parent().unwrap_or(&tmp)).map_err(|e| e.to_string())?;
            if std::fs::hard_link(paths.data.join(rel), &to).is_err() {
                std::fs::copy(paths.data.join(rel), &to).map_err(|e| format!("{}: {e}", rel.display()))?;
            }
        }
        let mut all = vec![PathBuf::from(MANIFEST)];
        all.extend(files.iter().cloned());
        gy_connect::archive::write_tgz(dest, &tmp, &all)
    })();
    let _ = std::fs::remove_dir_all(&tmp);
    staged?;
    Ok((files.len(), total))
}

/// Pinned hashes of known assets, by path under the data folder.
fn pinned() -> Vec<(String, &'static str)> {
    let mut v = Vec::new();
    for spec in [&crate::models::E5_SMALL, &crate::models::OCR_DET, &crate::models::OCR_REC] {
        for a in spec.assets {
            v.push((format!("models/{}/{}", spec.dir, a.path), a.sha256));
        }
    }
    v
}

/// Verify and install the package `src` into the data folder of `paths`.
/// Returns the number of files installed.
pub fn import(paths: &Paths, src: &Path) -> Result<usize, String> {
    let staging = paths.data.join("assets-import.tmp");
    let _ = std::fs::remove_dir_all(&staging);
    let limits = gy_connect::archive::Limits { max_entries: 20_000, max_unpacked: 4 << 30 };
    let result = (|| -> Result<usize, String> {
        gy_connect::archive::extract_tgz(src, &staging, limits)?;
        let manifest: Value = std::fs::read(staging.join(MANIFEST))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .ok_or("not an asset package (assets.json is missing)")?;
        if manifest["format"] != FORMAT {
            return Err("not an asset package of this program".into());
        }
        let pins = pinned();
        let mut files = Vec::new();
        for f in manifest["files"].as_array().ok_or("assets.json lists no files")? {
            let rel = f["path"].as_str().ok_or("assets.json: a file without a path")?;
            let rel_path = PathBuf::from(rel);
            let top = rel_path.components().next().and_then(|c| c.as_os_str().to_str()).unwrap_or("");
            if !ROOTS.contains(&top) || rel_path.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
                return Err(format!("{rel}: not a model or runtime file"));
            }
            let (size, sha, _) = gy_net::digest_file(&staging.join(&rel_path)).map_err(|e| format!("{rel}: {e}"))?;
            let sha = hex(&sha);
            if Some(size) != f["size"].as_u64() || Some(sha.as_str()) != f["sha256"].as_str() {
                return Err(format!("{rel}: does not match the package's manifest"));
            }
            if let Some((_, want)) = pins.iter().find(|(p, _)| p == rel)
                && *want != sha
            {
                return Err(format!("{rel}: does not match its pinned hash"));
            }
            files.push(rel_path);
        }
        // Everything checked: move into place.
        for rel in &files {
            let to = paths.data.join(rel);
            std::fs::create_dir_all(to.parent().unwrap_or(&paths.data)).map_err(|e| e.to_string())?;
            let _ = std::fs::remove_file(&to);
            std::fs::rename(staging.join(rel), &to).map_err(|e| format!("{}: {e}", rel.display()))?;
        }
        Ok(files.len())
    })();
    let _ = std::fs::remove_dir_all(&staging);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_then_import_on_another_profile() {
        let base = std::env::temp_dir().join(format!("gy-assets-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let a = Paths::at(base.join("a"));
        let b = Paths::at(base.join("b"));
        std::fs::create_dir_all(a.data.join("models/demo")).unwrap();
        std::fs::create_dir_all(a.data.join("runtime/pdfium/lib")).unwrap();
        std::fs::write(a.data.join("models/demo/w.bin"), vec![7u8; 5000]).unwrap();
        std::fs::write(a.data.join("models/demo/w.bin.part"), b"partial").unwrap();
        std::fs::write(a.data.join("runtime/pdfium/lib/libx.so"), b"lib").unwrap();
        std::fs::write(a.data.join("settings.json"), b"{}").unwrap();
        let pkg = base.join("assets.tar.gz");
        assert_eq!(export(&a, &pkg).unwrap(), (2, 5003));
        std::fs::create_dir_all(&b.data).unwrap();
        assert_eq!(import(&b, &pkg).unwrap(), 2);
        assert_eq!(std::fs::read(b.data.join("models/demo/w.bin")).unwrap().len(), 5000);
        assert!(!b.data.join("models/demo/w.bin.part").exists() && !b.data.join("settings.json").exists());
        assert!(!b.data.join("assets-import.tmp").exists());
        // A tampered package is refused and nothing is installed.
        let evil = base.join("evil");
        std::fs::create_dir_all(evil.join("models")).unwrap();
        std::fs::write(evil.join("models/x"), b"x").unwrap();
        std::fs::write(evil.join(MANIFEST), serde_json::to_vec(&json!({"format": FORMAT, "files": [{"path": "models/x", "size": 1, "sha256": "00"}]})).unwrap()).unwrap();
        gy_connect::archive::write_tgz(&base.join("evil.tgz"), &evil, &[PathBuf::from(MANIFEST), PathBuf::from("models/x")]).unwrap();
        assert!(import(&b, &base.join("evil.tgz")).unwrap_err().contains("manifest"));
        assert!(!b.data.join("models/x").exists());
        let _ = std::fs::remove_dir_all(base);
    }
}
