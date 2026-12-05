//! Where the host keeps its files.
//!
//! ```text
//! <base>/run/host.json        running host record (pid, endpoint, API port)
//! <base>/data/settings.json   settings
//! <base>/data/connectors.json sources
//! <base>/data/workspaces.json saved searches
//! <base>/data/keys.json       API and MCP keys (hashes only)
//! <base>/data/catalog.gycat   document catalog snapshot (+ per-volume journal state)
//! <base>/data/fts/            full-text index
//! <base>/data/vectors/        semantic index
//! <base>/data/models/         downloaded models
//! <base>/logs/                logs
//! ```
//!
//! `<base>` is `%APPDATA%\gety-reimpl` on Windows,
//! `~/Library/Application Support/gety-reimpl` on macOS and
//! `$XDG_DATA_HOME/gety-reimpl` (default `~/.local/share/gety-reimpl`)
//! elsewhere; `GY_HOME` overrides it and `GY_DATA_DIR` moves the data
//! folder alone. A data folder moved with [`Paths::move_data`] (`gy data
//! move`) is found through `<base>/data-location.txt`.

use std::path::PathBuf;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    pub base: PathBuf,
    pub data: PathBuf,
}

impl Paths {
    pub fn default_location() -> Paths {
        let base = std::env::var_os("GY_HOME").map(PathBuf::from).unwrap_or_else(default_base);
        let data = std::env::var_os("GY_DATA_DIR").map(PathBuf::from).unwrap_or_else(|| resolve_data(&base));
        Paths { base, data }
    }

    pub fn at(base: impl Into<PathBuf>) -> Paths {
        let base = base.into();
        Paths { data: resolve_data(&base), base }
    }

    /// Move the data folder to `to` (which must be missing or empty) and
    /// remember the new place. The host must not be running. Files are
    /// copied and checked before the old folder is removed, so an
    /// interrupted move leaves the old folder in use.
    pub fn move_data(&self, to: &std::path::Path) -> Result<Paths, String> {
        if std::env::var_os("GY_DATA_DIR").is_some() {
            return Err("GY_DATA_DIR is set; change it instead of moving the data folder".into());
        }
        let to = std::path::absolute(to).map_err(|e| e.to_string())?;
        let from = std::path::absolute(&self.data).map_err(|e| e.to_string())?;
        if to.starts_with(&from) || from.starts_with(&to) {
            return Err("the new place must not be inside the current data folder or contain it".into());
        }
        if to.exists() && std::fs::read_dir(&to).map_err(|e| e.to_string())?.next().is_some() {
            return Err(format!("{} is not empty", to.display()));
        }
        std::fs::create_dir_all(&to).map_err(|e| format!("cannot create {}: {e}", to.display()))?;
        if let Err(e) = copy_tree(&from, &to) {
            let _ = std::fs::remove_dir_all(&to);
            return Err(format!("copy failed, nothing was moved: {e}"));
        }
        let pointer = if to == self.base.join("data") { None } else { Some(to.clone()) };
        match &pointer {
            Some(p) => write_atomic(&self.base.join(LOCATION_FILE), p.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?,
            None => {
                let _ = std::fs::remove_file(self.base.join(LOCATION_FILE));
            }
        }
        let _ = std::fs::remove_dir_all(&from);
        Ok(Paths { base: self.base.clone(), data: to })
    }

    pub fn run(&self) -> PathBuf {
        self.base.join("run")
    }
    pub fn host_record(&self) -> PathBuf {
        self.run().join("host.json")
    }
    pub fn logs(&self) -> PathBuf {
        self.base.join("logs")
    }
    pub fn settings(&self) -> PathBuf {
        self.data.join("settings.json")
    }
    pub fn connectors(&self) -> PathBuf {
        self.data.join("connectors.json")
    }
    pub fn workspaces(&self) -> PathBuf {
        self.data.join("workspaces.json")
    }
    pub fn keys(&self) -> PathBuf {
        self.data.join("keys.json")
    }
    pub fn catalog(&self) -> PathBuf {
        self.data.join("catalog.gycat")
    }
    pub fn fts(&self) -> PathBuf {
        self.data.join("fts")
    }
    pub fn vectors(&self) -> PathBuf {
        self.data.join("vectors")
    }
    pub fn models(&self) -> PathBuf {
        self.data.join("models")
    }

    /// The CLI endpoint of a host using this base directory: a named pipe
    /// on Windows, a Unix socket elsewhere. Stable per base directory.
    pub fn endpoint(&self) -> String {
        if cfg!(windows) {
            let h = crate::keys::sha256(self.base.to_string_lossy().to_lowercase().as_bytes());
            let hex: String = h[..8].iter().map(|b| format!("{b:02x}")).collect();
            format!("npipe://gy-cli-{hex}")
        } else {
            format!("unix://{}", self.run().join("gy.sock").display())
        }
    }

    pub fn create(&self) -> std::io::Result<()> {
        for d in [self.run(), self.logs(), self.data.clone(), self.models()] {
            std::fs::create_dir_all(d)?;
        }
        Ok(())
    }
}

/// `<base>/data-location.txt`: the data folder's place after a move.
const LOCATION_FILE: &str = "data-location.txt";

fn resolve_data(base: &std::path::Path) -> PathBuf {
    std::fs::read_to_string(base.join(LOCATION_FILE))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| base.join("data"))
}

/// Copy every file and folder under `from` into `to`, checking sizes.
fn copy_tree(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let (src, dst) = (e.path(), to.join(e.file_name()));
        let ty = e.file_type()?;
        if ty.is_dir() {
            std::fs::create_dir_all(&dst)?;
            copy_tree(&src, &dst)?;
        } else if ty.is_file() {
            let n = std::fs::copy(&src, &dst)?;
            if n != e.metadata()?.len() {
                return Err(std::io::Error::other(format!("{} changed while being copied", src.display())));
            }
        }
    }
    Ok(())
}

fn default_base() -> PathBuf {
    let home = || std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_else(|| ".".into());
    if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(home).join("gety-reimpl")
    } else if cfg!(target_os = "macos") {
        home().join("Library/Application Support/gety-reimpl")
    } else {
        std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".local/share")).join("gety-reimpl")
    }
}

/// Write a file atomically: temporary file, flush to disk, rename.
pub fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod move_tests {
    use super::*;

    #[test]
    fn moved_data_is_found_again() {
        let base = std::env::temp_dir().join(format!("gy-move-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let p = Paths::at(base.join("home"));
        p.create().unwrap();
        std::fs::write(p.settings(), b"{\"a\":1}").unwrap();
        std::fs::create_dir_all(p.fts()).unwrap();
        std::fs::write(p.fts().join("seg"), vec![1u8; 3000]).unwrap();
        let elsewhere = base.join("disk2/gy-data");
        assert!(p.move_data(&p.data.join("inner")).is_err());
        let moved = p.move_data(&elsewhere).unwrap();
        assert_eq!(moved.data, std::path::absolute(&elsewhere).unwrap());
        assert!(!p.data.exists());
        let again = Paths::at(base.join("home"));
        assert_eq!(again.data, moved.data);
        assert_eq!(std::fs::read(again.settings()).unwrap(), b"{\"a\":1}");
        assert_eq!(std::fs::read(again.fts().join("seg")).unwrap().len(), 3000);
        // Moving back to the default place drops the pointer.
        std::fs::create_dir_all(base.join("x")).unwrap();
        std::fs::write(base.join("x/f"), b"1").unwrap();
        assert!(again.move_data(&base.join("x")).unwrap_err().contains("not empty"));
        let home = again.move_data(&base.join("home/data")).unwrap();
        assert!(!base.join("home").join(LOCATION_FILE).exists());
        assert_eq!(Paths::at(base.join("home")).data, home.data);
        let _ = std::fs::remove_dir_all(base);
    }
}
