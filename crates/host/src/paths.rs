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
//! folder alone.

use std::path::PathBuf;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    pub base: PathBuf,
    pub data: PathBuf,
}

impl Paths {
    pub fn default_location() -> Paths {
        let base = std::env::var_os("GY_HOME").map(PathBuf::from).unwrap_or_else(default_base);
        let data = std::env::var_os("GY_DATA_DIR").map(PathBuf::from).unwrap_or_else(|| base.join("data"));
        Paths { base, data }
    }

    pub fn at(base: impl Into<PathBuf>) -> Paths {
        let base = base.into();
        Paths { data: base.join("data"), base }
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
