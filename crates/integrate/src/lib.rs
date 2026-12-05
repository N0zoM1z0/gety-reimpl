//! "Connect AI apps": registering the gety-reimpl MCP server with MCP
//! client applications, as the reference's integrations do (see
//! `docs/reverse-engineering/03-interfaces.md`).
//!
//! | Client | Where | Entry |
//! | --- | --- | --- |
//! | Claude Desktop | `<config>/Claude/claude_desktop_config.json` | `mcpServers.gety`: stdio bridge `gy mcp-proxy --key …` |
//! | Codex | `$CODEX_HOME` or `~/.codex` → `config.toml` | `[mcp_servers.gety]` with `url` and `http_headers` |
//! | Cursor | `~/.cursor/mcp.json` | `mcpServers.gety`: `url`, `headers` |
//! | VS Code | `<config>/Code/User/mcp.json` | `servers.gety`: `type: "http"`, `url`, `headers` |
//! | LM Studio | `lmstudio://add_mcp?name=gety&config=<base64>` | the app imports the link |
//! | OpenCode | `$XDG_CONFIG_HOME` or `~/.config` → `opencode/opencode.json` | `mcp.gety`: `type: "remote"`, `url`, `headers`, `oauth: false` |
//! | Windsurf | `~/.codeium/windsurf/mcp_config.json` | `mcpServers.gety`: `serverUrl`, `headers` |
//! | Antigravity | `~/.gemini/config/mcp_config.json` | `mcpServers.gety`: `serverUrl`, `headers` |
//! | Gemini CLI | `$GEMINI_CLI_HOME` or `~/.gemini` → `settings.json` | `mcpServers.gety`: `type: "http"`, `url`, `headers` |
//! | GitHub Copilot CLI | `$COPILOT_HOME` or `~/.copilot` → `mcp-config.json` | `mcpServers.gety`: `type: "http"`, `url`, `headers`, `tools: ["*"]` |
//!
//! `<config>` is `%APPDATA%` on Windows, `~/Library/Application Support`
//! on macOS and `$XDG_CONFIG_HOME` (`~/.config`) elsewhere.
//!
//! Files are edited in place: only our entry is added, replaced or removed,
//! everything else keeps its value, position and (TOML) its text, and the
//! result is written atomically. JSON entries carry
//! `"_managedBy": "gety-reimpl"`, the TOML table a marker comment; an
//! existing `gety` entry without the mark belongs to the user and is never
//! overwritten or removed. Nothing is created for a client whose
//! configuration folder does not exist (the application is not
//! installed).
//!
//! The reference also integrates Grok Build, Cherry Studio, WorkBuddy,
//! Kimi Code, DeepSeek Harness, OpenClaw and Hermes Agent; their entry
//! formats are not confirmed yet, so they are not offered.

pub mod json;
mod toml;

pub use json::{Json, parse};
use std::path::{Path, PathBuf};

/// Name of our entry in the clients' server maps.
pub const ENTRY: &str = "gety";
/// Field marking a JSON entry as written by us, and its value.
pub const MARKER_KEY: &str = "_managedBy";
pub const MARKER: &str = "gety-reimpl";

/// An MCP client application.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Client {
    ClaudeDesktop,
    Codex,
    Cursor,
    VsCode,
    LmStudio,
    OpenCode,
    Windsurf,
    Antigravity,
    GeminiCli,
    CopilotCli,
}

/// How a client is configured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mechanism {
    /// A JSON file; our entry goes into the object at this key.
    Json(&'static str),
    /// A TOML file with `[mcp_servers.<name>]` tables.
    Toml,
    /// A link the application opens to import the server.
    Link,
}

/// The folders client configurations live in (from the environment, or
/// temporary folders in tests).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dirs {
    /// The user's home folder.
    pub home: Option<PathBuf>,
    /// The platform's per-user configuration folder (`%APPDATA%`,
    /// `~/Library/Application Support`, `$XDG_CONFIG_HOME` or `~/.config`).
    pub config: Option<PathBuf>,
    /// `$XDG_CONFIG_HOME` or `~/.config` (used by OpenCode on every platform).
    pub xdg_config: Option<PathBuf>,
    /// Per-client overrides: `CODEX_HOME`, `GEMINI_CLI_HOME`, `COPILOT_HOME`.
    pub codex_home: Option<PathBuf>,
    pub gemini_home: Option<PathBuf>,
    pub copilot_home: Option<PathBuf>,
}

impl Dirs {
    pub fn from_env() -> Dirs {
        let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let home = var("USERPROFILE").filter(|_| cfg!(windows)).or_else(|| var("HOME")).or_else(|| var("USERPROFILE"));
        let xdg_config = var("XDG_CONFIG_HOME").or_else(|| home.as_ref().map(|h| h.join(".config")));
        let config = if cfg!(windows) {
            var("APPDATA")
        } else if cfg!(target_os = "macos") {
            home.as_ref().map(|h| h.join("Library/Application Support"))
        } else {
            xdg_config.clone()
        };
        Dirs { home, config, xdg_config, codex_home: var("CODEX_HOME"), gemini_home: var("GEMINI_CLI_HOME"), copilot_home: var("COPILOT_HOME") }
    }
}

impl Client {
    pub const ALL: [Client; 10] = [
        Client::ClaudeDesktop,
        Client::Codex,
        Client::Cursor,
        Client::VsCode,
        Client::LmStudio,
        Client::OpenCode,
        Client::Windsurf,
        Client::Antigravity,
        Client::GeminiCli,
        Client::CopilotCli,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Client::ClaudeDesktop => "Claude Desktop",
            Client::Codex => "Codex",
            Client::Cursor => "Cursor",
            Client::VsCode => "VS Code",
            Client::LmStudio => "LM Studio",
            Client::OpenCode => "OpenCode",
            Client::Windsurf => "Windsurf",
            Client::Antigravity => "Antigravity",
            Client::GeminiCli => "Gemini CLI",
            Client::CopilotCli => "GitHub Copilot CLI",
        }
    }

    /// Stable id; also the name of the MCP key created for the client.
    pub fn id(self) -> &'static str {
        match self {
            Client::ClaudeDesktop => "claude-desktop",
            Client::Codex => "codex",
            Client::Cursor => "cursor",
            Client::VsCode => "vscode",
            Client::LmStudio => "lm-studio",
            Client::OpenCode => "opencode",
            Client::Windsurf => "windsurf",
            Client::Antigravity => "antigravity",
            Client::GeminiCli => "gemini-cli",
            Client::CopilotCli => "copilot-cli",
        }
    }

    /// The client with this id (also accepts the reference's `snake_case`
    /// ids and `claude`).
    pub fn from_id(id: &str) -> Option<Client> {
        let id = id.to_ascii_lowercase().replace('_', "-");
        let id = if id == "claude" { "claude-desktop".to_string() } else { id };
        Client::ALL.into_iter().find(|c| c.id() == id)
    }

    pub fn mechanism(self) -> Mechanism {
        match self {
            Client::Codex => Mechanism::Toml,
            Client::LmStudio => Mechanism::Link,
            Client::VsCode => Mechanism::Json("servers"),
            Client::OpenCode => Mechanism::Json("mcp"),
            _ => Mechanism::Json("mcpServers"),
        }
    }

    /// The configuration file (`None` for link-based clients or when the
    /// folders it depends on are unknown).
    pub fn config_path(self, d: &Dirs) -> Option<PathBuf> {
        let home = || d.home.clone();
        Some(match self {
            Client::ClaudeDesktop => d.config.as_ref()?.join("Claude").join("claude_desktop_config.json"),
            Client::Codex => d.codex_home.clone().or_else(|| Some(home()?.join(".codex")))?.join("config.toml"),
            Client::Cursor => home()?.join(".cursor").join("mcp.json"),
            Client::VsCode => d.config.as_ref()?.join("Code").join("User").join("mcp.json"),
            Client::LmStudio => return None,
            Client::OpenCode => d.xdg_config.as_ref()?.join("opencode").join("opencode.json"),
            Client::Windsurf => home()?.join(".codeium").join("windsurf").join("mcp_config.json"),
            Client::Antigravity => home()?.join(".gemini").join("config").join("mcp_config.json"),
            Client::GeminiCli => d.gemini_home.clone().or_else(|| Some(home()?.join(".gemini")))?.join("settings.json"),
            Client::CopilotCli => d.copilot_home.clone().or_else(|| Some(home()?.join(".copilot")))?.join("mcp-config.json"),
        })
    }
}

/// What an entry points at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Server {
    /// The `gy` executable (stdio bridge for clients that only start processes).
    pub gy_exe: PathBuf,
    /// The HTTP MCP endpoint (`http://127.0.0.1:31226/mcp`).
    pub mcp_url: String,
    /// The MCP key the client presents.
    pub key: String,
    /// The host's `GY_HOME`, passed to the bridge when it is not the default.
    pub gy_home: Option<String>,
}

/// The MCP endpoint next to a REST base: `http://h:p/api/v1` → `http://h:p/mcp`.
pub fn mcp_url(api: &str) -> String {
    let base = api.trim_end_matches('/');
    let base = base.strip_suffix("/api/v1").unwrap_or(base);
    format!("{base}/mcp")
}

/// State of a client's configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// The client's configuration folder does not exist.
    AppMissing,
    NotConnected,
    /// Our entry is present.
    Connected,
    /// A `gety` entry exists that we did not write.
    Foreign,
    /// The file exists but cannot be read or parsed.
    Unreadable(String),
    /// Configured by opening a link; nothing to inspect.
    ByLink,
}

impl Status {
    pub fn describe(&self) -> String {
        match self {
            Status::AppMissing => "not installed".into(),
            Status::NotConnected => "not connected".into(),
            Status::Connected => "connected".into(),
            Status::Foreign => "has a \"gety\" entry not written by gety-reimpl (left alone)".into(),
            Status::Unreadable(e) => format!("configuration unreadable: {e}"),
            Status::ByLink => "added through a link the app opens".into(),
        }
    }
}

/// What `connect` did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The configuration file was written.
    Written(PathBuf),
    /// Open this link; the application imports the server itself.
    OpenLink(String),
}

/// The JSON entry we write for `client`.
pub fn entry(client: Client, server: &Server) -> Json {
    let s = |v: &str| Json::Str(v.to_string());
    let auth = || Json::Obj(vec![("Authorization".into(), s(&format!("Bearer {}", server.key)))]);
    let url = || ("url".to_string(), s(&server.mcp_url));
    let mut fields: Vec<(String, Json)> = match client {
        Client::ClaudeDesktop => {
            let mut f = vec![
                ("command".into(), s(&server.gy_exe.to_string_lossy())),
                ("args".into(), Json::Arr(vec![s("mcp-proxy"), s("--key"), s(&server.key)])),
            ];
            if let Some(h) = &server.gy_home {
                f.push(("env".into(), Json::Obj(vec![("GY_HOME".into(), s(h))])));
            }
            f
        }
        Client::Cursor | Client::LmStudio | Client::Codex => vec![url(), ("headers".into(), auth())],
        Client::VsCode | Client::GeminiCli => vec![("type".into(), s("http")), url(), ("headers".into(), auth())],
        Client::CopilotCli => vec![("type".into(), s("http")), url(), ("headers".into(), auth()), ("tools".into(), Json::Arr(vec![s("*")]))],
        Client::OpenCode => vec![("type".into(), s("remote")), url(), ("headers".into(), auth()), ("oauth".into(), Json::Bool(false)), ("enabled".into(), Json::Bool(true))],
        Client::Windsurf | Client::Antigravity => vec![("serverUrl".into(), s(&server.mcp_url)), ("headers".into(), auth())],
    };
    if client != Client::LmStudio {
        fields.push((MARKER_KEY.into(), s(MARKER)));
    }
    Json::Obj(fields)
}

/// LM Studio's import link: `config` is the base64 of the JSON entry.
pub fn lm_studio_link(server: &Server) -> String {
    let config = entry(Client::LmStudio, server).pretty(false);
    format!("lmstudio://add_mcp?name={ENTRY}&config={}", base64(config.trim().as_bytes()))
}

fn base64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            out.push(if i <= c.len() { T[(n >> shift) as usize & 63] as char } else { '=' });
        }
    }
    out
}

fn is_ours(e: &Json) -> bool {
    e.get(MARKER_KEY).and_then(Json::as_str) == Some(MARKER)
}

/// Read a JSON configuration: `Ok(None)` when the file does not exist.
fn read_json(path: &Path) -> Result<Option<(Json, bool)>, String> {
    let Some(text) = read_text(path)? else { return Ok(None) };
    let crlf = text.contains("\r\n");
    if text.trim().is_empty() {
        return Ok(Some((Json::Obj(Vec::new()), crlf)));
    }
    let v = parse(&text)?;
    if !matches!(v, Json::Obj(_)) {
        return Err("the top level is not an object".into());
    }
    Ok(Some((v, crlf)))
}

fn read_text(path: &Path) -> Result<Option<String>, String> {
    match std::fs::read(path) {
        Ok(b) => String::from_utf8(b).map(Some).map_err(|_| "not UTF-8".to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

fn installed(path: &Path) -> bool {
    path.parent().is_some_and(Path::is_dir)
}

pub fn status(client: Client, dirs: &Dirs) -> Status {
    let mech = client.mechanism();
    if mech == Mechanism::Link {
        return Status::ByLink;
    }
    let Some(path) = client.config_path(dirs) else { return Status::AppMissing };
    if !installed(&path) {
        return Status::AppMissing;
    }
    match mech {
        Mechanism::Json(key) => match read_json(&path) {
            Err(e) => Status::Unreadable(e),
            Ok(None) => Status::NotConnected,
            Ok(Some((doc, _))) => match doc.get(key).and_then(|s| s.get(ENTRY)) {
                None => Status::NotConnected,
                Some(e) if is_ours(e) => Status::Connected,
                Some(_) => Status::Foreign,
            },
        },
        Mechanism::Toml => match read_text(&path) {
            Err(e) => Status::Unreadable(e),
            Ok(None) => Status::NotConnected,
            Ok(Some(text)) => match toml::find(&text, ENTRY) {
                toml::Found::None => Status::NotConnected,
                toml::Found::Ours(..) => Status::Connected,
                toml::Found::Foreign => Status::Foreign,
            },
        },
        Mechanism::Link => Status::ByLink,
    }
}

/// Add or refresh our entry. Refuses when the client is not installed, the
/// file cannot be parsed, or a `gety` entry of the user's is in the way.
pub fn connect(client: Client, dirs: &Dirs, server: &Server) -> Result<Outcome, String> {
    if client.mechanism() == Mechanism::Link {
        return Ok(Outcome::OpenLink(lm_studio_link(server)));
    }
    let path = client.config_path(dirs).ok_or_else(|| format!("cannot tell where {} keeps its settings", client.label()))?;
    if !installed(&path) {
        return Err(format!("{} is not installed ({} does not exist)", client.label(), path.parent().unwrap_or(&path).display()));
    }
    match client.mechanism() {
        Mechanism::Json(key) => {
            let (mut doc, crlf) = read_json(&path)?.unwrap_or((Json::Obj(Vec::new()), cfg!(windows)));
            let servers = doc.entry_obj(key).ok_or_else(|| format!("`{key}` is not an object"))?;
            match servers.get(ENTRY) {
                Some(e) if !is_ours(e) => return Err(format!("{} already has a \"{ENTRY}\" server that gety-reimpl did not write; remove it first", client.label())),
                _ => servers.set(ENTRY, entry(client, server)),
            }
            write_atomic(&path, &doc.pretty(crlf))?;
        }
        Mechanism::Toml => {
            let text = read_text(&path)?.unwrap_or_default();
            let new = toml::upsert(&text, ENTRY, &server.mcp_url, &format!("Bearer {}", server.key)).map_err(|e| format!("{}: {e}", client.label()))?;
            write_atomic(&path, &new)?;
        }
        Mechanism::Link => unreachable!(),
    }
    Ok(Outcome::Written(path))
}

/// Remove our entry; `Ok(false)` when there was none. A user's `gety`
/// entry is left alone (error).
pub fn disconnect(client: Client, dirs: &Dirs) -> Result<bool, String> {
    let Some(path) = client.config_path(dirs) else { return Ok(false) };
    match client.mechanism() {
        Mechanism::Link => Ok(false),
        Mechanism::Json(key) => {
            let Some((mut doc, crlf)) = read_json(&path)? else { return Ok(false) };
            let Some(servers) = doc.get_mut(key) else { return Ok(false) };
            match servers.get(ENTRY) {
                None => return Ok(false),
                Some(e) if !is_ours(e) => return Err(format!("the \"{ENTRY}\" server in {} was not written by gety-reimpl", path.display())),
                Some(_) => servers.remove(ENTRY),
            }
            write_atomic(&path, &doc.pretty(crlf))?;
            Ok(true)
        }
        Mechanism::Toml => {
            let Some(text) = read_text(&path)? else { return Ok(false) };
            match toml::remove(&text, ENTRY)? {
                Some(new) => {
                    write_atomic(&path, &new)?;
                    Ok(true)
                }
                None => Ok(false),
            }
        }
    }
}

/// Write `text` next to `path` and rename it over `path`.
pub fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = path.with_file_name(format!(".{name}.gety-reimpl.tmp"));
    let result = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.map_err(|e| format!("cannot write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests;
