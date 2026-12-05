//! "Connect AI apps": writing the gety-reimpl MCP server into the
//! configuration files of MCP clients.
//!
//! | Client | File | Entry |
//! | --- | --- | --- |
//! | Claude Desktop | `%APPDATA%\Claude\claude_desktop_config.json` | `mcpServers.gety`: `command` = `gy.exe`, `args` = `["mcp-proxy", "--key", key]` (stdio bridge) |
//! | Cursor | `%USERPROFILE%\.cursor\mcp.json` | `mcpServers.gety`: `url` = HTTP MCP endpoint, `headers.Authorization` |
//! | VS Code | `%APPDATA%\Code\User\mcp.json` | `servers.gety`: `type: "http"`, `url`, `headers` |
//!
//! Files are edited in place: the document is parsed into an
//! order-preserving tree (comments and trailing commas of JSONC files are
//! accepted), only our entry is added, replaced or removed, every other
//! key keeps its value and position, and the result is written atomically
//! (temporary file in the same folder, then rename). Our entries carry
//! `"_managedBy": "gety-reimpl"`; an existing `gety` entry without that
//! mark belongs to the user and is never overwritten or removed. Nothing is
//! created for a client whose configuration folder does not exist (the
//! application is not installed).
//!
//! This module is OS-independent and tested everywhere with temporary
//! files; the Windows settings window drives it.

#![cfg_attr(not(windows), allow(dead_code))] // used by the Windows settings window

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Name of our entry in the clients' server maps.
pub const ENTRY: &str = "gety";
/// Field marking an entry as written by us, and its value.
pub const MARKER_KEY: &str = "_managedBy";
pub const MARKER: &str = "gety-reimpl";

/// An MCP client application.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Client {
    ClaudeDesktop,
    Cursor,
    VsCode,
}

/// The folders client configurations live in (from the environment, or
/// temporary folders in tests).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dirs {
    /// `%APPDATA%` (roaming application data).
    pub appdata: Option<PathBuf>,
    /// The user's home folder (`%USERPROFILE%`, `$HOME`).
    pub home: Option<PathBuf>,
}

impl Dirs {
    pub fn from_env() -> Dirs {
        let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        Dirs { appdata: var("APPDATA"), home: var("USERPROFILE").or_else(|| var("HOME")) }
    }
}

impl Client {
    pub const ALL: [Client; 3] = [Client::ClaudeDesktop, Client::Cursor, Client::VsCode];

    pub fn label(self) -> &'static str {
        match self {
            Client::ClaudeDesktop => "Claude Desktop",
            Client::Cursor => "Cursor",
            Client::VsCode => "VS Code",
        }
    }

    /// Stable id; also the name of the MCP key created for the client.
    pub fn id(self) -> &'static str {
        match self {
            Client::ClaudeDesktop => "claude-desktop",
            Client::Cursor => "cursor",
            Client::VsCode => "vscode",
        }
    }

    pub fn config_path(self, dirs: &Dirs) -> Option<PathBuf> {
        match self {
            Client::ClaudeDesktop => Some(dirs.appdata.as_ref()?.join("Claude").join("claude_desktop_config.json")),
            Client::Cursor => Some(dirs.home.as_ref()?.join(".cursor").join("mcp.json")),
            Client::VsCode => Some(dirs.appdata.as_ref()?.join("Code").join("User").join("mcp.json")),
        }
    }

    /// Key of the server map in the client's file.
    fn servers_key(self) -> &'static str {
        match self {
            Client::VsCode => "servers",
            _ => "mcpServers",
        }
    }
}

/// What an entry points at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Server {
    /// `gy.exe` (stdio bridge for clients that only start processes).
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
}

impl Status {
    /// The state in the UI's language.
    pub fn describe(&self) -> String {
        use crate::i18n::{S, t, tf};
        match self {
            Status::AppMissing => t(S::ClientMissing).into(),
            Status::NotConnected => t(S::ClientNotConnected).into(),
            Status::Connected => t(S::ClientConnected).into(),
            Status::Foreign => t(S::ClientForeign).into(),
            Status::Unreadable(e) => tf(S::ClientUnreadable, &[e]),
        }
    }
}

/// The entry we write for `client`.
pub fn entry(client: Client, server: &Server) -> Json {
    let s = |v: &str| Json::Str(v.to_string());
    let auth = || Json::Obj(vec![("Authorization".into(), s(&format!("Bearer {}", server.key)))]);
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
        Client::Cursor => vec![("url".into(), s(&server.mcp_url)), ("headers".into(), auth())],
        Client::VsCode => vec![("type".into(), s("http")), ("url".into(), s(&server.mcp_url)), ("headers".into(), auth())],
    };
    fields.push((MARKER_KEY.into(), s(MARKER)));
    Json::Obj(fields)
}

fn is_ours(e: &Json) -> bool {
    e.get(MARKER_KEY).and_then(Json::as_str) == Some(MARKER)
}

/// Read a configuration: `Ok(None)` when the file does not exist.
fn read(path: &Path) -> Result<Option<(Json, bool)>, String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let text = String::from_utf8(bytes).map_err(|_| "not UTF-8".to_string())?;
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

pub fn status(client: Client, path: &Path) -> Status {
    if !path.parent().is_some_and(Path::is_dir) {
        return Status::AppMissing;
    }
    match read(path) {
        Err(e) => Status::Unreadable(e),
        Ok(None) => Status::NotConnected,
        Ok(Some((doc, _))) => match doc.get(client.servers_key()).and_then(|s| s.get(ENTRY)) {
            None => Status::NotConnected,
            Some(e) if is_ours(e) => Status::Connected,
            Some(_) => Status::Foreign,
        },
    }
}

/// Add or refresh our entry. Refuses when the client is not installed, the
/// file cannot be parsed, or a `gety` entry of the user's is in the way.
pub fn connect(client: Client, path: &Path, server: &Server) -> Result<(), String> {
    if !path.parent().is_some_and(Path::is_dir) {
        return Err(format!("{} is not installed ({} does not exist)", client.label(), path.parent().unwrap_or(path).display()));
    }
    let (mut doc, crlf) = read(path)?.unwrap_or((Json::Obj(Vec::new()), cfg!(windows)));
    let servers = doc.entry_obj(client.servers_key()).ok_or_else(|| format!("`{}` is not an object", client.servers_key()))?;
    match servers.get(ENTRY) {
        Some(e) if !is_ours(e) => return Err(format!("{} already has a \"{ENTRY}\" server that gety-reimpl did not write; remove it first", client.label())),
        _ => servers.set(ENTRY, entry(client, server)),
    }
    write_atomic(path, &doc.pretty(crlf))
}

/// Remove our entry; `Ok(false)` when there was none. A user's `gety`
/// entry is left alone (error).
pub fn disconnect(client: Client, path: &Path) -> Result<bool, String> {
    let Some((mut doc, crlf)) = read(path)? else { return Ok(false) };
    let Some(servers) = doc.get_mut(client.servers_key()) else { return Ok(false) };
    match servers.get(ENTRY) {
        None => return Ok(false),
        Some(e) if !is_ours(e) => return Err(format!("the \"{ENTRY}\" server in {} was not written by gety-reimpl", path.display())),
        Some(_) => servers.remove(ENTRY),
    }
    write_atomic(path, &doc.pretty(crlf))?;
    Ok(true)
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

// ---------------------------------------------------------------- JSON tree

/// An order-preserving JSON value. Numbers keep their source text so a
/// rewritten file differs only where we changed it.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(f) => f.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Json> {
        match self {
            Json::Obj(f) => f.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Set `key` in place (appended when new).
    pub fn set(&mut self, key: &str, value: Json) {
        if let Json::Obj(f) = self {
            match f.iter_mut().find(|(k, _)| k == key) {
                Some(slot) => slot.1 = value,
                None => f.push((key.to_string(), value)),
            }
        }
    }

    pub fn remove(&mut self, key: &str) {
        if let Json::Obj(f) = self {
            f.retain(|(k, _)| k != key);
        }
    }

    /// The object at `key`, created empty when missing (`None` when `key`
    /// holds something else; a `null` counts as missing).
    fn entry_obj(&mut self, key: &str) -> Option<&mut Json> {
        if matches!(self.get(key), None | Some(Json::Null)) {
            self.set(key, Json::Obj(Vec::new()));
        }
        self.get_mut(key).filter(|v| matches!(v, Json::Obj(_)))
    }

    /// Two-space indented text with a final line break.
    pub fn pretty(&self, crlf: bool) -> String {
        let mut out = String::new();
        self.write(&mut out, 0);
        out.push('\n');
        if crlf { out.replace('\n', "\r\n") } else { out }
    }

    fn write(&self, out: &mut String, depth: usize) {
        let pad = |out: &mut String, d: usize| out.extend(std::iter::repeat_n("  ", d));
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => out.push_str(n),
            Json::Str(s) => write_str(out, s),
            Json::Arr(a) if a.is_empty() => out.push_str("[]"),
            Json::Obj(f) if f.is_empty() => out.push_str("{}"),
            Json::Arr(a) => {
                out.push_str("[\n");
                for (i, v) in a.iter().enumerate() {
                    pad(out, depth + 1);
                    v.write(out, depth + 1);
                    out.push_str(if i + 1 < a.len() { ",\n" } else { "\n" });
                }
                pad(out, depth);
                out.push(']');
            }
            Json::Obj(f) => {
                out.push_str("{\n");
                for (i, (k, v)) in f.iter().enumerate() {
                    pad(out, depth + 1);
                    write_str(out, k);
                    out.push_str(": ");
                    v.write(out, depth + 1);
                    out.push_str(if i + 1 < f.len() { ",\n" } else { "\n" });
                }
                pad(out, depth);
                out.push('}');
            }
        }
    }
}

fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parse JSON, accepting the JSONC extensions VS Code uses (`//` and
/// `/* */` comments, trailing commas) and a leading byte-order mark.
/// Comments are not kept.
pub fn parse(text: &str) -> Result<Json, String> {
    let mut p = Parser { s: text.strip_prefix('\u{feff}').unwrap_or(text).as_bytes(), i: 0, depth: 0 };
    let v = p.value()?;
    p.ws()?;
    if p.i != p.s.len() {
        return Err(p.err("trailing characters"));
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl Parser<'_> {
    fn err(&self, what: &str) -> String {
        let line = self.s[..self.i.min(self.s.len())].iter().filter(|&&b| b == b'\n').count() + 1;
        format!("{what} at line {line}")
    }

    fn ws(&mut self) -> Result<(), String> {
        loop {
            match self.s.get(self.i) {
                Some(b' ' | b'\t' | b'\n' | b'\r') => self.i += 1,
                Some(b'/') if self.s.get(self.i + 1) == Some(&b'/') => {
                    while self.s.get(self.i).is_some_and(|&b| b != b'\n') {
                        self.i += 1;
                    }
                }
                Some(b'/') if self.s.get(self.i + 1) == Some(&b'*') => {
                    let end = self.s[self.i + 2..].windows(2).position(|w| w == b"*/").ok_or_else(|| self.err("unterminated comment"))?;
                    self.i += end + 4;
                }
                _ => return Ok(()),
            }
        }
    }

    fn eat(&mut self, b: u8) -> bool {
        if self.s.get(self.i) == Some(&b) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.ws()?;
        self.depth += 1;
        if self.depth > 256 {
            return Err(self.err("nested too deeply"));
        }
        let v = match self.s.get(self.i) {
            Some(b'{') => {
                self.i += 1;
                let mut fields = Vec::new();
                loop {
                    self.ws()?;
                    if self.eat(b'}') {
                        break;
                    }
                    let k = self.string()?;
                    self.ws()?;
                    if !self.eat(b':') {
                        return Err(self.err("expected ':'"));
                    }
                    let v = self.value()?;
                    fields.retain(|(x, _): &(String, Json)| *x != k);
                    fields.push((k, v));
                    self.ws()?;
                    if !self.eat(b',') {
                        self.ws()?;
                        if !self.eat(b'}') {
                            return Err(self.err("expected ',' or '}'"));
                        }
                        break;
                    }
                }
                Json::Obj(fields)
            }
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws()?;
                    if self.eat(b']') {
                        break;
                    }
                    items.push(self.value()?);
                    self.ws()?;
                    if !self.eat(b',') {
                        self.ws()?;
                        if !self.eat(b']') {
                            return Err(self.err("expected ',' or ']'"));
                        }
                        break;
                    }
                }
                Json::Arr(items)
            }
            Some(b'"') => Json::Str(self.string()?),
            Some(b't') if self.s[self.i..].starts_with(b"true") => {
                self.i += 4;
                Json::Bool(true)
            }
            Some(b'f') if self.s[self.i..].starts_with(b"false") => {
                self.i += 5;
                Json::Bool(false)
            }
            Some(b'n') if self.s[self.i..].starts_with(b"null") => {
                self.i += 4;
                Json::Null
            }
            Some(b'-' | b'0'..=b'9') => {
                let start = self.i;
                while self.s.get(self.i).is_some_and(|b| matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')) {
                    self.i += 1;
                }
                let n = std::str::from_utf8(&self.s[start..self.i]).unwrap_or("");
                if n.parse::<f64>().is_err() {
                    return Err(self.err("bad number"));
                }
                Json::Num(n.to_string())
            }
            _ => return Err(self.err("expected a value")),
        };
        self.depth -= 1;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, String> {
        if !self.eat(b'"') {
            return Err(self.err("expected a string"));
        }
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&b) = self.s.get(self.i) else { return Err(self.err("unterminated string")) };
            self.i += 1;
            match b {
                b'"' => break,
                b'\\' => {
                    let Some(&e) = self.s.get(self.i) else { return Err(self.err("unterminated string")) };
                    self.i += 1;
                    let c = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            if (0xD800..0xDC00).contains(&hi) && self.s[self.i..].starts_with(b"\\u") {
                                self.i += 2;
                                let lo = self.hex4()?;
                                char::from_u32(0x10000 + ((hi - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF)).unwrap_or('\u{fffd}')
                            } else {
                                char::from_u32(hi).unwrap_or('\u{fffd}')
                            }
                        }
                        _ => return Err(self.err("bad escape")),
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
                b => out.push(b),
            }
        }
        String::from_utf8(out).map_err(|_| self.err("bad UTF-8"))
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let h = self.s.get(self.i..self.i + 4).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u32::from_str_radix(h, 16).ok());
        self.i += 4;
        h.ok_or_else(|| self.err("bad \\u escape"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Temp(PathBuf);

    impl Temp {
        fn new(tag: &str) -> Temp {
            let p = std::env::temp_dir().join(format!("gy-app-integrations-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Temp(p)
        }
        fn dirs(&self) -> Dirs {
            Dirs { appdata: Some(self.0.join("AppData")), home: Some(self.0.join("Home")) }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn server() -> Server {
        Server {
            gy_exe: PathBuf::from(r"C:\Program Files\gety-reimpl\gy.exe"),
            mcp_url: mcp_url("http://127.0.0.1:31226/api/v1"),
            key: "gy_mcp_0123".into(),
            gy_home: None,
        }
    }

    fn json_of(p: &Path) -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
    }

    #[test]
    fn urls_and_paths() {
        assert_eq!(mcp_url("http://127.0.0.1:31226/api/v1"), "http://127.0.0.1:31226/mcp");
        assert_eq!(mcp_url("http://127.0.0.1:4000/api/v1/"), "http://127.0.0.1:4000/mcp");
        let d = Dirs { appdata: Some("/a".into()), home: Some("/h".into()) };
        assert_eq!(Client::ClaudeDesktop.config_path(&d), Some(PathBuf::from("/a/Claude/claude_desktop_config.json")));
        assert_eq!(Client::Cursor.config_path(&d), Some(PathBuf::from("/h/.cursor/mcp.json")));
        assert_eq!(Client::VsCode.config_path(&d), Some(PathBuf::from("/a/Code/User/mcp.json")));
        assert_eq!(Client::Cursor.config_path(&Dirs::default()), None);
    }

    #[test]
    fn claude_desktop_preserves_other_entries() {
        let t = Temp::new("claude");
        let path = Client::ClaudeDesktop.config_path(&t.dirs()).unwrap();
        assert_eq!(status(Client::ClaudeDesktop, &path), Status::AppMissing);
        assert!(connect(Client::ClaudeDesktop, &path, &server()).is_err()); // nothing created for a missing app
        assert!(!path.parent().unwrap().exists());

        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let original = "{\n  \"globalShortcut\": \"Ctrl+Space\",\n  \"mcpServers\": {\n    \"files\": {\"command\": \"npx\", \"args\": [\"-y\", \"server-fs\", \"C:\\\\x\"], \"n\": 1.50}\n  },\n  \"zeta\": [1, 2e3, null, true]\n}\n";
        std::fs::write(&path, original).unwrap();
        assert_eq!(status(Client::ClaudeDesktop, &path), Status::NotConnected);
        connect(Client::ClaudeDesktop, &path, &server()).unwrap();
        assert_eq!(status(Client::ClaudeDesktop, &path), Status::Connected);
        let v = json_of(&path);
        assert_eq!(v["globalShortcut"], "Ctrl+Space");
        assert_eq!(v["mcpServers"]["files"]["args"][2], "C:\\x");
        assert_eq!(v["mcpServers"]["gety"]["command"], r"C:\Program Files\gety-reimpl\gy.exe");
        assert_eq!(v["mcpServers"]["gety"]["args"], serde_json::json!(["mcp-proxy", "--key", "gy_mcp_0123"]));
        assert_eq!(v["mcpServers"]["gety"][MARKER_KEY], MARKER);
        let text = std::fs::read_to_string(&path).unwrap();
        // Order and number spelling kept; our entry appended after "files".
        assert!(text.find("globalShortcut").unwrap() < text.find("mcpServers").unwrap());
        assert!(text.find("\"files\"").unwrap() < text.find("\"gety\"").unwrap());
        assert!(text.contains("1.50") && text.contains("2e3"));
        assert!(text.find("\"zeta\"").unwrap() > text.find("\"gety\"").unwrap());

        // Reconnecting replaces our entry (new key) without duplicating it.
        let mut s2 = server();
        s2.key = "gy_mcp_new".into();
        s2.gy_home = Some(r"D:\profile".into());
        connect(Client::ClaudeDesktop, &path, &s2).unwrap();
        let v = json_of(&path);
        assert_eq!(v["mcpServers"]["gety"]["args"][2], "gy_mcp_new");
        assert_eq!(v["mcpServers"]["gety"]["env"]["GY_HOME"], r"D:\profile");
        assert_eq!(std::fs::read_to_string(&path).unwrap().matches("\"gety\"").count(), 1);

        assert_eq!(disconnect(Client::ClaudeDesktop, &path), Ok(true));
        assert_eq!(disconnect(Client::ClaudeDesktop, &path), Ok(false));
        let v = json_of(&path);
        assert!(v["mcpServers"].get("gety").is_none());
        assert_eq!(v["mcpServers"]["files"]["command"], "npx");
        // No temporary files left behind.
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn foreign_entries_are_left_alone() {
        let t = Temp::new("foreign");
        let path = Client::Cursor.config_path(&t.dirs()).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mine = r#"{"mcpServers": {"gety": {"url": "http://example/mcp"}}}"#;
        std::fs::write(&path, mine).unwrap();
        assert_eq!(status(Client::Cursor, &path), Status::Foreign);
        assert!(connect(Client::Cursor, &path, &server()).unwrap_err().contains("did not write"));
        assert!(disconnect(Client::Cursor, &path).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), mine); // untouched
    }

    #[test]
    fn cursor_creates_a_new_file() {
        let t = Temp::new("cursor");
        let path = Client::Cursor.config_path(&t.dirs()).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        assert_eq!(status(Client::Cursor, &path), Status::NotConnected);
        connect(Client::Cursor, &path, &server()).unwrap();
        let v = json_of(&path);
        assert_eq!(v["mcpServers"]["gety"]["url"], "http://127.0.0.1:31226/mcp");
        assert_eq!(v["mcpServers"]["gety"]["headers"]["Authorization"], "Bearer gy_mcp_0123");
        assert!(v["mcpServers"]["gety"].get("command").is_none());
    }

    #[test]
    fn vscode_jsonc() {
        let t = Temp::new("vscode");
        let path = Client::VsCode.config_path(&t.dirs()).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let jsonc = "\u{feff}// user servers\r\n{\r\n  \"servers\": {\r\n    /* github */ \"github\": {\"type\": \"http\", \"url\": \"https://api.githubcopilot.com/mcp/\",},\r\n  },\r\n  \"inputs\": [],\r\n}\r\n";
        std::fs::write(&path, jsonc).unwrap();
        assert_eq!(status(Client::VsCode, &path), Status::NotConnected);
        connect(Client::VsCode, &path, &server()).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\r\n"), "line endings kept");
        let v = json_of(&path);
        assert_eq!(v["servers"]["github"]["url"], "https://api.githubcopilot.com/mcp/");
        assert_eq!(v["servers"]["gety"]["type"], "http");
        assert_eq!(v["servers"]["gety"]["headers"]["Authorization"], "Bearer gy_mcp_0123");
        assert_eq!(v["inputs"], serde_json::json!([]));
        assert_eq!(status(Client::VsCode, &path), Status::Connected);
    }

    #[test]
    fn unreadable_files_are_not_overwritten() {
        let t = Temp::new("bad");
        let path = Client::Cursor.config_path(&t.dirs()).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "{ not json").unwrap();
        assert!(matches!(status(Client::Cursor, &path), Status::Unreadable(_)));
        assert!(connect(Client::Cursor, &path, &server()).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ not json");
        std::fs::write(&path, r#"{"mcpServers": ["x"]}"#).unwrap();
        assert!(connect(Client::Cursor, &path, &server()).is_err());
    }

    #[test]
    fn json_round_trip() {
        let src = r#"{"a": "q\"\\\n\u00e9\ud83d\ude00", "b": [], "c": {}, "d": -0.5e-3, "e": [{"x": null}]}"#;
        let v = parse(src).unwrap();
        assert_eq!(v.get("a").and_then(Json::as_str), Some("q\"\\\né😀"));
        let again = parse(&v.pretty(false)).unwrap();
        assert_eq!(again, v);
        let sj: serde_json::Value = serde_json::from_str(&v.pretty(false)).unwrap();
        assert_eq!(sj, serde_json::from_str::<serde_json::Value>(src).unwrap());
        for bad in ["", "{", "[1,,]", "{\"a\" 1}", "tru", "\"x", "{} x", "/* x"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        assert!(parse(&"[".repeat(300)).is_err());
    }
}
