//! The permission model: parsing and validating a manifest's
//! `permissions`, the review the user sees (tier, high-risk reasons), and
//! the translation into Deno flags for one poll.

use crate::manifest::{ConfigField, FieldType};
use serde_json::{Map, Value, json};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Permissions {
    /// No sandbox (`--allow-all`).
    Unrestricted,
    Sandbox(Grants),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Grants {
    pub net: Vec<NetEntry>,
    pub read: Vec<ReadEntry>,
    pub env: Vec<String>,
    pub run: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetEntry {
    /// `"*"`.
    Any,
    /// A host name or IP literal (IPv6 in brackets) with an optional port.
    Host { host: String, port: Option<u16> },
    /// `*.domain`: the domain and its subdomains, any port.
    Domain(String),
    /// The host of a `text` config field.
    Field(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadEntry {
    /// `~` or `~/a/b`, optionally only on some systems.
    Home { segments: Vec<String>, os: Option<Vec<Os>> },
    /// A `directory` config field.
    Field(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
    Macos,
    Windows,
    Linux,
}

impl Os {
    pub fn current() -> Os {
        if cfg!(windows) {
            Os::Windows
        } else if cfg!(target_os = "macos") {
            Os::Macos
        } else {
            Os::Linux
        }
    }

    fn parse(s: &str) -> Option<Os> {
        match s {
            "macos" => Some(Os::Macos),
            "windows" => Some(Os::Windows),
            "linux" => Some(Os::Linux),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Os::Macos => "macos",
            Os::Windows => "windows",
            Os::Linux => "linux",
        }
    }
}

/// System information every sandboxed connector may read.
pub const SYSTEM_INFO_APIS: &[&str] = &["homedir", "cpus", "systemMemoryInfo", "osRelease", "osUptime", "loadavg", "statfs"];

impl Permissions {
    /// Parse `permissions` (`"unrestricted"` or an object of grants);
    /// config-field references are checked against `fields`.
    pub fn parse(v: &Value, fields: &[ConfigField]) -> Result<Permissions, String> {
        let obj = match v {
            Value::String(s) if s == "unrestricted" => return Ok(Permissions::Unrestricted),
            Value::Object(o) => o,
            other => return Err(format!("expected \"unrestricted\" or an object, got {}", kind_of(other))),
        };
        let mut g = Grants::default();
        for (key, val) in obj {
            if !["net", "read", "env", "run"].contains(&key.as_str()) {
                return Err(format!("permissions.{key}: unknown key; allowed keys are net, read, env, run"));
            }
            let list = match val {
                Value::Array(a) => a,
                other => return Err(format!("permissions.{key}: expected an array, got {}", kind_of(other))),
            };
            for (i, e) in list.iter().enumerate() {
                let at = format!("permissions.{key}[{i}]");
                match key.as_str() {
                    "net" => g.net.push(parse_net(e, fields).map_err(|m| format!("{at}: {m}"))?),
                    "read" => g.read.push(parse_read(e, fields).map_err(|m| format!("{at}: {m}"))?),
                    "env" => {
                        let s = e.as_str().ok_or_else(|| format!("{at}: expected a string, got {}", kind_of(e)))?;
                        if !valid_env(s) {
                            return Err(format!("{at}: {s:?} is not a variable name (expected ^[A-Za-z_][A-Za-z0-9_]*$)"));
                        }
                        g.env.push(s.to_string());
                    }
                    "run" => {
                        let s = e.as_str().ok_or_else(|| format!("{at}: expected a string, got {}", kind_of(e)))?;
                        if s.contains(['/', '\\']) {
                            return Err(format!("{at}: {s:?} must be a program name without path separators"));
                        }
                        if !valid_program(s) {
                            return Err(format!("{at}: {s:?} is not a program name (expected ^[A-Za-z0-9][A-Za-z0-9._+-]*$)"));
                        }
                        g.run.push(s.to_string());
                    }
                    _ => return Err(format!("permissions.{key}: unknown key; allowed keys are net, read, env, run")),
                }
            }
        }
        Ok(Permissions::Sandbox(g))
    }

    /// Why the install needs a second confirmation.
    pub fn high_risk_reasons(&self) -> Vec<&'static str> {
        let Permissions::Sandbox(g) = self else { return Vec::new() };
        let mut r = Vec::new();
        if !g.run.is_empty() {
            r.push("runs_programs");
        }
        if g.net.iter().any(|n| matches!(n, NetEntry::Any) || matches!(n, NetEntry::Domain(d) if !d.contains('.'))) {
            r.push("any_host");
        }
        if g.read.iter().any(|e| matches!(e, ReadEntry::Home { segments, .. } if segments.is_empty())) {
            r.push("home_read");
        }
        r
    }

    pub fn tier(&self) -> &'static str {
        match self {
            Permissions::Unrestricted => "high_risk",
            Permissions::Sandbox(g) => {
                if !self.high_risk_reasons().is_empty() {
                    "high_risk"
                } else if !g.read.is_empty() || !g.env.is_empty() {
                    "read_and_network"
                } else if !g.net.is_empty() {
                    "network_only"
                } else {
                    "offline"
                }
            }
        }
    }

    /// The review shown before installing: mode, tier, reasons and every
    /// grant, with config-field values resolved against `config`.
    pub fn report(&self, fields: &[ConfigField], config: &Map<String, Value>) -> Value {
        let Permissions::Sandbox(g) = self else {
            return json!({"mode": "unrestricted", "tier": self.tier(), "high_risk_reasons": [], "net": [], "read": [], "env": [], "run": [], "base_grants": []});
        };
        let field = |id: &str| {
            let title = fields.iter().find(|f| f.id == id).map(|f| f.title.clone()).unwrap_or_default();
            let value = config.get(id).and_then(Value::as_str).filter(|s| !s.trim().is_empty());
            json!({"kind": "config_field", "field_id": id, "field_title": title, "value": value})
        };
        let net: Vec<Value> = g
            .net
            .iter()
            .map(|n| match n {
                NetEntry::Any => json!({"kind": "literal", "value": "*"}),
                NetEntry::Host { host, port } => json!({"kind": "literal", "value": host_port(host, *port)}),
                NetEntry::Domain(d) => json!({"kind": "literal", "value": format!("*.{d}")}),
                NetEntry::Field(f) => field(f),
            })
            .collect();
        let read: Vec<Value> = g
            .read
            .iter()
            .map(|r| match r {
                ReadEntry::Home { segments, os } => {
                    let p = if segments.is_empty() { "~".to_string() } else { format!("~/{}", segments.join("/")) };
                    match os {
                        Some(os) => json!({"kind": "literal", "value": p, "os": os.iter().map(|o| o.as_str()).collect::<Vec<_>>()}),
                        None => json!({"kind": "literal", "value": p}),
                    }
                }
                ReadEntry::Field(f) => field(f),
            })
            .collect();
        json!({
            "mode": "sandbox",
            "tier": self.tier(),
            "high_risk_reasons": self.high_risk_reasons(),
            "net": net,
            "read": read,
            "env": g.env,
            "run": g.run,
            "base_grants": ["data_dir", "session_tmp", "system_info"],
        })
    }

    /// Check config values the grants take: a `net` field must hold a URL
    /// or `host[:port]` without wildcards, a `read` field an absolute path.
    pub fn check_config(&self, config: &Map<String, Value>) -> Result<(), String> {
        let Permissions::Sandbox(g) = self else { return Ok(()) };
        for n in &g.net {
            if let NetEntry::Field(f) = n {
                net_from_value(config.get(f).and_then(Value::as_str).unwrap_or("")).map_err(|e| format!("config field `{f}` {e}"))?;
            }
        }
        for r in &g.read {
            if let ReadEntry::Field(f) = r {
                let v = config.get(f).and_then(Value::as_str).unwrap_or("").trim();
                if !v.is_empty() && !is_absolute_any(v) {
                    return Err(format!("config field `{f}` must be an absolute path"));
                }
            }
        }
        Ok(())
    }

    /// Fields whose values become grants (shown in the review).
    pub fn referenced_fields(&self) -> Vec<String> {
        let Permissions::Sandbox(g) = self else { return Vec::new() };
        let mut v: Vec<String> = g
            .net
            .iter()
            .filter_map(|n| if let NetEntry::Field(f) = n { Some(f.clone()) } else { None })
            .chain(g.read.iter().filter_map(|r| if let ReadEntry::Field(f) = r { Some(f.clone()) } else { None }))
            .collect();
        v.dedup();
        v
    }

    /// Grants of `self` that `old` did not have (for update reviews), as
    /// report entries.
    pub fn added_since(&self, old: &Permissions, fields: &[ConfigField], config: &Map<String, Value>) -> Value {
        let new = self.report(fields, config);
        let Permissions::Sandbox(_) = old else {
            return json!({"mode_changed": false, "net": [], "read": [], "env": [], "run": []});
        };
        let before = old.report(fields, config);
        if let Permissions::Unrestricted = self {
            return json!({"mode_changed": true, "net": [], "read": [], "env": [], "run": []});
        }
        let diff = |k: &str| -> Vec<Value> {
            let had = before[k].as_array().cloned().unwrap_or_default();
            new[k].as_array().into_iter().flatten().filter(|e| !had.contains(e)).cloned().collect()
        };
        json!({"mode_changed": false, "net": diff("net"), "read": diff("read"), "env": diff("env"), "run": diff("run")})
    }
}

/// Where a poll runs, for building its flags.
pub struct SandboxPaths<'a> {
    pub data_dir: &'a Path,
    pub tmp_dir: &'a Path,
    pub code_dir: &'a Path,
    pub runtime_dir: &'a Path,
    pub home_dir: &'a Path,
    /// `PATH` used to resolve `run` names.
    pub path_env: Option<&'a std::ffi::OsStr>,
    pub os: Os,
}

/// The Deno permission flags of a poll.
pub fn deno_flags(perms: &Permissions, config: &Map<String, Value>, p: &SandboxPaths) -> Result<Vec<String>, String> {
    let g = match perms {
        Permissions::Unrestricted => return Ok(vec!["--allow-all".into()]),
        Permissions::Sandbox(g) => g,
    };
    let mut flags = vec!["--no-remote".to_string(), "--no-npm".to_string(), "--ignore-env".to_string()];

    let mut read: Vec<PathBuf> = vec![p.data_dir.into(), p.tmp_dir.into(), p.code_dir.into(), p.runtime_dir.into()];
    for r in &g.read {
        match r {
            ReadEntry::Home { segments, os } => {
                if os.as_ref().is_some_and(|o| !o.contains(&p.os)) {
                    continue;
                }
                let mut path = p.home_dir.to_path_buf();
                for s in segments {
                    path.push(s);
                }
                read.push(path);
            }
            ReadEntry::Field(f) => {
                let v = config.get(f).and_then(Value::as_str).unwrap_or("").trim();
                if v.is_empty() {
                    continue;
                }
                if !is_absolute_any(v) {
                    return Err(format!("config field `{f}` must be an absolute path"));
                }
                read.push(PathBuf::from(v));
            }
        }
    }
    flags.push(format!("--allow-read={}", path_list(&read)?));
    flags.push(format!("--allow-write={}", path_list(&[p.data_dir.into(), p.tmp_dir.into()])?));
    flags.push(format!("--allow-sys={}", SYSTEM_INFO_APIS.join(",")));
    if !g.env.is_empty() {
        flags.push(format!("--allow-env={}", g.env.join(",")));
    }
    if g.net.iter().any(|n| matches!(n, NetEntry::Any)) {
        flags.push("--allow-net".into());
    } else {
        let mut hosts = Vec::new();
        for n in &g.net {
            match n {
                NetEntry::Any => {}
                NetEntry::Host { host, port } => hosts.push(host_port(host, *port)),
                NetEntry::Domain(d) => hosts.push(format!("*.{d}")),
                NetEntry::Field(f) => {
                    if let Some((h, port)) = net_from_value(config.get(f).and_then(Value::as_str).unwrap_or("")).map_err(|e| format!("config field `{f}` {e}"))? {
                        hosts.push(host_port(&h, port));
                    }
                }
            }
        }
        hosts.dedup();
        if !hosts.is_empty() {
            flags.push(format!("--allow-net={}", hosts.join(",")));
        }
    }
    let progs: Vec<PathBuf> = g.run.iter().filter_map(|name| which(name, p.path_env, p.os)).collect();
    if !progs.is_empty() {
        flags.push(format!("--allow-run={}", path_list(&progs)?));
    }
    Ok(flags)
}

fn path_list(paths: &[PathBuf]) -> Result<String, String> {
    let mut out: Vec<String> = Vec::new();
    for p in paths {
        let s = p.to_string_lossy().into_owned();
        if s.contains(',') {
            return Err(format!("cannot grant {s}: paths containing a comma are not supported"));
        }
        if !out.contains(&s) {
            out.push(s);
        }
    }
    Ok(out.join(","))
}

/// Resolve a program name through `PATH` (with `PATHEXT` on Windows).
pub fn which(name: &str, path_env: Option<&std::ffi::OsStr>, os: Os) -> Option<PathBuf> {
    let path = path_env?;
    let exts: Vec<String> = if os == Os::Windows {
        let pe = std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into());
        std::iter::once(String::new()).chain(pe.split(';').filter(|e| !e.is_empty()).map(|e| e.to_ascii_lowercase())).collect()
    } else {
        vec![String::new()]
    };
    for dir in std::env::split_paths(path) {
        if !dir.is_absolute() {
            continue;
        }
        for e in &exts {
            let cand = dir.join(format!("{name}{e}"));
            if is_executable(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

fn is_executable(p: &Path) -> bool {
    let Ok(m) = std::fs::metadata(p) else { return false };
    if !m.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        m.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn host_port(host: &str, port: Option<u16>) -> String {
    match port {
        Some(p) => format!("{host}:{p}"),
        None => host.to_string(),
    }
}

fn kind_of(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn valid_env(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && (b[0].is_ascii_alphabetic() || b[0] == b'_') && b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

fn valid_program(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && b[0].is_ascii_alphanumeric() && b.iter().all(|c| c.is_ascii_alphanumeric() || b"._+-".contains(c))
}

fn field_ref<'a>(o: &'a Map<String, Value>, fields: &[ConfigField], want: FieldType) -> Result<&'a str, String> {
    if o.len() != 1 {
        return Err("unknown key; expected { \"config_field\": \"<id>\" }".into());
    }
    let id = o.get("config_field").and_then(Value::as_str).ok_or("expected { \"config_field\": \"<id>\" }")?;
    let f = fields.iter().find(|f| f.id == id).ok_or_else(|| format!("config field {id} is not declared in config.fields"))?;
    if f.kind == FieldType::Password {
        return Err(format!("must not reference password field {id}; its value would be shown in the permission dialog"));
    }
    if f.kind != want {
        return Err(format!("config field {id} must be a {} field", want.as_str()));
    }
    Ok(id)
}

fn parse_net(e: &Value, fields: &[ConfigField]) -> Result<NetEntry, String> {
    match e {
        Value::String(s) => parse_net_str(s, true),
        Value::Object(o) => field_ref(o, fields, FieldType::Text).map(|id| NetEntry::Field(id.to_string())),
        other => Err(format!("expected a host string or {{ \"config_field\": \"<id>\" }}, got {}", kind_of(other))),
    }
}

/// A `net` grant written as text.
fn parse_net_str(s: &str, wildcards: bool) -> Result<NetEntry, String> {
    const EXPECTED: &str = "expected \"*\", \"host\", \"host:port\", \"*.domain\", an IPv4 address or \"[IPv6]\"";
    if s == "*" {
        return if wildcards { Ok(NetEntry::Any) } else { Err("must not contain a wildcard".into()) };
    }
    if s.contains("://") {
        let host = s.split("://").nth(1).unwrap_or("").split(['/', '?', '#']).next().unwrap_or("");
        return Err(format!("{s:?} must be a host, not a URL; write {host:?}"));
    }
    if s.contains(['/', '@', '?', '#']) {
        let host = s.rsplit('@').next().unwrap_or("").split('/').next().unwrap_or("");
        return Err(format!("{s:?} must be a host without a path or user info; write {host:?}"));
    }
    if let Some(d) = s.strip_prefix("*.") {
        if !wildcards {
            return Err("must not contain a wildcard".into());
        }
        if d.contains(':') {
            return Err(format!("{s:?}: wildcard domains match any port and cannot have one"));
        }
        check_hostname(d).map_err(|e| format!("{s:?} is not a valid host; {e}"))?;
        return Ok(NetEntry::Domain(d.to_string()));
    }
    if s.contains('*') {
        return Err(format!("{s:?}: {EXPECTED}"));
    }
    let (host, port) = if let Some(rest) = s.strip_prefix('[') {
        let close = rest.find(']').ok_or_else(|| format!("{s:?}: missing \"]\" after the IPv6 address"))?;
        let addr = &rest[..close];
        if addr.parse::<Ipv6Addr>().is_err() {
            return Err(format!("{s:?}: {addr} is not an IPv6 address"));
        }
        let after = &rest[close + 1..];
        let port = match after {
            "" => None,
            p => Some(p.strip_prefix(':').ok_or_else(|| format!("{s:?}: {EXPECTED}"))?),
        };
        (format!("[{}]", addr.to_ascii_lowercase()), port)
    } else {
        match s.matches(':').count() {
            0 => (s.to_string(), None),
            1 => {
                let (h, p) = s.split_once(':').unwrap_or((s, ""));
                (h.to_string(), Some(p))
            }
            _ => return Err(format!("{s:?}: IPv6 addresses must be written in brackets, e.g. \"[::1]\" or \"[::1]:8080\"")),
        }
    };
    let port = match port {
        None => None,
        Some(p) => match p.parse::<u32>() {
            Ok(n) if (1..=65535).contains(&n) && !p.starts_with('+') => Some(n as u16),
            _ => return Err(format!("{s:?}: port {p} must be a number from 1 to 65535")),
        },
    };
    if !host.starts_with('[') && host.parse::<Ipv4Addr>().is_err() {
        check_hostname(&host).map_err(|e| format!("{s:?} is not a valid host; {e}"))?;
    }
    Ok(NetEntry::Host { host, port })
}

fn check_hostname(h: &str) -> Result<(), String> {
    if h.is_empty() || h.len() > 253 {
        return Err(EXPECTED_HOST.into());
    }
    if !h.is_ascii() {
        return Err("internationalized domain names must be written in punycode (xn--...)".into());
    }
    if h.bytes().any(|b| b.is_ascii_uppercase()) {
        return Err(format!("host names must be lowercase; write {:?}", h.to_ascii_lowercase()));
    }
    for label in h.split('.') {
        if label.is_empty() || label.len() > 63 || label.starts_with('-') || label.ends_with('-') || !label.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') {
            return Err(EXPECTED_HOST.into());
        }
    }
    Ok(())
}

const EXPECTED_HOST: &str = "expected \"*\", \"host\", \"host:port\", \"*.domain\", an IPv4 address or \"[IPv6]\"";

/// The host and explicit port a `net` config value grants (`None` when
/// empty). Accepts a URL or `host[:port]`, never wildcards.
pub fn net_from_value(v: &str) -> Result<Option<(String, Option<u16>)>, String> {
    let v = v.trim();
    if v.is_empty() {
        return Ok(None);
    }
    if v.contains('*') {
        return Err("must not contain a wildcard".into());
    }
    const BAD: &str = "must be a URL or host name, such as https://example.com or example.com:8443";
    let hostport = match v.split_once("://") {
        Some((scheme, rest)) => {
            if scheme.is_empty() || !scheme.bytes().all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b)) {
                return Err(BAD.into());
            }
            let auth = rest.split(['/', '?', '#']).next().unwrap_or("");
            auth.rsplit('@').next().unwrap_or("").to_ascii_lowercase()
        }
        None => v.to_string(),
    };
    match parse_net_str(&hostport, false) {
        Ok(NetEntry::Host { host, port }) => Ok(Some((host, port))),
        _ => Err(BAD.into()),
    }
}

fn parse_read(e: &Value, fields: &[ConfigField]) -> Result<ReadEntry, String> {
    match e {
        Value::String(s) => Ok(ReadEntry::Home { segments: home_segments(s)?, os: None }),
        Value::Object(o) if o.contains_key("config_field") => field_ref(o, fields, FieldType::Directory).map(|id| ReadEntry::Field(id.to_string())),
        Value::Object(o) => {
            if let Some(k) = o.keys().find(|k| *k != "path" && *k != "os") {
                return Err(format!("unknown key {k}; expected {{ \"path\": \"<path>\", \"os\": [...] }}"));
            }
            let path = o.get("path").and_then(Value::as_str).ok_or("path: expected a string")?;
            let list = o.get("os").and_then(Value::as_array).ok_or("os: expected an array")?;
            if list.is_empty() {
                return Err("os: must list at least one of macos, windows, linux".into());
            }
            let mut os = Vec::new();
            for x in list {
                let s = x.as_str().ok_or("os: expected a string")?;
                os.push(Os::parse(s).ok_or_else(|| format!("os: unknown os {s}; expected macos, windows or linux"))?);
            }
            Ok(ReadEntry::Home { segments: home_segments(path)?, os: Some(os) })
        }
        other => Err(format!("expected a path string, {{ \"path\": \"<path>\", \"os\": [...] }} or {{ \"config_field\": \"<id>\" }}, got {}", kind_of(other))),
    }
}

fn home_segments(s: &str) -> Result<Vec<String>, String> {
    if s == "~" {
        return Ok(Vec::new());
    }
    let Some(rest) = s.strip_prefix("~/") else {
        if is_absolute_any(s) {
            return Err(format!("{s:?} is an absolute path; use a path under \"~\" or a directory config field"));
        }
        return Err(format!("{s:?} must be \"~\" or start with \"~/\""));
    };
    let segs: Vec<String> = rest.split('/').map(str::to_string).collect();
    if let Some(bad) = segs.iter().find(|x| x.is_empty() || *x == "." || *x == ".." || x.contains('\\')) {
        return Err(format!("{s:?} has an invalid path segment {bad:?}; segments must be non-empty, not \".\" or \"..\", and use \"/\" as the separator"));
    }
    Ok(segs)
}

/// Absolute on any system: `/x`, `\\server\share`, `C:\x`, `C:/x`.
fn is_absolute_any(s: &str) -> bool {
    let b = s.as_bytes();
    s.starts_with('/') || s.starts_with("\\\\") || (b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields() -> Vec<ConfigField> {
        serde_json::from_value(json!([
            {"id": "base_url", "title": "Server", "type": "text"},
            {"id": "export_dir", "title": "Export folder", "type": "directory"},
            {"id": "token", "title": "Token", "type": "password"},
            {"id": "n", "title": "N", "type": "number"}
        ]))
        .unwrap()
    }

    fn parse(v: Value) -> Result<Permissions, String> {
        Permissions::parse(&v, &fields())
    }

    #[test]
    fn modes() {
        assert_eq!(parse(json!("unrestricted")).unwrap(), Permissions::Unrestricted);
        assert_eq!(parse(json!({})).unwrap(), Permissions::Sandbox(Grants::default()));
        assert!(parse(json!("sandbox")).unwrap_err().contains("expected \"unrestricted\" or an object"));
        assert!(parse(json!({"ffi": []})).unwrap_err().contains("allowed keys are net, read, env, run"));
        assert!(parse(json!({"net": "x"})).unwrap_err().contains("expected an array"));
    }

    #[test]
    fn net_entries() {
        let ok = |s: &str| parse_net_str(s, true).unwrap();
        assert_eq!(ok("*"), NetEntry::Any);
        assert_eq!(ok("api.notion.com"), NetEntry::Host { host: "api.notion.com".into(), port: None });
        assert_eq!(ok("files.example.com:8443"), NetEntry::Host { host: "files.example.com".into(), port: Some(8443) });
        assert_eq!(ok("*.notion.so"), NetEntry::Domain("notion.so".into()));
        assert_eq!(ok("10.0.0.1:80"), NetEntry::Host { host: "10.0.0.1".into(), port: Some(80) });
        assert_eq!(ok("[::1]:8080"), NetEntry::Host { host: "[::1]".into(), port: Some(8080) });
        assert_eq!(ok("[2001:DB8::1]"), NetEntry::Host { host: "[2001:db8::1]".into(), port: None });
        assert_eq!(ok("localhost"), NetEntry::Host { host: "localhost".into(), port: None });
        let bad = |s: &str| parse_net_str(s, true).unwrap_err();
        assert!(bad("https://api.example.com/v1").contains("not a URL; write \"api.example.com\""));
        assert!(bad("user@api.example.com").contains("without a path or user info"));
        assert!(bad("api.example.com/v1").contains("without a path"));
        assert!(bad("*.example.com:443").contains("cannot have one"));
        assert!(bad("API.example.com").contains("lowercase; write \"api.example.com\""));
        assert!(bad("bücher.de").contains("punycode"));
        assert!(bad("::1").contains("brackets"));
        assert!(bad("[::1").contains("missing \"]\""));
        assert!(bad("[zz]").contains("not an IPv6 address"));
        assert!(bad("example.com:0").contains("1 to 65535"));
        assert!(bad("example.com:70000").contains("1 to 65535"));
        assert!(bad("ex*ample.com").contains("expected"));
        assert!(bad("-bad.com").contains("not a valid host"));
        assert!(parse(json!({"net": [{"config_field": "export_dir"}]})).unwrap_err().contains("must be a text field"));
        assert!(parse(json!({"net": [{"config_field": "token"}]})).unwrap_err().contains("password field"));
        assert!(parse(json!({"net": [{"config_field": "nope"}]})).unwrap_err().contains("not declared"));
        assert!(parse(json!({"net": [3]})).unwrap_err().contains("permissions.net[0]"));
    }

    #[test]
    fn read_env_run_entries() {
        let p = parse(json!({
            "read": ["~/.codex/sessions", {"path": "~/Library/Application Support/Google/Chrome", "os": ["macos"]}, {"config_field": "export_dir"}],
            "env": ["ACME_LOG_LEVEL"],
            "run": ["git"]
        }))
        .unwrap();
        let Permissions::Sandbox(g) = &p else { panic!() };
        assert_eq!(g.read[0], ReadEntry::Home { segments: vec![".codex".into(), "sessions".into()], os: None });
        assert_eq!(g.read[2], ReadEntry::Field("export_dir".into()));
        assert!(parse(json!({"read": ["/etc"]})).unwrap_err().contains("absolute path"));
        assert!(parse(json!({"read": ["C:\\Users"]})).unwrap_err().contains("absolute path"));
        assert!(parse(json!({"read": ["docs"]})).unwrap_err().contains("must be \"~\" or start with \"~/\""));
        assert!(parse(json!({"read": ["~/a/../b"]})).unwrap_err().contains("invalid path segment"));
        assert!(parse(json!({"read": ["~/a//b"]})).unwrap_err().contains("invalid path segment"));
        assert!(parse(json!({"read": [{"path": "~/x", "os": []}]})).unwrap_err().contains("at least one"));
        assert!(parse(json!({"read": [{"path": "~/x", "os": ["bsd"]}]})).unwrap_err().contains("unknown os"));
        assert!(parse(json!({"read": [{"config_field": "base_url"}]})).unwrap_err().contains("directory field"));
        assert!(parse(json!({"env": ["1X"]})).unwrap_err().contains("not a variable name"));
        assert!(parse(json!({"run": ["/usr/bin/git"]})).unwrap_err().contains("without path separators"));
        assert!(parse(json!({"run": ["-x"]})).unwrap_err().contains("not a program name"));
    }

    #[test]
    fn risk_and_tiers() {
        assert_eq!(parse(json!({})).unwrap().tier(), "offline");
        assert_eq!(parse(json!({"net": ["api.x.com"]})).unwrap().tier(), "network_only");
        assert_eq!(parse(json!({"net": ["api.x.com"], "read": ["~/x"]})).unwrap().tier(), "read_and_network");
        let r = parse(json!({"net": ["*.com"], "read": ["~"], "run": ["git"]})).unwrap();
        assert_eq!(r.high_risk_reasons(), vec!["runs_programs", "any_host", "home_read"]);
        assert_eq!(r.tier(), "high_risk");
        assert_eq!(parse(json!({"net": ["*"]})).unwrap().high_risk_reasons(), vec!["any_host"]);
        assert!(parse(json!({"net": ["*.notion.so"]})).unwrap().high_risk_reasons().is_empty());
        assert_eq!(Permissions::Unrestricted.report(&[], &Map::new())["mode"], "unrestricted");
        let cfg = json!({"base_url": "https://notes.acme.example:8443/api"}).as_object().unwrap().clone();
        let rep = parse(json!({"net": [{"config_field": "base_url"}]})).unwrap().report(&fields(), &cfg);
        assert_eq!(rep["net"][0]["field_title"], "Server");
        assert_eq!(rep["tier"], "network_only");
    }

    #[test]
    fn config_values() {
        assert_eq!(net_from_value("https://notes.acme.example:8443/api?x").unwrap(), Some(("notes.acme.example".into(), Some(8443))));
        assert_eq!(net_from_value("https://Notes.Acme.Example").unwrap(), Some(("notes.acme.example".into(), None)));
        assert_eq!(net_from_value("example.com:8443").unwrap(), Some(("example.com".into(), Some(8443))));
        assert_eq!(net_from_value("  ").unwrap(), None);
        assert!(net_from_value("*.example.com").unwrap_err().contains("wildcard"));
        assert!(net_from_value("not a host").unwrap_err().contains("URL or host name"));
        let p = parse(json!({"net": [{"config_field": "base_url"}], "read": [{"config_field": "export_dir"}]})).unwrap();
        assert!(p.check_config(&json!({"export_dir": "relative/dir"}).as_object().unwrap().clone()).unwrap_err().contains("absolute path"));
        assert!(p.check_config(&json!({"base_url": "*"}).as_object().unwrap().clone()).is_err());
        assert!(p.check_config(&json!({"base_url": "https://x.example", "export_dir": "/data"}).as_object().unwrap().clone()).is_ok());
        assert_eq!(p.referenced_fields(), vec!["base_url", "export_dir"]);
    }

    #[test]
    fn flags() {
        let root = std::env::temp_dir().join(format!("gy-perm-{}", std::process::id()));
        let bin = root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let git = bin.join(if cfg!(windows) { "git.exe" } else { "git" });
        std::fs::write(&git, b"").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&git, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let path_env = std::env::join_paths([bin.clone()]).unwrap();
        let (data, tmp, code, rt, home) = (root.join("data"), root.join("tmp"), root.join("code"), root.join("rt"), root.join("home"));
        let sp = SandboxPaths { data_dir: &data, tmp_dir: &tmp, code_dir: &code, runtime_dir: &rt, home_dir: &home, path_env: Some(&path_env), os: Os::Linux };
        let p = parse(json!({
            "net": ["api.notion.com", "*.notion.so", "files.example.com:8443", {"config_field": "base_url"}],
            "read": ["~/.codex/sessions", {"path": "~/Library/Chrome", "os": ["macos"]}, {"config_field": "export_dir"}],
            "env": ["ACME_LOG_LEVEL", "ACME_HOME"],
            "run": ["git", "definitely-not-installed-xyz"]
        }))
        .unwrap();
        let cfg = json!({"base_url": "https://notes.acme.example:9000/x", "export_dir": "/srv/export"}).as_object().unwrap().clone();
        let f = deno_flags(&p, &cfg, &sp).unwrap();
        let d = |p: &Path| p.to_string_lossy().into_owned();
        assert_eq!(f[..3], ["--no-remote", "--no-npm", "--ignore-env"]);
        assert_eq!(f[3], format!("--allow-read={},{},{},{},{},/srv/export", d(&data), d(&tmp), d(&code), d(&rt), d(&home.join(".codex").join("sessions"))));
        assert_eq!(f[4], format!("--allow-write={},{}", d(&data), d(&tmp)));
        assert_eq!(f[5], "--allow-sys=homedir,cpus,systemMemoryInfo,osRelease,osUptime,loadavg,statfs");
        assert_eq!(f[6], "--allow-env=ACME_LOG_LEVEL,ACME_HOME");
        assert_eq!(f[7], "--allow-net=api.notion.com,*.notion.so,files.example.com:8443,notes.acme.example:9000");
        assert_eq!(f[8], format!("--allow-run={}", d(&git)));
        assert_eq!(f.len(), 9);

        // Empty config values grant nothing; "*" is the bare flag; no lists, no flags.
        let f = deno_flags(&p, &Map::new(), &sp).unwrap();
        assert!(!f.iter().any(|x| x.contains("notes.acme") || x.contains("/srv/export")));
        let f = deno_flags(&parse(json!({"net": ["*", "a.example"]})).unwrap(), &Map::new(), &sp).unwrap();
        assert!(f.contains(&"--allow-net".to_string()));
        let f = deno_flags(&parse(json!({})).unwrap(), &Map::new(), &sp).unwrap();
        assert!(!f.iter().any(|x| x.starts_with("--allow-net") || x.starts_with("--allow-env") || x.starts_with("--allow-run")));
        assert_eq!(deno_flags(&Permissions::Unrestricted, &Map::new(), &sp).unwrap(), vec!["--allow-all"]);
        let windows = SandboxPaths { os: Os::Macos, ..sp };
        assert!(deno_flags(&p, &cfg, &windows).unwrap()[3].contains("Chrome"));
        let bad = json!({"export_dir": "/a,b"}).as_object().unwrap().clone();
        assert!(deno_flags(&p, &bad, &windows).unwrap_err().contains("comma"));
        let _ = std::fs::remove_dir_all(root);
    }
}
