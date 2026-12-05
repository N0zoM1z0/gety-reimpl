//! Connector manifests (`manifest.json`, or the `gety` object of an npm
//! package's `package.json`): strict parsing and validation, the default
//! schedule, configuration fields and the user's values for them.

use crate::perm::Permissions;
use crate::semver::Version;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use std::path::{Component, Path};

/// The app version manifests' `min_gety_app_version` is compared with:
/// the reference release this project is compatible with.
pub const APP_VERSION: Version = Version::new(0, 8, 0);
/// The first reference release with the sandbox; `permissions` and
/// `sync_version` require at least this `min_gety_app_version`.
pub const SANDBOX_APP_VERSION: Version = Version::new(0, 7, 0);
/// Intervals below this are raised to it.
pub const MIN_INTERVAL_SECS: u64 = 60;
/// Interval used when neither the manifest nor the user sets a schedule.
pub const DEFAULT_INTERVAL_SECS: u64 = 3600;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    id: String,
    name: String,
    version: String,
    min_gety_app_version: String,
    entry: String,
    capabilities: Vec<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    author: Option<Author>,
    #[serde(default)]
    icon: Option<String>,
    #[serde(default)]
    schedule: Option<RawSchedule>,
    #[serde(default)]
    config: Option<RawConfig>,
    #[serde(default)]
    doc_link: Option<RawDocLink>,
    #[serde(default)]
    schema: Option<RawSchema>,
    #[serde(default, deserialize_with = "present")]
    permissions: Option<Value>,
    #[serde(default)]
    sync_version: Option<i64>,
}

/// `Some(value)` for a present key, `null` included (absent stays `None`).
fn present<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(d).map(Some)
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Author {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawSchedule {
    #[serde(default)]
    pub strategy: Option<String>,
    #[serde(default)]
    pub interval: Option<u64>,
    #[serde(default)]
    pub interval_seconds: Option<u64>,
    #[serde(default)]
    pub time: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawConfig {
    #[serde(default)]
    fields: Vec<ConfigField>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDocLink {
    kind: String,
    field: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSchema {
    #[serde(default)]
    extra_gety_indexed_fields: Option<Vec<IndexedField>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexedField {
    pub field: String,
    pub strategy: IndexingStrategy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexingStrategy {
    FastText,
    FullText,
    Semantic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FieldType {
    Text,
    Password,
    Number,
    Checkbox,
    Dropdown,
    Directory,
}

impl FieldType {
    pub fn as_str(self) -> &'static str {
        match self {
            FieldType::Text => "text",
            FieldType::Password => "password",
            FieldType::Number => "number",
            FieldType::Checkbox => "checkbox",
            FieldType::Dropdown => "dropdown",
            FieldType::Directory => "directory",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigOption {
    pub value: String,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigField {
    pub id: String,
    pub title: String,
    #[serde(rename = "type")]
    pub kind: FieldType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default)]
    pub required: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<ConfigOption>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_value: Option<Value>,
}

impl ConfigField {
    /// Check a value against the field's type: `Err` names the problem.
    pub fn check(&self, v: &Value) -> Result<(), String> {
        match self.kind {
            FieldType::Text | FieldType::Password | FieldType::Directory => v.as_str().map(|_| ()).ok_or_else(|| "must be a string".into()),
            FieldType::Number => v.as_f64().map(|_| ()).ok_or_else(|| "must be a number".into()),
            FieldType::Checkbox => v.as_bool().map(|_| ()).ok_or_else(|| "must be a boolean".into()),
            FieldType::Dropdown => {
                let s = v.as_str().ok_or("must be a string")?;
                if self.options.iter().flatten().any(|o| o.value == s) { Ok(()) } else { Err("must match one of the declared options".into()) }
            }
        }
    }

    /// Whether a (checked) value counts as filled in.
    fn filled(v: &Value) -> bool {
        match v {
            Value::Null => false,
            Value::String(s) => !s.trim().is_empty(),
            _ => true,
        }
    }
}

/// How a result's link is found.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocLink {
    /// `url` or `file`.
    pub kind: String,
    /// A document field (`id`, `title`, …) or a metadata key.
    pub field: String,
}

/// When a connector is polled automatically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Manual,
    Interval { secs: u64, clamped: bool },
    /// Local time of day, in seconds.
    Daily { secs: u32 },
}

impl Schedule {
    /// Parse a manifest `schedule` object (or a user override in the same
    /// shape). `Ok(None)` means "the default".
    pub fn from_raw(r: &RawSchedule) -> Result<Option<Schedule>, String> {
        if r.interval.is_some() && r.interval_seconds.is_some() {
            return Err("specify either `interval` or `interval_seconds`, not both".into());
        }
        let interval = r.interval.or(r.interval_seconds);
        let clamp = |n: u64| Schedule::Interval { secs: n.max(MIN_INTERVAL_SECS), clamped: n < MIN_INTERVAL_SECS };
        match r.strategy.as_deref() {
            None => {
                if r.time.is_some() {
                    return Err("`time` is only valid with `strategy: \"daily\"`".into());
                }
                Ok(interval.map(clamp))
            }
            Some("manual") => {
                if interval.is_some() || r.time.is_some() {
                    return Err("`manual` schedule must not include `interval`, `interval_seconds`, or `time`".into());
                }
                Ok(Some(Schedule::Manual))
            }
            Some("interval") => {
                if r.time.is_some() {
                    return Err("`interval` schedule must not include `time`".into());
                }
                let n = interval.ok_or("`interval` schedule requires `interval_seconds`")?;
                Ok(Some(clamp(n)))
            }
            Some("daily") => {
                if interval.is_some() {
                    return Err("`daily` schedule must not include `interval` or `interval_seconds`".into());
                }
                let t = r.time.as_deref().ok_or("`daily` schedule requires `time`")?;
                let secs = parse_time_of_day(t).ok_or_else(|| format!("invalid daily `time` value `{t}`; expected `HH:mm` or `HH:mm:ss`"))?;
                Ok(Some(Schedule::Daily { secs }))
            }
            Some(other) => Err(format!("unknown schedule strategy `{other}`; expected manual, interval or daily")),
        }
    }

    pub fn from_value(v: &Value) -> Result<Option<Schedule>, String> {
        let r: RawSchedule = serde_json::from_value(v.clone()).map_err(|e| format!("invalid schedule: {e}"))?;
        Schedule::from_raw(&r)
    }

    /// The canonical JSON form (`update_schedule`).
    pub fn to_json(self) -> Value {
        match self {
            Schedule::Manual => serde_json::json!({"strategy": "manual"}),
            Schedule::Interval { secs, .. } => serde_json::json!({"strategy": "interval", "interval_seconds": secs}),
            Schedule::Daily { secs } => {
                let t = if secs % 60 == 0 { format!("{:02}:{:02}", secs / 3600, secs / 60 % 60) } else { format!("{:02}:{:02}:{:02}", secs / 3600, secs / 60 % 60, secs % 60) };
                serde_json::json!({"strategy": "daily", "time": t})
            }
        }
    }
}

fn parse_time_of_day(t: &str) -> Option<u32> {
    let parts: Vec<&str> = t.split(':').collect();
    if !(2..=3).contains(&parts.len()) || parts.iter().any(|p| p.len() != 2 || !p.bytes().all(|b| b.is_ascii_digit())) {
        return None;
    }
    let n: Vec<u32> = parts.iter().map(|p| p.parse().unwrap_or(99)).collect();
    let (h, m, s) = (n[0], n[1], n.get(2).copied().unwrap_or(0));
    (h < 24 && m < 60 && s < 60).then_some(h * 3600 + m * 60 + s)
}

/// A validated manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub id: String,
    pub name: String,
    pub version: Version,
    pub min_app_version: Version,
    pub entry: String,
    pub capabilities: Vec<String>,
    pub description: Option<String>,
    pub author: Option<Author>,
    pub icon: Option<String>,
    /// `None`: the default schedule.
    pub schedule: Option<Schedule>,
    pub fields: Vec<ConfigField>,
    pub doc_link: Option<DocLink>,
    pub indexed_fields: Vec<IndexedField>,
    pub permissions: Permissions,
    pub sync_version: u32,
    /// The manifest as written.
    pub json: Value,
}

/// `^[a-z0-9][a-z0-9_-]*$`
pub fn valid_id(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty() && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) && b.iter().all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' || c == b'-')
}

/// A relative path that stays inside the connector root.
fn inside_root(p: &str) -> bool {
    if p.trim().is_empty() || p.starts_with('/') || p.starts_with('\\') || p.contains(':') {
        return false;
    }
    let mut depth = 0i32;
    for c in Path::new(&p.replace('\\', "/")).components() {
        match c {
            Component::Normal(_) => depth += 1,
            Component::CurDir => {}
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            _ => return false,
        }
    }
    depth > 0
}

impl Manifest {
    pub fn parse(bytes: &[u8]) -> Result<Manifest, String> {
        let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("manifest is not valid JSON: {e}"))?;
        Manifest::from_value(v)
    }

    pub fn from_value(json: Value) -> Result<Manifest, String> {
        if !json.is_object() {
            return Err("manifest schema mismatch: expected a JSON object".into());
        }
        let raw: Raw = serde_json::from_value(json.clone()).map_err(|e| format!("manifest schema mismatch: {e}"))?;
        if !valid_id(&raw.id) {
            return Err(format!("manifest id `{}` does not match required pattern `^[a-z0-9][a-z0-9_-]*$`", raw.id));
        }
        if raw.name.trim().is_empty() {
            return Err("manifest name is empty".into());
        }
        let version = Version::parse(&raw.version).ok_or_else(|| format!("manifest version `{}` is not valid SemVer", raw.version))?;
        let min_app_version = Version::parse(&raw.min_gety_app_version).ok_or_else(|| format!("manifest min_gety_app_version `{}` is not valid SemVer", raw.min_gety_app_version))?;
        if raw.entry.trim().is_empty() {
            return Err("manifest entry is missing or empty".into());
        }
        if !inside_root(&raw.entry) {
            return Err("manifest entry must be a relative path inside the connector root".into());
        }
        if let Some(icon) = &raw.icon
            && !inside_root(icon)
        {
            return Err("manifest icon must be a relative path inside the connector root".into());
        }
        if raw.capabilities.is_empty() {
            return Err("manifest must declare at least one capability".into());
        }
        if let Some(c) = raw.capabilities.iter().find(|c| c.as_str() != "data-source") {
            return Err(format!("manifest schema mismatch: unknown capability `{c}`; expected `data-source`"));
        }
        let schedule = match &raw.schedule {
            Some(s) => Schedule::from_raw(s).map_err(|e| format!("invalid schedule: {e}"))?,
            None => None,
        };
        let fields = raw.config.map(|c| c.fields).unwrap_or_default();
        for (i, f) in fields.iter().enumerate() {
            if fields[..i].iter().any(|g| g.id == f.id) {
                return Err(format!("manifest config field id `{}` is duplicated", f.id));
            }
            if f.kind == FieldType::Dropdown && f.options.as_ref().is_none_or(|o| o.is_empty()) {
                return Err(format!("dropdown field `{}` must declare a non-empty `options` list", f.id));
            }
            if let Some(d) = &f.default_value
                && let Err(e) = f.check(d)
            {
                return Err(format!("default_value for field `{}` does not match field type `{}`: {e}", f.id, f.kind.as_str()));
            }
        }
        let doc_link = match raw.doc_link {
            Some(d) => {
                let kind = d.kind.to_ascii_lowercase();
                if kind != "url" && kind != "file" {
                    return Err(format!("manifest schema mismatch: unknown doc_link kind `{}`", d.kind));
                }
                Some(DocLink { kind, field: d.field })
            }
            None => None,
        };
        let permissions = match &raw.permissions {
            None => Permissions::Unrestricted,
            Some(v) => Permissions::parse(v, &fields).map_err(|e| format!("invalid permissions: {e}"))?,
        };
        let sync_version = match raw.sync_version {
            None => 1,
            Some(n) if n >= 1 && n <= u32::MAX as i64 => n as u32,
            Some(n) => return Err(format!("sync_version must be an integer of at least 1, got {n}")),
        };
        let needs_sandbox_app = |what: &str| -> Result<(), String> {
            if min_app_version.precedence(&SANDBOX_APP_VERSION).is_lt() {
                return Err(format!(
                    "manifest declares `{what}`, which requires min_gety_app_version {SANDBOX_APP_VERSION} or newer (declared: {min_app_version}); raise min_gety_app_version"
                ));
            }
            Ok(())
        };
        if raw.permissions.is_some() {
            needs_sandbox_app("permissions")?;
        }
        if raw.sync_version.is_some() {
            needs_sandbox_app("sync_version")?;
        }
        let mut indexed_fields = raw.schema.and_then(|s| s.extra_gety_indexed_fields).unwrap_or_default();
        indexed_fields.sort();
        indexed_fields.dedup();
        Ok(Manifest {
            id: raw.id,
            name: raw.name,
            version,
            min_app_version,
            entry: raw.entry,
            capabilities: raw.capabilities,
            description: raw.description,
            author: raw.author,
            icon: raw.icon,
            schedule,
            fields,
            doc_link,
            indexed_fields,
            permissions,
            sync_version,
            json,
        })
    }

    /// Whether this app can run the connector.
    pub fn compatible(&self) -> bool {
        self.min_app_version.precedence(&APP_VERSION).is_le()
    }

    pub fn check_compatible(&self) -> Result<(), String> {
        if self.compatible() { Ok(()) } else { Err(format!("manifest requires Gety {} or newer (current: {APP_VERSION})", self.min_app_version)) }
    }

    pub fn field(&self, id: &str) -> Option<&ConfigField> {
        self.fields.iter().find(|f| f.id == id)
    }

    /// The configuration a poll gets: saved values over defaults, checked.
    /// Returns the merged values and the required fields still empty.
    pub fn resolve_config(&self, saved: &Map<String, Value>) -> Result<(Map<String, Value>, Vec<String>), String> {
        let mut out = Map::new();
        for (k, v) in saved {
            let f = self.field(k).ok_or_else(|| format!("config field `{k}` is not declared in config.fields"))?;
            if v.is_null() {
                continue;
            }
            f.check(v).map_err(|e| format!("config field `{k}` {e}"))?;
            out.insert(k.clone(), v.clone());
        }
        let mut missing = Vec::new();
        for f in &self.fields {
            if !out.contains_key(&f.id)
                && let Some(d) = &f.default_value
            {
                out.insert(f.id.clone(), d.clone());
            }
            if f.required && !out.get(&f.id).is_some_and(ConfigField::filled) {
                missing.push(f.id.clone());
            }
        }
        Ok((out, missing))
    }

    /// Values of password fields (to keep them out of logs).
    pub fn secrets(&self, config: &Map<String, Value>) -> Vec<String> {
        self.fields
            .iter()
            .filter(|f| f.kind == FieldType::Password)
            .filter_map(|f| config.get(&f.id)?.as_str().filter(|s| s.len() >= 3).map(str::to_string))
            .collect()
    }

    /// The configuration with password values replaced, and their ids.
    pub fn redact(&self, config: &Map<String, Value>) -> (Map<String, Value>, Vec<String>) {
        let mut out = config.clone();
        let mut ids = Vec::new();
        for f in self.fields.iter().filter(|f| f.kind == FieldType::Password) {
            if let Some(v) = out.get_mut(&f.id)
                && !v.is_null()
            {
                *v = Value::String("[redacted]".into());
                ids.push(f.id.clone());
            }
        }
        (out, ids)
    }

    /// The effective schedule: a user override, the manifest's, or the default.
    pub fn effective_schedule(&self, user: Option<&Value>) -> Schedule {
        user.and_then(|v| Schedule::from_value(v).ok().flatten())
            .or(self.schedule)
            .unwrap_or(Schedule::Interval { secs: DEFAULT_INTERVAL_SECS, clamped: false })
    }
}

/// Carry saved settings over to another version's fields: same id and
/// type keeps the value; a changed type falls back to the new default; a
/// removed field is dropped; values outside new dropdown options are
/// dropped. Returns `(values, dropped ids, reset ids)`.
pub fn carry_config(old: &Manifest, new: &Manifest, saved: &Map<String, Value>) -> (Map<String, Value>, Vec<String>, Vec<String>) {
    let mut out = Map::new();
    let (mut dropped, mut reset) = (Vec::new(), Vec::new());
    for (k, v) in saved {
        match (old.field(k), new.field(k)) {
            (_, None) => dropped.push(k.clone()),
            (Some(o), Some(n)) if o.kind != n.kind => reset.push(k.clone()),
            (_, Some(n)) => {
                if n.check(v).is_ok() {
                    out.insert(k.clone(), v.clone());
                } else {
                    reset.push(k.clone());
                }
            }
        }
    }
    (out, dropped, reset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base() -> Value {
        json!({"id": "acme-notes", "name": "Acme Notes", "version": "1.2.0", "min_gety_app_version": "0.7.0", "entry": "main.ts", "capabilities": ["data-source"]})
    }

    fn with(k: &str, v: Value) -> Value {
        let mut m = base();
        m[k] = v;
        m
    }

    fn err(v: Value) -> String {
        Manifest::from_value(v).unwrap_err()
    }

    #[test]
    fn minimal_and_full() {
        let m = Manifest::from_value(base()).unwrap();
        assert_eq!(m.id, "acme-notes");
        assert_eq!(m.permissions, Permissions::Unrestricted);
        assert_eq!(m.sync_version, 1);
        assert!(m.compatible());
        assert_eq!(m.effective_schedule(None), Schedule::Interval { secs: 3600, clamped: false });

        let mut full = base();
        full["description"] = json!("Notes");
        full["author"] = json!({"name": "Acme", "email": null});
        full["icon"] = json!("assets/icon.svg");
        full["schedule"] = json!({"strategy": "daily", "time": "09:30"});
        full["config"] = json!({"fields": [
            {"id": "token", "title": "Token", "type": "password", "required": true},
            {"id": "base_url", "title": "Server", "type": "text", "default_value": "https://notes.acme.example"},
            {"id": "kind", "title": "Kind", "type": "dropdown", "options": [{"value": "a", "label": "A"}], "default_value": "a"},
            {"id": "limit", "title": "Limit", "type": "number", "default_value": 50},
            {"id": "deep", "title": "Deep", "type": "checkbox", "default_value": false},
            {"id": "dir", "title": "Export folder", "type": "directory"}
        ]});
        full["doc_link"] = json!({"kind": "URL", "field": "url"});
        full["schema"] = json!({"extra_gety_indexed_fields": [{"field": "tags", "strategy": "full_text"}]});
        full["permissions"] = json!({"net": [{"config_field": "base_url"}, "api.acme.example"], "read": [{"config_field": "dir"}]});
        full["sync_version"] = json!(2);
        let m = Manifest::from_value(full).unwrap();
        assert_eq!(m.schedule, Some(Schedule::Daily { secs: 9 * 3600 + 30 * 60 }));
        assert_eq!(m.doc_link.as_ref().unwrap().kind, "url");
        assert_eq!(m.sync_version, 2);
        assert_eq!(m.fields.len(), 6);

        let (cfg, missing) = m.resolve_config(&Map::new()).unwrap();
        assert_eq!(missing, vec!["token"]);
        assert_eq!(cfg["limit"], 50);
        let saved = json!({"token": "s3cret", "limit": 10}).as_object().unwrap().clone();
        let (cfg, missing) = m.resolve_config(&saved).unwrap();
        assert!(missing.is_empty());
        assert_eq!(cfg["limit"], 10);
        assert_eq!(m.secrets(&cfg), vec!["s3cret"]);
        assert_eq!(m.redact(&cfg).0["token"], "[redacted]");
        let bad = json!({"kind": "zzz"}).as_object().unwrap().clone();
        assert!(m.resolve_config(&bad).unwrap_err().contains("options"));
        let unknown = json!({"nope": 1}).as_object().unwrap().clone();
        assert!(m.resolve_config(&unknown).unwrap_err().contains("not declared"));
    }

    #[test]
    fn rejects() {
        assert!(err(with("id", json!("Acme"))).contains("does not match required pattern"));
        assert!(err(with("id", json!("-x"))).contains("pattern"));
        assert!(err(with("version", json!("1.2"))).contains("not valid SemVer"));
        assert!(err(with("min_gety_app_version", json!("latest"))).contains("min_gety_app_version"));
        assert!(err(with("entry", json!(""))).contains("missing or empty"));
        assert!(err(with("entry", json!("../main.ts"))).contains("inside the connector root"));
        assert!(err(with("entry", json!("/abs/main.ts"))).contains("inside the connector root"));
        assert!(err(with("entry", json!("C:/x.ts"))).contains("inside the connector root"));
        assert!(err(with("icon", json!("a/../../i.svg"))).contains("icon"));
        assert!(err(with("capabilities", json!([]))).contains("at least one capability"));
        assert!(err(with("capabilities", json!(["preview"]))).contains("schema mismatch"));
        assert!(err(with("extra", json!(1))).contains("schema mismatch"));
        assert!(err(with("permissions", Value::Null)).contains("invalid permissions"));
        assert!(err(with("sync_version", json!(0))).contains("at least 1"));
        let mut old = with("permissions", json!({}));
        old["min_gety_app_version"] = json!("0.6.2");
        assert!(err(old).contains("raise min_gety_app_version"));
        let mut old = with("sync_version", json!(2));
        old["min_gety_app_version"] = json!("0.6.0");
        assert!(err(old).contains("raise min_gety_app_version"));
        assert!(err(with("config", json!({"fields": [{"id": "a", "title": "A", "type": "text"}, {"id": "a", "title": "B", "type": "text"}]}))).contains("duplicated"));
        assert!(err(with("config", json!({"fields": [{"id": "a", "title": "A", "type": "dropdown"}]}))).contains("non-empty `options`"));
        assert!(err(with("config", json!({"fields": [{"id": "a", "title": "A", "type": "number", "default_value": "x"}]}))).contains("does not match field type"));
        assert!(err(with("config", json!({"fields": [{"id": "a", "title": "A", "type": "color"}]}))).contains("schema mismatch"));
        assert!(err(with("doc_link", json!({"kind": "web", "field": "url"}))).contains("doc_link"));
        let mut newer = base();
        newer["min_gety_app_version"] = json!("9.0.0");
        let m = Manifest::from_value(newer).unwrap();
        assert!(!m.compatible());
        assert!(m.check_compatible().unwrap_err().contains("requires Gety 9.0.0 or newer"));
    }

    #[test]
    fn schedules() {
        let s = |v: Value| Schedule::from_value(&v);
        assert_eq!(s(json!({"interval": 600})).unwrap(), Some(Schedule::Interval { secs: 600, clamped: false }));
        assert_eq!(s(json!({"interval": 5})).unwrap(), Some(Schedule::Interval { secs: 60, clamped: true }));
        assert_eq!(s(json!({"strategy": "interval", "interval_seconds": 900})).unwrap(), Some(Schedule::Interval { secs: 900, clamped: false }));
        assert_eq!(s(json!({"strategy": "manual"})).unwrap(), Some(Schedule::Manual));
        assert_eq!(s(json!({"strategy": "daily", "time": "23:59:30"})).unwrap(), Some(Schedule::Daily { secs: 86_370 }));
        assert_eq!(s(json!({})).unwrap(), None);
        assert!(s(json!({"interval": 1, "interval_seconds": 2})).unwrap_err().contains("not both"));
        assert!(s(json!({"time": "09:00"})).unwrap_err().contains("only valid with"));
        assert!(s(json!({"strategy": "manual", "interval": 60})).unwrap_err().contains("must not include"));
        assert!(s(json!({"strategy": "interval", "interval_seconds": 60, "time": "09:00"})).unwrap_err().contains("must not include `time`"));
        assert!(s(json!({"strategy": "daily", "interval_seconds": 60, "time": "09:00"})).unwrap_err().contains("must not include"));
        assert!(s(json!({"strategy": "daily"})).unwrap_err().contains("requires `time`"));
        assert!(s(json!({"strategy": "daily", "time": "9:00"})).unwrap_err().contains("HH:mm"));
        assert!(s(json!({"strategy": "daily", "time": "24:00"})).is_err());
        assert!(s(json!({"strategy": "weekly"})).is_err());
        assert_eq!(Schedule::Daily { secs: 9 * 3600 }.to_json(), json!({"strategy": "daily", "time": "09:00"}));
    }

    #[test]
    fn config_carry_over() {
        let mut a = base();
        a["config"] = json!({"fields": [
            {"id": "token", "title": "T", "type": "password"},
            {"id": "limit", "title": "L", "type": "number"},
            {"id": "old", "title": "O", "type": "text"},
            {"id": "kind", "title": "K", "type": "dropdown", "options": [{"value": "x", "label": "X"}, {"value": "y", "label": "Y"}]}
        ]});
        let mut b = base();
        b["config"] = json!({"fields": [
            {"id": "token", "title": "T", "type": "password"},
            {"id": "limit", "title": "L", "type": "text"},
            {"id": "kind", "title": "K", "type": "dropdown", "options": [{"value": "x", "label": "X"}]},
            {"id": "new", "title": "N", "type": "text", "default_value": "d"}
        ]});
        let (a, b) = (Manifest::from_value(a).unwrap(), Manifest::from_value(b).unwrap());
        let saved = json!({"token": "t", "limit": 5, "old": "o", "kind": "y"}).as_object().unwrap().clone();
        let (out, dropped, reset) = carry_config(&a, &b, &saved);
        assert_eq!(out, json!({"token": "t"}).as_object().unwrap().clone());
        assert_eq!(dropped, vec!["old"]);
        let mut reset = reset;
        reset.sort();
        assert_eq!(reset, vec!["kind", "limit"]);
        assert_eq!(b.resolve_config(&out).unwrap().0["new"], "d");
    }
}
