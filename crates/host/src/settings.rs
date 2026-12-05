//! Settings: a JSON document with built-in defaults, plus the flat dotted
//! view `gety config list|get|set` exposes.
//!
//! Stored values are merged over the defaults on load, so new settings
//! appear with their default and unknown ones are kept. `set` checks the
//! value against the default's type (bool, number, string, list of
//! strings) and against the allowed values of enumerations.

use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

/// Built-in defaults (the reference's settings shape where it applies).
pub fn defaults() -> Value {
    json!({
        "general": {
            "hotkey": "Alt+Space",
            "language": "auto",
            "silent_startup": true,
            "thread_priority": "normal",
            "prefer_battery_saver_enabled": false,
            "data_sharing_control": "always_allow",
            "search_result_title_click_action": "show_preview",
            "api_lan_access_enabled": false,
            "api_port": 31226,
            "ocr": { "enabled": true },
            "semantic": { "enabled": true, "model": "multilingual-e5-small", "model_dir": "" }
        },
        "fs_index_settings": {
            "builtin_filter": { "hidden_files": true, "system_files": true, "temp_files": true },
            "filename_glob_patterns": [],
            "path_glob_patterns": [],
            "exclude_exts": [],
            "exclude_folders": []
        },
        "file_type_policies": {}
    })
}

/// Keys `config list` shows, with allowed values for enumerations.
const EXPOSED: &[(&str, &[&str])] = &[
    ("general.data_sharing_control", &["always_allow", "ask_every_time"]),
    ("general.language", &["auto", "en", "zh-CN"]),
    ("general.thread_priority", &["low", "normal", "high"]),
    ("general.api_lan_access_enabled", &[]),
    ("general.api_port", &[]),
    ("general.ocr.enabled", &[]),
    ("general.prefer_battery_saver_enabled", &[]),
    ("general.semantic.enabled", &[]),
    ("general.semantic.model", &[]),
    ("general.semantic.model_dir", &[]),
    ("general.hotkey", &[]),
    ("fs_index_settings.builtin_filter.hidden_files", &[]),
    ("fs_index_settings.builtin_filter.system_files", &[]),
    ("fs_index_settings.builtin_filter.temp_files", &[]),
    ("fs_index_settings.filename_glob_patterns", &[]),
    ("fs_index_settings.path_glob_patterns", &[]),
    ("fs_index_settings.exclude_exts", &[]),
    ("fs_index_settings.exclude_folders", &[]),
];

pub struct Settings {
    path: PathBuf,
    value: RwLock<Value>,
}

fn merge(base: &mut Value, over: &Value) {
    match (base, over) {
        (Value::Object(b), Value::Object(o)) => {
            for (k, v) in o {
                match b.get_mut(k) {
                    Some(slot) if slot.is_object() && v.is_object() => merge(slot, v),
                    _ => {
                        b.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (b, o) => *b = o.clone(),
    }
}

fn get_path<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    key.split('.').try_fold(v, |cur, part| cur.get(part))
}

impl Settings {
    pub fn open(path: &Path) -> Settings {
        let mut value = defaults();
        if let Some(stored) = std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
            merge(&mut value, &stored);
        }
        Settings { path: path.to_path_buf(), value: RwLock::new(value) }
    }

    pub fn snapshot(&self) -> Value {
        self.value.read().unwrap().clone()
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        get_path(&self.value.read().unwrap(), key).cloned()
    }

    pub fn bool(&self, key: &str) -> bool {
        self.get(key).and_then(|v| v.as_bool()).unwrap_or(false)
    }

    pub fn str(&self, key: &str) -> String {
        self.get(key).and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
    }

    /// `(key, value, allowed values)` of every exposed setting.
    pub fn list(&self) -> Vec<(String, Value, Vec<String>)> {
        let v = self.value.read().unwrap();
        EXPOSED
            .iter()
            .map(|(k, allowed)| (k.to_string(), get_path(&v, k).cloned().unwrap_or(Value::Null), allowed.iter().map(|s| s.to_string()).collect()))
            .collect()
    }

    /// Set an exposed setting from its text form (`true`, `8080`, `'["*.bak"]'`).
    pub fn set(&self, key: &str, text: &str) -> Result<Value, String> {
        let Some((_, allowed)) = EXPOSED.iter().find(|(k, _)| *k == key) else {
            return Err(format!("unknown setting `{key}` (see `config list`)"));
        };
        let default = get_path(&defaults(), key).cloned().unwrap_or(Value::Null);
        let value = match &default {
            Value::Bool(_) => Value::Bool(match text.trim() {
                "true" | "1" | "on" | "yes" => true,
                "false" | "0" | "off" | "no" => false,
                _ => return Err(format!("`{key}` takes true or false")),
            }),
            Value::Number(_) => Value::from(text.trim().parse::<u64>().map_err(|_| format!("`{key}` takes a whole number"))?),
            Value::Array(_) => {
                let v: Value = serde_json::from_str(text).map_err(|_| format!("`{key}` takes a JSON array of strings"))?;
                if !v.as_array().is_some_and(|a| a.iter().all(Value::is_string)) {
                    return Err(format!("`{key}` takes a JSON array of strings"));
                }
                v
            }
            _ => {
                if !allowed.is_empty() && !allowed.contains(&text) {
                    return Err(format!("`{key}` takes one of: {}", allowed.join(", ")));
                }
                Value::String(text.to_string())
            }
        };
        self.set_value(key, value.clone())?;
        Ok(value)
    }

    /// Set any path (internal callers; no type check).
    pub fn set_value(&self, key: &str, value: Value) -> Result<(), String> {
        let mut v = self.value.write().unwrap();
        let mut cur = &mut *v;
        let parts: Vec<&str> = key.split('.').collect();
        for p in &parts[..parts.len() - 1] {
            if !cur.get(*p).is_some_and(Value::is_object) {
                cur.as_object_mut().ok_or("not an object")?.insert(p.to_string(), Value::Object(Map::new()));
            }
            cur = cur.get_mut(*p).ok_or("missing")?;
        }
        cur.as_object_mut().ok_or("not an object")?.insert(parts[parts.len() - 1].to_string(), value);
        let bytes = serde_json::to_vec_pretty(&*v).map_err(|e| e.to_string())?;
        crate::paths::write_atomic(&self.path, &bytes).map_err(|e| e.to_string())
    }

    /// The file-system filter settings.
    pub fn filter_settings(&self) -> gy_catalog::FilterSettings {
        let v = self.value.read().unwrap();
        let strs = |k: &str| -> Vec<String> {
            get_path(&v, k).and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
        };
        let flag = |k: &str| get_path(&v, k).and_then(Value::as_bool).unwrap_or(true);
        gy_catalog::FilterSettings {
            hidden_files: flag("fs_index_settings.builtin_filter.hidden_files"),
            system_files: flag("fs_index_settings.builtin_filter.system_files"),
            temp_files: flag("fs_index_settings.builtin_filter.temp_files"),
            filename_glob_patterns: strs("fs_index_settings.filename_glob_patterns"),
            path_glob_patterns: strs("fs_index_settings.path_glob_patterns"),
            exclude_exts: strs("fs_index_settings.exclude_exts"),
            exclude_folders: strs("fs_index_settings.exclude_folders"),
        }
    }

    /// Effective file-type policies (defaults + overrides).
    pub fn policies(&self) -> gy_catalog::Policies {
        let mut p = gy_catalog::Policies::default();
        if let Some(map) = self.get("file_type_policies").and_then(|v| v.as_object().cloned()) {
            for (id, o) in map {
                if let Some(t) = gy_catalog::FileType::from_id(&id) {
                    let b = |k: &str| o.get(k).and_then(Value::as_bool);
                    p.set(t, b("enabled"), b("ocr"), b("semantic"));
                }
            }
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_get_set_persist() {
        let p = std::env::temp_dir().join(format!("gy-settings-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let s = Settings::open(&p);
        assert!(s.bool("general.ocr.enabled"));
        assert_eq!(s.set("general.ocr.enabled", "false").unwrap(), Value::Bool(false));
        assert!(s.set("general.data_sharing_control", "sometimes").is_err());
        assert!(s.set("nope", "1").is_err());
        s.set("fs_index_settings.exclude_exts", r#"[".bak"]"#).unwrap();
        assert!(s.set("fs_index_settings.exclude_exts", "x").is_err());
        let again = Settings::open(&p);
        assert!(!again.bool("general.ocr.enabled"));
        assert_eq!(again.filter_settings().exclude_exts, vec![".bak".to_string()]);
        assert!(again.list().iter().any(|(k, _, a)| k == "general.data_sharing_control" && a.len() == 2));
        assert_eq!(again.str("general.language"), "auto");
        assert_eq!(again.set("general.language", "zh-CN").unwrap(), json!("zh-CN"));
        assert!(again.set("general.language", "fr").is_err());
        again.set_value("file_type_policies.image", json!({"enabled": false})).unwrap();
        assert!(!again.policies().get(gy_catalog::FileType::Image).enabled);
        let _ = std::fs::remove_file(&p);
    }
}
