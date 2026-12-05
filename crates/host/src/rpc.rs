//! Method dispatch shared by the CLI socket, the REST API and MCP.
//!
//! A request is `{"method": "...", "params": {...}}`; a response is
//! `{"ok": true, "result": ...}` or
//! `{"ok": false, "error": {"kind": "...", "message": "..."}}` — the
//! reference CLI's error shape. Nothing here counts or limits usage.

use crate::engine::{Engine, Workspace};
use crate::keys::Group;
use crate::search::{SearchError, SearchParams};
use gy_catalog::DocState;
use serde_json::{Value, json};
use std::sync::atomic::Ordering;

/// Methods served outside this crate (custom connectors), consulted before
/// the host's own. Register with [`Engine::register_extension`].
pub trait RpcExtension: Send + Sync {
    /// The full response (`ok`/`err` shape) for `method`, or `None` to
    /// leave the request to the next extension and finally the host.
    fn handle(&self, engine: &Engine, method: &str, params: &Value) -> Option<Value>;
}

/// An error response.
pub fn err(kind: &str, message: impl Into<String>) -> Value {
    json!({"ok": false, "error": {"kind": kind, "message": message.into()}})
}

/// A success response.
pub fn ok(v: Value) -> Value {
    json!({"ok": true, "result": v})
}

fn s<'a>(p: &'a Value, k: &str) -> Option<&'a str> {
    p.get(k).and_then(Value::as_str)
}

impl From<SearchError> for Value {
    fn from(e: SearchError) -> Value {
        err(e.kind, e.message)
    }
}

impl Engine {
    /// Handle one request.
    pub fn dispatch(&self, req: &Value) -> Value {
        let method = s(req, "method").unwrap_or("");
        let p = req.get("params").cloned().unwrap_or(json!({}));
        for x in self.extensions() {
            if let Some(v) = x.handle(self, method, &p) {
                return v;
            }
        }
        match method {
            "status" => ok(self.status()),
            "search" => match serde_json::from_value::<SearchParams>(p) {
                Ok(sp) => self.search(&sp).map(ok).unwrap_or_else(Value::from),
                Err(e) => err("request_validation_failed", e.to_string()),
            },
            "doc.get" => {
                let (Some(c), Some(d)) = (s(&p, "connector_id"), s(&p, "doc_id")) else {
                    return err("request_validation_failed", "connector_id and doc_id are required");
                };
                let n = |k: &str| p.get(k).and_then(Value::as_u64).map(|v| v as usize);
                self.get_doc(c, d, n("page_start"), n("page_end"), n("offset")).map(ok).unwrap_or_else(Value::from)
            }
            "doc.reindex" => {
                let (Some(c), Some(d)) = (s(&p, "connector_id"), s(&p, "doc_id")) else {
                    return err("request_validation_failed", "connector_id and doc_id are required");
                };
                match self.find_doc(c, d) {
                    Some(id) => {
                        self.reindex(id);
                        ok(json!({"accepted": true}))
                    }
                    None => err("resource_not_found", format!("no document {d} in {c}")),
                }
            }
            "connector.list" => ok(json!(self.sources().iter().map(|c| self.source_json(c)).collect::<Vec<_>>())),
            "connector.show" => match self.sources().into_iter().find(|c| Some(c.id.as_str()) == s(&p, "id")) {
                Some(c) => ok(self.source_json(&c)),
                None => err("resource_not_found", "no such connector"),
            },
            "connector.add" => match self.add_source(s(&p, "path").unwrap_or(""), s(&p, "name")) {
                Ok(c) => ok(json!({"id": c.id, "name": c.name, "path": c.path, "type": c.kind})),
                Err(e) => err("invalid_connector_config", e),
            },
            "connector.remove" => match self.remove_source(s(&p, "id").unwrap_or("")) {
                Ok(removed) => ok(json!({"removed": removed})),
                Err(e) => err("internal_error", e),
            },
            "connector.enable" | "connector.disable" => match self.set_source_enabled(s(&p, "id").unwrap_or(""), method == "connector.enable") {
                Ok(()) => ok(json!({"accepted": true})),
                Err(e) => err("resource_not_found", e),
            },
            "connector.poll" | "connector.restart" => match self.sources().into_iter().find(|c| Some(c.id.as_str()) == s(&p, "id")) {
                Some(c) => {
                    self.resync_source(&c);
                    ok(json!({"accepted": true}))
                }
                None => err("resource_not_found", "no such connector"),
            },
            "connector.configure" => {
                // Folder and volume sources: only their update schedule.
                let Some(src) = self.sources().into_iter().find(|c| Some(c.id.as_str()) == s(&p, "id")) else {
                    return err("resource_not_found", "no such connector");
                };
                if p.get("config").is_some_and(|v| !v.is_null()) || p.get("set").and_then(Value::as_object).is_some_and(|m| !m.is_empty()) {
                    return err("request_validation_failed", "folder and drive sources have no configuration besides --schedule");
                }
                let mut extra = if src.extra.is_object() { src.extra.clone() } else { json!({}) };
                match p.get("schedule") {
                    None => {}
                    Some(Value::Null) => {
                        extra.as_object_mut().map(|m| m.remove("update_schedule"));
                    }
                    Some(Value::String(d)) if d == "default" => {
                        extra.as_object_mut().map(|m| m.remove("update_schedule"));
                    }
                    Some(v) => match crate::engine::FolderSchedule::parse(v) {
                        Ok(_) => extra["update_schedule"] = v.clone(),
                        Err(e) => return err("request_validation_failed", e),
                    },
                }
                if let Err(e) = self.set_source_extra(&src.id, extra) {
                    return err("internal_error", e);
                }
                self.restart_watchers();
                match self.sources().into_iter().find(|c| c.id == src.id) {
                    Some(c) => ok(self.source_json(&c)),
                    None => err("resource_not_found", "no such connector"),
                }
            }
            "connector.rebuild" => match self.rebuild_source(s(&p, "id").unwrap_or("")) {
                Ok(()) => ok(json!({"accepted": true})),
                Err(e) => err("resource_not_found", e),
            },
            "index.pause" => {
                let now = crate::now_unix();
                let until = match s(&p, "for") {
                    None | Some("") => None,
                    Some("1h") => Some((now + 3600) as u64),
                    Some("today") => {
                        // Next local midnight.
                        let off = i64::from(crate::local_offset_secs(now));
                        Some(((now + off).div_euclid(86_400) * 86_400 + 86_400 - off) as u64)
                    }
                    Some(other) => return err("request_validation_failed", format!("unsupported pause duration `{other}` (1h or today)")),
                };
                self.pause_ai(until);
                ok(json!({"paused": true, "paused_until": until.map(crate::unix_to_rfc3339)}))
            }
            "index.resume" => {
                self.resume_ai();
                ok(json!({"paused": false}))
            }
            "index.boost" => {
                let on = !p["stop"].as_bool().unwrap_or(false);
                self.boosting.store(on, Ordering::SeqCst);
                ok(json!({"boosting": on}))
            }
            "config.list" => ok(json!(
                self.settings.list().into_iter().map(|(k, v, a)| json!({"key": k, "value": v, "allowed_values": a})).collect::<Vec<_>>()
            )),
            "config.get" => match self.settings.get(s(&p, "key").unwrap_or("")) {
                Some(v) => ok(json!({"key": s(&p, "key"), "value": v})),
                None => err("resource_not_found", "unknown setting"),
            },
            "config.set" => {
                let key = s(&p, "key").unwrap_or("");
                match self.settings.set(key, s(&p, "value").unwrap_or("")) {
                    Ok(v) => {
                        if key.starts_with("file_type_policies") {
                            self.catalog.write().unwrap().set_policies(&self.settings.policies());
                        }
                        if key.starts_with("fs_index_settings") || key.starts_with("file_type_policies") {
                            self.reconcile();
                        } else if key == "general.ocr.enabled" {
                            self.requeue_deep();
                        }
                        ok(json!({"key": key, "value": v, "effect": "live"}))
                    }
                    Err(e) => err("request_validation_failed", e),
                }
            }
            "workspace.list" => ok(json!(self.workspaces())),
            "workspace.add" => match serde_json::from_value::<Workspace>(p) {
                Ok(w) => {
                    let mut all = self.workspaces();
                    all.retain(|x| !x.name.eq_ignore_ascii_case(&w.name));
                    all.push(w);
                    self.set_workspaces(all).map(|_| ok(json!({"saved": true}))).unwrap_or_else(|e| err("internal_error", e.to_string()))
                }
                Err(e) => err("request_validation_failed", e.to_string()),
            },
            "workspace.remove" => {
                let mut all = self.workspaces();
                let before = all.len();
                all.retain(|x| Some(x.name.as_str()) != s(&p, "name"));
                let n = before - all.len();
                self.set_workspaces(all).map(|_| ok(json!({"removed": n}))).unwrap_or_else(|e| err("internal_error", e.to_string()))
            }
            "api.list" | "mcp.list" => {
                let g = if method == "api.list" { Group::Api } else { Group::Mcp };
                ok(json!({"keys": self.keys.list(g), "endpoint": self.api_endpoint()}))
            }
            "api.add" | "mcp.add" => {
                let g = if method == "api.add" { Group::Api } else { Group::Mcp };
                let name = s(&p, "name").unwrap_or("default");
                let created = crate::now_rfc3339();
                match self.keys.add(g, name, created.clone()) {
                    Ok(secret) => {
                        let ep = self.api_endpoint();
                        let base = ep.trim_end_matches('/');
                        let root = base.strip_suffix("/api/v1").unwrap_or(base);
                        let mcp = format!("{root}/mcp");
                        let config = json!({"mcpServers": {"gety": {"type": "http", "url": mcp, "headers": {"Authorization": format!("Bearer {secret}")}}}});
                        let hint: String = secret.chars().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect();
                        // The reference's answer: the key, its credential and the endpoint.
                        ok(json!({
                            "api_key": secret,
                            "credential": {"client_type": if g == Group::Mcp { "mcp" } else { "api" }, "created_at": created, "folders": Value::Null, "key_hint": hint, "name": name, "scope": "all"},
                            "endpoint": {"listen": root.strip_prefix("http://").unwrap_or(root), "mcp_url": mcp, "rest_url": ep, "state": "listening"},
                            "mcp_servers_config": if g == Group::Mcp { config } else { Value::Null },
                        }))
                    }
                    Err(e) => err("internal_error", e.to_string()),
                }
            }
            "api.remove" | "mcp.remove" => {
                let g = if method == "api.remove" { Group::Api } else { Group::Mcp };
                match self.keys.remove(g, s(&p, "name").unwrap_or("")) {
                    Ok(n) => ok(json!({"removed": n})),
                    Err(e) => err("internal_error", e.to_string()),
                }
            }
            "host.shutdown" => {
                self.stopping.store(true, Ordering::SeqCst);
                ok(json!({"stopping": true}))
            }
            "" => err("request_validation_failed", "missing method"),
            other => err("request_validation_failed", format!("unknown method {other}")),
        }
    }

    pub fn api_endpoint(&self) -> String {
        if let Some(u) = self.api_url.lock().unwrap().clone() {
            return u;
        }
        let port = self.settings.get("general.api_port").and_then(|v| v.as_u64()).unwrap_or(31226);
        format!("http://127.0.0.1:{port}/api/v1")
    }

    fn source_json(&self, c: &crate::engine::SourceConfig) -> Value {
        if c.kind == "custom" {
            let n = self.custom_count(&c.id);
            let version = c.extra.get("version").cloned().unwrap_or(Value::Null);
            return json!({"id": c.id, "name": c.name, "type": c.kind, "path": c.path, "enabled": c.enabled, "documents": n, "extracted": n, "version": version});
        }
        let (docs, done) = match self.source_root(c) {
            Some(r) => {
                let cat = self.catalog.read().unwrap();
                let ids: Vec<_> = cat.doc_ids().filter(|&d| cat.is_within(d, r)).collect();
                let done = ids.iter().filter(|&&d| cat.state(d).has_text()).count();
                (ids.len(), done)
            }
            None => (0, 0),
        };
        let schedule = c.extra.get("update_schedule").cloned().unwrap_or(Value::Null);
        json!({"id": c.id, "name": c.name, "type": c.kind, "path": c.path, "rootPath": c.path, "enabled": c.enabled, "documents": docs, "extracted": done,
               "update_strategy": if c.schedule().is_some() { "scheduled" } else { "automatic" }, "update_schedule": schedule})
    }

    /// `gety status` shape.
    pub fn status(&self) -> Value {
        let cat = self.catalog.read().unwrap();
        let mut files = 0u64;
        let mut pending = 0u64;
        let mut failed = 0u64;
        let mut deep = 0u64;
        for d in cat.doc_ids() {
            match cat.state(d) {
                DocState::Pending => pending += 1,
                DocState::AwaitingDeep => {
                    deep += 1;
                    files += 1;
                }
                DocState::Failed => failed += 1,
                s if s.has_text() => files += 1,
                _ => {}
            }
        }
        drop(cat);
        let sem = self.semantic.as_ref().map(|s| s.progress()).unwrap_or_default();
        let errors: Vec<Value> = self.errors().into_iter().map(|(k, m)| json!({"key": k, "status": "error", "message": m})).collect();
        json!({
            "host": {
                "kind": "gety-reimpl",
                "version": env!("CARGO_PKG_VERSION"),
                "pid": std::process::id(),
                "base_dir": self.paths.base.display().to_string(),
                "data_dir": self.paths.data.display().to_string(),
                "log_dir": self.paths.logs().display().to_string(),
                "api": self.api_endpoint(),
            },
            "indexing": {
                "complete": pending == 0 && deep == 0 && sem.pending == 0 && !self.reconciling(),
                "files": files,
                "pending_extract": pending,
                "failed": failed,
                "awaiting_deep": deep,
                "semantic_done": sem.done,
                "semantic_pending": sem.pending,
                "paused": self.paused.load(Ordering::SeqCst),
                "paused_until": self.paused_until().map(crate::unix_to_rfc3339),
                "boosting": self.boosting.load(Ordering::SeqCst),
            },
            "errors": errors,
        })
    }
}
