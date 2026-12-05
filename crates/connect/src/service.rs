//! The connector service: installed connectors' records, polls, the
//! scheduler, and the `connector.*` methods it serves for the host.

use crate::deno;
use crate::install::{self, Endpoints, Origin, Resolution, Resolved, Source};
use crate::manifest::{self, Manifest, Schedule};
use crate::perm::{self, Os, SandboxPaths};
use crate::process::{self, CancelToken, Launch, Outcome, Sink};
use crate::semver::Version;
use crate::wire::{self, MAX_FRAME_BYTES, PROTOCOL_VERSION, Update};
use gy_host::rpc::{err, ok};
use gy_host::{CustomOp, Engine, SourceConfig};
use gy_net::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

/// What the host keeps about an installed custom connector (the
/// source's `extra`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub origin: Origin,
    pub version: String,
    /// Code folder (the linked folder itself for local installs).
    pub code_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// The manifest the connector was installed with.
    pub manifest: Value,
    /// The user's settings (defaults are applied at poll time).
    #[serde(default)]
    pub config: Map<String, Value>,
    /// User override of the manifest's schedule (manifest shape).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<Value>,
    /// Checkpoint of the last successful poll.
    #[serde(default)]
    pub last_state: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_poll: Option<LastPoll>,
    /// Consecutive failed polls.
    #[serde(default)]
    pub failures: u32,
    #[serde(default)]
    pub installed_at: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastPoll {
    /// `done`, `failed` or `cancelled`.
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub started_at: i64,
    pub finished_at: i64,
    pub finished: String,
    pub upserts: u64,
    pub deletes: u64,
    pub duration_ms: u64,
}

/// The result of one poll.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PollReport {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub upserts: u64,
    pub deletes: u64,
    pub state_committed: bool,
}

impl PollReport {
    fn failed(e: impl Into<String>) -> PollReport {
        PollReport { status: "failed".into(), error: Some(e.into()), upserts: 0, deletes: 0, state_committed: false }
    }
}

pub struct Options {
    /// Where Deno and the host scripts live (`<data>/runtime/deno`).
    pub deno_root: Option<PathBuf>,
    pub client: Client,
    pub endpoints: Endpoints,
    pub idle_timeout: Duration,
    pub cancel_grace: Duration,
    /// Polls running at once.
    pub max_parallel: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            deno_root: None,
            client: Client::new(),
            endpoints: Endpoints::from_env(),
            idle_timeout: process::IDLE_TIMEOUT,
            cancel_grace: process::CANCEL_GRACE,
            max_parallel: 2,
        }
    }
}

#[derive(Default)]
struct Sched {
    running: HashMap<String, CancelToken>,
    requested: Vec<String>,
}

type Fail = (&'static str, String);

fn bad(m: impl Into<String>) -> Fail {
    ("request_validation_failed", m.into())
}

pub struct Connectors {
    engine: Weak<Engine>,
    data: PathBuf,
    logs: PathBuf,
    deno_root: PathBuf,
    opts: Options,
    sched: Mutex<Sched>,
    wake: Condvar,
    /// Serializes read-modify-write of records.
    records: Mutex<()>,
}

impl Connectors {
    pub fn new(engine: &Arc<Engine>, opts: Options) -> Arc<Connectors> {
        let data = engine.paths.data.clone();
        let deno_root = opts.deno_root.clone().unwrap_or_else(|| data.join("runtime").join("deno"));
        Arc::new(Connectors {
            engine: Arc::downgrade(engine),
            logs: engine.paths.logs().join("connectors"),
            data,
            deno_root,
            opts,
            sched: Mutex::new(Sched::default()),
            wake: Condvar::new(),
            records: Mutex::new(()),
        })
    }

    pub fn deno_root(&self) -> &Path {
        &self.deno_root
    }

    fn engine(&self) -> Result<Arc<Engine>, Fail> {
        self.engine.upgrade().ok_or(("internal_error", "the host is shutting down".into()))
    }

    fn dir(&self, id: &str) -> PathBuf {
        self.data.join("connectors").join(id)
    }

    pub fn log_path(&self, id: &str) -> PathBuf {
        self.logs.join(format!("{id}.log"))
    }

    fn source(e: &Engine, id: &str) -> Result<(SourceConfig, Record), Fail> {
        let s = e.sources().into_iter().find(|s| s.id == id && s.kind == "custom").ok_or(("resource_not_found", format!("no custom connector {id}")))?;
        let r: Record = serde_json::from_value(s.extra.clone()).map_err(|x| ("internal_error", format!("connector {id} has an unreadable record: {x}")))?;
        Ok((s, r))
    }

    /// Change a record under the records lock.
    fn update_record(&self, e: &Engine, id: &str, f: impl FnOnce(&mut Record)) -> Result<Record, Fail> {
        let _g = self.records.lock().unwrap_or_else(|p| p.into_inner());
        let (_, mut r) = Self::source(e, id)?;
        f(&mut r);
        e.set_source_extra(id, serde_json::to_value(&r).map_err(|x| ("internal_error", x.to_string()))?).map_err(|x| ("internal_error", x))?;
        Ok(r)
    }

    /// The connector's current manifest: re-read from a linked folder,
    /// read from the installed copy otherwise.
    fn manifest_of(r: &Record) -> Result<Manifest, String> {
        let dir = Path::new(&r.code_dir);
        let m = match &r.origin {
            Origin::LocalFolder { .. } => install::read_manifest(dir, false)?,
            Origin::Npm { .. } => install::read_manifest(dir, true).or_else(|_| Manifest::from_value(r.manifest.clone()))?,
            Origin::Github { .. } => install::read_manifest(dir, false).or_else(|_| Manifest::from_value(r.manifest.clone()))?,
        };
        Ok(m)
    }

    // ---- polls ----------------------------------------------------------

    fn begin(&self, id: &str) -> Option<CancelToken> {
        let mut s = self.sched.lock().unwrap_or_else(|p| p.into_inner());
        if s.running.contains_key(id) {
            return None;
        }
        let c = CancelToken::new();
        s.running.insert(id.to_string(), c.clone());
        s.requested.retain(|x| x != id);
        Some(c)
    }

    fn end(&self, id: &str) {
        self.sched.lock().unwrap_or_else(|p| p.into_inner()).running.remove(id);
        self.wake.notify_all();
    }

    pub fn is_running(&self, id: &str) -> bool {
        self.sched.lock().unwrap_or_else(|p| p.into_inner()).running.contains_key(id)
    }

    /// Ask the scheduler to poll `id` soon.
    pub fn request_poll(&self, id: &str) {
        let mut s = self.sched.lock().unwrap_or_else(|p| p.into_inner());
        if !s.requested.iter().any(|x| x == id) {
            s.requested.push(id.to_string());
        }
        drop(s);
        self.wake.notify_all();
    }

    /// Cancel a running poll (no-op when none runs).
    pub fn cancel(&self, id: &str) {
        if let Some(c) = self.sched.lock().unwrap_or_else(|p| p.into_inner()).running.get(id) {
            c.cancel();
        }
    }

    /// Cancel a running poll and wait until it has ended.
    pub fn cancel_and_wait(&self, id: &str, limit: Duration) -> bool {
        self.cancel(id);
        self.sched.lock().unwrap_or_else(|p| p.into_inner()).requested.retain(|x| x != id);
        self.wait_until_idle(id, limit)
    }

    /// Wait until no poll of `id` runs; false on timeout.
    pub fn wait_until_idle(&self, id: &str, limit: Duration) -> bool {
        let t = Instant::now();
        let mut s = self.sched.lock().unwrap_or_else(|p| p.into_inner());
        while s.running.contains_key(id) {
            if t.elapsed() >= limit {
                return false;
            }
            s = self.wake.wait_timeout(s, Duration::from_millis(50)).unwrap_or_else(|p| p.into_inner()).0;
        }
        true
    }

    pub fn cancel_all(&self) {
        for c in self.sched.lock().unwrap_or_else(|p| p.into_inner()).running.values() {
            c.cancel();
        }
    }

    /// Run one poll of `id` now, on this thread; when one is already
    /// running, wait for it to end first.
    pub fn poll_blocking(&self, id: &str) -> PollReport {
        let t = Instant::now();
        loop {
            if let Some(cancel) = self.begin(id) {
                let r = self.run_poll(id, &cancel);
                self.end(id);
                return r;
            }
            let left = (self.opts.idle_timeout * 2).saturating_sub(t.elapsed());
            if left.is_zero() || !self.wait_until_idle(id, left) {
                return PollReport::failed(format!("a poll of {id} is still running"));
            }
        }
    }

    /// Run a poll on a thread of its own; `cancel` reaches it.
    pub fn poll_in_background(self: &Arc<Self>, id: &str) -> bool {
        let Some(cancel) = self.begin(id) else { return false };
        let me = self.clone();
        let owned = id.to_string();
        let spawned = std::thread::Builder::new().name(format!("gy-poll-{id}")).spawn(move || {
            me.run_poll(&owned, &cancel);
            me.end(&owned);
        });
        if spawned.is_err() {
            self.end(id);
            return false;
        }
        true
    }

    fn run_poll(&self, id: &str, cancel: &CancelToken) -> PollReport {
        let started = gy_host::now_unix();
        let t = Instant::now();
        let Ok(engine) = self.engine() else { return PollReport::failed("the host is shutting down") };
        let mut log = Logger::open(&self.log_path(id));
        log.line("info", &format!("poll started (protocol {PROTOCOL_VERSION})"));
        let (report, state) = match self.poll_once(&engine, id, cancel, &mut log) {
            Ok(x) => x,
            Err(e) => (PollReport::failed(e), None),
        };
        match &report.error {
            Some(e) => log.line("error", &format!("poll {}: {e}", report.status)),
            None => log.line("info", &format!("poll {}: {} upserts, {} deletes{}", report.status, report.upserts, report.deletes, if report.state_committed { ", state saved" } else { "" })),
        }
        let finished_at = gy_host::now_unix();
        let lp = LastPoll {
            status: report.status.clone(),
            error: report.error.clone(),
            started_at: started,
            finished_at,
            finished: gy_host::now_rfc3339(),
            upserts: report.upserts,
            deletes: report.deletes,
            duration_ms: t.elapsed().as_millis() as u64,
        };
        let _ = self.update_record(&engine, id, |r| {
            if report.status == "done" {
                if let Some(s) = state {
                    r.last_state = s;
                }
                r.failures = 0;
            } else if report.status == "failed" {
                r.failures = r.failures.saturating_add(1);
            }
            r.last_poll = Some(lp);
        });
        report
    }

    /// One poll; returns the report and the state to commit.
    fn poll_once(&self, engine: &Engine, id: &str, cancel: &CancelToken, log: &mut Logger) -> Result<(PollReport, Option<Value>), String> {
        let (src, rec) = Self::source(engine, id).map_err(|e| e.1)?;
        if !src.enabled {
            return Err("the connector is disabled".into());
        }
        let m = Self::manifest_of(&rec)?;
        if m.id != id {
            return Err(format!("the manifest's id changed to {} (installed as {id})", m.id));
        }
        m.check_compatible()?;
        let (config, missing) = m.resolve_config(&rec.config)?;
        if !missing.is_empty() {
            return Err(format!("settings to fill in: {}", missing.join(", ")));
        }
        m.permissions.check_config(&config)?;
        log.secrets = m.secrets(&config);

        if std::env::var_os("GY_DENO").is_none() && !deno::deno_path(&self.deno_root).is_file() {
            log.line("info", &format!("downloading Deno {} into {}", deno::DENO_VERSION, self.deno_root.display()));
        }
        let deno = deno::ensure_deno(&self.deno_root, &self.opts.client, &mut |_| {})?;
        let host = deno::ensure_host_files(&self.deno_root)?;
        let base = self.dir(id);
        let (data_dir, deno_dir) = (base.join("data"), base.join("deno_dir"));
        // One poll per connector at a time: whatever is left in tmp/ is stale.
        let _ = std::fs::remove_dir_all(base.join("tmp"));
        let tmp_dir = base.join("tmp").join(format!("session-{}-{}", std::process::id(), gy_host::now_unix()));
        for d in [&data_dir, &deno_dir, &tmp_dir] {
            std::fs::create_dir_all(d).map_err(|e| format!("failed to prepare connector directories: {e}"))?;
        }
        let home = home_dir();
        let code_dir = PathBuf::from(&rec.code_dir);
        let path_env = std::env::var_os("PATH");
        let sp = SandboxPaths {
            data_dir: &data_dir,
            tmp_dir: &tmp_dir,
            code_dir: &code_dir,
            runtime_dir: &host.dir,
            home_dir: &home,
            path_env: path_env.as_deref(),
            os: Os::current(),
        };
        let flags = perm::deno_flags(&m.permissions, &config, &sp)?;

        let frame_without_state = start_frame(&config, &Value::Null, &data_dir, &home);
        let base_len = frame_without_state.len() - "null".len() + 1;
        let start = start_frame(&config, &rec.last_state, &data_dir, &home);
        if start.len() + 1 > MAX_FRAME_BYTES {
            return Err(format!("StartFrame exceeded max size: actual {} bytes, max {MAX_FRAME_BYTES}", start.len() + 1));
        }

        let mut args = vec![
            "run".to_string(),
            "--no-prompt".into(),
            "--no-config".into(),
            "--no-lock".into(),
            format!("--import-map={}", host.import_map.display()),
        ];
        args.extend(flags);
        args.push(host.runner.to_string_lossy().into_owned());
        args.push(code_dir.to_string_lossy().into_owned());
        args.push(m.entry.clone());
        let tmp = tmp_dir.to_string_lossy().into_owned();
        let mut env = vec![
            ("DENO_DIR".to_string(), deno_dir.to_string_lossy().into_owned()),
            ("TMPDIR".into(), tmp.clone()),
            ("TMP".into(), tmp.clone()),
            ("TEMP".into(), tmp),
            ("NO_COLOR".into(), "1".into()),
            ("DENO_NO_UPDATE_CHECK".into(), "1".into()),
        ];
        // Other DENO_* variables are dropped (some make Deno itself write
        // files, outside the sandbox); the trust store settings are kept.
        for k in ["DENO_CERT", "DENO_TLS_CA_STORE"] {
            if let Ok(v) = std::env::var(k) {
                env.push((k.to_string(), v));
            }
        }
        if cfg!(target_os = "macos") {
            let mut p: Vec<PathBuf> = path_env.as_deref().map(|p| std::env::split_paths(p).collect()).unwrap_or_default();
            for extra in ["/opt/homebrew/bin", "/usr/local/bin"] {
                if !p.iter().any(|x| x == Path::new(extra)) {
                    p.push(extra.into());
                }
            }
            if let Ok(joined) = std::env::join_paths(p) {
                env.push(("PATH".into(), joined.to_string_lossy().into_owned()));
            }
        }
        let launch = Launch {
            deno,
            args,
            cwd: data_dir.clone(),
            env,
            env_remove: vec!["LD_*".into(), "DYLD_*".into(), "DENO_*".into()],
            start_frame: start,
            idle_timeout: self.opts.idle_timeout,
            cancel_grace: self.opts.cancel_grace,
        };
        log.line("info", &format!("running {} {} ({}, {})", m.id, m.version, if matches!(m.permissions, perm::Permissions::Unrestricted) { "full access" } else { "sandbox" }, rec.origin_label()));
        let mut sink = Apply { engine, id, link: m.doc_link.clone(), upserts: 0, deletes: 0, state: None, base_len, log };
        let outcome = process::run(launch, cancel, &mut sink);
        let (upserts, deletes, state) = (sink.upserts, sink.deletes, sink.state.take());
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let report = |status: &str, error: Option<String>, committed: bool| PollReport { status: status.into(), error, upserts, deletes, state_committed: committed };
        Ok(match outcome {
            Outcome::Done => {
                let committed = state.is_some();
                (report("done", None, committed), state)
            }
            Outcome::Cancelled => (report("cancelled", None, false), None),
            Outcome::Failed(e) => (report("failed", Some(e), false), None),
        })
    }

    // ---- scheduling -----------------------------------------------------

    /// Start the scheduler thread.
    pub fn start_scheduler(self: &Arc<Self>) {
        let me = self.clone();
        std::thread::Builder::new().name("gy-connect-scheduler".into()).spawn(move || me.schedule_loop()).ok();
    }

    fn schedule_loop(self: Arc<Self>) {
        loop {
            let Some(engine) = self.engine.upgrade() else { return };
            if engine.stopping.load(Ordering::SeqCst) {
                self.cancel_all();
                return;
            }
            let now = gy_host::now_unix();
            let sources: Vec<SourceConfig> = engine.sources().into_iter().filter(|s| s.kind == "custom").collect();
            drop(engine);
            let (running, requested) = {
                let s = self.sched.lock().unwrap_or_else(|p| p.into_inner());
                (s.running.keys().cloned().collect::<Vec<_>>(), s.requested.clone())
            };
            let mut slots = self.opts.max_parallel.saturating_sub(running.len());
            for s in &sources {
                if slots == 0 {
                    break;
                }
                if !s.enabled || running.contains(&s.id) {
                    continue;
                }
                let asked = requested.contains(&s.id);
                if (asked || is_due(s, now)) && self.poll_in_background(&s.id) {
                    slots -= 1;
                }
            }
            // Requests for connectors that are gone or disabled are dropped.
            {
                let mut st = self.sched.lock().unwrap_or_else(|p| p.into_inner());
                st.requested.retain(|id| sources.iter().any(|s| &s.id == id && s.enabled));
                let _ = self.wake.wait_timeout(st, Duration::from_secs(1));
            }
        }
    }

    // ---- install, configure, update ---------------------------------------

    fn source_from(params: &Value) -> Result<Source, Fail> {
        let s = |k: &str| params.get(k).and_then(Value::as_str).filter(|v| !v.trim().is_empty());
        let version = s("version");
        match (s("path"), s("github"), s("npm")) {
            (Some(p), None, None) => {
                if version.is_some() {
                    return Err(bad("--version applies to --github and --npm installs"));
                }
                Ok(Source::Local(PathBuf::from(p)))
            }
            (None, Some(g), None) => Source::github(g, version).map_err(bad),
            (None, None, Some(n)) => Source::npm(n, version).map_err(bad),
            _ => Err(bad("give exactly one of a directory, --github or --npm")),
        }
    }

    /// Saved settings changed by `config` (merged) and `set` (key → value).
    fn merged_config(base: &Map<String, Value>, params: &Value) -> Result<Map<String, Value>, Fail> {
        let mut out = base.clone();
        match params.get("config") {
            None | Some(Value::Null) => {}
            Some(Value::Object(o)) => out.extend(o.clone()),
            Some(_) => return Err(bad("config must be a JSON object")),
        }
        match params.get("set") {
            None | Some(Value::Null) => {}
            Some(Value::Object(o)) => {
                for (k, v) in o {
                    if k.contains('.') {
                        return Err(bad(format!("config field `{k}`: dotted paths are not supported; connector settings are flat")));
                    }
                    out.insert(k.clone(), v.clone());
                }
            }
            Some(_) => return Err(bad("set must be a JSON object")),
        }
        Ok(out)
    }

    fn preview(r: &Resolved, config: &Map<String, Value>, installed: bool) -> Value {
        let m = &r.manifest;
        let (resolved, missing) = m.resolve_config(config).unwrap_or_else(|_| (Map::new(), Vec::new()));
        let mut v = json!({
            "id": m.id,
            "name": m.name,
            "version": m.version.to_string(),
            "description": m.description,
            "author": m.author.as_ref().map(|a| json!({"name": a.name, "email": a.email, "url": a.url})),
            "origin": r.origin(),
            "min_gety_app_version": m.min_app_version.to_string(),
            "compatible": m.compatible(),
            "permissions": m.permissions.report(&m.fields, &resolved),
            "config_schema": m.fields,
            "needs_input": missing,
            "default_update_schedule": m.effective_schedule(None).to_json(),
            "already_installed": installed,
        });
        if let Resolution::Npm { deprecated: Some(d), .. } = &r.kind {
            v["deprecated"] = json!(d);
        }
        v
    }

    pub fn install(&self, params: &Value) -> Result<Value, Fail> {
        let engine = self.engine()?;
        let source = Self::source_from(params)?;
        let resolved = install::resolve(&self.opts.client, &self.opts.endpoints, &source).map_err(|e| ("install_failed", e))?;
        let m = resolved.manifest.clone();
        let installed = engine.sources().iter().any(|s| s.id == m.id);
        let config = Self::merged_config(&Map::new(), params)?;
        if params.get("dry_run").and_then(Value::as_bool).unwrap_or(false) {
            return Ok(Self::preview(&resolved, &config, installed));
        }
        if let Some(want) = params.get("expect_id").and_then(Value::as_str)
            && want != m.id
        {
            return Err(("install_failed", format!("the source now names connector {} instead of the reviewed {want}", m.id)));
        }
        if let Some(want) = params.get("expect_version").and_then(Value::as_str)
            && want != m.version.to_string()
        {
            return Err(("install_failed", format!("the source now carries version {} instead of the reviewed {want}", m.version)));
        }
        if installed {
            return Err(("invalid_connector_config", format!("a connector with id {} is already installed; use `gy connector update` to switch versions", m.id)));
        }
        m.check_compatible().map_err(|e| ("incompatible", e))?;
        let (resolved_cfg, missing) = m.resolve_config(&config).map_err(bad)?;
        if !missing.is_empty() {
            return Err(bad(format!("settings to fill in (--set, --config): {}", missing.join(", "))));
        }
        m.permissions.check_config(&resolved_cfg).map_err(bad)?;
        let dest = self.dir(&m.id).join("code").join(m.version.to_string());
        if !matches!(resolved.kind, Resolution::Local { .. }) {
            std::fs::create_dir_all(dest.parent().unwrap_or(&dest)).map_err(|e| ("internal_error", e.to_string()))?;
        }
        let fetched = install::fetch(&self.opts.client, &self.opts.endpoints, &resolved, &dest).map_err(|e| ("install_failed", e))?;
        let rec = Record {
            origin: resolved.origin(),
            version: m.version.to_string(),
            code_dir: fetched.code_dir.to_string_lossy().into_owned(),
            digest: fetched.digest.clone(),
            manifest: m.json.clone(),
            config,
            schedule: None,
            last_state: Value::Null,
            last_poll: None,
            failures: 0,
            installed_at: gy_host::now_rfc3339(),
        };
        let extra = serde_json::to_value(&rec).map_err(|e| ("internal_error", e.to_string()))?;
        engine.add_custom_source(&m.id, &m.name, extra).map_err(|e| ("invalid_connector_config", e))?;
        Logger::open(&self.log_path(&m.id)).line("info", &format!("installed {} {} from {}", m.id, m.version, rec.origin_label()));
        self.request_poll(&m.id);
        Ok(self.detail(&engine, &m.id).unwrap_or(json!({"id": m.id})))
    }

    pub fn configure(&self, params: &Value) -> Result<Value, Fail> {
        let engine = self.engine()?;
        let id = params.get("id").and_then(Value::as_str).ok_or_else(|| bad("id is required"))?;
        let (_, rec) = Self::source(&engine, id)?;
        let m = Self::manifest_of(&rec).map_err(|e| ("invalid_connector_config", e))?;
        let config = Self::merged_config(&rec.config, params)?;
        let (resolved, _) = m.resolve_config(&config).map_err(bad)?;
        m.permissions.check_config(&resolved).map_err(bad)?;
        let schedule = match params.get("schedule") {
            None => rec.schedule.clone(),
            Some(Value::Null) => None,
            Some(Value::String(s)) if s == "default" => None,
            Some(v) => {
                Schedule::from_value(v).map_err(bad)?.ok_or_else(|| bad("the schedule needs a strategy"))?;
                Some(v.clone())
            }
        };
        self.update_record(&engine, id, |r| {
            r.config = config;
            r.schedule = schedule;
        })?;
        Ok(self.detail(&engine, id).unwrap_or(json!({"id": id})))
    }

    /// Resolve the version an update targets: `version`, or the available
    /// update. `Ok(None)` when the connector is current.
    fn update_target(&self, rec: &Record, version: Option<&str>) -> Result<Option<Resolved>, Fail> {
        let current = Version::parse(&rec.version).ok_or_else(|| ("internal_error", format!("installed version {} is not SemVer", rec.version)))?;
        let (c, ep) = (&self.opts.client, &self.opts.endpoints);
        match &rec.origin {
            Origin::LocalFolder { .. } => Err(bad("a linked local folder always runs its current code; there is nothing to update")),
            Origin::Npm { package } => {
                let (meta, _) = install::npm_metadata(c, ep, package, version).map_err(|e| ("update_failed", e))?;
                let target = match version {
                    Some(v) => v.strip_prefix('v').unwrap_or(v).to_string(),
                    None => match install::npm_update(&meta, &current) {
                        Some(v) => v,
                        None => return Ok(None),
                    },
                };
                install::npm_resolve_in(&meta, package, &target).map(Some).map_err(|e| ("update_failed", e))
            }
            Origin::Github { repo, .. } => {
                let r = install::resolve(c, ep, &Source::Github { repo: repo.clone(), tag: version.map(str::to_string) }).map_err(|e| ("update_failed", e))?;
                if version.is_none() && r.manifest.version.precedence(&current).is_le() {
                    return Ok(None);
                }
                Ok(Some(r))
            }
        }
    }

    pub fn outdated(&self) -> Result<Value, Fail> {
        let engine = self.engine()?;
        let mut updates = Vec::new();
        let mut failures = Vec::new();
        for s in engine.sources().into_iter().filter(|s| s.kind == "custom") {
            let Ok(rec) = serde_json::from_value::<Record>(s.extra.clone()) else { continue };
            if matches!(rec.origin, Origin::LocalFolder { .. }) {
                continue;
            }
            match self.update_target(&rec, None) {
                Ok(Some(r)) => updates.push(json!({"id": s.id, "name": s.name, "origin": rec.origin, "current": rec.version, "available": r.manifest.version.to_string()})),
                Ok(None) => {}
                Err((_, m)) => failures.push(json!({"id": s.id, "message": m})),
            }
        }
        Ok(json!({"updates": updates, "failures": failures}))
    }

    pub fn versions(&self, params: &Value) -> Result<Value, Fail> {
        let engine = self.engine()?;
        let id = params.get("id").and_then(Value::as_str).ok_or_else(|| bad("id is required"))?;
        let (_, rec) = Self::source(&engine, id)?;
        let Origin::Npm { package } = &rec.origin else {
            return Err(bad("versions are listed for npm-installed connectors; for GitHub use --version <tag>"));
        };
        let (meta, registry) = install::npm_metadata(&self.opts.client, &self.opts.endpoints, package, None).map_err(|e| ("update_failed", e))?;
        let current = Version::parse(&rec.version);
        let available = current.as_ref().and_then(|c| install::npm_update(&meta, c));
        let list: Vec<Value> = install::npm_versions(&meta)
            .into_iter()
            .map(|c| {
                json!({
                    "version": c.version, "deprecated": c.deprecated, "compatible": c.compatible,
                    "current": c.version == rec.version, "update": Some(&c.version) == available.as_ref(),
                })
            })
            .collect();
        Ok(json!({"id": id, "package": package, "registry": registry, "current": rec.version, "versions": list}))
    }

    pub fn update(&self, params: &Value) -> Result<Value, Fail> {
        let engine = self.engine()?;
        let id = params.get("id").and_then(Value::as_str).ok_or_else(|| bad("id is required"))?;
        let version = params.get("version").and_then(Value::as_str).filter(|v| !v.trim().is_empty());
        let (_, rec) = Self::source(&engine, id)?;
        let Some(target) = self.update_target(&rec, version)? else {
            return Ok(json!({"status": "current", "id": id, "version": rec.version}));
        };
        let old = Self::manifest_of(&rec).or_else(|_| Manifest::from_value(rec.manifest.clone())).map_err(|e| ("internal_error", e))?;
        let new = &target.manifest;
        if new.id != id {
            return Err(("update_failed", format!("version {} names connector {}, not {id}", new.version, new.id)));
        }
        let (carried, dropped, reset) = manifest::carry_config(&old, new, &rec.config);
        let config = Self::merged_config(&carried, params)?;
        let (resolved_cfg, missing) = new.resolve_config(&config).map_err(bad)?;
        let mut resync = Vec::new();
        if new.version.precedence(&old.version).is_lt() {
            resync.push("downgrade");
        }
        if new.sync_version != old.sync_version {
            resync.push("sync_version_changed");
        }
        if new.indexed_fields != old.indexed_fields {
            resync.push("indexed_fields_changed");
        }
        let current = new.version.to_string() == rec.version;
        let preview = json!({
            "id": id,
            "current_version": rec.version,
            "target_version": new.version.to_string(),
            "compatible": new.compatible(),
            "resync": resync,
            "added_permissions": new.permissions.added_since(&old.permissions, &new.fields, &resolved_cfg),
            "permissions": new.permissions.report(&new.fields, &resolved_cfg),
            "dropped_fields": dropped,
            "reset_fields": reset,
            "needs_input": missing,
            "deprecated": match &target.kind { Resolution::Npm { deprecated, .. } => json!(deprecated), _ => Value::Null },
        });
        if params.get("dry_run").and_then(Value::as_bool).unwrap_or(false) {
            return Ok(json!({"status": if current { "current" } else { "preview" }, "preview": preview}));
        }
        if current {
            return Ok(json!({"status": "current", "id": id, "version": rec.version}));
        }
        new.check_compatible().map_err(|e| ("incompatible", e))?;
        if !missing.is_empty() {
            return Err(bad(format!("settings to fill in (--set, --config): {}", missing.join(", "))));
        }
        new.permissions.check_config(&resolved_cfg).map_err(bad)?;
        if !self.cancel_and_wait(id, Duration::from_secs(30)) {
            return Err(("internal_error", format!("the running poll of {id} did not stop")));
        }
        // Hold off the scheduler while switching.
        let guard = self.begin(id).ok_or(("internal_error", format!("a poll of {id} started meanwhile")))?;
        let result = (|| -> Result<Value, Fail> {
            let dest = self.dir(id).join("code").join(new.version.to_string());
            std::fs::create_dir_all(dest.parent().unwrap_or(&dest)).map_err(|e| ("internal_error", e.to_string()))?;
            let fetched = install::fetch(&self.opts.client, &self.opts.endpoints, &target, &dest).map_err(|e| ("update_failed", e))?;
            if !resync.is_empty() {
                engine.custom_clear(id).map_err(|e| ("internal_error", e.to_string()))?;
            }
            let old_dir = PathBuf::from(&rec.code_dir);
            self.update_record(&engine, id, |r| {
                r.origin = target.origin();
                r.version = new.version.to_string();
                r.code_dir = fetched.code_dir.to_string_lossy().into_owned();
                r.digest = fetched.digest.clone();
                r.manifest = new.json.clone();
                r.config = config.clone();
                if !resync.is_empty() {
                    r.last_state = Value::Null;
                }
            })?;
            if old_dir != fetched.code_dir && old_dir.starts_with(self.dir(id)) {
                let _ = std::fs::remove_dir_all(&old_dir);
            }
            Logger::open(&self.log_path(id)).line("info", &format!("switched from {} to {}{}", rec.version, new.version, if resync.is_empty() { String::new() } else { format!(" (resync: {})", resync.join(", ")) }));
            Ok(json!({"status": "updated", "id": id, "from": rec.version, "to": new.version.to_string(), "resynced": !resync.is_empty(), "preview": preview}))
        })();
        drop(guard);
        self.end(id);
        if result.is_ok() {
            self.request_poll(id);
        }
        result
    }

    pub fn remove(&self, id: &str) -> Result<Value, Fail> {
        let engine = self.engine()?;
        self.cancel_and_wait(id, Duration::from_secs(30));
        let removed = engine.remove_source(id).map_err(|e| ("internal_error", e))?;
        let _ = std::fs::remove_dir_all(self.dir(id));
        Ok(json!({"removed": removed}))
    }

    pub fn rebuild(&self, id: &str) -> Result<Value, Fail> {
        let engine = self.engine()?;
        Self::source(&engine, id)?;
        self.cancel_and_wait(id, Duration::from_secs(30));
        engine.custom_clear(id).map_err(|e| ("internal_error", e.to_string()))?;
        self.update_record(&engine, id, |r| r.last_state = Value::Null)?;
        self.request_poll(id);
        Ok(json!({"accepted": true}))
    }

    /// The `connector show` view of a custom connector.
    pub fn detail(&self, engine: &Engine, id: &str) -> Result<Value, Fail> {
        let (src, rec) = Self::source(engine, id)?;
        let m = Self::manifest_of(&rec).or_else(|_| Manifest::from_value(rec.manifest.clone()));
        let (permissions, schedule, config, redacted, problem) = match &m {
            Ok(m) => {
                let (cfg, missing) = m.resolve_config(&rec.config).unwrap_or_else(|_| (rec.config.clone(), Vec::new()));
                let (red, ids) = m.redact(&cfg);
                let problem = if missing.is_empty() { Value::Null } else { json!(format!("settings to fill in: {}", missing.join(", "))) };
                (m.permissions.report(&m.fields, &cfg), m.effective_schedule(rec.schedule.as_ref()).to_json(), red, ids, problem)
            }
            Err(e) => (Value::Null, Value::Null, Map::new(), Vec::new(), json!(e)),
        };
        let running = self.is_running(id);
        let status = if running {
            "running"
        } else if !src.enabled {
            "stopped"
        } else if rec.last_poll.as_ref().is_some_and(|p| p.status == "failed") || !problem.is_null() {
            "error"
        } else {
            "idle"
        };
        Ok(json!({
            "id": src.id,
            "name": src.name,
            "type": "custom",
            "kind": "custom",
            "version": rec.version,
            "enabled": src.enabled,
            "status": status,
            "origin": rec.origin,
            "digest": rec.digest,
            "code_dir": rec.code_dir,
            "documents": engine.custom_count(id),
            "permissions": permissions,
            "update_schedule": schedule,
            "config": config,
            "redacted_fields": redacted,
            "last_poll": rec.last_poll,
            "has_state": !rec.last_state.is_null(),
            "problem": problem,
            "log": self.log_path(id).display().to_string(),
            "installed_at": rec.installed_at,
        }))
    }

    fn is_custom(engine: &Engine, params: &Value) -> Option<String> {
        let id = params.get("id").and_then(Value::as_str)?;
        engine.sources().iter().any(|s| s.id == id && s.kind == "custom").then(|| id.to_string())
    }

    /// Serve a host method, or `None` to leave it to the host.
    pub fn handle(&self, engine: &Engine, method: &str, params: &Value) -> Option<Value> {
        let res = match method {
            "connector.install" => self.install(params),
            "connector.configure" => {
                // Folder and drive sources are configured by the host.
                Self::is_custom(engine, params)?;
                self.configure(params)
            }
            "connector.outdated" => self.outdated(),
            "connector.update" => self.update(params),
            "connector.versions" => self.versions(params),
            "connector.poll" => {
                let id = Self::is_custom(engine, params)?;
                if params.get("wait").and_then(Value::as_bool).unwrap_or(false) {
                    let r = self.poll_blocking(&id);
                    Ok(serde_json::to_value(r).unwrap_or(Value::Null))
                } else {
                    self.request_poll(&id);
                    Ok(json!({"accepted": true}))
                }
            }
            "connector.restart" => {
                let id = Self::is_custom(engine, params)?;
                self.cancel_and_wait(&id, Duration::from_secs(30));
                self.request_poll(&id);
                Ok(json!({"accepted": true}))
            }
            "connector.rebuild" => {
                let id = Self::is_custom(engine, params)?;
                self.rebuild(&id)
            }
            "connector.remove" => {
                let id = Self::is_custom(engine, params)?;
                self.remove(&id)
            }
            "connector.disable" => {
                let id = Self::is_custom(engine, params)?;
                self.cancel(&id);
                return None;
            }
            "connector.show" => {
                let id = Self::is_custom(engine, params)?;
                self.detail(engine, &id)
            }
            _ => return None,
        };
        Some(match res {
            Ok(v) => ok(v),
            Err((kind, msg)) => err(kind, msg),
        })
    }
}

impl Record {
    fn origin_label(&self) -> String {
        match &self.origin {
            Origin::LocalFolder { path } => format!("local folder {path}"),
            Origin::Github { repo, tag } => format!("GitHub {repo} {tag}"),
            Origin::Npm { package } => format!("npm {package}@{}", self.version),
        }
    }
}

/// Whether the scheduler should poll `s` at `now` (Unix seconds).
fn is_due(s: &SourceConfig, now: i64) -> bool {
    let Ok(rec) = serde_json::from_value::<Record>(s.extra.clone()) else { return false };
    let schedule = Manifest::from_value(rec.manifest.clone())
        .map(|m| m.effective_schedule(rec.schedule.as_ref()))
        .unwrap_or(Schedule::Interval { secs: manifest::DEFAULT_INTERVAL_SECS, clamped: false });
    due_at(&schedule, rec.last_poll.as_ref(), rec.failures, now, gy_host::local_offset_secs(now) as i64)
}

/// The scheduling rule: never polled → now (unless manual); after a
/// failure → exponential backoff from one minute, capped by the interval
/// and one hour; otherwise the schedule.
pub fn due_at(schedule: &Schedule, last: Option<&LastPoll>, failures: u32, now: i64, offset: i64) -> bool {
    if matches!(schedule, Schedule::Manual) {
        return false;
    }
    let Some(last) = last else { return true };
    let interval = match schedule {
        Schedule::Interval { secs, .. } => *secs as i64,
        _ => 86_400,
    };
    if last.status == "failed" && failures > 0 {
        let backoff = (60i64 << (failures - 1).min(10)).min(3600).min(interval);
        return now >= last.finished_at + backoff;
    }
    match schedule {
        Schedule::Manual => false,
        Schedule::Interval { secs, .. } => now >= last.finished_at + *secs as i64,
        Schedule::Daily { secs } => {
            let local = now + offset;
            let mut occurrence = local - local.rem_euclid(86_400) + *secs as i64 - offset;
            if occurrence > now {
                occurrence -= 86_400;
            }
            last.started_at < occurrence
        }
    }
}

fn home_dir() -> PathBuf {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var).map(PathBuf::from).unwrap_or_default()
}

fn start_frame(config: &Map<String, Value>, state: &Value, data_dir: &Path, home: &Path) -> Vec<u8> {
    let v = json!({
        "protocol_version": PROTOCOL_VERSION,
        "config": config,
        "last_state": state,
        "data_dir": data_dir.to_string_lossy(),
        "home_dir": home.to_string_lossy(),
    });
    serde_json::to_vec(&v).unwrap_or_default()
}

/// Applies batches to the engine as they arrive.
struct Apply<'a> {
    engine: &'a Engine,
    id: &'a str,
    link: Option<manifest::DocLink>,
    upserts: u64,
    deletes: u64,
    state: Option<Value>,
    /// Size of the next StartFrame minus its state, newline included.
    base_len: usize,
    log: &'a mut Logger,
}

/// Operations applied per call (the host applies a batch in bounded units).
const APPLY_UNIT: usize = 256;

impl Sink for Apply<'_> {
    fn batch(&mut self, updates: Vec<Update>, state: Option<Value>) -> Result<(), String> {
        let mut ops = Vec::with_capacity(updates.len().min(APPLY_UNIT));
        for u in updates {
            let op = wire::to_op(u, self.link.as_ref())?;
            match &op {
                CustomOp::Upsert(_) => self.upserts += 1,
                CustomOp::Delete(_) => self.deletes += 1,
            }
            ops.push(op);
            if ops.len() >= APPLY_UNIT {
                self.engine.custom_apply(self.id, std::mem::take(&mut ops)).map_err(|e| format!("applying updates: {e}"))?;
            }
        }
        if !ops.is_empty() {
            self.engine.custom_apply(self.id, ops).map_err(|e| format!("applying updates: {e}"))?;
        }
        if let Some(s) = state {
            let n = serde_json::to_vec(&s).map(|b| b.len()).unwrap_or(usize::MAX);
            if self.base_len.saturating_add(n) > MAX_FRAME_BYTES {
                return Err(format!("the connector's state ({n} bytes) would not fit the next StartFrame ({MAX_FRAME_BYTES} bytes)"));
            }
            self.state = Some(s);
        }
        Ok(())
    }

    fn log(&mut self, level: &str, message: &str) {
        self.log.line(level, message);
    }
}

/// Appends to `<base>/logs/connectors/<id>.log`, keeping one rotated copy.
pub struct Logger {
    file: Option<std::fs::File>,
    secrets: Vec<String>,
}

impl Logger {
    pub fn open(path: &Path) -> Logger {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if std::fs::metadata(path).is_ok_and(|m| m.len() > 8 << 20) {
            let mut old = path.as_os_str().to_os_string();
            old.push(".1");
            let _ = std::fs::rename(path, PathBuf::from(old));
        }
        Logger { file: std::fs::OpenOptions::new().create(true).append(true).open(path).ok(), secrets: Vec::new() }
    }

    pub fn line(&mut self, level: &str, message: &str) {
        let Some(f) = self.file.as_mut() else { return };
        let mut m = message.to_string();
        for s in &self.secrets {
            m = m.replace(s.as_str(), "[redacted]");
        }
        let _ = writeln!(f, "{} {:<6} {}", gy_host::now_rfc3339(), level.to_ascii_uppercase(), m.replace('\n', "\n    "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lp(status: &str, started: i64, finished: i64) -> LastPoll {
        LastPoll { status: status.into(), started_at: started, finished_at: finished, ..Default::default() }
    }

    #[test]
    fn scheduling() {
        let hourly = Schedule::Interval { secs: 3600, clamped: false };
        assert!(due_at(&hourly, None, 0, 1000, 0));
        assert!(!due_at(&Schedule::Manual, None, 0, 1000, 0));
        assert!(!due_at(&hourly, Some(&lp("done", 0, 1000)), 0, 4000, 0));
        assert!(due_at(&hourly, Some(&lp("done", 0, 1000)), 0, 4600, 0));
        // Failures back off: 60 s, 120 s, 240 s …
        assert!(!due_at(&hourly, Some(&lp("failed", 0, 1000)), 1, 1059, 0));
        assert!(due_at(&hourly, Some(&lp("failed", 0, 1000)), 1, 1060, 0));
        assert!(!due_at(&hourly, Some(&lp("failed", 0, 1000)), 3, 1200, 0));
        assert!(due_at(&hourly, Some(&lp("failed", 0, 1000)), 3, 1240, 0));
        // Daily at 09:00 local (UTC+1): 08:00 UTC.
        let daily = Schedule::Daily { secs: 9 * 3600 };
        let day = 20_000 * 86_400i64;
        let last = lp("done", day - 3600, day - 3500);
        assert!(!due_at(&daily, Some(&last), 0, day + 7 * 3600, 3600));
        assert!(due_at(&daily, Some(&last), 0, day + 8 * 3600, 3600));
        let polled_today = lp("done", day + 8 * 3600 + 5, day + 8 * 3600 + 50);
        assert!(!due_at(&daily, Some(&polled_today), 0, day + 20 * 3600, 3600));
        assert!(due_at(&daily, Some(&polled_today), 0, day + 86_400 + 8 * 3600, 3600));
    }

    #[test]
    fn record_roundtrip() {
        let r = Record {
            origin: Origin::Npm { package: "@acme/x".into() },
            version: "1.0.0".into(),
            code_dir: "/c".into(),
            digest: Some("sha256:00".into()),
            manifest: json!({"id": "x"}),
            config: Map::new(),
            schedule: None,
            last_state: json!({"cursor": 1}),
            last_poll: None,
            failures: 0,
            installed_at: String::new(),
        };
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["origin"], json!({"type": "npm", "package": "@acme/x"}));
        assert_eq!(serde_json::from_value::<Record>(v).unwrap(), r);
    }
}
