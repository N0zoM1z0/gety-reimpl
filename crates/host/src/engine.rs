//! The engine: sources, the catalog, the extraction pipeline and the
//! indexes, with their persistence.
//!
//! Documents of file-system sources live in one [`Catalog`]; their key in
//! the content and semantic indexes is the catalog row id. Every change a
//! source reports ([`Change`]) is applied at once: removals drop the
//! document from the indexes before its row can be reused, new and
//! modified documents are queued for extraction. Extraction runs on worker
//! threads without holding the catalog lock while a file is read; types
//! with a deep pass (OCR) then wait as `AwaitingDeep` for one
//! background-priority worker that holds while AI work is paused.
//!
//! Locking rule: never take `catalog` (a std `RwLock`, which prefers
//! writers) while already holding it — a second read queued behind a
//! waiting writer deadlocks. Helpers that need the catalog take the
//! caller's guard (`source_in`).

use crate::keys::KeyStore;
use crate::paths::Paths;
use crate::plug::{ContentIndex, Extractor, SemanticIndex};
use crate::settings::Settings;
use gy_catalog::{Catalog, Change, DocState, EntryId, Filter};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

/// A configured source (`connector` in the reference's vocabulary).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceConfig {
    pub id: String,
    /// `folder` or `ntfs`.
    pub kind: String,
    pub name: String,
    pub path: String,
    #[serde(default = "yes")]
    pub enabled: bool,
    #[serde(default)]
    pub created_at: String,
    /// Connector-specific settings (custom connectors: package, version,
    /// configuration, schedule, sync state).
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub extra: serde_json::Value,
}

fn yes() -> bool {
    true
}

/// A saved search (`workspace`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Workspace {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub connectors: Vec<String>,
    #[serde(default)]
    pub folders: Vec<String>,
    #[serde(default)]
    pub file_extensions: Vec<String>,
    #[serde(default)]
    pub updated_from: Option<String>,
    #[serde(default)]
    pub updated_to: Option<String>,
}

/// How a scheduled folder or volume source is kept current
/// (`extra.update_schedule`, the reference's schedule shapes). Sources
/// without one are watched for changes instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FolderSchedule {
    /// Only on request (`connector poll`).
    Manual,
    /// Every N seconds (at least 60).
    Interval(u64),
    /// Once a day at this many seconds after local midnight.
    Daily(u32),
}

impl FolderSchedule {
    pub fn parse(v: &serde_json::Value) -> Result<FolderSchedule, String> {
        if let Some(n) = v.get("interval").and_then(serde_json::Value::as_u64) {
            return Ok(FolderSchedule::Interval(n.max(60)));
        }
        match v.get("strategy").and_then(serde_json::Value::as_str) {
            Some("manual") => Ok(FolderSchedule::Manual),
            Some("interval") => {
                let n = v.get("interval_seconds").and_then(serde_json::Value::as_u64).ok_or("an interval schedule needs interval_seconds")?;
                Ok(FolderSchedule::Interval(n.max(60)))
            }
            Some("daily") => {
                let t = v.get("time").and_then(serde_json::Value::as_str).ok_or("a daily schedule needs a time (HH:mm)")?;
                let parts: Vec<u32> = t.split(':').map(|x| x.parse::<u32>()).collect::<Result<_, _>>().map_err(|_| format!("bad time {t}"))?;
                match parts[..] {
                    [h, m] if h < 24 && m < 60 => Ok(FolderSchedule::Daily(h * 3600 + m * 60)),
                    [h, m, s] if h < 24 && m < 60 && s < 60 => Ok(FolderSchedule::Daily(h * 3600 + m * 60 + s)),
                    _ => Err(format!("bad time {t} (HH:mm or HH:mm:ss)")),
                }
            }
            _ => Err("the schedule needs a strategy: manual, interval or daily".into()),
        }
    }

    /// Whether a run is due at `now` (Unix seconds) after one at `last`,
    /// with the local time `offset` seconds from UTC.
    pub fn due(self, last: i64, now: i64, offset: i64) -> bool {
        match self {
            FolderSchedule::Manual => false,
            FolderSchedule::Interval(n) => now >= last + n as i64,
            FolderSchedule::Daily(t) => {
                let today = (now + offset).div_euclid(86_400) * 86_400 + i64::from(t) - offset;
                now >= today && last < today
            }
        }
    }
}

impl SourceConfig {
    /// The source's update schedule; `None` means watched for changes.
    pub fn schedule(&self) -> Option<FolderSchedule> {
        if self.kind == "custom" {
            return None;
        }
        self.extra.get("update_schedule").and_then(|v| FolderSchedule::parse(v).ok())
    }
}

/// The pieces a host is assembled from.
pub struct Parts {
    pub extractor: Option<Arc<dyn Extractor>>,
    pub content: Option<Arc<dyn ContentIndex>>,
    pub semantic: Option<Arc<dyn SemanticIndex>>,
}

pub struct Engine {
    /// Weak handle to ourselves for background threads.
    pub(crate) me: std::sync::Weak<Engine>,
    pub paths: Paths,
    pub settings: Settings,
    pub keys: KeyStore,
    pub catalog: RwLock<Catalog>,
    pub(crate) custom: crate::custom::Store,
    sources: RwLock<Vec<SourceConfig>>,
    workspaces: RwLock<Vec<Workspace>>,
    pub extractor: Option<Arc<dyn Extractor>>,
    pub content: Option<Arc<dyn ContentIndex>>,
    pub semantic: Option<Arc<dyn SemanticIndex>>,
    queue: Mutex<VecDeque<EntryId>>,
    queued: Mutex<HashSet<EntryId>>,
    wake: Condvar,
    /// Documents awaiting the deep pass (OCR), and the set guarding it.
    deep: Mutex<(VecDeque<EntryId>, HashSet<EntryId>)>,
    deep_wake: Condvar,
    /// Set while the deep pass runs one document.
    deep_busy: AtomicBool,
    pub paused: AtomicBool,
    /// End of a timed pause (Unix seconds).
    paused_until: Mutex<Option<u64>>,
    /// AI work (OCR, embeddings) held back by the power governor.
    pub ai_held: AtomicBool,
    /// Set while the start-up reconciliation runs.
    reconciling: AtomicBool,
    pub boosting: AtomicBool,
    pub stopping: AtomicBool,
    /// Bumped on every catalog change (search caches, snapshot scheduling).
    pub generation: AtomicU64,
    saved_generation: AtomicU64,
    /// Searches answered since the heap was last trimmed, and when the
    /// last one finished (`Instant` as milliseconds since `born`).
    pub(crate) searches_untrimmed: AtomicU64,
    /// A content-index maintenance thread is running.
    maintaining: Arc<AtomicBool>,
    pub(crate) last_search_ms: AtomicU64,
    born: Instant,
    errors: Mutex<Vec<(String, String)>>,
    /// Address the REST/MCP server actually listens on.
    pub api_url: Mutex<Option<String>>,
    watchers: Mutex<Vec<gy_fs::watch::Watcher>>,
    /// Volume sources kept current from their change journal.
    pub(crate) journaled: Mutex<HashSet<String>>,
    extensions: RwLock<Vec<Arc<dyn crate::rpc::RpcExtension>>>,
    sharing_gate: RwLock<Option<Arc<dyn crate::plug::SharingGate>>>,
}

impl Engine {
    /// Open the profile at `paths` (creating it) with the given engines.
    pub fn open(paths: Paths, parts: Parts) -> std::io::Result<Arc<Engine>> {
        limit_malloc_arenas();
        paths.create()?;
        let settings = Settings::open(&paths.settings());
        let keys = KeyStore::open(&paths.keys());
        let sources: Vec<SourceConfig> = read_json(&paths.connectors()).unwrap_or_default();
        let workspaces: Vec<Workspace> = read_json(&paths.workspaces()).unwrap_or_default();
        let custom_ids: Vec<String> = sources.iter().filter(|s| s.kind == "custom").map(|s| s.id.clone()).collect();
        let custom = crate::custom::CustomStore::load(&paths.data, &custom_ids);
        let pause: PauseState = read_json(&paths.data.join("indexing_pause.json")).unwrap_or_default();
        let pause_live = pause.paused && pause.until.is_none_or(|u| (crate::now_unix() as u64) < u);
        let mut catalog = Catalog::load(&paths.catalog()).unwrap_or_default();
        catalog.set_policies(&settings.policies());
        // Queued embeddings read their text back from the content index.
        if let (Some(sem), Some(content)) = (&parts.semantic, &parts.content) {
            let content = content.clone();
            sem.set_text_source(Arc::new(move |k| content.content(k).map(|(t, _)| t)));
        }
        let e = Arc::new_cyclic(|me| Engine {
            me: me.clone(),
            paths,
            settings,
            keys,
            catalog: RwLock::new(catalog),
            custom: RwLock::new(custom),
            sources: RwLock::new(sources),
            workspaces: RwLock::new(workspaces),
            extractor: parts.extractor,
            content: parts.content,
            semantic: parts.semantic,
            queue: Mutex::new(VecDeque::new()),
            queued: Mutex::new(HashSet::new()),
            wake: Condvar::new(),
            deep: Mutex::new((VecDeque::new(), HashSet::new())),
            deep_wake: Condvar::new(),
            deep_busy: AtomicBool::new(false),
            paused: AtomicBool::new(pause_live),
            paused_until: Mutex::new(if pause_live { pause.until } else { None }),
            ai_held: AtomicBool::new(false),
            reconciling: AtomicBool::new(true),
            boosting: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            generation: AtomicU64::new(1),
            saved_generation: AtomicU64::new(1),
            searches_untrimmed: AtomicU64::new(0),
            maintaining: Arc::new(AtomicBool::new(false)),
            last_search_ms: AtomicU64::new(0),
            born: Instant::now(),
            errors: Mutex::new(Vec::new()),
            api_url: Mutex::new(None),
            watchers: Mutex::new(Vec::new()),
            journaled: Mutex::new(HashSet::new()),
            extensions: RwLock::new(Vec::new()),
            sharing_gate: RwLock::new(None),
        });
        if pause_live && let Some(sem) = &e.semantic {
            sem.pause(true);
        }
        Ok(e)
    }

    /// Serve more methods through the dispatcher (custom connectors).
    /// Install the prompt that confirms data sharing (the desktop app).
    pub fn set_sharing_gate(&self, gate: Option<Arc<dyn crate::plug::SharingGate>>) {
        *self.sharing_gate.write().unwrap() = gate;
    }

    /// May the API/MCP client `client` receive `what`? `Ok` or an RPC error
    /// (`data_sharing_unavailable|declined|cancelled`), following
    /// `general.data_sharing_control`.
    pub fn check_sharing(&self, client: &str, what: &str) -> Result<(), serde_json::Value> {
        if self.settings.str("general.data_sharing_control") != "ask_every_time" {
            return Ok(());
        }
        let gate = self.sharing_gate.read().unwrap().clone();
        let Some(gate) = gate else {
            return Err(crate::rpc::err(
                "data_sharing_unavailable",
                "data sharing needs confirmation, but no app is running to ask; run `gy config set general.data_sharing_control always_allow` to allow API and MCP access",
            ));
        };
        match gate.ask(client, what) {
            crate::plug::Consent::Allow => Ok(()),
            crate::plug::Consent::Deny => Err(crate::rpc::err("data_sharing_declined", "the user declined to share this data")),
            crate::plug::Consent::Cancel => Err(crate::rpc::err("data_sharing_cancelled", "the request was not confirmed")),
        }
    }

    pub fn register_extension(&self, ext: Arc<dyn crate::rpc::RpcExtension>) {
        self.extensions.write().unwrap().push(ext);
    }

    pub(crate) fn extensions(&self) -> Vec<Arc<dyn crate::rpc::RpcExtension>> {
        self.extensions.read().unwrap().clone()
    }

    pub fn sources(&self) -> Vec<SourceConfig> {
        self.sources.read().unwrap().clone()
    }

    pub fn workspaces(&self) -> Vec<Workspace> {
        self.workspaces.read().unwrap().clone()
    }

    pub fn set_workspaces(&self, w: Vec<Workspace>) -> std::io::Result<()> {
        write_json(&self.paths.workspaces(), &w)?;
        *self.workspaces.write().unwrap() = w;
        Ok(())
    }

    pub fn errors(&self) -> Vec<(String, String)> {
        self.errors.lock().unwrap().clone()
    }

    pub(crate) fn error(&self, key: &str, msg: String) {
        let mut e = self.errors.lock().unwrap();
        e.retain(|(k, _)| k != key);
        e.push((key.to_string(), msg));
    }

    /// Root row of a source.
    pub fn source_root(&self, s: &SourceConfig) -> Option<EntryId> {
        let cat = self.catalog.read().unwrap();
        gy_fs::find_root(&cat, Path::new(&s.path))
    }

    /// The source owning a catalog row.
    pub fn source_of(&self, id: EntryId) -> Option<SourceConfig> {
        let cat = self.catalog.read().unwrap();
        self.source_in(&cat, id)
    }

    /// [`Engine::source_of`] with a catalog guard the caller already holds
    /// (taking the lock again could deadlock behind a waiting writer).
    pub fn source_in(&self, cat: &Catalog, id: EntryId) -> Option<SourceConfig> {
        let name = cat.name(cat.root_of(id));
        self.sources.read().unwrap().iter().find(|s| s.path.trim_end_matches(['\\', '/']).eq_ignore_ascii_case(name)).cloned()
    }

    pub fn filter_for(&self, root_path: &str) -> Filter {
        Filter::new(self.settings.filter_settings()).for_root(root_path)
    }

    /// Bring the catalog and the indexes in line with the configured
    /// sources: drop roots of removed sources, walk new ones, queue every
    /// document whose text is missing.
    pub fn reconcile(&self) {
        let sources = self.sources();
        let mut changes = Vec::new();
        {
            let mut cat = self.catalog.write().unwrap();
            let roots: Vec<EntryId> = cat.roots().collect();
            for r in roots {
                let name = cat.name(r).to_string();
                let wanted = sources.iter().any(|s| s.enabled && s.kind != "custom" && s.path.trim_end_matches(['\\', '/']).eq_ignore_ascii_case(&name));
                if !wanted {
                    changes.extend(cat.remove_tree(r).into_iter().map(Change::Removed));
                }
            }
        }
        self.apply(&changes);
        for s in sources.iter().filter(|s| s.enabled && s.kind != "custom") {
            // Volume sources resume from their journal inside `walk_source`.
            if s.kind == "ntfs" || self.source_root(s).is_none() {
                self.walk_source(s);
            } else {
                let t = Instant::now();
                self.resync_source(s);
                log(&format!("re-synced {} ({}) in {:.1?}", s.name, s.path, t.elapsed()));
            }
        }
        // Text that should exist but does not (crash before a commit, an
        // index deleted by hand): extract again.
        let mut todo = Vec::new();
        {
            let mut cat = self.catalog.write().unwrap();
            let ids: Vec<EntryId> = cat.doc_ids().collect();
            for id in ids {
                let st = cat.state(id);
                let have = self.content.as_ref().is_some_and(|c| c.contains(id as u64));
                if st == DocState::Pending || (st.has_text() && !have && self.content.is_some()) {
                    cat.set_state(id, DocState::Pending);
                    todo.push(id);
                }
            }
        }
        self.enqueue(todo);
        self.requeue_deep();
        self.queue_missing_vectors();
        self.bump();
    }

    /// Whether documents of `ty` get a deep pass with the current settings.
    fn deep_enabled(&self, ty: gy_catalog::FileType) -> bool {
        let ocr = self.settings.bool("general.ocr.enabled") && self.settings.policies().get(ty).ocr;
        self.extractor.as_ref().is_some_and(|x| x.has_deep(ty, ocr))
    }

    /// Line the deep queue up with the settings: documents awaiting the
    /// deep pass are queued (or settle at fast-complete when it is switched
    /// off), fast-complete documents of a type that now has one wait for it.
    pub fn requeue_deep(&self) {
        let mut todo = Vec::new();
        {
            let mut cat = self.catalog.write().unwrap();
            let ids: Vec<EntryId> = cat.doc_ids().filter(|&d| matches!(cat.state(d), DocState::AwaitingDeep | DocState::FastComplete)).collect();
            for id in ids {
                let Some(ty) = cat.kind(id) else { continue };
                if self.deep_enabled(ty) {
                    cat.set_state(id, DocState::AwaitingDeep);
                    todo.push(id);
                } else if cat.state(id) == DocState::AwaitingDeep {
                    cat.set_state(id, DocState::FastComplete);
                }
            }
        }
        self.enqueue_deep(todo);
        self.bump();
    }

    fn enqueue_deep(&self, ids: Vec<EntryId>) {
        if ids.is_empty() {
            return;
        }
        let mut g = self.deep.lock().unwrap();
        let (q, seen) = &mut *g;
        for id in ids {
            if seen.insert(id) {
                q.push_back(id);
            }
        }
        self.deep_wake.notify_all();
    }

    /// Documents waiting for the deep pass.
    pub fn pending_deep(&self) -> usize {
        self.deep.lock().unwrap().0.len() + usize::from(self.deep_busy.load(Ordering::SeqCst))
    }

    /// Whether AI work (OCR, embeddings) is paused right now.
    pub fn ai_paused(&self) -> bool {
        (self.paused.load(Ordering::SeqCst) || self.ai_held.load(Ordering::SeqCst)) && !self.stopping.load(Ordering::SeqCst)
    }

    /// Documents whose text is indexed but whose vectors are missing (a new
    /// or changed embedding model, a deleted vector store) go back to the
    /// semantic queue.
    fn queue_missing_vectors(&self) {
        let (Some(sem), Some(content)) = (&self.semantic, &self.content) else { return };
        if !self.settings.bool("general.semantic.enabled") {
            return;
        }
        let policies = self.settings.policies();
        let docs: Vec<(EntryId, String, bool)> = {
            let cat = self.catalog.read().unwrap();
            cat.doc_ids()
                .filter(|&d| cat.state(d).has_text() && !sem.contains(d as u64))
                .map(|d| (d, cat.name(d).to_string(), cat.kind(d).is_some_and(|k| policies.get(k).semantic)))
                .collect()
        };
        let lazy = sem.reads_text();
        for (d, title, full) in docs {
            // Read the text now only when the index cannot read it later:
            // this may be every document of the index.
            let text = if lazy || !full { String::new() } else { content.content(d as u64).map(|(t, _)| t).unwrap_or_default() };
            sem.index(d as u64, &title, &text, full);
        }
    }

    fn walk_source(&self, s: &SourceConfig) {
        #[cfg(windows)]
        if s.kind == "ntfs" {
            if self.journaled.lock().unwrap().contains(&s.id) || self.build_volume(s) {
                return;
            }
            // No volume access: index the drive like a folder.
            if self.source_root(s).is_some() {
                self.resync_source(s);
                return;
            }
        }
        let filter = Filter::new(self.settings.filter_settings());
        let t = Instant::now();
        let mut cat = self.catalog.write().unwrap();
        // Another walk of the same source (start-up reconciliation racing
        // `add_source`) may have finished while we waited for the lock.
        if gy_fs::find_root(&cat, Path::new(&s.path)).is_some() {
            drop(cat);
            self.resync_source(s);
            return;
        }
        match gy_fs::scan(&mut cat, Path::new(&s.path), &filter) {
            Ok((root, stats)) => {
                let docs: Vec<EntryId> = cat.doc_ids().filter(|&d| cat.is_within(d, root)).collect();
                drop(cat);
                log(&format!("walked {} ({}): {stats:?} in {:.1?}", s.name, s.path, t.elapsed()));
                self.enqueue(docs);
            }
            Err(e) => self.error(&format!("connector:{}", s.id), format!("cannot read {}: {e}", s.path)),
        }
    }

    /// Compare every known directory of a source with the disk.
    pub fn resync_source(&self, s: &SourceConfig) {
        let Some(root) = self.source_root(s) else { return };
        let filter = self.filter_for(&s.path);
        // Children of every directory from one pass over the table (the
        // table alone finds a directory's children by scanning all rows).
        let (dirs, mut index) = {
            let cat = self.catalog.read().unwrap();
            let dirs: Vec<(EntryId, PathBuf)> = cat.live_ids().filter(|&d| cat.is_dir(d) && cat.is_within(d, root)).map(|d| (d, PathBuf::from(cat.path(d)))).collect();
            (dirs, cat.child_index())
        };
        for (d, p) in dirs {
            let changes = {
                let mut cat = self.catalog.write().unwrap();
                // Gone, or its slot reused by another row since the list was
                // made (syncing that row at the old path would remove it).
                if !cat.is_live(d) || !cat.is_dir(d) || Path::new(&cat.path(d)) != p {
                    continue;
                }
                if cat.tree_epoch() != index.epoch() {
                    // Changed by another thread (a watcher) meanwhile.
                    index = cat.child_index();
                }
                let existing: Vec<EntryId> = index.children(d).iter().copied().filter(|&c| cat.parent(c) == d && cat.is_live(c)).collect();
                let changes = gy_fs::sync_dir_with(&mut cat, d, &p, &filter, existing);
                // Syncing `d` changes only its own subtree, whose new
                // directories are walked whole: the index still holds the
                // children of the directories left.
                index.set_epoch(cat.tree_epoch());
                changes
            };
            self.apply(&changes);
        }
    }

    /// Apply source changes to the indexes and the queue.
    pub fn apply(&self, changes: &[Change]) {
        if changes.is_empty() {
            return;
        }
        let mut todo = Vec::new();
        for c in changes {
            match *c {
                Change::Removed(id) => self.drop_doc(id),
                Change::Created(id) | Change::Modified(id) => todo.push(id),
                Change::Renamed { id, doc_changed } => {
                    let is_doc = self.catalog.read().unwrap().is_doc(id);
                    if doc_changed && !is_doc {
                        self.drop_doc(id);
                    } else {
                        todo.push(id); // the title is part of the semantic summary
                    }
                }
            }
        }
        {
            let mut cat = self.catalog.write().unwrap();
            todo.retain(|&id| cat.is_live(id) && cat.is_doc(id));
            for &id in &todo {
                cat.set_state(id, DocState::Pending);
            }
        }
        self.enqueue(todo);
        self.bump();
    }

    fn drop_doc(&self, id: EntryId) {
        self.queued.lock().unwrap().remove(&id);
        if let Some(c) = &self.content {
            let _ = c.delete(id as u64);
        }
        if let Some(s) = &self.semantic {
            s.delete(id as u64);
        }
    }

    fn enqueue(&self, ids: Vec<EntryId>) {
        if ids.is_empty() {
            return;
        }
        let mut q = self.queue.lock().unwrap();
        let mut seen = self.queued.lock().unwrap();
        for id in ids {
            if seen.insert(id) {
                q.push_back(id);
            }
        }
        self.wake.notify_all();
    }

    pub fn bump(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
    }

    pub fn pending(&self) -> usize {
        self.queue.lock().unwrap().len()
    }

    /// Add a folder source; returns its config.
    pub fn add_source(&self, path: &str, name: Option<&str>) -> Result<SourceConfig, String> {
        let p = Path::new(path);
        let meta = std::fs::metadata(p).map_err(|e| format!("cannot open {path}: {e}"))?;
        if !meta.is_dir() {
            return Err(format!("{path} is not a folder"));
        }
        let canon = absolute(p);
        let mut sources = self.sources.write().unwrap();
        if sources.iter().any(|s| s.path.eq_ignore_ascii_case(&canon)) {
            return Err(format!("{canon} is already indexed"));
        }
        let n = sources.iter().filter_map(|s| s.id.rsplit('_').next()?.parse::<u32>().ok()).max().unwrap_or(0) + 1;
        let leaf = Path::new(&canon).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| canon.clone());
        // A drive root becomes a volume source (MFT + change journal).
        let volume = cfg!(windows) && canon.len() <= 3 && canon.as_bytes().get(1) == Some(&b':');
        let s = SourceConfig {
            id: format!("{}_{n}", if volume { "ntfs" } else { "folder" }),
            kind: if volume { "ntfs" } else { "folder" }.into(),
            name: name.map(str::to_string).unwrap_or(leaf),
            path: canon,
            enabled: true,
            created_at: crate::now_rfc3339(),
            extra: serde_json::Value::Null,
        };
        sources.push(s.clone());
        write_json(&self.paths.connectors(), &*sources).map_err(|e| e.to_string())?;
        drop(sources);
        self.walk_source(&s);
        self.start_watcher(&s);
        self.bump();
        Ok(s)
    }

    /// Register a custom connector (its runtime delivers the documents).
    pub fn add_custom_source(&self, id: &str, name: &str, extra: serde_json::Value) -> Result<SourceConfig, String> {
        let mut sources = self.sources.write().unwrap();
        if sources.iter().any(|s| s.id == id || s.name.eq_ignore_ascii_case(name)) {
            return Err(format!("a connector named {name} ({id}) already exists"));
        }
        let s = SourceConfig {
            id: id.to_string(),
            kind: "custom".into(),
            name: name.to_string(),
            path: String::new(),
            enabled: true,
            created_at: crate::now_rfc3339(),
            extra,
        };
        sources.push(s.clone());
        write_json(&self.paths.connectors(), &*sources).map_err(|e| e.to_string())?;
        Ok(s)
    }

    /// Replace a connector's `extra` settings.
    pub fn set_source_extra(&self, id: &str, extra: serde_json::Value) -> Result<(), String> {
        let mut sources = self.sources.write().unwrap();
        let s = sources.iter_mut().find(|s| s.id == id).ok_or_else(|| format!("no connector {id}"))?;
        s.extra = extra;
        write_json(&self.paths.connectors(), &*sources).map_err(|e| e.to_string())
    }

    pub fn remove_source(&self, id: &str) -> Result<bool, String> {
        if self.sources().iter().any(|s| s.id == id && s.kind == "custom") {
            self.custom_clear(id).map_err(|e| e.to_string())?;
        }
        let mut sources = self.sources.write().unwrap();
        let before = sources.len();
        sources.retain(|s| s.id != id);
        let removed = sources.len() != before;
        write_json(&self.paths.connectors(), &*sources).map_err(|e| e.to_string())?;
        drop(sources);
        if removed {
            self.reconcile();
            self.restart_watchers();
        }
        Ok(removed)
    }

    pub fn set_source_enabled(&self, id: &str, enabled: bool) -> Result<(), String> {
        let mut sources = self.sources.write().unwrap();
        let s = sources.iter_mut().find(|s| s.id == id).ok_or_else(|| format!("no connector {id}"))?;
        s.enabled = enabled;
        write_json(&self.paths.connectors(), &*sources).map_err(|e| e.to_string())?;
        drop(sources);
        self.reconcile();
        self.restart_watchers();
        Ok(())
    }

    /// Drop a source's documents and walk it again.
    pub fn rebuild_source(&self, id: &str) -> Result<(), String> {
        let s = self.sources().into_iter().find(|s| s.id == id).ok_or_else(|| format!("no connector {id}"))?;
        if let Some(root) = self.source_root(&s) {
            let removed = self.catalog.write().unwrap().remove_tree(root);
            self.apply(&removed.into_iter().map(Change::Removed).collect::<Vec<_>>());
        }
        self.walk_source(&s);
        Ok(())
    }

    /// Re-extract one document, or every document below a folder.
    pub fn reindex(&self, id: EntryId) {
        let ids: Vec<EntryId> = {
            let cat = self.catalog.read().unwrap();
            if cat.is_dir(id) { cat.doc_ids().filter(|&d| cat.is_within(d, id)).collect() } else { vec![id] }
        };
        self.apply(&ids.into_iter().map(Change::Modified).collect::<Vec<_>>());
    }

    pub fn start_watchers(self: &Arc<Self>) {
        let journaled = self.journaled.lock().unwrap().clone();
        for s in self.sources().iter().filter(|s| s.enabled && s.kind != "custom" && !journaled.contains(&s.id)) {
            self.start_watcher(s);
        }
    }

    pub(crate) fn restart_watchers(&self) {
        self.watchers.lock().unwrap().clear();
        let journaled = self.journaled.lock().unwrap().clone();
        for s in self.sources().iter().filter(|s| s.enabled && s.kind != "custom" && !journaled.contains(&s.id)) {
            self.start_watcher(s);
        }
    }

    fn start_watcher(&self, s: &SourceConfig) {
        if s.schedule().is_some() {
            return;
        }
        match gy_fs::watch::Watcher::start(Path::new(&s.path)) {
            Ok((w, rx)) => {
                self.watchers.lock().unwrap().push(w);
                let path = s.path.clone();
                // A weak handle: the thread must not keep the engine alive.
                let weak = self.me.clone();
                std::thread::Builder::new()
                    .name("gy-sync".into())
                    .spawn(move || {
                        while let Ok(batch) = rx.recv() {
                            let Some(e) = weak.upgrade() else { return };
                            if batch.rescan {
                                // Events were lost: re-walk the whole source.
                                if let Some(s) = e.sources().into_iter().find(|s| s.path == path) {
                                    e.resync_source(&s);
                                }
                                continue;
                            }
                            let filter = e.filter_for(&path);
                            for dir in batch.dirs {
                                let changes = {
                                    let mut cat = e.catalog.write().unwrap();
                                    gy_fs::sync_path(&mut cat, &dir, &filter)
                                };
                                e.apply(&changes);
                            }
                        }
                    })
                    .ok();
            }
            Err(e) => self.error(&format!("watch:{}", s.id), format!("cannot watch {}: {e}", s.path)),
        }
    }

    /// Start the background machinery: reconcile the sources with the disk
    /// (on its own thread, so the front doors open at once), `n` extraction
    /// workers, the deep-pass (OCR) worker, the source scheduler and
    /// housekeeping.
    pub fn start_workers(self: &Arc<Self>, n: usize) {
        let e = self.clone();
        std::thread::Builder::new()
            .name("gy-reconcile".into())
            .spawn(move || {
                e.reconcile();
                e.reconciling.store(false, Ordering::SeqCst);
            })
            .ok();
        for i in 0..n.max(1) {
            let e = self.clone();
            std::thread::Builder::new().name(format!("gy-extract-{i}")).spawn(move || e.worker()).ok();
        }
        let e = self.clone();
        std::thread::Builder::new().name("gy-deep".into()).spawn(move || e.deep_worker()).ok();
        let e = self.clone();
        std::thread::Builder::new().name("gy-schedule".into()).spawn(move || e.scheduler()).ok();
        let e = self.clone();
        std::thread::Builder::new().name("gy-housekeeping".into()).spawn(move || e.housekeeping()).ok();
    }

    fn worker(&self) {
        loop {
            let id = {
                let mut q = self.queue.lock().unwrap();
                loop {
                    if self.stopping.load(Ordering::SeqCst) {
                        return;
                    }
                    if let Some(id) = q.pop_front() {
                        break id;
                    }
                    q = self.wake.wait_timeout(q, Duration::from_millis(500)).unwrap().0;
                }
            };
            self.queued.lock().unwrap().remove(&id);
            self.process(id);
        }
    }

    /// Extract one document and feed the indexes.
    fn process(&self, id: EntryId) {
        let (path, title, ty) = {
            let cat = self.catalog.read().unwrap();
            if !cat.is_live(id) || !cat.is_doc(id) || cat.state(id) != DocState::Pending {
                return;
            }
            (cat.path(id), cat.name(id).to_string(), cat.kind(id))
        };
        let Some(ty) = ty else { return };
        let result = match &self.extractor {
            Some(x) => x.extract(Path::new(&path), ty),
            None => Err("no extractor".into()),
        };
        let state = match &result {
            Ok(ex) => {
                if let Some(c) = &self.content {
                    if let Err(err) = c.upsert_paged(id as u64, &ex.text, ex.markdown, &ex.page_starts()) {
                        self.error("content", format!("index write failed: {err}"));
                        return;
                    }
                }
                if let Some(s) = &self.semantic {
                    let policy = self.settings.policies().get(ty);
                    if self.settings.bool("general.semantic.enabled") {
                        s.index(id as u64, &title, &ex.text, policy.semantic);
                    }
                }
                match self.deep_enabled(ty) {
                    // Nothing left for the deep pass (a PDF with a text
                    // layer on every page): complete without queueing it.
                    true if !self.extractor.as_ref().is_some_and(|x| x.wants_deep(ty, ex)) => DocState::FullComplete,
                    true => DocState::AwaitingDeep,
                    false => DocState::FastComplete,
                }
            }
            Err(_) => {
                if let Some(c) = &self.content {
                    let _ = c.delete(id as u64);
                }
                DocState::Failed
            }
        };
        let mut cat = self.catalog.write().unwrap();
        let set = cat.is_live(id) && cat.state(id) == DocState::Pending;
        if set {
            cat.set_state(id, state);
        }
        drop(cat);
        if set && state == DocState::AwaitingDeep {
            self.enqueue_deep(vec![id]);
        }
        self.bump();
    }

    /// The deep-pass worker: one document at a time, held while AI work is
    /// paused, at the lowest thread priority the platform offers.
    fn deep_worker(&self) {
        lower_thread_priority();
        loop {
            let id = {
                let mut g = self.deep.lock().unwrap();
                loop {
                    if self.stopping.load(Ordering::SeqCst) {
                        return;
                    }
                    if !self.ai_paused()
                        && let Some(id) = g.0.pop_front()
                    {
                        g.1.remove(&id);
                        self.deep_busy.store(true, Ordering::SeqCst);
                        break id;
                    }
                    g = self.deep_wake.wait_timeout(g, Duration::from_millis(500)).unwrap().0;
                }
            };
            self.process_deep(id);
            self.deep_busy.store(false, Ordering::SeqCst);
        }
    }

    /// Run the deep pass of one document and replace its text.
    fn process_deep(&self, id: EntryId) {
        let (path, title, ty) = {
            let cat = self.catalog.read().unwrap();
            if !cat.is_live(id) || !cat.is_doc(id) || cat.state(id) != DocState::AwaitingDeep {
                return;
            }
            (cat.path(id), cat.name(id).to_string(), cat.kind(id))
        };
        let (Some(ty), Some(x)) = (ty, &self.extractor) else { return };
        let state = match x.extract_deep(Path::new(&path), ty) {
            // Nothing new: the fast text (and its vectors) stand.
            Ok(None) => DocState::FullComplete,
            Ok(Some(ex)) => {
                if let Some(c) = &self.content
                    && let Err(err) = c.upsert_paged(id as u64, &ex.text, ex.markdown, &ex.page_starts())
                {
                    self.error("content", format!("index write failed: {err}"));
                    return;
                }
                if let Some(s) = &self.semantic
                    && self.settings.bool("general.semantic.enabled")
                {
                    s.index(id as u64, &title, &ex.text, self.settings.policies().get(ty).semantic);
                }
                DocState::FullComplete
            }
            Err(err) => {
                // The fast text stays searchable; the deep pass is not retried
                // until the document changes.
                log(&format!("deep extraction of {path} failed: {err}"));
                DocState::FastComplete
            }
        };
        let mut cat = self.catalog.write().unwrap();
        if cat.is_live(id) && cat.state(id) == DocState::AwaitingDeep {
            cat.set_state(id, state);
        }
        drop(cat);
        self.bump();
    }

    /// Merge the content index's segments on a background-priority thread
    /// (one at a time; a later call while it runs is dropped). Each commit
    /// adds a segment and deletions only mark documents, so without this a
    /// long-running host searches ever more segments.
    fn maintain_content(&self) {
        let Some(c) = self.content.clone() else { return };
        if self.maintaining.swap(true, Ordering::SeqCst) {
            return;
        }
        let flag = self.maintaining.clone();
        let spawned = std::thread::Builder::new().name("gy-maintain".into()).spawn(move || {
            lower_thread_priority();
            let t = Instant::now();
            match c.maintain() {
                Ok(()) if t.elapsed() > Duration::from_secs(1) => log(&format!("content index maintained in {:.1} s", t.elapsed().as_secs_f64())),
                Ok(()) => {}
                Err(e) => log(&format!("content index maintenance failed: {e}")),
            }
            trim_heap();
            flag.store(false, Ordering::SeqCst);
        });
        if spawned.is_err() {
            self.maintaining.store(false, Ordering::SeqCst);
        }
    }

    fn housekeeping(&self) {
        let mut last_save = Instant::now();
        while !self.stopping.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(500));
            let idle = self.pending() == 0;
            let dirty = self.generation.load(Ordering::SeqCst) != self.saved_generation.load(Ordering::SeqCst);
            if dirty && (idle || last_save.elapsed() > Duration::from_secs(60)) && last_save.elapsed() > Duration::from_secs(2) {
                self.save();
                last_save = Instant::now();
                if idle && !self.reconciling.load(Ordering::SeqCst) {
                    // A burst of indexing is over: hand the freed heap back,
                    // merge the small segments it left and purge deleted
                    // documents.
                    trim_heap();
                    self.maintain_content();
                }
            }
            // Searches over large documents free big buffers on several
            // threads: hand them back once the searching stops for a while.
            if self.searches_untrimmed.load(Ordering::SeqCst) > 0 && self.ms_since_birth().saturating_sub(self.last_search_ms.load(Ordering::SeqCst)) > 3000 {
                self.searches_untrimmed.store(0, Ordering::SeqCst);
                trim_heap();
            }
            let expired = self.paused_until.lock().unwrap().is_some_and(|u| crate::now_unix() as u64 >= u);
            if expired {
                self.resume_ai();
            }
        }
    }

    /// Re-scan scheduled sources when they are due. The start-up
    /// reconciliation counts as a run, so the clocks start at start-up.
    fn scheduler(&self) {
        let start = crate::now_unix();
        let mut last: HashMap<String, i64> = HashMap::new();
        while !self.stopping.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(500));
            if self.reconciling.load(Ordering::SeqCst) {
                continue;
            }
            let now = crate::now_unix();
            let offset = i64::from(crate::local_offset_secs(now));
            for s in self.sources() {
                let Some(sched) = s.schedule().filter(|_| s.enabled) else { continue };
                let prev = *last.entry(s.id.clone()).or_insert(start);
                if sched.due(prev, now, offset) {
                    last.insert(s.id.clone(), now);
                    log(&format!("scheduled update of {}", s.name));
                    self.resync_source(&s);
                }
            }
        }
    }

    /// Pause AI indexing (OCR and embeddings; scanning and fast text
    /// extraction continue) until `until` (Unix seconds) or until resumed.
    /// The pause survives restarts.
    pub fn pause_ai(&self, until: Option<u64>) {
        self.paused.store(true, Ordering::SeqCst);
        *self.paused_until.lock().unwrap() = until;
        if let Some(sem) = &self.semantic {
            sem.pause(true);
        }
        self.save_pause();
    }

    pub fn resume_ai(&self) {
        self.paused.store(false, Ordering::SeqCst);
        *self.paused_until.lock().unwrap() = None;
        if let Some(sem) = &self.semantic {
            sem.pause(self.ai_paused());
        }
        self.deep_wake.notify_all();
        self.save_pause();
    }

    /// When a timed pause ends (Unix seconds).
    pub fn paused_until(&self) -> Option<u64> {
        *self.paused_until.lock().unwrap()
    }

    fn save_pause(&self) {
        let state = PauseState { paused: self.paused.load(Ordering::SeqCst), until: self.paused_until() };
        if let Err(e) = write_json(&self.paths.data.join("indexing_pause.json"), &state) {
            self.error("settings", format!("cannot save the pause state: {e}"));
        }
    }

    /// Whether the start-up reconciliation is still running.
    pub fn reconciling(&self) -> bool {
        self.reconciling.load(Ordering::SeqCst)
    }

    /// Persist the catalog and commit the content index.
    pub fn save(&self) {
        let g = self.generation.load(Ordering::SeqCst);
        if let Some(c) = &self.content
            && let Err(e) = c.commit()
        {
            self.error("content", format!("commit failed: {e}"));
        }
        let cat = self.catalog.read().unwrap();
        if let Err(e) = cat.save(&self.paths.catalog()) {
            self.error("catalog", format!("snapshot failed: {e}"));
            return;
        }
        self.saved_generation.store(g, Ordering::SeqCst);
    }

    pub fn stop(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        if let Some(sem) = &self.semantic {
            sem.pause(true);
        }
        self.wake.notify_all();
        self.deep_wake.notify_all();
        self.watchers.lock().unwrap().clear();
        self.save();
    }

    /// Wait until extraction is idle (tests, `--wait`): the fast queue
    /// empty and, unless AI work is paused, the deep queue too.
    pub fn wait_idle(&self, limit: Duration) -> bool {
        let t = Instant::now();
        while t.elapsed() < limit {
            if !self.reconciling.load(Ordering::SeqCst)
                && self.pending() == 0
                && self.queued.lock().unwrap().is_empty()
                && (self.ai_paused() || self.pending_deep() == 0)
            {
                let cat = self.catalog.read().unwrap();
                if !cat.doc_ids().any(|d| cat.state(d) == DocState::Pending || (!self.ai_paused() && cat.state(d) == DocState::AwaitingDeep)) {
                    return true;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(p: &Path) -> Option<T> {
    serde_json::from_slice(&std::fs::read(p).ok()?).ok()
}

fn write_json<T: Serialize + ?Sized>(p: &Path, v: &T) -> std::io::Result<()> {
    crate::paths::write_atomic(p, &serde_json::to_vec_pretty(v).map_err(std::io::Error::other)?)
}

/// Absolute path text without resolving symlinks or adding `\\?\`.
fn absolute(p: &Path) -> String {
    let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().map(|d| d.join(p)).unwrap_or_else(|_| p.to_path_buf()) };
    let s = abs.to_string_lossy().into_owned();
    let t = s.trim_end_matches(['\\', '/']);
    if t.is_empty() || t.ends_with(':') { s } else { t.to_string() }
}

/// A pause of AI indexing as persisted in `indexing_pause.json`.
#[derive(Default, Serialize, Deserialize)]
struct PauseState {
    paused: bool,
    until: Option<u64>,
}

impl Engine {
    pub(crate) fn ms_since_birth(&self) -> u64 {
        self.born.elapsed().as_millis() as u64
    }

    /// Note a finished search (for trimming the heap after a burst).
    pub(crate) fn searched(&self) {
        self.last_search_ms.store(self.ms_since_birth(), Ordering::SeqCst);
        self.searches_untrimmed.fetch_add(1, Ordering::SeqCst);
    }
}

/// Bound glibc's malloc arenas (once per process): searches and extraction
/// run on short-lived threads, and every new thread may otherwise get an
/// arena of its own that keeps its freed memory.
pub fn limit_malloc_arenas() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: mallopt only changes allocator tuning; called before the
        // host starts its threads.
        ONCE.call_once(|| unsafe {
            libc::mallopt(libc::M_ARENA_MAX, 4);
        });
    }
}

/// Return freed heap pages to the operating system (best effort).
pub fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: glibc's malloc_trim only releases free memory.
    unsafe {
        libc::malloc_trim(0);
    }
    #[cfg(windows)]
    // SAFETY: compacting the process heap only decommits free blocks.
    unsafe {
        use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCompact};
        HeapCompact(GetProcessHeap(), 0);
    }
}

/// Drop the calling thread to background priority (best effort).
fn lower_thread_priority() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN};
        // SAFETY: pseudo-handle of the current thread.
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
        }
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: plain syscall; on Linux `who = 0` is the calling thread.
        unsafe {
            libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        }
    }
}

pub fn log(msg: &str) {
    eprintln!("[{}] {msg}", crate::now_rfc3339());
}
