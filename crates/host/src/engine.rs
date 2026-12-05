//! The engine: sources, the catalog, the extraction pipeline and the
//! indexes, with their persistence.
//!
//! Documents of file-system sources live in one [`Catalog`]; their key in
//! the content and semantic indexes is the catalog row id. Every change a
//! source reports ([`Change`]) is applied at once: removals drop the
//! document from the indexes before its row can be reused, new and
//! modified documents are queued for extraction. Extraction runs on worker
//! threads without holding the catalog lock while a file is read.

use crate::keys::KeyStore;
use crate::paths::Paths;
use crate::plug::{ContentIndex, Extractor, SemanticIndex};
use crate::settings::Settings;
use gy_catalog::{Catalog, Change, DocState, EntryId, Filter};
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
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
    pub paused: AtomicBool,
    /// Set while the start-up reconciliation runs.
    reconciling: AtomicBool,
    pub boosting: AtomicBool,
    pub stopping: AtomicBool,
    /// Bumped on every catalog change (search caches, snapshot scheduling).
    pub generation: AtomicU64,
    saved_generation: AtomicU64,
    errors: Mutex<Vec<(String, String)>>,
    /// Address the REST/MCP server actually listens on.
    pub api_url: Mutex<Option<String>>,
    watchers: Mutex<Vec<gy_fs::watch::Watcher>>,
    /// Volume sources kept current from their change journal.
    pub(crate) journaled: Mutex<HashSet<String>>,
    extensions: RwLock<Vec<Arc<dyn crate::rpc::RpcExtension>>>,
}

impl Engine {
    /// Open the profile at `paths` (creating it) with the given engines.
    pub fn open(paths: Paths, parts: Parts) -> std::io::Result<Arc<Engine>> {
        paths.create()?;
        let settings = Settings::open(&paths.settings());
        let keys = KeyStore::open(&paths.keys());
        let sources: Vec<SourceConfig> = read_json(&paths.connectors()).unwrap_or_default();
        let workspaces: Vec<Workspace> = read_json(&paths.workspaces()).unwrap_or_default();
        let custom_ids: Vec<String> = sources.iter().filter(|s| s.kind == "custom").map(|s| s.id.clone()).collect();
        let custom = crate::custom::CustomStore::load(&paths.data, &custom_ids);
        let mut catalog = Catalog::load(&paths.catalog()).unwrap_or_default();
        catalog.set_policies(&settings.policies());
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
            paused: AtomicBool::new(false),
            reconciling: AtomicBool::new(true),
            boosting: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            generation: AtomicU64::new(1),
            saved_generation: AtomicU64::new(1),
            errors: Mutex::new(Vec::new()),
            api_url: Mutex::new(None),
            watchers: Mutex::new(Vec::new()),
            journaled: Mutex::new(HashSet::new()),
            extensions: RwLock::new(Vec::new()),
        });
        Ok(e)
    }

    /// Serve more methods through the dispatcher (custom connectors).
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
        let root = cat.root_of(id);
        let name = cat.name(root).to_string();
        drop(cat);
        self.sources.read().unwrap().iter().find(|s| s.path.trim_end_matches(['\\', '/']).eq_ignore_ascii_case(&name)).cloned()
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
                self.resync_source(s);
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
        self.queue_missing_vectors();
        self.bump();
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
        for (d, title, full) in docs {
            let text = content.content(d as u64).map(|(t, _)| t).unwrap_or_default();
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
        let dirs: Vec<(EntryId, PathBuf)> = {
            let cat = self.catalog.read().unwrap();
            cat.live_ids().filter(|&d| cat.is_dir(d) && cat.is_within(d, root)).map(|d| (d, PathBuf::from(cat.path(d)))).collect()
        };
        for (d, p) in dirs {
            let changes = {
                let mut cat = self.catalog.write().unwrap();
                if !cat.is_live(d) {
                    continue;
                }
                gy_fs::sync_dir(&mut cat, d, &p, &filter)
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

    fn restart_watchers(&self) {
        self.watchers.lock().unwrap().clear();
        let journaled = self.journaled.lock().unwrap().clone();
        for s in self.sources().iter().filter(|s| s.enabled && s.kind != "custom" && !journaled.contains(&s.id)) {
            self.start_watcher(s);
        }
    }

    fn start_watcher(&self, s: &SourceConfig) {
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

    /// Spawn `n` extraction workers and the housekeeping thread.
    /// Start the background machinery: reconcile the sources with the disk
    /// (on its own thread, so the front doors open at once), then `n`
    /// extraction workers and housekeeping.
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
                    if let Err(err) = c.upsert(id as u64, &ex.text, ex.markdown) {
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
                DocState::FastComplete
            }
            Err(_) => {
                if let Some(c) = &self.content {
                    let _ = c.delete(id as u64);
                }
                DocState::Failed
            }
        };
        let mut cat = self.catalog.write().unwrap();
        if cat.is_live(id) && cat.state(id) == DocState::Pending {
            cat.set_state(id, state);
        }
        drop(cat);
        self.bump();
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
            }
        }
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
        self.watchers.lock().unwrap().clear();
        self.save();
    }

    /// Wait until the extraction queue is empty (tests, `--wait`).
    pub fn wait_idle(&self, limit: Duration) -> bool {
        let t = Instant::now();
        while t.elapsed() < limit {
            if !self.reconciling.load(Ordering::SeqCst) && self.pending() == 0 && self.queued.lock().unwrap().is_empty() {
                let cat = self.catalog.read().unwrap();
                if !cat.doc_ids().any(|d| cat.state(d) == DocState::Pending) {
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

pub fn log(msg: &str) {
    eprintln!("[{}] {msg}", crate::now_rfc3339());
}
