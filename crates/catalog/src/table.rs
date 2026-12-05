//! Columnar document table.
//!
//! One row per indexed document or folder of every file-system source,
//! struct-of-arrays so a title scan touches only the columns it needs (the
//! prefilter mask first, names only for survivors):
//!
//! | column     | type  | bytes/row | meaning |
//! | ---------- | ----- | --------: | ------- |
//! | `mask`     | u32   | 4 | letter/digit prefilter of the name (0 for non-documents) |
//! | `parent`   | u32   | 4 | containing folder row |
//! | `name_off` | u32   | 4 | offset into the name arena |
//! | `name_len` | u16   | 2 | UTF-8 length of the name |
//! | `flags`    | u16   | 2 | [`flag`] bits |
//! | `attrs`    | u32   | 4 | Win32 attributes |
//! | `mtime`    | u64   | 8 | modification time, FILETIME (100 ns since 1601) |
//! | `size`     | u64   | 8 | file size in bytes |
//! | `fref`     | u64   | 8 | file reference (NTFS: sequence << 48 \| record; elsewhere the inode) |
//! | `kind`     | u8    | 1 | [`FileType`] (0 = none) |
//! | `state`    | u8    | 1 | [`DocState`] |
//! | names      | UTF-8 | ~len | |
//!
//! About 46 bytes plus the name per row. Roots (volumes, folder sources)
//! are rows with `parent == NO_PARENT` whose name is their full path
//! (`C:`, `D:\Projects`). Only folders and files of an enabled
//! [`FileType`] are meant to be stored; the [`flag::DOC`] bit marks rows
//! that are searchable documents under the current policies.

use crate::filetype::{FileType, Policies};
use gy_core::{FileAttributes, FileRef};
use gy_matcher::mask::name_mask;

pub type EntryId = u32;
pub const NO_PARENT: EntryId = u32::MAX;

/// Row flag bits (`flags` column).
pub mod flag {
    pub const DIR: u16 = 1 << 0;
    pub const ASCII: u16 = 1 << 1;
    pub const ROOT: u16 = 1 << 2;
    pub const DELETED: u16 = 1 << 3;
    /// A searchable document: a file whose type is enabled.
    pub const DOC: u16 = 1 << 4;
    /// Excluded from results (`hide_from_search` in the reference).
    pub const HIDDEN: u16 = 1 << 5;
}

/// Path separator used when joining names.
#[cfg(windows)]
pub const SEP: char = '\\';
#[cfg(not(windows))]
pub const SEP: char = '/';

/// Extraction lifecycle of a document (the reference's `extraction_status`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DocState {
    /// Not a document, or nothing to extract.
    #[default]
    None = 0,
    /// Waiting for (fast) text extraction.
    Pending = 1,
    /// Text extracted; nothing deeper to do.
    FastComplete = 2,
    /// Text extracted, deep extraction (OCR, layout) queued.
    AwaitingDeep = 3,
    /// Deep extraction done.
    FullComplete = 4,
    /// Extraction failed (unreadable, unsupported, encrypted).
    Failed = 5,
}

impl DocState {
    pub fn from_u8(v: u8) -> DocState {
        match v {
            1 => DocState::Pending,
            2 => DocState::FastComplete,
            3 => DocState::AwaitingDeep,
            4 => DocState::FullComplete,
            5 => DocState::Failed,
            _ => DocState::None,
        }
    }

    /// The reference's spelling, `None` for rows without a status.
    pub fn as_str(self) -> Option<&'static str> {
        match self {
            DocState::None => None,
            DocState::Pending => Some("pending"),
            DocState::FastComplete => Some("fast_complete"),
            DocState::AwaitingDeep => Some("awaiting_deep"),
            DocState::FullComplete => Some("full_complete"),
            DocState::Failed => Some("failed"),
        }
    }

    /// Text is available for search.
    pub fn has_text(self) -> bool {
        matches!(self, DocState::FastComplete | DocState::AwaitingDeep | DocState::FullComplete)
    }
}

/// What an indexer did to a catalog row; the host turns these into
/// extraction, re-extraction and deletion work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// A new row (a folder, or a document to extract).
    Created(EntryId),
    /// A row is gone; its content and vectors must be dropped.
    Removed(EntryId),
    /// Renamed or moved; `doc_changed` when it became or stopped being a
    /// document.
    Renamed { id: EntryId, doc_changed: bool },
    /// Content or metadata changed (re-extract documents).
    Modified(EntryId),
}

/// File metadata as indexers deliver it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Meta {
    pub attrs: FileAttributes,
    /// FILETIME (100 ns ticks since 1601-01-01 UTC).
    pub mtime: u64,
    pub size: u64,
    pub fref: u64,
}

impl Meta {
    pub fn dir(mtime: u64, fref: u64) -> Meta {
        Meta { attrs: FileAttributes(FileAttributes::DIRECTORY), mtime, size: 0, fref }
    }

    pub fn file(mtime: u64, size: u64, fref: u64) -> Meta {
        Meta { attrs: FileAttributes(FileAttributes::ARCHIVE), mtime, size, fref }
    }
}

#[derive(Clone)]
pub struct Catalog {
    pub(crate) mask: Vec<u32>,
    pub(crate) parent: Vec<EntryId>,
    pub(crate) name_off: Vec<u32>,
    pub(crate) name_len: Vec<u16>,
    pub(crate) flags: Vec<u16>,
    pub(crate) attrs: Vec<u32>,
    pub(crate) mtime: Vec<u64>,
    pub(crate) size: Vec<u64>,
    pub(crate) fref: Vec<u64>,
    pub(crate) kind: Vec<u8>,
    pub(crate) state: Vec<u8>,
    pub(crate) names: Vec<u8>,
    pub(crate) free: Vec<EntryId>,
    /// Bytes of `names` no longer referenced (renames, deletions).
    pub(crate) dead_name_bytes: usize,
    /// Bit set of enabled [`FileType`]s (bit = type value).
    pub(crate) enabled: u32,
    /// Bumped by every change to the tree (rows added, removed, renamed or
    /// moved); not persisted.
    pub(crate) tree_epoch: u64,
}

/// Children of every directory at one moment ([`Catalog::child_index`]):
/// the table looks children up by scanning its parent column, so bulk
/// work over many directories reads them from here instead.
pub struct ChildIndex {
    start: Vec<u32>,
    ids: Vec<EntryId>,
    epoch: u64,
}

impl ChildIndex {
    /// Live children of `dir` when the index was built.
    pub fn children(&self, dir: EntryId) -> &[EntryId] {
        let d = dir as usize;
        match (self.start.get(d), self.start.get(d + 1)) {
            (Some(&a), Some(&b)) => &self.ids[a as usize..b as usize],
            _ => &[],
        }
    }

    /// The catalog's [`Catalog::tree_epoch`] the index matches.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Declare the index current again after tree changes known not to
    /// touch the children of the directories still to be read.
    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }
}

impl Default for Catalog {
    fn default() -> Self {
        Catalog {
            mask: Vec::new(),
            parent: Vec::new(),
            name_off: Vec::new(),
            name_len: Vec::new(),
            flags: Vec::new(),
            attrs: Vec::new(),
            mtime: Vec::new(),
            size: Vec::new(),
            fref: Vec::new(),
            kind: Vec::new(),
            state: Vec::new(),
            names: Vec::new(),
            free: Vec::new(),
            dead_name_bytes: 0,
            tree_epoch: 0,
            enabled: Policies::default().enabled_mask(),
        }
    }
}

impl Catalog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Slots in the table (live + deleted).
    #[inline]
    pub fn slots(&self) -> usize {
        self.mask.len()
    }

    /// Live rows.
    pub fn len(&self) -> usize {
        self.slots() - self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether a file of this name would be a document under the current
    /// policies (indexers use it to skip everything else).
    pub fn wants_file(&self, name: &str) -> bool {
        FileType::from_name(name).is_some_and(|t| self.enabled & (1 << t as u32) != 0)
    }

    /// Apply new type policies: re-evaluates the [`flag::DOC`] bit of every
    /// row. Returns the rows that became documents (they need extraction).
    pub fn set_policies(&mut self, p: &Policies) -> Vec<EntryId> {
        self.enabled = p.enabled_mask();
        let mut gained = Vec::new();
        for i in 0..self.slots() {
            let f = self.flags[i];
            if f & (flag::DELETED | flag::DIR) != 0 || self.kind[i] == 0 {
                continue;
            }
            let doc = self.enabled & (1 << self.kind[i]) != 0;
            let was = f & flag::DOC != 0;
            if doc != was {
                self.flags[i] = if doc { f | flag::DOC } else { f & !flag::DOC };
                self.mask[i] = if doc { name_mask(self.name(i as EntryId)) } else { 0 };
                if doc {
                    gained.push(i as EntryId);
                }
            }
        }
        gained
    }

    /// Add a root (volume or folder source); `path` is its full path.
    pub fn add_root(&mut self, path: &str, meta: Meta) -> EntryId {
        let path = path.trim_end_matches(['\\', '/']);
        let path = if path.is_empty() { "/" } else { path };
        let meta = Meta { attrs: FileAttributes(meta.attrs.0 | FileAttributes::DIRECTORY), ..meta };
        self.insert(NO_PARENT, path, meta, flag::ROOT)
    }

    /// Add a child row.
    pub fn push(&mut self, parent: EntryId, name: &str, meta: Meta) -> EntryId {
        debug_assert!(parent == NO_PARENT || (parent as usize) < self.slots());
        self.insert(parent, name, meta, 0)
    }

    fn classify(&self, name: &str, is_dir: bool) -> (u8, u16) {
        if is_dir {
            return (0, flag::DIR);
        }
        match FileType::from_name(name) {
            Some(t) => (t as u8, if self.enabled & (1 << t as u32) != 0 { flag::DOC } else { 0 }),
            None => (0, 0),
        }
    }

    fn insert(&mut self, parent: EntryId, name: &str, meta: Meta, extra: u16) -> EntryId {
        self.tree_epoch += 1;
        let name = truncate_name(name);
        let off = self.names.len() as u32;
        self.names.extend_from_slice(name.as_bytes());
        let (kind, kflags) = self.classify(name, meta.attrs.is_dir());
        let mut flags = extra | kflags;
        if name.is_ascii() {
            flags |= flag::ASCII;
        }
        let mask = if flags & flag::DOC != 0 { name_mask(name) } else { 0 };
        let state = if flags & flag::DOC != 0 { DocState::Pending } else { DocState::None } as u8;
        if let Some(id) = self.free.pop() {
            let i = id as usize;
            self.mask[i] = mask;
            self.parent[i] = parent;
            self.name_off[i] = off;
            self.name_len[i] = name.len() as u16;
            self.flags[i] = flags;
            self.attrs[i] = meta.attrs.0;
            self.mtime[i] = meta.mtime;
            self.size[i] = meta.size;
            self.fref[i] = meta.fref;
            self.kind[i] = kind;
            self.state[i] = state;
            id
        } else {
            let id = self.slots() as EntryId;
            self.mask.push(mask);
            self.parent.push(parent);
            self.name_off.push(off);
            self.name_len.push(name.len() as u16);
            self.flags.push(flags);
            self.attrs.push(meta.attrs.0);
            self.mtime.push(meta.mtime);
            self.size.push(meta.size);
            self.fref.push(meta.fref);
            self.kind.push(kind);
            self.state.push(state);
            id
        }
    }

    /// Delete a row. Children must be removed by the caller (change
    /// journals report per-entry deletions; see [`Catalog::remove_tree`]).
    pub fn remove(&mut self, id: EntryId) {
        let i = id as usize;
        if self.flags[i] & flag::DELETED != 0 {
            return;
        }
        self.tree_epoch += 1;
        self.dead_name_bytes += self.name_len[i] as usize;
        self.flags[i] = flag::DELETED;
        self.mask[i] = 0;
        self.parent[i] = NO_PARENT;
        self.name_len[i] = 0;
        self.kind[i] = 0;
        self.state[i] = 0;
        self.free.push(id);
    }

    /// Delete a row and everything below it; returns the removed rows.
    pub fn remove_tree(&mut self, id: EntryId) -> Vec<EntryId> {
        let mut removed: Vec<EntryId> = (0..self.slots() as EntryId)
            .filter(|&r| r != id && self.is_live(r) && self.is_within(r, id))
            .collect();
        removed.push(id);
        for &r in &removed {
            self.remove(r);
        }
        removed
    }

    /// Rename and/or move a row. Returns true when its document status
    /// changed (the caller then extracts or drops its content).
    pub fn rename(&mut self, id: EntryId, new_parent: EntryId, new_name: &str) -> bool {
        self.tree_epoch += 1;
        let i = id as usize;
        let new_name = truncate_name(new_name);
        let mut changed = false;
        if self.name(id) != new_name {
            self.dead_name_bytes += self.name_len[i] as usize;
            self.name_off[i] = self.names.len() as u32;
            self.names.extend_from_slice(new_name.as_bytes());
            self.name_len[i] = new_name.len() as u16;
            let was_doc = self.flags[i] & flag::DOC != 0;
            let (kind, kflags) = self.classify(new_name, self.flags[i] & flag::DIR != 0);
            let keep = self.flags[i] & !(flag::ASCII | flag::DOC);
            self.flags[i] = keep | kflags | if new_name.is_ascii() { flag::ASCII } else { 0 };
            self.kind[i] = kind;
            let is_doc = kflags & flag::DOC != 0;
            self.mask[i] = if is_doc { name_mask(new_name) } else { 0 };
            if is_doc != was_doc {
                self.state[i] = if is_doc { DocState::Pending } else { DocState::None } as u8;
                changed = true;
            }
        }
        self.parent[i] = new_parent;
        changed
    }

    /// Re-parent a row without touching its name.
    pub fn set_parent(&mut self, id: EntryId, parent: EntryId) {
        self.tree_epoch += 1;
        self.parent[id as usize] = parent;
    }

    /// A counter bumped by every change to the tree (see [`ChildIndex`]).
    pub fn tree_epoch(&self) -> u64 {
        self.tree_epoch
    }

    /// The children of every directory, built in one pass (counting
    /// sort over the parent column; ids ascending, as
    /// [`children`](Self::children) lists them).
    pub fn child_index(&self) -> ChildIndex {
        let n = self.slots();
        let mut start = vec![0u32; n + 2];
        for (i, &p) in self.parent.iter().enumerate() {
            if p != NO_PARENT && (p as usize) < n && self.flags[i] & flag::DELETED == 0 {
                start[p as usize + 2] += 1;
            }
        }
        for d in 2..start.len() {
            start[d] += start[d - 1];
        }
        let mut ids = vec![0 as EntryId; start[n + 1] as usize];
        for (i, &p) in self.parent.iter().enumerate() {
            if p != NO_PARENT && (p as usize) < n && self.flags[i] & flag::DELETED == 0 {
                let at = &mut start[p as usize + 1];
                ids[*at as usize] = i as EntryId;
                *at += 1;
            }
        }
        start.pop();
        ChildIndex { start, ids, epoch: self.tree_epoch }
    }

    /// Update metadata. Returns true when the content may have changed
    /// (size or modification time differ) for a document.
    pub fn set_meta(&mut self, id: EntryId, meta: Meta) -> bool {
        let i = id as usize;
        let changed = self.mtime[i] != meta.mtime || self.size[i] != meta.size;
        self.attrs[i] = meta.attrs.0;
        self.mtime[i] = meta.mtime;
        self.size[i] = meta.size;
        if meta.fref != 0 {
            self.fref[i] = meta.fref;
        }
        let dir = if meta.attrs.is_dir() { flag::DIR } else { 0 };
        self.flags[i] = (self.flags[i] & !flag::DIR) | dir;
        changed && self.flags[i] & flag::DOC != 0
    }

    #[inline]
    pub fn is_live(&self, id: EntryId) -> bool {
        self.flags[id as usize] & flag::DELETED == 0
    }

    #[inline]
    pub fn name(&self, id: EntryId) -> &str {
        let i = id as usize;
        let off = self.name_off[i] as usize;
        let bytes = &self.names[off..off + self.name_len[i] as usize];
        // SAFETY: only `&str` slices are ever appended to `names`, and every
        // (offset, len) pair points at the start/end of one such slice
        // (checked by `validate` for loaded snapshots).
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }

    #[inline]
    pub fn parent(&self, id: EntryId) -> EntryId {
        self.parent[id as usize]
    }

    #[inline]
    pub fn mask(&self, id: EntryId) -> u32 {
        self.mask[id as usize]
    }

    #[inline]
    pub fn masks(&self) -> &[u32] {
        &self.mask
    }

    #[inline]
    pub fn flags(&self, id: EntryId) -> u16 {
        self.flags[id as usize]
    }

    #[inline]
    pub fn is_dir(&self, id: EntryId) -> bool {
        self.flags[id as usize] & flag::DIR != 0
    }

    #[inline]
    pub fn is_root(&self, id: EntryId) -> bool {
        self.flags[id as usize] & flag::ROOT != 0
    }

    /// A searchable document (live, enabled type, not hidden).
    #[inline]
    pub fn is_doc(&self, id: EntryId) -> bool {
        self.flags[id as usize] & (flag::DOC | flag::DELETED | flag::HIDDEN) == flag::DOC
    }

    pub fn set_hidden(&mut self, id: EntryId, hidden: bool) {
        let f = &mut self.flags[id as usize];
        *f = if hidden { *f | flag::HIDDEN } else { *f & !flag::HIDDEN };
    }

    #[inline]
    pub fn attrs(&self, id: EntryId) -> FileAttributes {
        FileAttributes(self.attrs[id as usize])
    }

    /// Modification time as FILETIME.
    #[inline]
    pub fn mtime(&self, id: EntryId) -> u64 {
        self.mtime[id as usize]
    }

    #[inline]
    pub fn size(&self, id: EntryId) -> u64 {
        self.size[id as usize]
    }

    #[inline]
    pub fn file_ref(&self, id: EntryId) -> FileRef {
        FileRef(self.fref[id as usize])
    }

    #[inline]
    pub fn kind(&self, id: EntryId) -> Option<FileType> {
        FileType::from_u8(self.kind[id as usize])
    }

    #[inline]
    pub fn state(&self, id: EntryId) -> DocState {
        DocState::from_u8(self.state[id as usize])
    }

    pub fn set_state(&mut self, id: EntryId, s: DocState) {
        self.state[id as usize] = s as u8;
    }

    /// The reference's `doc_type`: `file:<ext>` or `fs:folder`.
    pub fn doc_type(&self, id: EntryId) -> String {
        if self.is_dir(id) {
            return "fs:folder".into();
        }
        gy_core::DocType::for_file_name(self.name(id)).to_string()
    }

    /// Ids of live rows.
    pub fn live_ids(&self) -> impl Iterator<Item = EntryId> + '_ {
        (0..self.slots() as EntryId).filter(|&id| self.is_live(id))
    }

    /// Ids of searchable documents.
    pub fn doc_ids(&self) -> impl Iterator<Item = EntryId> + '_ {
        (0..self.slots() as EntryId).filter(|&id| self.is_doc(id))
    }

    /// Root rows.
    pub fn roots(&self) -> impl Iterator<Item = EntryId> + '_ {
        self.live_ids().filter(|&id| self.is_root(id))
    }

    /// The root a row belongs to.
    pub fn root_of(&self, id: EntryId) -> EntryId {
        let mut cur = id;
        let mut guard = 0;
        while self.parent(cur) != NO_PARENT && guard < 256 {
            cur = self.parent(cur);
            guard += 1;
        }
        cur
    }

    /// Full path of a row.
    pub fn path(&self, id: EntryId) -> String {
        let mut s = String::new();
        self.path_into(id, &mut s);
        s
    }

    /// Write the full path of `id` into `out` (cleared first).
    pub fn path_into(&self, id: EntryId, out: &mut String) {
        out.clear();
        let mut chain = [0 as EntryId; 256];
        let mut depth = 0;
        let mut cur = id;
        while cur != NO_PARENT && depth < chain.len() {
            chain[depth] = cur;
            depth += 1;
            cur = self.parent(cur);
        }
        for (i, &e) in chain[..depth].iter().rev().enumerate() {
            if i > 0 && !out.ends_with(['/', '\\']) {
                out.push(SEP);
            }
            out.push_str(self.name(e));
        }
    }

    /// Whether `ancestor` is `id` or one of its ancestors.
    #[inline]
    pub fn is_within(&self, id: EntryId, ancestor: EntryId) -> bool {
        let mut cur = id;
        let mut guard = 0;
        while cur != NO_PARENT && guard < 256 {
            if cur == ancestor {
                return true;
            }
            cur = self.parent(cur);
            guard += 1;
        }
        false
    }

    /// Live children of `dir` (linear scan of the parent column).
    pub fn children(&self, dir: EntryId) -> Vec<EntryId> {
        self.parent
            .iter()
            .enumerate()
            .filter(|&(i, &p)| p == dir && self.flags[i] & flag::DELETED == 0)
            .map(|(i, _)| i as EntryId)
            .collect()
    }

    /// Child of `dir` named `name` (case-insensitive), if any.
    pub fn child(&self, dir: EntryId, name: &str) -> Option<EntryId> {
        self.parent
            .iter()
            .enumerate()
            .find(|&(i, &p)| p == dir && self.flags[i] & flag::DELETED == 0 && eq_name(self.name(i as EntryId), name))
            .map(|(i, _)| i as EntryId)
    }

    /// Resolve a full path (case-insensitive; linear in the table size —
    /// for setup and lookups, not per-keystroke work).
    pub fn find_path(&self, path: &str) -> Option<EntryId> {
        let path = path.trim_end_matches(['\\', '/']);
        let root = self
            .roots()
            .filter(|&r| starts_with_path(path, self.name(r)))
            .max_by_key(|&r| self.name(r).len())?;
        let rest = path[self.name(root).len()..].trim_start_matches(['\\', '/']);
        let mut cur = root;
        for comp in rest.split(['\\', '/']).filter(|c| !c.is_empty()) {
            cur = self.child(cur, comp)?;
        }
        Some(cur)
    }

    /// Row of a file reference below `root` (linear; hosts keep a map).
    pub fn find_ref(&self, root: EntryId, fref: FileRef) -> Option<EntryId> {
        (0..self.slots() as EntryId).find(|&i| self.fref[i as usize] == fref.0 && self.is_live(i) && self.is_within(i, root))
    }

    /// Heap bytes held by the table.
    pub fn memory_bytes(&self) -> usize {
        self.mask.capacity() * 4
            + self.parent.capacity() * 4
            + self.name_off.capacity() * 4
            + self.name_len.capacity() * 2
            + self.flags.capacity() * 2
            + self.attrs.capacity() * 4
            + self.mtime.capacity() * 8
            + self.size.capacity() * 8
            + self.fref.capacity() * 8
            + self.kind.capacity()
            + self.state.capacity()
            + self.names.capacity()
            + self.free.capacity() * 4
    }

    /// Recompute the prefilter masks (all documents, or only non-ASCII
    /// names, whose masks depend on the pinyin table).
    pub fn recompute_masks(&mut self, include_ascii: bool) {
        for i in 0..self.slots() {
            let f = self.flags[i];
            if f & flag::DOC == 0 || f & flag::DELETED != 0 || (!include_ascii && f & flag::ASCII != 0) {
                continue;
            }
            self.mask[i] = name_mask(self.name(i as EntryId));
        }
    }

    /// Rewrite the name arena without dead bytes when it pays off.
    pub fn compact_names(&mut self) {
        if self.dead_name_bytes < self.names.len() / 4 {
            return;
        }
        let mut names = Vec::with_capacity(self.names.len() - self.dead_name_bytes);
        for i in 0..self.slots() {
            let off = self.name_off[i] as usize;
            let len = self.name_len[i] as usize;
            self.name_off[i] = names.len() as u32;
            names.extend_from_slice(&self.names[off..off + len]);
        }
        self.names = names;
        self.dead_name_bytes = 0;
    }

    /// Release excess capacity after a bulk build.
    pub fn shrink_to_fit(&mut self) {
        self.mask.shrink_to_fit();
        self.parent.shrink_to_fit();
        self.name_off.shrink_to_fit();
        self.name_len.shrink_to_fit();
        self.flags.shrink_to_fit();
        self.attrs.shrink_to_fit();
        self.mtime.shrink_to_fit();
        self.size.shrink_to_fit();
        self.fref.shrink_to_fit();
        self.kind.shrink_to_fit();
        self.state.shrink_to_fit();
        self.names.shrink_to_fit();
        self.free.shrink_to_fit();
    }
}

/// Windows file names compare case-insensitively.
fn eq_name(a: &str, b: &str) -> bool {
    a.len() == b.len() && (a.eq_ignore_ascii_case(b) || a.to_lowercase() == b.to_lowercase())
}

fn starts_with_path(path: &str, prefix: &str) -> bool {
    if prefix == "/" {
        return path.starts_with('/');
    }
    path.len() >= prefix.len()
        && path.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        && (path.len() == prefix.len() || matches!(path.as_bytes()[prefix.len()], b'\\' | b'/'))
}

/// Names longer than `u16::MAX` bytes cannot exist on NTFS; clamp anyway.
fn truncate_name(name: &str) -> &str {
    if name.len() <= u16::MAX as usize {
        return name;
    }
    let mut end = u16::MAX as usize;
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    &name[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (Catalog, EntryId, EntryId, EntryId) {
        let mut t = Catalog::new();
        let root = t.add_root("C:", Meta::dir(0, 5));
        let users = t.push(root, "Users", Meta::dir(1, 0x10_0000_0000_0040));
        let file = t.push(users, "报告.docx", Meta::file(2, 100, 0x17_0000_0003_d4ab));
        (t, root, users, file)
    }

    #[test]
    fn paths_lookup_and_docs() {
        let (t, root, users, file) = sample();
        assert_eq!(t.path(file), format!("C:{SEP}Users{SEP}报告.docx"));
        assert_eq!(t.find_path("c:\\users"), Some(users));
        assert_eq!(t.find_path("C:/Users/报告.docx"), Some(file));
        assert!(t.is_within(file, root));
        assert!(t.is_dir(users) && !t.is_dir(file));
        assert!(t.is_doc(file) && !t.is_doc(users));
        assert_eq!(t.kind(file), Some(FileType::Word));
        assert_eq!(t.state(file), DocState::Pending);
        assert_eq!(t.file_ref(file).to_string(), "1700000003d4ab");
        assert_eq!(t.doc_type(file), "file:docx");
        assert_eq!(t.doc_type(users), "fs:folder");
        assert_eq!(t.find_ref(root, FileRef(0x17_0000_0003_d4ab)), Some(file));
        assert_eq!(t.root_of(file), root);
        assert!(t.wants_file("a.PDF") && !t.wants_file("a.rs"));
    }

    #[test]
    fn rename_changes_doc_status() {
        let (mut t, root, users, file) = sample();
        assert!(t.rename(file, root, "moved.tmp"));
        assert!(!t.is_doc(file) && t.mask(file) == 0 && t.state(file) == DocState::None);
        assert!(t.rename(file, users, "back.md"));
        assert!(t.is_doc(file) && t.state(file) == DocState::Pending);
        assert!(!t.rename(file, root, "other.md"));
        assert_eq!(t.path(file), format!("C:{SEP}other.md"));
        assert!(t.set_meta(file, Meta::file(9, 100, 0)));
        assert!(!t.set_meta(file, Meta::file(9, 100, 0)));
    }

    #[test]
    fn remove_tree_and_reuse() {
        let (mut t, root, users, file) = sample();
        let removed = t.remove_tree(users);
        assert_eq!(removed.len(), 2);
        assert!(!t.is_live(file));
        assert_eq!(t.len(), 1);
        let again = t.push(root, "Again", Meta::dir(3, 0));
        assert!(again == users || again == file, "freed slot is reused");
        t.compact_names();
        assert_eq!(t.name(again), "Again");
    }

    #[test]
    fn child_index_matches_children() {
        let (mut t, root, users, file) = sample();
        let extra = t.push(users, "extra.md", Meta::file(1, 2, 3));
        let e0 = t.tree_epoch();
        let ix = t.child_index();
        assert_eq!(ix.epoch(), e0);
        for d in [root, users, file, extra] {
            assert_eq!(ix.children(d), t.children(d).as_slice(), "dir {d}");
        }
        assert!(ix.children(999).is_empty());
        // Tree changes move the epoch on; metadata changes do not.
        t.set_meta(file, Meta::file(9, 9, 9));
        assert_eq!(t.tree_epoch(), e0);
        t.remove(extra);
        assert_ne!(t.tree_epoch(), e0);
        assert_eq!(t.child_index().children(users), t.children(users).as_slice());
    }

    #[test]
    fn policies_toggle_docs() {
        let (mut t, _, _, file) = sample();
        let mut p = Policies::default();
        p.set(FileType::Word, Some(false), None, None);
        assert!(t.set_policies(&p).is_empty());
        assert!(!t.is_doc(file));
        let gained = t.set_policies(&Policies::default());
        assert_eq!(gained, vec![file]);
        assert!(t.is_doc(file) && t.mask(file) != 0);
        t.set_hidden(file, true);
        assert!(!t.is_doc(file));
    }
}
