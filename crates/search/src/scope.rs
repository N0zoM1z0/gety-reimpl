//! Result scope: which documents a search may return.
//!
//! Mirrors the reference's search filters: sources (connectors), file
//! extensions, folders, an update-time range and, for workspaces, the
//! combination of those. Every retrieval path applies the same scope, so
//! fusion never sees an out-of-scope document.

use gy_catalog::{Catalog, EntryId};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scope {
    /// Root rows of the allowed sources (empty = all).
    pub roots: Vec<EntryId>,
    /// Lower-case extensions without the dot (empty = any).
    pub extensions: Vec<String>,
    /// Folder rows; a document must be below one of them (empty = anywhere).
    pub folders: Vec<EntryId>,
    /// Inclusive FILETIME range on the update time.
    pub updated: Option<(u64, u64)>,
    /// Set when a requested folder does not resolve: nothing matches.
    pub empty: bool,
}

impl Scope {
    pub fn all() -> Scope {
        Scope::default()
    }

    pub fn is_unrestricted(&self) -> bool {
        !self.empty && self.roots.is_empty() && self.extensions.is_empty() && self.folders.is_empty() && self.updated.is_none()
    }

    /// Whether document `id` is in scope (the caller checked `is_doc`).
    pub fn admits(&self, cat: &Catalog, id: EntryId) -> bool {
        if self.empty {
            return false;
        }
        if let Some((from, to)) = self.updated {
            let t = cat.mtime(id);
            if t < from || t > to {
                return false;
            }
        }
        if !self.extensions.is_empty() {
            let name = cat.name(id);
            let ext = name.rfind('.').map(|i| &name[i + 1..]).unwrap_or("");
            if !self.extensions.iter().any(|e| e.eq_ignore_ascii_case(ext)) {
                return false;
            }
        }
        if !self.roots.is_empty() && !self.roots.contains(&cat.root_of(id)) {
            return false;
        }
        if !self.folders.is_empty() && !self.folders.iter().any(|&f| cat.is_within(id, f)) {
            return false;
        }
        true
    }
}
