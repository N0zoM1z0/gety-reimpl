//! NTFS volume sources (Windows): a whole drive indexed from its Master
//! File Table and kept current from the USN change journal, the way the
//! reference's `ntfs` connector works. Volume handles come from an
//! elevated process or the `gy-service` broker; without either the source
//! falls back to a folder walk with a watcher (the reference refuses the
//! connector instead).
//!
//! The journal position is saved next to the catalog snapshot
//! (`<data>/<source id>.gyvol`); after a restart the journal is replayed
//! from there, or the volume is rebuilt when the journal was reset.

use crate::engine::{Engine, SourceConfig, log};
use gy_catalog::{Catalog, Change, EntryId, Filter, Meta, NO_PARENT};
use gy_ntfs::mft::MftReader;
use gy_ntfs::volume::{ApplyStats, VolumeBuilder, VolumeIndex};
use std::path::PathBuf;
use std::sync::atomic::Ordering;

fn state_path(e: &Engine, s: &SourceConfig) -> PathBuf {
    e.paths.data.join(format!("{}.gyvol", s.id))
}

fn letter_of(s: &SourceConfig) -> Option<char> {
    let c = s.path.chars().next()?.to_ascii_uppercase();
    (c.is_ascii_alphabetic() && s.path[1..].trim_end_matches(['\\', '/']) == ":").then_some(c)
}

/// Remove rows the filter excludes (top-down, memoised); returns them.
fn prune(cat: &mut Catalog, root: EntryId, filter: &Filter) -> Vec<EntryId> {
    let n = cat.slots();
    // 0 unknown, 1 kept, 2 excluded
    let mut state = vec![0u8; n];
    let mut removed = Vec::new();
    let ids: Vec<EntryId> = cat.live_ids().filter(|&i| i != root && cat.is_within(i, root)).collect();
    for id in ids {
        let mut chain = Vec::new();
        let mut cur = id;
        while cur != NO_PARENT && cur != root && state[cur as usize] == 0 {
            chain.push(cur);
            cur = cat.parent(cur);
        }
        let mut excluded = cur != NO_PARENT && cur != root && state[cur as usize] == 2;
        for &c in chain.iter().rev() {
            if !excluded {
                let path = cat.path(c);
                excluded = filter.excludes(&path, cat.name(c), cat.attrs(c), cat.is_dir(c));
            }
            state[c as usize] = if excluded { 2 } else { 1 };
        }
    }
    for (i, s) in state.iter().enumerate() {
        if *s == 2 && cat.is_live(i as EntryId) {
            cat.remove(i as EntryId);
            removed.push(i as EntryId);
        }
    }
    removed
}

impl Engine {
    /// Index a volume source from its MFT. `false` when the volume cannot
    /// be opened (the caller falls back to a folder walk).
    pub(crate) fn build_volume(&self, s: &SourceConfig) -> bool {
        let Some(letter) = letter_of(s) else { return false };
        let file = match gy_ntfs::win::open_volume(letter) {
            Ok(f) => f,
            Err(e) => {
                self.error(&format!("connector:{}", s.id), format!("no access to volume {letter}: ({e}); indexing it as a folder instead. Install gy-service or run elevated for the fast path."));
                return false;
            }
        };
        let t = std::time::Instant::now();
        // Resume from the saved journal position when possible.
        if let Ok(mut vi) = VolumeIndex::load(&state_path(self, s))
            && self.source_root(s).is_some()
            && let Ok(j) = gy_ntfs::win::query_journal(&file)
            && j.journal_id == vi.journal_id
            && j.first_usn <= vi.next_usn
        {
            let filter = self.filter_for(&s.path);
            let mut buf = vec![0u8; 256 << 10];
            loop {
                let Ok((next, recs)) = gy_ntfs::win::read_journal(&file, vi.journal_id, vi.next_usn, false, &mut buf) else { break };
                if recs.is_empty() {
                    break;
                }
                self.apply_journal(&mut vi, &recs, &filter);
                vi.next_usn = vi.next_usn.max(next);
            }
            log(&format!("volume {letter}: resumed from the journal in {:.1?}", t.elapsed()));
            self.spawn_tail(s.clone(), vi, file);
            return true;
        }
        let Ok(j) = gy_ntfs::win::query_journal(&file) else { return false };
        let Ok(mut reader) = MftReader::open(&file) else { return false };
        let filter = Filter::new(self.settings.filter_settings()).for_root(&format!("{letter}:\\"));
        let (vi, docs) = {
            let mut cat = self.catalog.write().unwrap();
            if let Some(old) = gy_fs::find_root(&cat, std::path::Path::new(&s.path)) {
                cat.remove_tree(old);
            }
            let mut b = VolumeBuilder::new(&mut cat, &format!("{letter}:"));
            if reader.for_each(|e| b.add(e)).is_err() {
                return false;
            }
            let mut vi = b.finish();
            vi.journal_id = j.journal_id;
            vi.next_usn = j.next_usn;
            prune(&mut cat, vi.root, &filter);
            let docs: Vec<EntryId> = cat.doc_ids().filter(|&d| cat.is_within(d, vi.root)).collect();
            (vi, docs)
        };
        log(&format!("volume {letter}: {} documents from the MFT in {:.1?}", docs.len(), t.elapsed()));
        self.apply(&docs.into_iter().map(Change::Created).collect::<Vec<_>>());
        let _ = vi.save(&state_path(self, s));
        self.spawn_tail(s.clone(), vi, file);
        true
    }

    /// Apply journal records, keeping the filter's exclusions and refreshing
    /// sizes (the journal has none).
    fn apply_journal(&self, vi: &mut VolumeIndex, recs: &[gy_ntfs::usn::UsnRecord], filter: &Filter) {
        let mut stats = ApplyStats::default();
        let mut changes = Vec::new();
        {
            let mut cat = self.catalog.write().unwrap();
            for r in recs {
                let Some(c) = vi.apply(&mut cat, r, &mut stats) else { continue };
                if let Change::Created(id) | Change::Modified(id) | Change::Renamed { id, .. } = c {
                    let path = cat.path(id);
                    if filter.excludes(&path, cat.name(id), cat.attrs(id), cat.is_dir(id)) {
                        changes.extend(cat.remove_tree(id).into_iter().map(Change::Removed));
                        continue;
                    }
                    if !cat.is_dir(id)
                        && let Ok(m) = gy_fs::stat(std::path::Path::new(&path))
                    {
                        let fref = cat.file_ref(id).0;
                        cat.set_meta(id, Meta { fref, ..m });
                    }
                }
                changes.push(c);
            }
        }
        self.apply(&changes);
    }

    fn spawn_tail(&self, s: SourceConfig, mut vi: VolumeIndex, file: std::fs::File) {
        self.journaled.lock().unwrap().insert(s.id.clone());
        let weak = self.me.clone();
        let state = state_path(self, &s);
        std::thread::Builder::new()
            .name(format!("gy-usn-{}", s.id))
            .spawn(move || {
                let mut buf = vec![0u8; 256 << 10];
                let mut last_save = std::time::Instant::now();
                loop {
                    let Some(e) = weak.upgrade() else { return };
                    if e.stopping.load(Ordering::SeqCst) {
                        let _ = vi.save(&state);
                        return;
                    }
                    let filter = e.filter_for(&s.path);
                    drop(e);
                    // Blocks until changes arrive (or a short timeout inside the API).
                    match gy_ntfs::win::read_journal(&file, vi.journal_id, vi.next_usn, true, &mut buf) {
                        Ok((next, recs)) => {
                            let Some(e) = weak.upgrade() else { return };
                            e.apply_journal(&mut vi, &recs, &filter);
                            vi.next_usn = vi.next_usn.max(next);
                            if last_save.elapsed() > std::time::Duration::from_secs(60) {
                                let _ = vi.save(&state);
                                last_save = std::time::Instant::now();
                            }
                        }
                        Err(err) => {
                            log(&format!("journal of {} failed: {err}", s.path));
                            std::thread::sleep(std::time::Duration::from_secs(10));
                        }
                    }
                }
            })
            .ok();
    }
}
