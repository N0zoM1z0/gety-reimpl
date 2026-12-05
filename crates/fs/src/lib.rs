//! File-system sources: directory enumeration with file references, the
//! initial walk of a folder into the [`Catalog`], incremental
//! re-synchronisation of single directories, and change watchers.
//!
//! * [`read_dir`] lists one directory with metadata and the file reference
//!   of every entry, in one system call per buffer on Windows
//!   (`GetFileInformationByHandleEx(FileIdBothDirectoryInfo)`) and through
//!   `readdir` + `lstat` elsewhere (the inode is the reference).
//! * [`scan`] walks a folder source: folders and documents (files whose
//!   type is enabled) go into the catalog, everything the [`Filter`]
//!   excludes is skipped with its subtree, symlinks and junctions are not
//!   followed.
//! * [`sync_dir`] compares one directory with the catalog and reports the
//!   differences as [`Change`]s; watchers only say *which* directories
//!   changed, so every platform shares this logic.
//! * [`watch::Watcher`] reports changed directories: `ReadDirectoryChangesW`
//!   on Windows, inotify on Linux, periodic rescans elsewhere.

pub mod watch;

use gy_catalog::{Catalog, Change, EntryId, Filter, Meta, NO_PARENT};
use gy_core::FileAttributes;
use std::io;
use std::path::{Path, PathBuf};

/// One directory entry with what the catalog stores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub name: String,
    pub meta: Meta,
}

impl DirEntry {
    pub fn is_dir(&self) -> bool {
        self.meta.attrs.is_dir()
    }

    /// Symlink, junction or other reparse point (never descended).
    pub fn is_link(&self) -> bool {
        self.meta.attrs.intersects(FileAttributes::REPARSE_POINT)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScanStats {
    pub docs: u64,
    pub dirs: u64,
    /// Entries skipped by the filter (subtrees count once).
    pub excluded: u64,
    /// Files that are not documents.
    pub ignored: u64,
    /// Directories that could not be read (permissions, races).
    pub errors: u64,
}

/// Metadata of a path itself (roots, single files).
pub fn stat(path: &Path) -> io::Result<Meta> {
    sys::stat(path)
}

/// List one directory.
pub fn read_dir(path: &Path) -> io::Result<Vec<DirEntry>> {
    sys::read_dir(path)
}

/// Walk `root` into `cat` under a new root row; returns the root and stats.
pub fn scan(cat: &mut Catalog, root: &Path, filter: &Filter) -> io::Result<(EntryId, ScanStats)> {
    let meta = stat(root)?;
    if !meta.attrs.is_dir() {
        return Err(io::Error::new(io::ErrorKind::NotADirectory, "a folder source must be a directory"));
    }
    let root_id = cat.add_root(&root.to_string_lossy(), meta);
    let mut stats = ScanStats::default();
    let filter = filter.for_root(&root.to_string_lossy());
    walk_into(cat, root_id, root.to_path_buf(), &filter, &mut stats, &mut |_| {});
    Ok((root_id, stats))
}

/// Walk the directory `path` (row `dir`) and everything below it, adding
/// rows; `created` sees every new row.
fn walk_into(cat: &mut Catalog, dir: EntryId, path: PathBuf, filter: &Filter, stats: &mut ScanStats, created: &mut dyn FnMut(EntryId)) {
    let mut stack = vec![(dir, path)];
    while let Some((dir_id, dir_path)) = stack.pop() {
        let entries = match read_dir(&dir_path) {
            Ok(e) => e,
            Err(_) => {
                stats.errors += 1;
                continue;
            }
        };
        for e in entries {
            let child_path = dir_path.join(&e.name);
            if filter.excludes(&child_path.to_string_lossy(), &e.name, e.meta.attrs, e.is_dir()) {
                stats.excluded += 1;
                continue;
            }
            if e.is_dir() {
                let id = cat.push(dir_id, &e.name, e.meta);
                created(id);
                stats.dirs += 1;
                if !e.is_link() {
                    stack.push((id, child_path));
                }
            } else if cat.wants_file(&e.name) {
                let id = cat.push(dir_id, &e.name, e.meta);
                created(id);
                stats.docs += 1;
            } else {
                stats.ignored += 1;
            }
        }
    }
}

/// Directories with more children than this match names through a map.
const SMALL_DIR: usize = 32;

/// Bring the children of directory row `dir` (at `path`) in line with the
/// disk. `filter` should be the source's [`Filter::for_root`] view. New subdirectories are walked completely; vanished ones are
/// removed with their subtree. A file whose reference reappears under a
/// new name in the same directory is reported as renamed.
pub fn sync_dir(cat: &mut Catalog, dir: EntryId, path: &Path, filter: &Filter) -> Vec<Change> {
    let existing = cat.children(dir);
    sync_dir_with(cat, dir, path, filter, existing)
}

/// [`sync_dir`] with the live children of `dir` already known (from a
/// [`gy_catalog::ChildIndex`] when many directories are synced: the
/// table finds children by scanning every row).
pub fn sync_dir_with(cat: &mut Catalog, dir: EntryId, path: &Path, filter: &Filter, existing: Vec<EntryId>) -> Vec<Change> {
    let mut changes = Vec::new();
    let disk = match read_dir(path) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if !cat.is_root(dir) && cat.is_live(dir) {
                for id in cat.remove_tree(dir) {
                    changes.push(Change::Removed(id));
                }
            }
            return changes;
        }
        Err(_) => return changes,
    };
    let wanted: Vec<DirEntry> = disk
        .into_iter()
        .filter(|e| {
            let p = path.join(&e.name);
            !filter.excludes(&p.to_string_lossy(), &e.name, e.meta.attrs, e.is_dir()) && (e.is_dir() || cat.wants_file(&e.name))
        })
        .collect();
    let mut matched = vec![false; existing.len()];
    let mut fresh = Vec::new();
    // Large directories look existing children up by lower-cased name
    // (comparing every entry with every child is quadratic); `eq_name`
    // implies equal lower-cased names, and the first match in row order
    // wins either way.
    let by_lower: Option<std::collections::HashMap<String, Vec<usize>>> = (existing.len() > SMALL_DIR).then(|| {
        let mut m: std::collections::HashMap<String, Vec<usize>> = std::collections::HashMap::with_capacity(existing.len());
        for (i, &id) in existing.iter().enumerate() {
            m.entry(cat.name(id).to_lowercase()).or_default().push(i);
        }
        m
    });
    for e in &wanted {
        let same = |i: usize| eq_name(cat.name(existing[i]), &e.name) && cat.is_dir(existing[i]) == e.is_dir();
        let by_name = match &by_lower {
            Some(m) => m.get(&e.name.to_lowercase()).and_then(|c| c.iter().copied().find(|&i| same(i))),
            None => (0..existing.len()).find(|&i| same(i)),
        };
        match by_name {
            Some(i) => {
                matched[i] = true;
                let id = existing[i];
                if cat.set_meta(id, e.meta) {
                    changes.push(Change::Modified(id));
                }
            }
            None => fresh.push(e),
        }
    }
    // Unmatched children by file reference, for renames.
    let by_ref: std::collections::HashMap<u64, Vec<usize>> = if fresh.is_empty() {
        Default::default()
    } else {
        let mut m: std::collections::HashMap<u64, Vec<usize>> = Default::default();
        for (i, &id) in existing.iter().enumerate() {
            if !matched[i] && cat.file_ref(id).0 != 0 {
                m.entry(cat.file_ref(id).0).or_default().push(i);
            }
        }
        m
    };
    for e in fresh {
        // Same file reference under an unmatched old name: a rename in place.
        // (Same kind only: Unix reuses inodes of deleted files at once.)
        let renamed = by_ref
            .get(&e.meta.fref)
            .filter(|_| e.meta.fref != 0)
            .and_then(|c| c.iter().copied().find(|&i| !matched[i] && cat.is_dir(existing[i]) == e.is_dir()))
            .map(|i| (i, existing[i]));
        if let Some((i, id)) = renamed {
            matched[i] = true;
            let doc_changed = cat.rename(id, dir, &e.name);
            let modified = cat.set_meta(id, e.meta);
            changes.push(Change::Renamed { id, doc_changed });
            if modified && !doc_changed {
                changes.push(Change::Modified(id));
            }
            continue;
        }
        let id = cat.push(dir, &e.name, e.meta);
        changes.push(Change::Created(id));
        if e.is_dir() && !e.is_link() {
            let mut stats = ScanStats::default();
            walk_into(cat, id, path.join(&e.name), filter, &mut stats, &mut |c| changes.push(Change::Created(c)));
        }
    }
    for (i, &id) in existing.iter().enumerate() {
        if !matched[i] && cat.is_live(id) {
            for r in cat.remove_tree(id) {
                changes.push(Change::Removed(r));
            }
        }
    }
    changes
}

/// Re-synchronise the directory at `path` if it belongs to a known root;
/// creates missing intermediate folders. Returns no changes for paths
/// outside every root.
pub fn sync_path(cat: &mut Catalog, path: &Path, filter: &Filter) -> Vec<Change> {
    let text = path.to_string_lossy();
    if let Some(id) = cat.find_path(&text) {
        if cat.is_dir(id) {
            return sync_dir(cat, id, path, filter);
        }
        return path.parent().map(|p| sync_path(cat, p, filter)).unwrap_or_default();
    }
    // Unknown directory: sync the nearest known ancestor, which walks the
    // new part of the tree.
    let mut cur = path.parent();
    while let Some(p) = cur {
        if let Some(id) = cat.find_path(&p.to_string_lossy())
            && cat.is_dir(id)
        {
            return sync_dir(cat, id, p, filter);
        }
        cur = p.parent();
    }
    Vec::new()
}

/// Root row of a folder source with this path.
pub fn find_root(cat: &Catalog, path: &Path) -> Option<EntryId> {
    let text = path.to_string_lossy();
    let text = text.trim_end_matches(['\\', '/']);
    cat.roots().find(|&r| eq_name(cat.name(r), text) && cat.parent(r) == NO_PARENT)
}

fn eq_name(a: &str, b: &str) -> bool {
    a.len() == b.len() && (a.eq_ignore_ascii_case(b) || a.to_lowercase() == b.to_lowercase())
}

#[cfg(windows)]
mod sys {
    use super::DirEntry;
    use gy_catalog::Meta;
    use gy_core::FileAttributes;
    use std::io;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, FileIdBothDirectoryInfo, FileIdBothDirectoryRestartInfo, GetFileInformationByHandle,
        GetFileInformationByHandleEx,
    };

    const FILE_LIST_DIRECTORY: u32 = 0x0001;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const ERROR_NO_MORE_FILES: i32 = 18;

    fn open(path: &Path, access: u32) -> io::Result<std::fs::File> {
        std::fs::OpenOptions::new()
            .access_mode(access)
            .share_mode(7)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
    }

    pub fn stat(path: &Path) -> io::Result<Meta> {
        let f = open(path, FILE_READ_ATTRIBUTES)?;
        // SAFETY: zero is a valid bit pattern for this out-parameter.
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid handle owned by `f`, valid out-pointer.
        if unsafe { GetFileInformationByHandle(f.as_raw_handle(), &mut info) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let ft = |t: windows_sys::Win32::Foundation::FILETIME| (t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64;
        Ok(Meta {
            attrs: FileAttributes(info.dwFileAttributes),
            mtime: ft(info.ftLastWriteTime),
            size: (info.nFileSizeHigh as u64) << 32 | info.nFileSizeLow as u64,
            fref: (info.nFileIndexHigh as u64) << 32 | info.nFileIndexLow as u64,
        })
    }

    pub fn read_dir(path: &Path) -> io::Result<Vec<DirEntry>> {
        let dir = open(path, FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES)?;
        let mut buf = vec![0u64; 8 << 10]; // 64 KiB, 8-byte aligned
        let mut out = Vec::new();
        let mut class = FileIdBothDirectoryRestartInfo;
        loop {
            // SAFETY: valid directory handle; the buffer is writable for its byte length.
            let ok = unsafe {
                GetFileInformationByHandleEx(dir.as_raw_handle(), class, buf.as_mut_ptr().cast(), (buf.len() * 8) as u32)
            };
            if ok == 0 {
                let e = io::Error::last_os_error();
                if e.raw_os_error() == Some(ERROR_NO_MORE_FILES) {
                    break;
                }
                return Err(e);
            }
            class = FileIdBothDirectoryInfo;
            // SAFETY: reinterpreting our own u64 buffer as bytes.
            let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len() * 8) };
            let mut off = 0usize;
            loop {
                // FILE_ID_BOTH_DIR_INFO: next u32 @0, LastWriteTime @24, EndOfFile @40,
                // FileAttributes @56, FileNameLength @60, FileId @96, FileName @104.
                let rec = &bytes[off..];
                let u32_at = |o: usize| u32::from_le_bytes(rec[o..o + 4].try_into().unwrap());
                let u64_at = |o: usize| u64::from_le_bytes(rec[o..o + 8].try_into().unwrap());
                let next = u32_at(0) as usize;
                let name_len = u32_at(60) as usize;
                if 104 + name_len <= rec.len() {
                    let units: Vec<u16> = rec[104..104 + name_len].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    let name = String::from_utf16_lossy(&units);
                    if name != "." && name != ".." {
                        out.push(DirEntry {
                            name,
                            meta: Meta { attrs: FileAttributes(u32_at(56)), mtime: u64_at(24), size: u64_at(40), fref: u64_at(96) },
                        });
                    }
                }
                if next == 0 || off + next >= bytes.len() {
                    break;
                }
                off += next;
            }
        }
        Ok(out)
    }
}

#[cfg(unix)]
mod sys {
    use super::DirEntry;
    use gy_catalog::Meta;
    use gy_core::FileAttributes;
    use gy_core::time::system_time_to_filetime;
    use std::io;
    use std::os::unix::fs::MetadataExt;
    use std::path::Path;

    fn meta_of(name: &str, md: &std::fs::Metadata) -> Meta {
        let ft = md.file_type();
        let mut attrs = if ft.is_dir() { FileAttributes::DIRECTORY } else { FileAttributes::ARCHIVE };
        if name.starts_with('.') {
            attrs |= FileAttributes::HIDDEN;
        }
        if ft.is_symlink() {
            attrs |= FileAttributes::REPARSE_POINT;
        }
        Meta {
            attrs: FileAttributes(attrs),
            mtime: md.modified().map(system_time_to_filetime).unwrap_or(0),
            size: if ft.is_file() { md.len() } else { 0 },
            fref: md.ino(),
        }
    }

    pub fn stat(path: &Path) -> io::Result<Meta> {
        let md = std::fs::metadata(path)?;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(meta_of(&name, &md))
    }

    pub fn read_dir(path: &Path) -> io::Result<Vec<DirEntry>> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let Ok(entry) = entry else { continue };
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(md) = entry.path().symlink_metadata() else { continue };
            let mut meta = meta_of(&name, &md);
            // A symlink to a directory is listed as a (non-descended) folder.
            if md.file_type().is_symlink() && std::fs::metadata(entry.path()).is_ok_and(|m| m.is_dir()) {
                meta.attrs = FileAttributes(meta.attrs.0 | FileAttributes::DIRECTORY);
            }
            out.push(DirEntry { name, meta });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gy_catalog::FilterSettings;
    use std::fs;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gy-fs-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn scans_folders_and_documents_only() {
        let dir = tmp("scan");
        fs::create_dir_all(dir.join("a/b")).unwrap();
        fs::create_dir_all(dir.join(".git/objects")).unwrap();
        fs::write(dir.join("a/b/hello.txt"), b"hello").unwrap();
        fs::write(dir.join("中文.md"), b"x").unwrap();
        fs::write(dir.join("main.rs"), b"fn main() {}").unwrap();
        fs::write(dir.join("~$draft.docx"), b"").unwrap();
        let mut cat = Catalog::new();
        let filter = Filter::new(FilterSettings::default());
        let (root, stats) = scan(&mut cat, &dir, &filter).unwrap();
        assert_eq!((stats.docs, stats.dirs, stats.ignored), (2, 2, 1));
        assert!(stats.excluded >= 1); // .git (hidden on Unix), ~$draft.docx (temporary)
        let hello = cat.find_path(&dir.join("a/b/hello.txt").to_string_lossy()).unwrap();
        assert!(cat.is_within(hello, root) && cat.is_doc(hello));
        assert_eq!(cat.size(hello), 5);
        assert_ne!(cat.file_ref(hello).0, 0);
        assert!(cat.mtime(hello) > gy_core::time::FILETIME_UNIX_EPOCH);
        assert_eq!(find_root(&cat, &dir), Some(root));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sync_reports_changes() {
        let dir = tmp("sync");
        fs::write(dir.join("keep.md"), b"1").unwrap();
        fs::write(dir.join("gone.txt"), b"1").unwrap();
        fs::write(dir.join("old name.md"), b"1").unwrap();
        let mut cat = Catalog::new();
        let filter = Filter::new(FilterSettings::default());
        let (root, _) = scan(&mut cat, &dir, &filter).unwrap();
        let renamed_id = cat.find_path(&dir.join("old name.md").to_string_lossy()).unwrap();

        fs::remove_file(dir.join("gone.txt")).unwrap();
        fs::rename(dir.join("old name.md"), dir.join("new name.md")).unwrap();
        fs::write(dir.join("keep.md"), b"changed content").unwrap();
        fs::create_dir_all(dir.join("sub/deeper")).unwrap();
        fs::write(dir.join("sub/deeper/new.pdf"), b"%PDF").unwrap();

        let changes = sync_dir(&mut cat, root, &dir, &filter);
        let created = changes.iter().filter(|c| matches!(c, Change::Created(_))).count();
        assert_eq!(created, 3, "{changes:?}"); // sub, deeper, new.pdf
        assert!(changes.contains(&Change::Renamed { id: renamed_id, doc_changed: false }), "{changes:?}");
        assert!(changes.iter().any(|c| matches!(c, Change::Removed(_))));
        assert!(changes.iter().any(|c| matches!(c, Change::Modified(_))));
        assert_eq!(cat.path(renamed_id), dir.join("new name.md").to_string_lossy());
        assert!(sync_dir(&mut cat, root, &dir, &filter).is_empty(), "second sync is a no-op");

        fs::remove_dir_all(dir.join("sub")).unwrap();
        let changes = sync_path(&mut cat, &dir.join("sub"), &filter);
        assert_eq!(changes.iter().filter(|c| matches!(c, Change::Removed(_))).count(), 3);
        fs::remove_dir_all(&dir).unwrap();
    }
}
