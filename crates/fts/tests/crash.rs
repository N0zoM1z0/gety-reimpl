//! Crash safety: a commit is atomic and durable; torn segment files from
//! an interrupted commit or merge are ignored and cleaned up on open.

mod common;

use common::TempDir;
use gy_fts::{Format, Index};
use gy_text::Query;
use std::fs;
use std::path::{Path, PathBuf};

fn segment_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> =
        fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "seg")).collect();
    v.sort();
    v
}

fn count(idx: &Index, q: &str) -> usize {
    idx.search(&Query::parse(q), &|_| true, 10).1
}

fn truncate(p: &Path, len: u64) {
    fs::OpenOptions::new().write(true).open(p).unwrap().set_len(len).unwrap();
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        fs::copy(e.path(), to.join(e.file_name())).unwrap();
    }
}

#[test]
fn torn_segment_after_commit_keeps_previous_commit() {
    let tmp = TempDir::new("crash");
    let dir = tmp.path();
    {
        let idx = Index::open(dir).unwrap();
        for i in 0..50u64 {
            idx.upsert(i, &format!("first batch alpha doc{i}"), Format::Plain).unwrap();
        }
        idx.delete(7).unwrap();
        idx.commit().unwrap();
    }
    let committed = fs::read(dir.join("MANIFEST")).unwrap();
    let before = segment_files(dir);
    {
        let idx = Index::open(dir).unwrap();
        for i in 100..150u64 {
            idx.upsert(i, &format!("second batch beta doc{i}"), Format::Plain).unwrap();
        }
        idx.delete(8).unwrap();
        idx.commit().unwrap();
    }
    // Simulate a crash in the second commit: its segment was only partly
    // written and the manifest rename never happened.
    let new_seg = segment_files(dir).into_iter().find(|p| !before.contains(p)).expect("new segment");
    let len = fs::metadata(&new_seg).unwrap().len();
    truncate(&new_seg, len / 2);
    fs::write(dir.join("MANIFEST"), &committed).unwrap();
    fs::write(dir.join("MANIFEST.tmp"), b"garbage from a torn manifest write").unwrap();

    let idx = Index::open(dir).unwrap();
    assert_eq!(count(&idx, "alpha"), 49);
    assert_eq!(count(&idx, "beta"), 0);
    assert!(!idx.contains(7) && idx.contains(8) && !idx.contains(100));
    assert_eq!(idx.stats().docs, 49);
    assert!(!new_seg.exists(), "torn segment removed");
    assert!(!dir.join("MANIFEST.tmp").exists());
    // The index keeps working: redo the lost work.
    for i in 100..150u64 {
        idx.upsert(i, &format!("second batch beta doc{i}"), Format::Plain).unwrap();
    }
    idx.commit().unwrap();
    drop(idx);
    let idx = Index::open(dir).unwrap();
    assert_eq!((count(&idx, "alpha"), count(&idx, "beta")), (49, 50));
}

#[test]
fn interrupted_merge_keeps_previous_state() {
    let tmp = TempDir::new("crash-merge");
    let dir = tmp.path();
    let snapshot = dir.with_extension("snapshot");
    let _cleanup = TempDir(snapshot.clone());
    {
        let idx = Index::open(dir).unwrap();
        for batch in 0..4u64 {
            for i in 0..20 {
                idx.upsert(batch * 100 + i, &format!("gamma batch{batch} item{i}"), Format::Plain).unwrap();
            }
            idx.commit().unwrap();
        }
        idx.delete(3).unwrap();
        idx.commit().unwrap();
        copy_dir(dir, &snapshot);
        idx.maintain().unwrap();
        assert_eq!(idx.stats().segments, 1);
    }
    // Crash after the merged segment was partly written: the snapshot's
    // manifest still lists the four inputs.
    let merged = segment_files(dir).pop().unwrap();
    let target = snapshot.join(merged.file_name().unwrap());
    fs::copy(&merged, &target).unwrap();
    truncate(&target, 100);
    let idx = Index::open(&snapshot).unwrap();
    assert_eq!(idx.stats().segments, 4);
    assert_eq!(count(&idx, "gamma"), 79);
    assert!(!target.exists());
    // And the completed merge reopens fine.
    let idx = Index::open(dir).unwrap();
    assert_eq!(count(&idx, "gamma"), 79);
}

#[test]
fn corrupt_listed_segment_is_an_error() {
    let tmp = TempDir::new("crash-corrupt");
    let dir = tmp.path();
    {
        let idx = Index::open(dir).unwrap();
        idx.upsert(1, "delta", Format::Plain).unwrap();
        idx.commit().unwrap();
    }
    let seg = segment_files(dir).pop().unwrap();
    let len = fs::metadata(&seg).unwrap().len();
    truncate(&seg, len - 1);
    let err = Index::open(dir).err().expect("must not open");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    // A corrupt manifest is reported too.
    fs::write(dir.join("MANIFEST"), b"GYFTMAN\0garbage").unwrap();
    assert_eq!(Index::open(dir).err().unwrap().kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn uncommitted_changes_are_dropped() {
    let tmp = TempDir::new("crash-uncommitted");
    let dir = tmp.path();
    {
        let idx = Index::open(dir).unwrap();
        idx.upsert(1, "epsilon one", Format::Plain).unwrap();
        idx.commit().unwrap();
        idx.upsert(2, "epsilon two", Format::Plain).unwrap();
        idx.delete(1).unwrap();
        assert_eq!(count(&idx, "epsilon"), 1);
    }
    let idx = Index::open(dir).unwrap();
    assert!(idx.contains(1) && !idx.contains(2));
}
