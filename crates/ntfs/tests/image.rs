//! End-to-end MFT test on a real NTFS image built with `mkntfs`/`ntfscp`
//! (ntfs-3g tools). Skipped when the tools are not installed.

use gy_catalog::Catalog;
use gy_ntfs::mft::MftReader;
use gy_ntfs::volume::VolumeIndex;
use std::process::Command;

fn have(tool: &str) -> bool {
    Command::new(tool).arg("--version").output().is_ok() || Command::new("sh").args(["-c", &format!("command -v {tool}")]).output().is_ok_and(|o| o.status.success())
}

#[test]
fn reads_mkntfs_image() {
    if !have("mkntfs") || !have("ntfscp") {
        eprintln!("skipping: ntfs-3g tools not installed");
        return;
    }
    let dir = std::env::temp_dir().join(format!("gy-ntfs-img-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let img = dir.join("vol.ntfs");
    let src = dir.join("payload.txt");
    std::fs::write(&src, b"hello").unwrap();
    let f = std::fs::File::create(&img).unwrap();
    f.set_len(16 << 20).unwrap();
    drop(f);
    assert!(Command::new("mkntfs").args(["-F", "-q", "-Q", "-L", "gy"]).arg(&img).status().unwrap().success());
    for name in ["报告 2024.txt", "Readme.md", "VisualStudioCode.lnk"] {
        assert!(Command::new("ntfscp").arg("-f").arg(&img).arg(&src).arg(name).status().unwrap().success());
    }

    let mut entries = Vec::new();
    let summary = MftReader::open(std::fs::File::open(&img).unwrap()).unwrap().for_each(|e| entries.push(e)).unwrap();
    assert_eq!(summary.corrupt, 0);
    let mut t = Catalog::new();
    let vi = VolumeIndex::build(&mut t, "T:", entries);
    let names: Vec<&str> = t.live_ids().map(|id| t.name(id)).collect();
    for want in ["T:", "报告 2024.txt", "Readme.md"] {
        assert!(names.contains(&want), "{want} missing from {names:?}");
    }
    assert!(!names.contains(&"VisualStudioCode.lnk"), "non-documents are not indexed: {names:?}");
    assert!(!names.iter().any(|n| n.starts_with('$')), "metadata files leaked: {names:?}");
    let readme = t.find_path("T:/Readme.md").unwrap();
    assert!(gy_core::time::filetime_to_unix(t.mtime(readme)) > 1_700_000_000);
    assert_eq!(t.size(readme), 5);
    assert!(t.is_doc(readme) && t.file_ref(readme).sequence() > 0);
    assert_eq!(vi.len(), 3);
    std::fs::remove_dir_all(&dir).unwrap();
}
