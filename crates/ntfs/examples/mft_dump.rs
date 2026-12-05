//! Print every entry of an NTFS volume or image: `mft_dump <path> [--all]`.
//! On Windows `<path>` may be `\\.\C:` (needs an elevated prompt).
use gy_ntfs::mft::{MftReader, is_user_visible};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("usage: mft_dump <volume-or-image> [--all]");
    let all = args.iter().any(|a| a == "--all");
    let mut r = MftReader::open(std::fs::File::open(path)?)?;
    println!("{:?}, {} record slots", r.geometry(), r.record_count());
    let s = r.for_each(|e| {
        if all || is_user_visible(&e) {
            println!("{:>8} parent={:<8} attrs={:#07x} mtime={:<18} {}", e.record, e.parent, e.attributes, e.modified, e.name);
        }
    })?;
    println!("{s:?}");
    Ok(())
}
