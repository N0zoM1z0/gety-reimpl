//! The manifest: the list of live segments and their tombstones.
//!
//! ```text
//! "GYFTMAN\0" u32 version  varint generation  varint next_id  varint n
//! n × (varint segment_id  varint file_len  varint n_docs  tombstones)
//! u64 checksum of everything before
//! ```
//!
//! It is replaced atomically on every commit: written to `MANIFEST.tmp`,
//! fsynced, renamed over `MANIFEST`, then the directory is fsynced. A
//! commit is durable once the rename is.

use crate::util::{Bitmap, checksum, corrupt, get_varint, le_u32, le_u64, put_varint};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"GYFTMAN\0";
const VERSION: u32 = 1;
pub const FILE: &str = "MANIFEST";
const TEMP: &str = "MANIFEST.tmp";

pub struct SegEntry {
    pub id: u64,
    pub file_len: u64,
    pub n_docs: u32,
    pub dead: Bitmap,
}

#[derive(Default)]
pub struct Manifest {
    pub generation: u64,
    pub next_id: u64,
    pub segments: Vec<SegEntry>,
}

pub fn segment_path(dir: &Path, id: u64) -> PathBuf {
    dir.join(format!("{id:016x}.seg"))
}

/// Segment id of a file name produced by [`segment_path`].
pub fn segment_id(name: &str) -> Option<u64> {
    let hex = name.strip_suffix(".seg")?;
    if hex.len() != 16 {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

impl Manifest {
    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(64 + self.segments.len() * 32);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        put_varint(&mut b, self.generation);
        put_varint(&mut b, self.next_id);
        put_varint(&mut b, self.segments.len() as u64);
        for s in &self.segments {
            put_varint(&mut b, s.id);
            put_varint(&mut b, s.file_len);
            put_varint(&mut b, s.n_docs as u64);
            s.dead.encode(&mut b);
        }
        let sum = checksum(&b);
        b.extend_from_slice(&sum.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> io::Result<Manifest> {
        if b.len() < 20 || &b[..8] != MAGIC {
            return Err(corrupt("manifest: bad header"));
        }
        let body = &b[..b.len() - 8];
        if le_u64(b, b.len() - 8) != checksum(body) {
            return Err(corrupt("manifest: checksum mismatch"));
        }
        if le_u32(b, 8) != VERSION {
            return Err(corrupt("manifest: unsupported version"));
        }
        let mut p = 12;
        let generation = get_varint(body, &mut p);
        let next_id = get_varint(body, &mut p);
        let n = get_varint(body, &mut p);
        let mut segments = Vec::new();
        for _ in 0..n {
            let id = get_varint(body, &mut p);
            let file_len = get_varint(body, &mut p);
            let n_docs = u32::try_from(get_varint(body, &mut p)).map_err(|_| corrupt("manifest: document count"))?;
            let dead = Bitmap::decode(body, &mut p, n_docs)?;
            if p > body.len() {
                return Err(corrupt("manifest: truncated"));
            }
            segments.push(SegEntry { id, file_len, n_docs, dead });
        }
        if p != body.len() {
            return Err(corrupt("manifest: trailing bytes"));
        }
        Ok(Manifest { generation, next_id, segments })
    }

    pub fn load(dir: &Path) -> io::Result<Option<Manifest>> {
        match fs::read(dir.join(FILE)) {
            Ok(b) => Manifest::decode(&b).map(Some),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
}

/// Atomically replace the manifest with `bytes`.
pub fn store(dir: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = dir.join(TEMP);
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, dir.join(FILE))?;
    sync_dir(dir)
}

/// Make renames and creations in `dir` durable (no-op where directories
/// cannot be opened, i.e. Windows; NTFS journals the rename itself).
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(dir)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

pub fn remove_temp(dir: &Path) {
    let _ = fs::remove_file(dir.join(TEMP));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_corruption() {
        let mut dead = Bitmap::new(100);
        dead.set(3);
        dead.set(99);
        let m = Manifest {
            generation: 7,
            next_id: 12,
            segments: vec![
                SegEntry { id: 4, file_len: 1234, n_docs: 100, dead },
                SegEntry { id: 11, file_len: 99, n_docs: 0, dead: Bitmap::new(0) },
            ],
        };
        let b = m.encode();
        let back = Manifest::decode(&b).unwrap();
        assert_eq!((back.generation, back.next_id, back.segments.len()), (7, 12, 2));
        assert_eq!(back.segments[0].dead.iter().collect::<Vec<_>>(), [3, 99]);
        assert_eq!((back.segments[1].id, back.segments[1].file_len), (11, 99));
        for cut in [0, 5, b.len() / 2, b.len() - 1] {
            assert!(Manifest::decode(&b[..cut]).is_err());
        }
        let mut flipped = b.clone();
        flipped[14] ^= 1;
        assert!(Manifest::decode(&flipped).is_err());
        assert_eq!(segment_id("000000000000000b.seg"), Some(11));
        assert_eq!(segment_id("b.seg"), None);
        assert_eq!(segment_path(Path::new("x"), 11).file_name().unwrap(), "000000000000000b.seg");
    }
}
