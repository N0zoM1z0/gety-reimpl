//! On-disk snapshot of a [`Catalog`].
//!
//! The format is the in-memory columns written back to back, so loading is a
//! handful of large `read_exact` calls (no per-entry parsing):
//!
//! ```text
//! "GYCT" u32 version  u32 endian-tag  u32 pinyin-table fingerprint
//! u64 slots  u64 name_bytes  u64 free  u64 dead_name_bytes  u32 enabled-types  u32 0
//! mask[u32] parent[u32] name_off[u32] name_len[u16] flags[u16] attrs[u32]
//! mtime[u64] size[u64] fref[u64] kind[u8] state[u8] names[u8] free[u32]
//! u64 checksum
//! ```
//!
//! Little-endian hosts only (every supported target). Indexers persist their
//! own resume state (e.g. the NTFS USN cursor) next to the snapshot.

use crate::table::Catalog;
use gy_core::{Error, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"GYCT";
const VERSION: u32 = 1;
const ENDIAN_TAG: u32 = 0x0102_0304;

/// Plain integer column element.
trait Pod: Copy + Default {}
impl Pod for u8 {}
impl Pod for u16 {}
impl Pod for u32 {}
impl Pod for u64 {}

fn bytes_of<T: Pod>(v: &[T]) -> &[u8] {
    // SAFETY: T is a primitive integer without padding or invalid bit patterns.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn bytes_of_mut<T: Pod>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: as above; any byte pattern is a valid integer.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Cheap rolling checksum (detects truncation and torn writes, not tampering).
#[derive(Default)]
struct Sum(u64);

impl Sum {
    fn feed(&mut self, b: &[u8]) {
        let mut chunks = b.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes(c.try_into().unwrap());
            self.0 = (self.0 ^ w).rotate_left(23).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        for &x in chunks.remainder() {
            self.0 = (self.0 ^ x as u64).rotate_left(7).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
}

fn put<W: Write>(w: &mut W, sum: &mut Sum, b: &[u8]) -> Result<()> {
    sum.feed(b);
    w.write_all(b)?;
    Ok(())
}

fn get<R: Read, T: Pod>(r: &mut R, sum: &mut Sum, n: usize) -> Result<Vec<T>> {
    let mut v = vec![T::default(); n];
    r.read_exact(bytes_of_mut(&mut v))?;
    sum.feed(bytes_of(&v));
    Ok(v)
}

impl Catalog {
    /// Write a snapshot atomically (temp file + rename).
    pub fn save(&self, path: &Path) -> Result<()> {
        assert!(cfg!(target_endian = "little"), "snapshots are little-endian only");
        let tmp = path.with_extension("tmp");
        {
            let mut w = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
            let mut sum = Sum::default();
            let mut header = Vec::with_capacity(56);
            header.extend_from_slice(MAGIC);
            header.extend_from_slice(&VERSION.to_le_bytes());
            header.extend_from_slice(&ENDIAN_TAG.to_le_bytes());
            header.extend_from_slice(&gy_matcher::pinyin::PinyinTable::global().fingerprint().to_le_bytes());
            for v in [self.slots(), self.names.len(), self.free.len(), self.dead_name_bytes] {
                header.extend_from_slice(&(v as u64).to_le_bytes());
            }
            header.extend_from_slice(&self.enabled.to_le_bytes());
            header.extend_from_slice(&0u32.to_le_bytes());
            put(&mut w, &mut sum, &header)?;
            put(&mut w, &mut sum, bytes_of(&self.mask))?;
            put(&mut w, &mut sum, bytes_of(&self.parent))?;
            put(&mut w, &mut sum, bytes_of(&self.name_off))?;
            put(&mut w, &mut sum, bytes_of(&self.name_len))?;
            put(&mut w, &mut sum, bytes_of(&self.flags))?;
            put(&mut w, &mut sum, bytes_of(&self.attrs))?;
            put(&mut w, &mut sum, bytes_of(&self.mtime))?;
            put(&mut w, &mut sum, bytes_of(&self.size))?;
            put(&mut w, &mut sum, bytes_of(&self.fref))?;
            put(&mut w, &mut sum, bytes_of(&self.kind))?;
            put(&mut w, &mut sum, bytes_of(&self.state))?;
            put(&mut w, &mut sum, &self.names)?;
            put(&mut w, &mut sum, bytes_of(&self.free))?;
            w.write_all(&sum.0.to_le_bytes())?;
            w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Load a snapshot written by [`Catalog::save`].
    pub fn load(path: &Path) -> Result<Catalog> {
        let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
        let mut sum = Sum::default();
        let mut header = [0u8; 56];
        r.read_exact(&mut header)?;
        sum.feed(&header);
        if &header[0..4] != MAGIC {
            return Err(Error::Format("not an index snapshot".into()));
        }
        let u32_at = |o: usize| u32::from_le_bytes(header[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(header[o..o + 8].try_into().unwrap()) as usize;
        if u32_at(4) != VERSION || u32_at(8) != ENDIAN_TAG {
            return Err(Error::Format(format!("unsupported snapshot version {}", u32_at(4))));
        }
        let (slots, name_bytes, free, dead) = (u64_at(16), u64_at(24), u64_at(32), u64_at(40));
        if slots > u32::MAX as usize || name_bytes > u32::MAX as usize || free > slots {
            return Err(Error::Format("corrupt snapshot header".into()));
        }
        let table_fp = u32_at(12);
        let enabled = u32_at(48);
        let mut t = Catalog {
            mask: get(&mut r, &mut sum, slots)?,
            parent: get(&mut r, &mut sum, slots)?,
            name_off: get(&mut r, &mut sum, slots)?,
            name_len: get(&mut r, &mut sum, slots)?,
            flags: get(&mut r, &mut sum, slots)?,
            attrs: get(&mut r, &mut sum, slots)?,
            mtime: get(&mut r, &mut sum, slots)?,
            size: get(&mut r, &mut sum, slots)?,
            fref: get(&mut r, &mut sum, slots)?,
            kind: get(&mut r, &mut sum, slots)?,
            state: get(&mut r, &mut sum, slots)?,
            names: get(&mut r, &mut sum, name_bytes)?,
            free: get(&mut r, &mut sum, free)?,
            dead_name_bytes: dead,
            enabled,
            tree_epoch: 0,
        };
        let mut tail = [0u8; 8];
        r.read_exact(&mut tail)?;
        if u64::from_le_bytes(tail) != sum.0 {
            return Err(Error::Format("snapshot checksum mismatch".into()));
        }
        t.validate()?;
        // Name masks include pinyin letters; rebuild them for non-ASCII
        // names if the snapshot was written with a different table.
        if table_fp != gy_matcher::pinyin::PinyinTable::global().fingerprint() {
            t.recompute_masks(false);
        }
        Ok(t)
    }

    /// Structural checks that make the unchecked name access sound.
    fn validate(&self) -> Result<()> {
        for i in 0..self.slots() {
            let off = self.name_off[i] as usize;
            let end = off + self.name_len[i] as usize;
            if end > self.names.len() || std::str::from_utf8(&self.names[off..end]).is_err() {
                return Err(Error::Format(format!("entry {i}: bad name span")));
            }
            let p = self.parent[i];
            if p != crate::table::NO_PARENT && p as usize >= self.slots() {
                return Err(Error::Format(format!("entry {i}: bad parent")));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::table::{Catalog, DocState, Meta};

    #[test]
    fn roundtrip() {
        let mut t = Catalog::new();
        let r = t.add_root("D:\\Data", Meta::dir(5, 5));
        let a = t.push(r, "α.txt", Meta::file(7, 42, 0x1_0000_0000_0099));
        let b = t.push(r, "gone.md", Meta::file(0, 0, 3));
        t.set_state(a, DocState::FastComplete);
        t.remove(b);
        let path = std::env::temp_dir().join(format!("gy-snap-{}.gycat", std::process::id()));
        t.save(&path).unwrap();
        let l = Catalog::load(&path).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!(l.path(a), t.path(a));
        assert_eq!((l.size(a), l.mtime(a), l.file_ref(a), l.state(a)), (42, 7, t.file_ref(a), DocState::FastComplete));
        assert!(l.is_doc(a));
        std::fs::write(&path, b"GYCTjunk").unwrap();
        assert!(Catalog::load(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
