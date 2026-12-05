//! Portable NTFS Master File Table reader.
//!
//! Reads the boot sector, locates `$MFT` through its own `$DATA` runs and
//! streams every file record in large sequential reads — the fastest way to
//! enumerate a volume (one pass yields names, parents, attributes and
//! timestamps). Works on any `Read + Seek` source: a raw volume handle on
//! Windows or an image file in tests.
//!
//! Format notes (all little-endian):
//! * boot sector: `"NTFS    "` at 3, bytes/sector u16 @0x0B, sectors/cluster
//!   u8 @0x0D, `$MFT` LCN u64 @0x30, clusters per record i8 @0x40 (negative
//!   = `2^-n` bytes).
//! * file record: `"FILE"`, update-sequence array offset/count @4/@6, flags
//!   u16 @22 (1 in use, 2 directory), base record u64 @32, first attribute
//!   offset u16 @20. Each 512-byte stride ends with the update sequence
//!   number, restored from the array before parsing.
//! * attributes: type u32, length u32 (`0xFFFFFFFF` ends the list),
//!   non-resident u8 @8; resident value length u32 @16, value offset u16
//!   @20; non-resident run list offset u16 @32, real size u64 @48.
//! * `$STANDARD_INFORMATION` (0x10): modification FILETIME @8, attributes @32.
//! * `$FILE_NAME` (0x30): parent reference @0, name length u8 @64, namespace
//!   u8 @65 (2 = DOS 8.3 alias, skipped), UTF-16 name @66.

use std::io::{self, Read, Seek, SeekFrom};

pub const ROOT_RECORD: u64 = 5;
/// `$Extend` directory (holds `$UsnJrnl`, `$ObjId`, ...): hidden like other metafiles.
pub const EXTEND_RECORD: u64 = 11;
/// Records below this number are NTFS metadata files.
pub const FIRST_USER_RECORD: u64 = 16;

const ATTR_STANDARD_INFORMATION: u32 = 0x10;
const ATTR_FILE_NAME: u32 = 0x30;
const ATTR_DATA: u32 = 0x80;
const ATTR_END: u32 = 0xFFFF_FFFF;
const FLAG_IN_USE: u16 = 0x1;
const FLAG_DIRECTORY: u16 = 0x2;
const NAMESPACE_DOS: u8 = 2;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;

/// Volume geometry from the boot sector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub bytes_per_sector: u32,
    pub bytes_per_cluster: u32,
    pub record_size: u32,
    pub mft_lcn: u64,
}

impl Geometry {
    pub fn parse(boot: &[u8]) -> io::Result<Geometry> {
        if boot.len() < 512 || &boot[3..11] != b"NTFS    " {
            return Err(invalid("not an NTFS boot sector"));
        }
        let bps = u16::from_le_bytes([boot[0x0B], boot[0x0C]]) as u32;
        let spc = boot[0x0D] as u32;
        let bpc = bps * spc;
        let mft_lcn = u64::from_le_bytes(boot[0x30..0x38].try_into().unwrap());
        let cpr = boot[0x40] as i8;
        let record_size = if cpr < 0 { 1u32 << (-cpr as u32) } else { cpr as u32 * bpc };
        if bps < 256 || bpc == 0 || !(256..=65536).contains(&record_size) {
            return Err(invalid("implausible NTFS geometry"));
        }
        Ok(Geometry { bytes_per_sector: bps, bytes_per_cluster: bpc, record_size, mft_lcn })
    }
}

/// One in-use file or directory, as needed by the index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MftEntry {
    /// MFT record number (low 48 bits of the file reference).
    pub record: u64,
    /// Sequence number of the record (high 16 bits of the file reference).
    pub sequence: u16,
    pub parent: u64,
    pub name: String,
    /// Win32 attributes; `DIRECTORY` is set for directories.
    pub attributes: u32,
    /// Last modification time (FILETIME).
    pub modified: u64,
    /// Size of the unnamed `$DATA` stream (0 for directories).
    pub size: u64,
}

impl MftEntry {
    /// The 64-bit file reference (sequence in the high 16 bits).
    pub fn file_ref(&self) -> u64 {
        ((self.sequence as u64) << 48) | self.record
    }
}

/// A contiguous run of the `$MFT` data: (`lcn`, `clusters`).
type Extent = (u64, u64);

pub struct MftReader<R> {
    src: R,
    geo: Geometry,
    extents: Vec<Extent>,
    mft_size: u64,
}

impl<R: Read + Seek> MftReader<R> {
    /// Read the boot sector and `$MFT`'s own record to locate the table.
    pub fn open(mut src: R) -> io::Result<MftReader<R>> {
        let mut boot = vec![0u8; 4096];
        src.seek(SeekFrom::Start(0))?;
        read_full(&mut src, &mut boot)?;
        let geo = Geometry::parse(&boot)?;
        // Record 0 describes $MFT itself; read one aligned cluster-sized block.
        let block = geo.bytes_per_cluster.max(geo.record_size) as usize;
        let mut rec0 = vec![0u8; block.next_multiple_of(geo.bytes_per_sector as usize)];
        src.seek(SeekFrom::Start(geo.mft_lcn * geo.bytes_per_cluster as u64))?;
        read_full(&mut src, &mut rec0)?;
        let rec0 = &mut rec0[..geo.record_size as usize];
        apply_fixups(rec0, geo.bytes_per_sector as usize)?;
        let (extents, mft_size) = mft_data_runs(rec0)?;
        Ok(MftReader { src, geo, extents, mft_size })
    }

    pub fn geometry(&self) -> Geometry {
        self.geo
    }

    /// Number of record slots in `$MFT`.
    pub fn record_count(&self) -> u64 {
        self.mft_size / self.geo.record_size as u64
    }

    /// Stream every in-use record with a name. `f` also receives records
    /// of metadata files; filter with [`is_user_visible`].
    pub fn for_each(&mut self, mut f: impl FnMut(MftEntry)) -> io::Result<ScanSummary> {
        let rs = self.geo.record_size as usize;
        let bpc = self.geo.bytes_per_cluster as u64;
        let chunk_bytes = (4 << 20) as u64; // 4 MiB sequential reads
        let mut buf = vec![0u8; chunk_bytes as usize];
        let mut summary = ScanSummary::default();
        let mut record_no: u64 = 0;
        let total_records = self.record_count();
        // Extension records may carry the $FILE_NAME of a base record.
        let mut pending_names: Vec<(u64, u64, String)> = Vec::new();
        let mut base_meta: std::collections::HashMap<u64, (u32, u64, u16, u64)> = std::collections::HashMap::new();

        for &(lcn, clusters) in &self.extents.clone() {
            let mut offset = lcn * bpc;
            let mut remaining = clusters * bpc;
            while remaining > 0 && record_no < total_records {
                let n = remaining.min(chunk_bytes);
                self.src.seek(SeekFrom::Start(offset))?;
                read_full(&mut self.src, &mut buf[..n as usize])?;
                for rec in buf[..n as usize].chunks_exact_mut(rs) {
                    if record_no >= total_records {
                        break;
                    }
                    summary.records += 1;
                    match parse_record(rec, self.geo.bytes_per_sector as usize) {
                        Ok(Some(p)) => {
                            if p.base != 0 {
                                if let Some((parent, name)) = p.name {
                                    pending_names.push((p.base, parent, name));
                                }
                            } else if let Some((parent, name)) = p.name {
                                summary.entries += 1;
                                f(MftEntry { record: record_no, sequence: p.sequence, parent, name, attributes: p.attributes, modified: p.modified, size: p.size });
                            } else if p.in_use {
                                base_meta.insert(record_no, (p.attributes, p.modified, p.sequence, p.size));
                            }
                        }
                        Ok(None) => {}
                        Err(_) => summary.corrupt += 1,
                    }
                    record_no += 1;
                }
                offset += n;
                remaining -= n;
            }
        }
        // Base records whose only $FILE_NAME lives in an extension record.
        for (base, parent, name) in pending_names {
            if let Some((attributes, modified, sequence, size)) = base_meta.remove(&base) {
                summary.entries += 1;
                f(MftEntry { record: base, sequence, parent, name, attributes, modified, size });
            }
        }
        Ok(summary)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScanSummary {
    pub records: u64,
    pub entries: u64,
    pub corrupt: u64,
}

/// Whether an entry should appear in the index (not a metadata file).
pub fn is_user_visible(e: &MftEntry) -> bool {
    e.record == ROOT_RECORD || (e.record >= FIRST_USER_RECORD && e.parent != EXTEND_RECORD)
}

struct Parsed {
    in_use: bool,
    base: u64,
    name: Option<(u64, String)>,
    attributes: u32,
    modified: u64,
    sequence: u16,
    size: u64,
}

/// Restore the update sequence: the last two bytes of every sector were
/// replaced by the sequence number when the record was written.
pub fn apply_fixups(rec: &mut [u8], sector: usize) -> io::Result<()> {
    let usa_off = u16::from_le_bytes([rec[4], rec[5]]) as usize;
    let usa_count = u16::from_le_bytes([rec[6], rec[7]]) as usize;
    if usa_count == 0 || usa_off + usa_count * 2 > rec.len() || (usa_count - 1) * sector > rec.len() {
        return Err(invalid("bad update sequence array"));
    }
    let usn = [rec[usa_off], rec[usa_off + 1]];
    for i in 1..usa_count {
        let end = i * sector;
        if rec[end - 2..end] != usn {
            return Err(invalid("torn file record"));
        }
        rec[end - 2] = rec[usa_off + 2 * i];
        rec[end - 1] = rec[usa_off + 2 * i + 1];
    }
    Ok(())
}

fn parse_record(rec: &mut [u8], sector: usize) -> io::Result<Option<Parsed>> {
    if &rec[0..4] != b"FILE" {
        return Ok(None); // never used or zeroed
    }
    apply_fixups(rec, sector)?;
    let flags = u16::from_le_bytes([rec[22], rec[23]]);
    if flags & FLAG_IN_USE == 0 {
        return Ok(None);
    }
    let base = u64::from_le_bytes(rec[32..40].try_into().unwrap()) & 0x0000_FFFF_FFFF_FFFF;
    let sequence = u16::from_le_bytes([rec[16], rec[17]]);
    let mut p = Parsed { in_use: true, base, name: None, attributes: 0, modified: 0, sequence, size: 0 };
    let mut best_ns = u8::MAX;
    for (ty, attr) in attributes(rec) {
        if ty == ATTR_DATA && attr.len() >= 16 && attr[9] == 0 {
            // Unnamed $DATA: non-resident real size @48, resident value length @16.
            if attr[8] != 0 && attr.len() >= 56 {
                p.size = u64::from_le_bytes(attr[48..56].try_into().unwrap());
            } else if attr.len() >= 20 {
                p.size = u32::from_le_bytes(attr[16..20].try_into().unwrap()) as u64;
            }
            continue;
        }
        let Some(value) = resident_value(attr) else { continue };
        match ty {
            ATTR_STANDARD_INFORMATION if value.len() >= 36 => {
                p.modified = u64::from_le_bytes(value[8..16].try_into().unwrap());
                p.attributes = u32::from_le_bytes(value[32..36].try_into().unwrap());
            }
            ATTR_FILE_NAME if value.len() >= 66 => {
                let ns = value[65];
                let len = value[64] as usize;
                if ns == NAMESPACE_DOS || 66 + len * 2 > value.len() {
                    continue;
                }
                // Prefer Win32 / Win32+DOS names over POSIX ones.
                let rank = if ns == 0 { 1 } else { 0 };
                if p.name.is_none() || rank < best_ns {
                    best_ns = rank;
                    let parent = u64::from_le_bytes(value[0..8].try_into().unwrap()) & 0x0000_FFFF_FFFF_FFFF;
                    let units: Vec<u16> = value[66..66 + len * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    p.name = Some((parent, String::from_utf16_lossy(&units)));
                }
            }
            _ => {}
        }
    }
    // $STANDARD_INFORMATION carries NTFS-internal bits above the Win32 range.
    p.attributes &= 0xFFFF;
    if flags & FLAG_DIRECTORY != 0 {
        p.attributes |= FILE_ATTRIBUTE_DIRECTORY;
    }
    Ok(Some(p))
}

/// Iterate `(type, attribute bytes)` of a fixed-up record.
fn attributes(rec: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    let mut off = u16::from_le_bytes([rec[20], rec[21]]) as usize;
    std::iter::from_fn(move || {
        if off + 8 > rec.len() {
            return None;
        }
        let ty = u32::from_le_bytes(rec[off..off + 4].try_into().unwrap());
        if ty == ATTR_END {
            return None;
        }
        let len = u32::from_le_bytes(rec[off + 4..off + 8].try_into().unwrap()) as usize;
        if len < 16 || off + len > rec.len() {
            return None;
        }
        let a = &rec[off..off + len];
        off += len;
        Some((ty, a))
    })
}

fn resident_value(attr: &[u8]) -> Option<&[u8]> {
    if attr[8] != 0 || attr.len() < 24 {
        return None;
    }
    let len = u32::from_le_bytes(attr[16..20].try_into().unwrap()) as usize;
    let off = u16::from_le_bytes([attr[20], attr[21]]) as usize;
    attr.get(off..off + len)
}

/// Unnamed non-resident `$DATA` of record 0: extents and real size.
fn mft_data_runs(rec0: &[u8]) -> io::Result<(Vec<Extent>, u64)> {
    if &rec0[0..4] != b"FILE" {
        return Err(invalid("$MFT record 0 missing"));
    }
    for (ty, a) in attributes(rec0) {
        if ty != ATTR_DATA || a[8] == 0 || a[9] != 0 || a.len() < 64 {
            continue;
        }
        let runs_off = u16::from_le_bytes([a[32], a[33]]) as usize;
        let real = u64::from_le_bytes(a[48..56].try_into().unwrap());
        return Ok((decode_runs(&a[runs_off..])?, real));
    }
    Err(invalid("$MFT has no non-resident $DATA"))
}

/// Decode an NTFS run list into absolute (`lcn`, `clusters`) extents.
/// Sparse runs (no offset) are skipped; `$MFT` never has them.
pub fn decode_runs(mut runs: &[u8]) -> io::Result<Vec<Extent>> {
    let mut out = Vec::new();
    let mut lcn: i64 = 0;
    while let Some(&h) = runs.first() {
        if h == 0 {
            break;
        }
        let ls = (h & 0x0F) as usize;
        let os = (h >> 4) as usize;
        if ls == 0 || ls > 8 || os > 8 || runs.len() < 1 + ls + os {
            return Err(invalid("bad run list"));
        }
        let mut len: u64 = 0;
        for (i, &b) in runs[1..1 + ls].iter().enumerate() {
            len |= (b as u64) << (8 * i);
        }
        if os > 0 {
            let mut delta: i64 = 0;
            for (i, &b) in runs[1 + ls..1 + ls + os].iter().enumerate() {
                delta |= (b as i64) << (8 * i);
            }
            let shift = 64 - 8 * os as u32;
            delta = (delta << shift) >> shift; // sign-extend
            lcn += delta;
            out.push((lcn as u64, len));
        }
        runs = &runs[1 + ls + os..];
    }
    Ok(out)
}

fn read_full<R: Read>(r: &mut R, buf: &mut [u8]) -> io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        match r.read(&mut buf[done..]) {
            Ok(0) => {
                // Short read at the end of an image: zero the rest.
                buf[done..].fill(0);
                return Ok(());
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs() {
        // 0x21: 1 length byte, 2 offset bytes. lcn 0x0400 len 0x18;
        // then -0x10 relative, len 4; sparse run; end.
        let r = [0x21, 0x18, 0x00, 0x04, 0x11, 0x04, 0xF0, 0x01, 0x05, 0x00];
        assert_eq!(decode_runs(&r).unwrap(), vec![(0x400, 0x18), (0x3F0, 4)]);
    }

    #[test]
    fn fixups() {
        let mut rec = vec![0u8; 1024];
        rec[0..4].copy_from_slice(b"FILE");
        rec[4..6].copy_from_slice(&48u16.to_le_bytes());
        rec[6..8].copy_from_slice(&3u16.to_le_bytes());
        rec[48..50].copy_from_slice(&[0xAB, 0xCD]); // sequence number
        rec[50..52].copy_from_slice(&[1, 2]); // original tail of sector 1
        rec[52..54].copy_from_slice(&[3, 4]); // original tail of sector 2
        rec[510..512].copy_from_slice(&[0xAB, 0xCD]);
        rec[1022..1024].copy_from_slice(&[0xAB, 0xCD]);
        apply_fixups(&mut rec, 512).unwrap();
        assert_eq!(&rec[510..512], &[1, 2]);
        assert_eq!(&rec[1022..1024], &[3, 4]);
        rec[1022] = 0; // torn write
        rec[1023] = 0;
        let mut again = rec.clone();
        again[48..50].copy_from_slice(&[0xAB, 0xCD]);
        assert!(apply_fixups(&mut again, 512).is_err());
    }
}
