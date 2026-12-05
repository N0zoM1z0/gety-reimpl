//! USN change-journal records (`USN_RECORD_V2` / `V3`), portable parsing.
//!
//! `FSCTL_READ_USN_JOURNAL` returns the next USN (8 bytes) followed by
//! records. Layouts (little-endian):
//!
//! ```text
//! V2: len u32 | major u16=2 | minor u16 | frn u64 | parent u64 | usn i64 | time i64
//!     | reason u32 | source u32 | security u32 | attrs u32 | name_len u16 | name_off u16 | name
//! V3: len u32 | major u16=3 | minor u16 | frn [16] | parent [16] | usn i64 | time i64
//!     | reason u32 | source u32 | security u32 | attrs u32 | name_len u16 | name_off u16 | name
//! ```
//!
//! On NTFS the low 64 bits of a V3 file id are the classic file reference;
//! its low 48 bits are the MFT record number.

pub const REASON_DATA_OVERWRITE: u32 = 0x0000_0001;
pub const REASON_DATA_EXTEND: u32 = 0x0000_0002;
pub const REASON_DATA_TRUNCATION: u32 = 0x0000_0004;
pub const REASON_FILE_CREATE: u32 = 0x0000_0100;
pub const REASON_FILE_DELETE: u32 = 0x0000_0200;
pub const REASON_RENAME_OLD_NAME: u32 = 0x0000_1000;
pub const REASON_RENAME_NEW_NAME: u32 = 0x0000_2000;
pub const REASON_BASIC_INFO_CHANGE: u32 = 0x0000_8000;
pub const REASON_CLOSE: u32 = 0x8000_0000;

/// Reasons the indexer cares about.
pub const REASON_MASK: u32 = REASON_DATA_OVERWRITE
    | REASON_DATA_EXTEND
    | REASON_DATA_TRUNCATION
    | REASON_FILE_CREATE
    | REASON_FILE_DELETE
    | REASON_RENAME_OLD_NAME
    | REASON_RENAME_NEW_NAME
    | REASON_BASIC_INFO_CHANGE;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsnRecord {
    pub record: u64,
    /// Sequence number of the file reference (high 16 bits).
    pub sequence: u16,
    pub parent: u64,
    pub usn: i64,
    /// FILETIME of the change.
    pub timestamp: u64,
    pub reason: u32,
    pub attributes: u32,
    pub name: String,
}

const RECORD_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;

/// Parse a `FSCTL_READ_USN_JOURNAL` / `FSCTL_ENUM_USN_DATA` output buffer:
/// returns the continuation value (next USN or next file reference) and the
/// records. Malformed tails are ignored.
pub fn parse_buffer(buf: &[u8]) -> (u64, Vec<UsnRecord>) {
    if buf.len() < 8 {
        return (0, Vec::new());
    }
    let next = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    let mut out = Vec::new();
    let mut off = 8;
    while off + 8 <= buf.len() {
        let len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        if len < 60 || off + len > buf.len() {
            break;
        }
        if let Some(r) = parse_record(&buf[off..off + len]) {
            out.push(r);
        }
        off += len.next_multiple_of(8);
    }
    (next, out)
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

pub fn parse_record(r: &[u8]) -> Option<UsnRecord> {
    let major = u16_at(r, 4);
    // Offsets of the fields after the two file ids differ by 16 bytes.
    let (frn, parent, base) = match major {
        2 => (u64_at(r, 8), u64_at(r, 16), 24),
        3 if r.len() >= 76 => (u64_at(r, 8), u64_at(r, 24), 40),
        _ => return None,
    };
    let usn = u64_at(r, base) as i64;
    let timestamp = u64_at(r, base + 8);
    let reason = u32_at(r, base + 16);
    let attributes = u32_at(r, base + 28);
    let name_len = u16_at(r, base + 32) as usize;
    let name_off = u16_at(r, base + 34) as usize;
    if name_off + name_len > r.len() || name_len % 2 != 0 {
        return None;
    }
    let units: Vec<u16> = r[name_off..name_off + name_len].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    Some(UsnRecord {
        record: frn & RECORD_MASK,
        sequence: (frn >> 48) as u16,
        parent: parent & RECORD_MASK,
        usn,
        timestamp,
        reason,
        attributes,
        name: String::from_utf16_lossy(&units),
    })
}

/// Build a V2 record (tests and tools).
pub fn encode_v2(r: &UsnRecord) -> Vec<u8> {
    let name: Vec<u16> = r.name.encode_utf16().collect();
    let len = (60 + name.len() * 2).next_multiple_of(8);
    let mut b = vec![0u8; len];
    b[0..4].copy_from_slice(&(len as u32).to_le_bytes());
    b[4..6].copy_from_slice(&2u16.to_le_bytes());
    b[8..16].copy_from_slice(&(r.record | (r.sequence as u64) << 48).to_le_bytes());
    b[16..24].copy_from_slice(&r.parent.to_le_bytes());
    b[24..32].copy_from_slice(&(r.usn as u64).to_le_bytes());
    b[32..40].copy_from_slice(&r.timestamp.to_le_bytes());
    b[40..44].copy_from_slice(&r.reason.to_le_bytes());
    b[52..56].copy_from_slice(&r.attributes.to_le_bytes());
    b[56..58].copy_from_slice(&((name.len() * 2) as u16).to_le_bytes());
    b[58..60].copy_from_slice(&60u16.to_le_bytes());
    for (i, u) in name.iter().enumerate() {
        b[60 + 2 * i..62 + 2 * i].copy_from_slice(&u.to_le_bytes());
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_buffer() {
        let a = UsnRecord { record: 70, sequence: 3, parent: 5, usn: 4096, timestamp: 1, reason: REASON_FILE_CREATE | REASON_CLOSE, attributes: 0x20, name: "新建.txt".into() };
        let b = UsnRecord { record: 71, sequence: 1, parent: 70, usn: 4200, timestamp: 2, reason: REASON_FILE_DELETE, attributes: 0x10, name: "dir".into() };
        let mut buf = 9999u64.to_le_bytes().to_vec();
        buf.extend(encode_v2(&a));
        buf.extend(encode_v2(&b));
        let (next, recs) = parse_buffer(&buf);
        assert_eq!(next, 9999);
        assert_eq!(recs, vec![a, b]);
    }
}
