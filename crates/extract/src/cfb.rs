//! A read-only OLE compound file (CFB) reader for the legacy Office
//! formats, plus the summary-information property set (document title).
//!
//! The whole file is in memory. Sector chains are followed with bounds
//! checks and cycle detection; the directory tree is walked iteratively;
//! stream sizes are clipped to what the chains actually provide.

use crate::error::{Error, Result};

const ENDOFCHAIN: u32 = 0xFFFF_FFFE;
const MAX_REGULAR: u32 = 0xFFFF_FFFA;
const NOSTREAM: u32 = 0xFFFF_FFFF;

#[derive(Debug, Clone)]
struct DirEntry {
    name: String,
    kind: u8,
    left: u32,
    right: u32,
    child: u32,
    start: u32,
    size: u64,
}

pub(crate) struct Cfb<'a> {
    data: &'a [u8],
    sector_size: usize,
    mini_cutoff: u64,
    fat: Vec<u32>,
    minifat: Vec<u32>,
    dirs: Vec<DirEntry>,
    mini_stream: Vec<u8>,
}

fn u16_at(d: &[u8], o: usize) -> Option<u16> {
    d.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    d.get(o..o + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn u64_at(d: &[u8], o: usize) -> Option<u64> {
    d.get(o..o + 8)
        .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
}

fn malformed(m: &str) -> Error {
    Error::Malformed(format!("compound file: {m}"))
}

impl<'a> Cfb<'a> {
    pub(crate) fn parse(data: &'a [u8]) -> Result<Cfb<'a>> {
        if data.len() < 512 || data[..8] != crate::CFB_MAGIC {
            return Err(malformed("bad header"));
        }
        let major = u16_at(data, 0x1A).unwrap_or(3);
        let shift = u16_at(data, 0x1E).unwrap_or(9);
        if !(7..=16).contains(&shift) {
            return Err(malformed("bad sector size"));
        }
        let sector_size = 1usize << shift;
        let mini_cutoff = u64::from(u32_at(data, 0x38).unwrap_or(4096));
        let num_fat = u32_at(data, 0x2C).unwrap_or(0) as usize;
        let dir_start = u32_at(data, 0x30).unwrap_or(ENDOFCHAIN);
        let minifat_start = u32_at(data, 0x3C).unwrap_or(ENDOFCHAIN);
        let mut difat_sector = u32_at(data, 0x44).unwrap_or(ENDOFCHAIN);
        let max_sectors = data.len() / sector_size + 1;

        // DIFAT: the header's 109 entries, then the DIFAT sector chain.
        let mut fat_sectors: Vec<u32> = Vec::new();
        for i in 0..109 {
            let s = u32_at(data, 0x4C + i * 4).unwrap_or(NOSTREAM);
            if s <= MAX_REGULAR {
                fat_sectors.push(s);
            }
        }
        let mut seen = 0usize;
        while difat_sector <= MAX_REGULAR
            && fat_sectors.len() < num_fat.min(max_sectors)
            && seen < max_sectors
        {
            seen += 1;
            let Some(sec) = Self::sector_of(data, sector_size, difat_sector) else {
                break;
            };
            let per = sector_size / 4 - 1;
            for i in 0..per {
                let s = u32_at(sec, i * 4).unwrap_or(NOSTREAM);
                if s <= MAX_REGULAR {
                    fat_sectors.push(s);
                }
            }
            difat_sector = u32_at(sec, per * 4).unwrap_or(ENDOFCHAIN);
        }
        fat_sectors.truncate(num_fat.max(1).min(max_sectors));
        let mut fat = Vec::with_capacity(fat_sectors.len() * sector_size / 4);
        for &s in &fat_sectors {
            if let Some(sec) = Self::sector_of(data, sector_size, s) {
                fat.extend(
                    sec.chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            }
        }
        let mut cfb = Cfb {
            data,
            sector_size,
            mini_cutoff,
            fat,
            minifat: Vec::new(),
            dirs: Vec::new(),
            mini_stream: Vec::new(),
        };

        let dir_bytes = cfb.chain_bytes(dir_start, u64::MAX);
        for e in dir_bytes.chunks_exact(128) {
            let name_len = (u16_at(e, 64).unwrap_or(0) as usize).min(64);
            let units: Vec<u16> = e[..name_len.saturating_sub(2)]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let mut size = u64_at(e, 120).unwrap_or(0);
            if major == 3 {
                size &= 0xFFFF_FFFF;
            }
            cfb.dirs.push(DirEntry {
                name: String::from_utf16_lossy(&units),
                kind: e[66],
                left: u32_at(e, 68).unwrap_or(NOSTREAM),
                right: u32_at(e, 72).unwrap_or(NOSTREAM),
                child: u32_at(e, 76).unwrap_or(NOSTREAM),
                start: u32_at(e, 116).unwrap_or(ENDOFCHAIN),
                size,
            });
            if cfb.dirs.len() > 1_000_000 {
                break;
            }
        }
        let Some(root) = cfb.dirs.first().cloned() else {
            return Err(malformed("empty directory"));
        };
        let mf = cfb.chain_bytes(minifat_start, u64::MAX);
        cfb.minifat = mf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        cfb.mini_stream = cfb.chain_bytes(root.start, root.size);
        Ok(cfb)
    }

    fn sector_of(data: &[u8], size: usize, n: u32) -> Option<&[u8]> {
        let start = (n as usize).checked_add(1)?.checked_mul(size)?;
        if start >= data.len() {
            return None;
        }
        Some(&data[start..(start + size).min(data.len())])
    }

    /// Concatenates a regular sector chain, stopping at `limit` bytes.
    fn chain_bytes(&self, start: u32, limit: u64) -> Vec<u8> {
        let mut out = Vec::new();
        let mut s = start;
        let mut steps = 0usize;
        let max_steps = self
            .fat
            .len()
            .max(1)
            .min(self.data.len() / self.sector_size + 1);
        while s <= MAX_REGULAR && steps <= max_steps && (out.len() as u64) < limit {
            steps += 1;
            let Some(sec) = Self::sector_of(self.data, self.sector_size, s) else {
                break;
            };
            out.extend_from_slice(sec);
            s = self.fat.get(s as usize).copied().unwrap_or(ENDOFCHAIN);
        }
        if (out.len() as u64) > limit {
            out.truncate(limit as usize);
        }
        out
    }

    fn mini_chain_bytes(&self, start: u32, limit: u64) -> Vec<u8> {
        let mut out = Vec::new();
        let mut s = start;
        let mut steps = 0usize;
        while s <= MAX_REGULAR && steps <= self.minifat.len() && (out.len() as u64) < limit {
            steps += 1;
            let off = s as usize * 64;
            let Some(chunk) = self
                .mini_stream
                .get(off..(off + 64).min(self.mini_stream.len()))
            else {
                break;
            };
            if chunk.is_empty() {
                break;
            }
            out.extend_from_slice(chunk);
            s = self.minifat.get(s as usize).copied().unwrap_or(ENDOFCHAIN);
        }
        if (out.len() as u64) > limit {
            out.truncate(limit as usize);
        }
        out
    }

    /// Index of a stream or storage by path (`Name` directly under the
    /// root, or `Storage/Name`; case-insensitive).
    pub(crate) fn find(&self, path: &str) -> Option<usize> {
        let mut cur = 0usize;
        for part in path.split('/') {
            cur = self.find_in(cur, part)?;
        }
        (cur != 0).then_some(cur)
    }

    /// Index of a child of the storage `parent` named `name`.
    fn find_in(&self, parent: usize, name: &str) -> Option<usize> {
        let root = self.dirs.get(parent)?;
        let mut stack = vec![root.child];
        let mut visited = vec![false; self.dirs.len()];
        while let Some(i) = stack.pop() {
            let Some(e) = self.dirs.get(i as usize) else {
                continue;
            };
            if std::mem::replace(&mut visited[i as usize], true) {
                continue;
            }
            if e.kind != 0 && e.name.eq_ignore_ascii_case(name) {
                return Some(i as usize);
            }
            stack.push(e.left);
            stack.push(e.right);
        }
        None
    }

    pub(crate) fn stream(&self, idx: usize) -> Vec<u8> {
        let Some(e) = self.dirs.get(idx) else {
            return Vec::new();
        };
        if e.size < self.mini_cutoff && idx != 0 {
            self.mini_chain_bytes(e.start, e.size)
        } else {
            self.chain_bytes(e.start, e.size)
        }
    }

    pub(crate) fn read(&self, name: &str) -> Option<Vec<u8>> {
        self.find(name).map(|i| self.stream(i))
    }

    /// `PIDSI_TITLE` from the `\x05SummaryInformation` property set.
    pub(crate) fn summary_title(&self) -> Option<String> {
        let d = self.read("\u{5}SummaryInformation")?;
        if u16_at(&d, 0)? != 0xFFFE {
            return None;
        }
        let set = u32_at(&d, 44)? as usize;
        let count = (u32_at(&d, set + 4)? as usize).min(1000);
        let mut codepage = 1252u32;
        let mut title = None;
        for i in 0..count {
            let pid = u32_at(&d, set + 8 + i * 8)?;
            let off = set.checked_add(u32_at(&d, set + 12 + i * 8)? as usize)?;
            let vt = u16_at(&d, off)?;
            match (pid, vt) {
                (1, 2) => codepage = u32::from(u16_at(&d, off + 4)?),
                (2, 0x1E) => title = Some((off, false)),
                (2, 0x1F) => title = Some((off, true)),
                _ => {}
            }
        }
        let (off, wide) = title?;
        let n = (u32_at(&d, off + 4)? as usize).min(4096);
        let s = if wide || codepage == 1200 {
            let bytes = d.get(off + 8..off + 8 + if wide { n * 2 } else { n })?;
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16_lossy(&units)
        } else {
            let bytes = d.get(off + 8..off + 8 + n)?;
            let enc = crate::text::codepage(codepage).unwrap_or(encoding_rs::WINDOWS_1252);
            enc.decode_without_bom_handling(bytes).0.into_owned()
        };
        let s = s
            .trim_matches(char::from(0))
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if s.is_empty() { None } else { Some(s) }
    }
}

/// Little-endian readers shared by the binary formats.
pub(crate) mod le {
    pub(crate) fn u16(d: &[u8], o: usize) -> Option<u16> {
        super::u16_at(d, o)
    }

    pub(crate) fn u32(d: &[u8], o: usize) -> Option<u32> {
        super::u32_at(d, o)
    }

    pub(crate) fn f64(d: &[u8], o: usize) -> Option<f64> {
        super::u64_at(d, o).map(f64::from_bits)
    }
}
