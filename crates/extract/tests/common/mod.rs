//! Fixture builders: every test document is generated here, nothing is
//! checked in.

#![allow(dead_code)]

use std::io::{Cursor, Write};

use gy_extract::{Error, Extracted, Kind, Options, extract_bytes};
use zip::write::SimpleFileOptions;

pub fn opts() -> Options {
    Options::default()
}

pub fn run(kind: Kind, data: &[u8]) -> Extracted {
    match extract_bytes(kind, data, &opts()) {
        Ok(e) => {
            check(&e, opts().max_bytes);
            e
        }
        Err(e) => panic!("{kind:?} extraction failed: {e}"),
    }
}

/// A deflated zip with the given entries.
pub fn zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    zip_with(entries, zip::CompressionMethod::Deflated)
}

/// A zip with uncompressed entries (fast to build in loops).
pub fn zip_stored(entries: &[(&str, &[u8])]) -> Vec<u8> {
    zip_with(entries, zip::CompressionMethod::Stored)
}

fn zip_with(entries: &[(&str, &[u8])], method: zip::CompressionMethod) -> Vec<u8> {
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let o = SimpleFileOptions::default().compression_method(method);
    for (name, data) in entries {
        w.start_file(*name, o).unwrap();
        w.write_all(data).unwrap();
    }
    w.finish().unwrap().into_inner()
}

pub fn zip_entries(entries: &[(&str, String)]) -> Vec<u8> {
    let v: Vec<(&str, &[u8])> = entries.iter().map(|(n, d)| (*n, d.as_bytes())).collect();
    zip(&v)
}

pub fn zip_str(entries: &[(&str, &str)]) -> Vec<u8> {
    let v: Vec<(&str, &[u8])> = entries.iter().map(|(n, d)| (*n, d.as_bytes())).collect();
    zip(&v)
}

/// Asserts that an extraction neither panicked nor tripped an internal
/// error, and that a successful result is internally consistent.
pub fn no_internal(r: &Result<Extracted, Error>) {
    match r {
        Err(Error::Internal(m)) => panic!("extractor panicked: {m}"),
        Ok(e) => check(e, opts().max_bytes),
        Err(_) => {}
    }
}

/// Output invariants: text within the cap, every range ordered, inside the
/// text and on char boundaries, pages in order.
pub fn check(e: &Extracted, cap: usize) {
    assert!(e.text.len() <= cap);
    let ok = |r: &std::ops::Range<usize>| {
        r.start <= r.end
            && r.end <= e.text.len()
            && e.text.is_char_boundary(r.start)
            && e.text.is_char_boundary(r.end)
    };
    for p in &e.pages {
        assert!(
            ok(&p.range),
            "bad page range {:?} in {} bytes",
            p.range,
            e.text.len()
        );
    }
    for w in e.pages.windows(2) {
        assert!(w[0].number < w[1].number && w[0].range.end <= w[1].range.start);
    }
    for a in &e.anchors {
        assert!(ok(&a.range) && !a.range.is_empty(), "bad anchor {a:?}");
    }
}

/// Truncates and corrupts `data` in many ways; every extraction must
/// return (an error is fine) without panicking.
pub fn fuzz(kind: Kind, data: &[u8]) {
    let o = opts();
    let step = (data.len() / 150).max(1);
    for cut in (0..data.len()).step_by(step) {
        no_internal(&extract_bytes(kind, &data[..cut], &o));
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ data.len() as u64);
    for _ in 0..150 {
        let mut d = data.to_vec();
        for _ in 0..1 + rng.next() % 8 {
            let i = (rng.next() % d.len() as u64) as usize;
            d[i] = rng.next() as u8;
        }
        no_internal(&extract_bytes(kind, &d, &o));
    }
}

/// Corrupts one XML part of a zip package (so the damage reaches the
/// parsers instead of failing the CRC) and re-zips it.
pub fn fuzz_part(kind: Kind, entries: &[(&str, String)], part: &str) {
    let o = opts();
    let original = entries
        .iter()
        .find(|(n, _)| *n == part)
        .map(|(_, d)| d.as_bytes().to_vec())
        .unwrap();
    let mut rng = Rng(0xD1B5_4A32_D192_ED03 ^ original.len() as u64);
    let specials = b"<>&/\"'=:;#x\0\xff";
    for round in 0..200 {
        let mut d = original.clone();
        if round % 4 == 0 {
            d.truncate((rng.next() % d.len() as u64) as usize);
        } else {
            for _ in 0..1 + rng.next() % 6 {
                let i = (rng.next() % d.len().max(1) as u64) as usize;
                let c = specials[(rng.next() % specials.len() as u64) as usize];
                if rng.next() % 2 == 0 && i < d.len() {
                    d[i] = c;
                } else {
                    d.insert(i.min(d.len()), c);
                }
            }
        }
        let rebuilt: Vec<(&str, &[u8])> = entries
            .iter()
            .map(|(n, s)| {
                if *n == part {
                    (*n, &d[..])
                } else {
                    (*n, s.as_bytes())
                }
            })
            .collect();
        no_internal(&extract_bytes(kind, &zip_stored(&rebuilt), &o));
    }
}

/// Tiny deterministic PRNG for corruption tests.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

// ----- compound files -----------------------------------------------------------

const END: u32 = 0xFFFF_FFFE;
const FREE: u32 = 0xFFFF_FFFF;
const FATSECT: u32 = 0xFFFF_FFFD;
const NOSTREAM: u32 = 0xFFFF_FFFF;

fn pad(v: &mut Vec<u8>, to: usize) {
    let r = v.len() % to;
    if r != 0 {
        v.resize(v.len() + to - r, 0);
    }
}

/// Writes a version 3 compound file (512-byte sectors). Streams under
/// 4096 bytes go to the mini stream, larger ones to regular sectors, so
/// both code paths of a reader are exercised.
pub fn cfb(streams: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut mini = Vec::new();
    let mut minifat: Vec<u32> = Vec::new();
    // (start, size, in_mini)
    let mut placement: Vec<(u32, u64, bool)> = Vec::new();
    let mut large: Vec<(usize, &Vec<u8>)> = Vec::new();
    for (i, (_, data)) in streams.iter().enumerate() {
        if data.len() < 4096 {
            let start = (mini.len() / 64) as u32;
            let n = data.len().div_ceil(64).max(1);
            for k in 0..n {
                minifat.push(if k + 1 == n {
                    END
                } else {
                    start + k as u32 + 1
                });
            }
            mini.extend_from_slice(data);
            pad(&mut mini, 64);
            if data.is_empty() {
                mini.resize(mini.len() + 64, 0);
            }
            placement.push((start, data.len() as u64, true));
        } else {
            placement.push((0, data.len() as u64, false));
            large.push((i, data));
        }
    }
    // Regular blobs: mini stream, large streams, minifat, directory.
    let mut sectors: Vec<u8> = Vec::new();
    let mut chains: Vec<(u32, u32)> = Vec::new(); // (first, count)
    let alloc = |blob: &[u8], sectors: &mut Vec<u8>, chains: &mut Vec<(u32, u32)>| -> u32 {
        if blob.is_empty() {
            return END;
        }
        let first = (sectors.len() / 512) as u32;
        sectors.extend_from_slice(blob);
        pad(sectors, 512);
        let count = (sectors.len() / 512) as u32 - first;
        chains.push((first, count));
        first
    };
    let mini_start = alloc(&mini, &mut sectors, &mut chains);
    for (i, data) in &large {
        let s = alloc(data, &mut sectors, &mut chains);
        placement[*i].0 = s;
    }
    let mf_bytes: Vec<u8> = minifat.iter().flat_map(|v| v.to_le_bytes()).collect();
    let minifat_start = alloc(&mf_bytes, &mut sectors, &mut chains);
    let minifat_sectors = mf_bytes.len().div_ceil(512) as u32;

    let mut dir = Vec::new();
    let entry = |name: &str, kind: u8, child: u32, right: u32, start: u32, size: u64| -> Vec<u8> {
        let mut e = vec![0u8; 128];
        let units: Vec<u16> = name.encode_utf16().collect();
        for (k, u) in units.iter().enumerate().take(31) {
            e[k * 2..k * 2 + 2].copy_from_slice(&u.to_le_bytes());
        }
        let name_len = if name.is_empty() {
            0
        } else {
            (units.len().min(31) + 1) * 2
        };
        e[64..66].copy_from_slice(&(name_len as u16).to_le_bytes());
        e[66] = kind;
        e[67] = 1;
        e[68..72].copy_from_slice(&NOSTREAM.to_le_bytes());
        e[72..76].copy_from_slice(&right.to_le_bytes());
        e[76..80].copy_from_slice(&child.to_le_bytes());
        e[116..120].copy_from_slice(&start.to_le_bytes());
        e[120..128].copy_from_slice(&size.to_le_bytes());
        e
    };
    let child = if streams.is_empty() { NOSTREAM } else { 1 };
    dir.extend(entry(
        "Root Entry",
        5,
        child,
        NOSTREAM,
        mini_start,
        mini.len() as u64,
    ));
    for (i, (name, _)) in streams.iter().enumerate() {
        let right = if i + 1 < streams.len() {
            i as u32 + 2
        } else {
            NOSTREAM
        };
        let (start, size, _) = placement[i];
        dir.extend(entry(name, 2, NOSTREAM, right, start, size));
    }
    while dir.len() % 512 != 0 {
        dir.extend(entry("", 0, NOSTREAM, NOSTREAM, END, 0));
    }
    let dir_start = alloc(&dir, &mut sectors, &mut chains);

    let data_sectors = (sectors.len() / 512) as u32;
    let mut nfat = 1u32;
    while (data_sectors + nfat) > nfat * 128 {
        nfat += 1;
    }
    assert!(nfat <= 109, "fixture too large for a header-only DIFAT");
    let total = (data_sectors + nfat) as usize;
    let mut fat = vec![FREE; nfat as usize * 128];
    for (first, count) in chains {
        for k in 0..count {
            fat[(first + k) as usize] = if k + 1 == count { END } else { first + k + 1 };
        }
    }
    for k in 0..nfat {
        fat[(data_sectors + k) as usize] = FATSECT;
    }
    let _ = total;

    let mut out = vec![0u8; 512];
    out[..8].copy_from_slice(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]);
    out[0x18..0x1A].copy_from_slice(&0x3Eu16.to_le_bytes());
    out[0x1A..0x1C].copy_from_slice(&3u16.to_le_bytes());
    out[0x1C..0x1E].copy_from_slice(&0xFFFEu16.to_le_bytes());
    out[0x1E..0x20].copy_from_slice(&9u16.to_le_bytes());
    out[0x20..0x22].copy_from_slice(&6u16.to_le_bytes());
    out[0x2C..0x30].copy_from_slice(&nfat.to_le_bytes());
    out[0x30..0x34].copy_from_slice(&dir_start.to_le_bytes());
    out[0x38..0x3C].copy_from_slice(&4096u32.to_le_bytes());
    out[0x3C..0x40].copy_from_slice(&minifat_start.to_le_bytes());
    out[0x40..0x44].copy_from_slice(&minifat_sectors.to_le_bytes());
    out[0x44..0x48].copy_from_slice(&END.to_le_bytes());
    for i in 0..109usize {
        let v = if (i as u32) < nfat {
            data_sectors + i as u32
        } else {
            FREE
        };
        out[0x4C + i * 4..0x50 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&sectors);
    for v in fat {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// A `\x05SummaryInformation` property set holding a title (code page 1252).
pub fn summary_info(title: &str) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&0xFFFEu16.to_le_bytes());
    v.extend_from_slice(&0u16.to_le_bytes());
    v.extend_from_slice(&0x0002_0006u32.to_le_bytes());
    v.extend_from_slice(&[0u8; 16]);
    v.extend_from_slice(&1u32.to_le_bytes());
    v.extend_from_slice(&[
        0xE0, 0x85, 0x9F, 0xF2, 0xF9, 0x4F, 0x68, 0x10, 0xAB, 0x91, 0x08, 0x00, 0x2B, 0x27, 0xB3,
        0xD9,
    ]);
    v.extend_from_slice(&48u32.to_le_bytes());
    let mut props = Vec::new();
    // codepage: VT_I2 1252
    let cp_off = 8 + 2 * 8;
    props.extend_from_slice(&2u16.to_le_bytes());
    props.extend_from_slice(&0u16.to_le_bytes());
    props.extend_from_slice(&1252u16.to_le_bytes());
    props.extend_from_slice(&0u16.to_le_bytes());
    let title_off = cp_off + props.len();
    let mut t = title.as_bytes().to_vec();
    t.push(0);
    props.extend_from_slice(&0x1Eu16.to_le_bytes());
    props.extend_from_slice(&0u16.to_le_bytes());
    props.extend_from_slice(&(t.len() as u32).to_le_bytes());
    props.extend_from_slice(&t);
    pad(&mut props, 4);
    let size = 8 + 16 + props.len();
    v.extend_from_slice(&(size as u32).to_le_bytes());
    v.extend_from_slice(&2u32.to_le_bytes());
    v.extend_from_slice(&1u32.to_le_bytes());
    v.extend_from_slice(&(cp_off as u32).to_le_bytes());
    v.extend_from_slice(&2u32.to_le_bytes());
    v.extend_from_slice(&(title_off as u32).to_le_bytes());
    v.extend_from_slice(&props);
    v
}

pub fn utf16(s: &str) -> Vec<u8> {
    s.encode_utf16().flat_map(|u| u.to_le_bytes()).collect()
}
