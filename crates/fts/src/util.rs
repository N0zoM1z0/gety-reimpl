//! Small building blocks: varints, little-endian readers, a checksum, a fast
//! hasher and the tombstone bitmap.

use std::hash::{BuildHasherDefault, Hasher};
use std::io;

/// Append `v` as a LEB128 varint.
#[inline]
pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Read a LEB128 varint at `*pos`, advancing it. Malformed or truncated
/// input yields garbage values but never reads out of bounds (missing bytes
/// read as zero).
#[inline]
pub fn get_varint(buf: &[u8], pos: &mut usize) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let Some(&b) = buf.get(*pos) else { return v };
        *pos += 1;
        v |= ((b & 0x7F) as u64) << (shift & 63);
        if b < 0x80 {
            return v;
        }
        shift += 7;
        if shift > 63 {
            return v;
        }
    }
}

#[inline]
pub fn le_u32(buf: &[u8], at: usize) -> u32 {
    match buf.get(at..at + 4) {
        Some(b) => u32::from_le_bytes(b.try_into().unwrap()),
        None => 0,
    }
}

#[inline]
pub fn le_u64(buf: &[u8], at: usize) -> u64 {
    match buf.get(at..at + 8) {
        Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
        None => 0,
    }
}

pub fn corrupt(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.into())
}

/// Cheap 64-bit checksum (detects truncation and torn writes, not tampering).
pub fn checksum(b: &[u8]) -> u64 {
    let mut h = 0x243F_6A88_85A3_08D3u64 ^ b.len() as u64;
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h = (h ^ w).rotate_left(23).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    for &x in chunks.remainder() {
        h = (h ^ x as u64).rotate_left(7).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    h ^ (h >> 29)
}

/// FxHash-style hasher: fast for short keys, fine for an in-process table.
#[derive(Default, Clone, Copy)]
pub struct FxHasher(u64);

const SEED: u64 = 0x51_7C_C1_B7_27_22_0A_95;

impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let r = chunks.remainder();
        if !r.is_empty() {
            let mut w = [0u8; 8];
            w[..r.len()].copy_from_slice(r);
            self.add(u64::from_le_bytes(w));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // Murmur3 finaliser: the multiply-xor steps above leave the low bits
        // (bucket index) depending on the first bytes only.
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^ (h >> 33)
    }
}

pub type FxBuild = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = std::collections::HashMap<K, V, FxBuild>;

/// Hash of a term's bytes (used by the interning tables).
#[inline]
pub fn hash_bytes(b: &[u8]) -> u64 {
    let mut h = FxHasher(b.len() as u64);
    h.write(b);
    h.finish()
}

/// Open-addressing set of byte strings, numbered in insertion order. The
/// caller supplies the hash ([`hash_bytes`]) so it is computed once per
/// token. Strings live back to back in one arena (no allocation per
/// entry); slots carry the upper hash bits so a probe touches an entry only
/// on a likely match.
#[derive(Default)]
pub struct Interner {
    slots: Vec<u64>,               // high 32 bits of the hash | entry + 1; 0 = empty
    entries: Vec<(u64, u32, u32)>, // hash, start, len
    arena: Vec<u8>,
}

const TAG: u64 = 0xFFFF_FFFF_0000_0000;

impl Interner {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn get(&self, i: u32) -> &[u8] {
        let (_, s, l) = self.entries[i as usize];
        &self.arena[s as usize..(s + l) as usize]
    }

    #[inline]
    pub fn hash(&self, i: u32) -> u64 {
        self.entries[i as usize].0
    }

    #[inline]
    fn probe(&self, h: u64, b: &[u8]) -> Result<u32, usize> {
        let mask = self.slots.len() - 1;
        let mut i = h as usize & mask;
        loop {
            let e = self.slots[i];
            if e == 0 {
                return Err(i);
            }
            if e & TAG == h & TAG {
                let id = (e as u32).wrapping_sub(1);
                let (eh, st, ln) = self.entries[id as usize];
                if eh == h && ln as usize == b.len() && &self.arena[st as usize..st as usize + b.len()] == b {
                    return Ok(id);
                }
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub fn find(&self, h: u64, b: &[u8]) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        self.probe(h, b).ok()
    }

    /// Id of `b`, inserting it if new; the flag says whether it was new.
    #[inline]
    pub fn intern(&mut self, h: u64, b: &[u8]) -> (u32, bool) {
        if (self.entries.len() + 1) * 2 > self.slots.len() {
            self.grow();
        }
        match self.probe(h, b) {
            Ok(id) => (id, false),
            Err(slot) => {
                let id = self.entries.len() as u32;
                self.slots[slot] = (h & TAG) | (id as u64 + 1);
                self.entries.push((h, self.arena.len() as u32, b.len() as u32));
                self.arena.extend_from_slice(b);
                (id, true)
            }
        }
    }

    fn grow(&mut self) {
        let n = (self.slots.len() * 2).max(64);
        self.slots = vec![0; n];
        let mask = n - 1;
        for (id, &(h, _, _)) in self.entries.iter().enumerate() {
            let mut i = h as usize & mask;
            while self.slots[i] != 0 {
                i = (i + 1) & mask;
            }
            self.slots[i] = (h & TAG) | (id as u64 + 1);
        }
    }

    /// Forget all entries, keeping the allocations.
    pub fn clear(&mut self) {
        if self.entries.len() * 16 < self.slots.len() && self.slots.len() > 4096 {
            self.slots = Vec::new();
        } else {
            self.slots.fill(0);
        }
        self.entries.clear();
        self.arena.clear();
    }

    pub fn heap_bytes(&self) -> usize {
        self.slots.capacity() * 8 + self.entries.capacity() * 16 + self.arena.capacity()
    }
}

/// A fixed-size bit set (tombstones of one segment).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bitmap {
    words: Vec<u64>,
    ones: u32,
}

impl Bitmap {
    pub fn new(bits: usize) -> Bitmap {
        Bitmap { words: vec![0; bits.div_ceil(64)], ones: 0 }
    }

    #[inline]
    pub fn get(&self, i: u32) -> bool {
        self.words.get(i as usize / 64).is_some_and(|w| w >> (i % 64) & 1 != 0)
    }

    /// Set bit `i`, growing the set if needed; returns whether it was clear.
    pub fn set(&mut self, i: u32) -> bool {
        let w = i as usize / 64;
        if w >= self.words.len() {
            self.words.resize(w + 1, 0);
        }
        let m = 1u64 << (i % 64);
        let was_clear = self.words[w] & m == 0;
        self.words[w] |= m;
        self.ones += was_clear as u32;
        was_clear
    }

    /// Number of set bits.
    #[inline]
    pub fn count(&self) -> u32 {
        self.ones
    }

    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let b = w.trailing_zeros();
                w &= w - 1;
                Some(wi as u32 * 64 + b)
            })
        })
    }

    pub fn heap_bytes(&self) -> usize {
        self.words.capacity() * 8
    }

    /// Serialise as either a delta list or raw words, whichever is smaller.
    pub fn encode(&self, out: &mut Vec<u8>) {
        let mut list = Vec::new();
        let mut prev = 0u32;
        for (n, i) in self.iter().enumerate() {
            put_varint(&mut list, (i - if n == 0 { 0 } else { prev + 1 }) as u64);
            prev = i;
        }
        let raw_len = self.words.len() * 8;
        if list.len() <= raw_len {
            out.push(0);
            put_varint(out, self.ones as u64);
            put_varint(out, list.len() as u64);
            out.extend_from_slice(&list);
        } else {
            out.push(1);
            put_varint(out, self.words.len() as u64);
            for w in &self.words {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
    }

    pub fn decode(buf: &[u8], pos: &mut usize, bits: u32) -> io::Result<Bitmap> {
        let mut bm = Bitmap::new(bits as usize);
        let kind = *buf.get(*pos).ok_or_else(|| corrupt("tombstones truncated"))?;
        *pos += 1;
        match kind {
            0 => {
                let n = get_varint(buf, pos);
                let len = get_varint(buf, pos) as usize;
                let end = pos.checked_add(len).filter(|&e| e <= buf.len()).ok_or_else(|| corrupt("tombstones truncated"))?;
                let mut p = *pos;
                let mut next = 0u64;
                for _ in 0..n {
                    let i = next + get_varint(&buf[..end], &mut p);
                    if i >= bits as u64 {
                        return Err(corrupt("tombstone out of range"));
                    }
                    bm.set(i as u32);
                    next = i + 1;
                }
                *pos = end;
            }
            1 => {
                let words = get_varint(buf, pos) as usize;
                if words > (bits as usize).div_ceil(64) || *pos + words * 8 > buf.len() {
                    return Err(corrupt("tombstones truncated"));
                }
                for w in 0..words {
                    bm.words[w] = le_u64(buf, *pos + w * 8);
                }
                *pos += words * 8;
                bm.ones = bm.words.iter().map(|w| w.count_ones()).sum();
            }
            _ => return Err(corrupt("unknown tombstone encoding")),
        }
        Ok(bm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varints_roundtrip() {
        let mut b = Vec::new();
        let vals = [0u64, 1, 127, 128, 300, 1 << 35, u64::MAX];
        for &v in &vals {
            put_varint(&mut b, v);
        }
        let mut p = 0;
        for &v in &vals {
            assert_eq!(get_varint(&b, &mut p), v);
        }
        assert_eq!(p, b.len());
        // Truncated input never panics.
        let mut p = 0;
        get_varint(&[0x80, 0x80], &mut p);
    }

    #[test]
    fn bitmap_encodings() {
        for bits in [0usize, 1, 64, 1000] {
            for step in [1usize, 3, 500] {
                let mut bm = Bitmap::new(bits);
                for i in (0..bits).step_by(step) {
                    bm.set(i as u32);
                }
                let mut out = Vec::new();
                bm.encode(&mut out);
                let mut p = 0;
                let back = Bitmap::decode(&out, &mut p, bits as u32).unwrap();
                assert_eq!(p, out.len());
                assert_eq!(back.iter().collect::<Vec<_>>(), bm.iter().collect::<Vec<_>>());
                assert_eq!(back.count(), bm.count());
            }
        }
    }
}
