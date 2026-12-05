//! Toneless pinyin readings for Han characters.
//!
//! The built-in table takes the primary reading of every character from the
//! `pinyin` crate (pinyin-data, MIT) and adds the alternative readings of a
//! hand-curated list of common polyphonic characters (`data/heteronyms.txt`).
//! Rare literary readings are left out on purpose: they mostly produce
//! surprising matches. `ü` is spelled `v` (`lv`, `nve`), the way users type.
//!
//! [`PinyinTable::from_listary_table`] reads the reference application's
//! own table format instead, so a machine with Listary installed can opt
//! into exactly the same readings (the file is read in place, never copied
//! into this project).
//!
//! Layout: CSR over `BASE..=LAST` — `offsets[c - BASE]..offsets[c - BASE + 1]`
//! index `readings` (syllable ids); `letters[c - BASE]` is the union of the
//! letters of all readings, used by the scan prefilter.

use pinyin::ToPinyin;
use std::collections::HashMap;
use std::sync::OnceLock;

/// First code point covered (`〇`, ideographic zero).
pub const BASE: u32 = 0x3007;
/// Last code point covered (end of the CJK Unified Ideographs block).
pub const LAST: u32 = 0x9FFF;

const HETERONYMS: &str = include_str!("../data/heteronyms.txt");

pub struct PinyinTable {
    syllables: Vec<Box<str>>,
    offsets: Vec<u32>,
    readings: Vec<u16>,
    letters: Vec<u32>,
    /// Content fingerprint, persisted with index snapshots (masks depend on it).
    fingerprint: u32,
}

static TABLE: OnceLock<PinyinTable> = OnceLock::new();

fn letters_of(s: &str) -> u32 {
    s.bytes().filter(u8::is_ascii_lowercase).fold(0, |m, b| m | 1 << (b - b'a'))
}

/// Accumulates per-char readings, then freezes into the CSR layout.
#[derive(Default)]
struct Builder {
    syllables: Vec<Box<str>>,
    ids: HashMap<Box<str>, u16>,
    per_char: Vec<Vec<u16>>,
}

impl Builder {
    fn new() -> Self {
        Builder { per_char: vec![Vec::new(); (LAST - BASE + 1) as usize], ..Default::default() }
    }

    fn add(&mut self, cp: u32, reading: &str) {
        if !(BASE..=LAST).contains(&cp) || reading.is_empty() {
            return;
        }
        let r: Box<str> = reading.replace('ü', "v").to_ascii_lowercase().into();
        let id = match self.ids.get(&r) {
            Some(&id) => id,
            None => {
                let id = self.syllables.len() as u16;
                self.syllables.push(r.clone());
                self.ids.insert(r, id);
                id
            }
        };
        let slot = &mut self.per_char[(cp - BASE) as usize];
        if !slot.contains(&id) {
            slot.push(id);
        }
    }

    fn finish(self) -> PinyinTable {
        let mut offsets = Vec::with_capacity(self.per_char.len() + 1);
        let mut readings = Vec::new();
        let mut letters = Vec::with_capacity(self.per_char.len());
        let mut fp: u32 = 0x811C_9DC5;
        for (i, ids) in self.per_char.iter().enumerate() {
            offsets.push(readings.len() as u32);
            let mut mask = 0;
            for &id in ids {
                let s = &self.syllables[id as usize];
                mask |= letters_of(s);
                for b in (i as u32).to_le_bytes().iter().chain(s.as_bytes()) {
                    fp = (fp ^ *b as u32).wrapping_mul(0x0100_0193);
                }
            }
            letters.push(mask);
            readings.extend_from_slice(ids);
        }
        offsets.push(readings.len() as u32);
        PinyinTable { syllables: self.syllables, offsets, readings, letters, fingerprint: fp }
    }
}

#[derive(Debug)]
pub struct TableError(pub String);

impl std::fmt::Display for TableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "pinyin table: {}", self.0)
    }
}

impl std::error::Error for TableError {}

impl PinyinTable {
    /// The built-in table (primary readings + curated heteronyms).
    pub fn builtin() -> PinyinTable {
        let mut b = Builder::new();
        for cp in BASE..=LAST {
            if let Some(py) = char::from_u32(cp).and_then(|c| c.to_pinyin()) {
                b.add(cp, py.plain());
            }
        }
        b.add(BASE, "ling"); // 〇
        for line in HETERONYMS.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(chars) = parts.next() else { continue };
            let readings: Vec<&str> = parts.collect();
            for c in chars.chars() {
                for r in &readings {
                    b.add(c as u32, r);
                }
            }
        }
        b.finish()
    }

    /// Parse the reference application's table format (`cnmatch.bin`):
    /// `u16 n` + `n` .NET length-prefixed strings (syllables), `u16 g` +
    /// `g` groups (`u8 len` + `len` u16 syllable ids), `u16 m` + `m` i16
    /// entries for U+3007.. (-1 = none, `< n` = one syllable, else group
    /// `entry - n`).
    pub fn from_listary_table(bytes: &[u8]) -> Result<PinyinTable, TableError> {
        let mut r = ByteReader { b: bytes, o: 0 };
        let n = r.u16()? as usize;
        let mut syl = Vec::with_capacity(n);
        for _ in 0..n {
            syl.push(r.dotnet_string()?);
        }
        let g = r.u16()? as usize;
        let mut groups = Vec::with_capacity(g);
        for _ in 0..g {
            let k = r.u8()? as usize;
            let mut v = Vec::with_capacity(k);
            for _ in 0..k {
                v.push(r.u16()? as usize);
            }
            groups.push(v);
        }
        let m = r.u16()? as usize;
        let mut b = Builder::new();
        for i in 0..m {
            let e = r.u16()? as i16;
            let cp = BASE + i as u32;
            if e < 0 {
                continue;
            }
            let e = e as usize;
            if e < n {
                b.add(cp, &syl[e]);
            } else {
                let grp = groups.get(e - n).ok_or_else(|| TableError(format!("bad group {e}")))?;
                for &s in grp {
                    b.add(cp, syl.get(s).ok_or_else(|| TableError(format!("bad syllable {s}")))?);
                }
            }
        }
        Ok(b.finish())
    }

    /// Install `table` as the process-wide table. Must happen before the
    /// first use of [`PinyinTable::global`]; returns `false` otherwise.
    pub fn install(table: PinyinTable) -> bool {
        TABLE.set(table).is_ok()
    }

    /// The process-wide table (the built-in one unless another was installed).
    pub fn global() -> &'static PinyinTable {
        TABLE.get_or_init(PinyinTable::builtin)
    }

    /// Whether `c` may have readings (cheap range test, no table access).
    #[inline]
    pub fn is_candidate(c: char) -> bool {
        (BASE..=LAST).contains(&(c as u32))
    }

    /// Syllable ids for `c` (empty if it has no reading).
    #[inline]
    pub fn reading_ids(&self, c: char) -> &[u16] {
        let cp = c as u32;
        if !(BASE..=LAST).contains(&cp) {
            return &[];
        }
        let i = (cp - BASE) as usize;
        &self.readings[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    #[inline]
    pub fn syllable(&self, id: u16) -> &str {
        &self.syllables[id as usize]
    }

    /// Readings of `c` as strings.
    pub fn readings(&self, c: char) -> impl Iterator<Item = &str> + '_ {
        self.reading_ids(c).iter().map(|&id| self.syllable(id))
    }

    /// Union of the letters of all readings of `c` (bit `n` = letter `a + n`).
    #[inline]
    pub fn letters(&self, c: char) -> u32 {
        let cp = c as u32;
        if !(BASE..=LAST).contains(&cp) {
            return 0;
        }
        self.letters[(cp - BASE) as usize]
    }

    pub fn syllable_count(&self) -> usize {
        self.syllables.len()
    }

    /// Number of characters that have at least one reading.
    pub fn covered_chars(&self) -> usize {
        self.offsets.windows(2).filter(|w| w[1] > w[0]).count()
    }

    /// Number of characters with more than one reading.
    pub fn polyphonic_chars(&self) -> usize {
        self.offsets.windows(2).filter(|w| w[1] > w[0] + 1).count()
    }

    pub fn fingerprint(&self) -> u32 {
        self.fingerprint
    }
}

struct ByteReader<'a> {
    b: &'a [u8],
    o: usize,
}

impl ByteReader<'_> {
    fn u8(&mut self) -> Result<u8, TableError> {
        let v = *self.b.get(self.o).ok_or_else(|| TableError("truncated".into()))?;
        self.o += 1;
        Ok(v)
    }
    fn u16(&mut self) -> Result<u16, TableError> {
        Ok(u16::from_le_bytes([self.u8()?, self.u8()?]))
    }
    /// .NET `BinaryWriter.Write(string)`: 7-bit length prefix + UTF-8.
    fn dotnet_string(&mut self) -> Result<String, TableError> {
        let mut n = 0usize;
        let mut shift = 0;
        loop {
            let x = self.u8()?;
            n |= ((x & 0x7F) as usize) << shift;
            shift += 7;
            if x < 0x80 {
                break;
            }
            if shift > 28 {
                return Err(TableError("bad string length".into()));
            }
        }
        let end = self.o.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| TableError("truncated string".into()))?;
        let s = std::str::from_utf8(&self.b[self.o..end]).map_err(|e| TableError(e.to_string()))?;
        self.o = end;
        Ok(s.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_readings() {
        let t = PinyinTable::global();
        let r = |c| t.readings(c).collect::<Vec<_>>();
        assert_eq!(r('中')[0], "zhong");
        assert!(r('行').contains(&"xing") && r('行').contains(&"hang"));
        assert!(r('长').contains(&"chang") && r('长').contains(&"zhang"));
        assert_eq!(r('女'), ["nv"]);
        assert_eq!(r('〇'), ["ling"]);
        assert_eq!(r('草'), ["cao"], "rare readings are not added");
        assert!(r('a').is_empty());
        assert!(t.syllable_count() > 380 && t.syllable_count() < 450);
    }

    #[test]
    fn parses_reference_format() {
        // n=2 syllables, g=1 group [0,1], m=3 entries: zero->0, none, group.
        let mut b = vec![2, 0, 4];
        b.extend_from_slice(b"ling");
        b.push(4);
        b.extend_from_slice(b"hang");
        b.extend_from_slice(&[1, 0, 2, 0, 0, 1, 0, 3, 0]);
        for e in [0i16, -1, 2] {
            b.extend_from_slice(&e.to_le_bytes());
        }
        let t = PinyinTable::from_listary_table(&b).unwrap();
        assert_eq!(t.readings('〇').collect::<Vec<_>>(), ["ling"]);
        assert_eq!(t.readings('\u{3009}').collect::<Vec<_>>(), ["ling", "hang"]);
        assert!(t.readings('\u{3008}').next().is_none());
    }
}
