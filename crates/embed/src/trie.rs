//! Byte-wise double-array trie over the vocabulary pieces.
//!
//! Each node `n` owns a `base`; its child for byte `c` lives in slot
//! `base + c` and is valid when that slot's `check` equals `n`. A node's
//! token id (if a piece ends there) is kept in a parallel array. One
//! common-prefix search from a position walks one slot per input byte, so
//! the Viterbi lattice of a piece costs O(bytes × longest match).
//!
//! The 250 k pieces of the XLM-R vocabulary build into about 1.1 M slots
//! (~13 MB) in well under a second.

const FREE: u32 = u32::MAX;
const NO_VALUE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Slot {
    base: u32,
    check: u32,
}

pub(crate) struct DoubleArray {
    slots: Vec<Slot>,
    values: Vec<u32>,
}

impl DoubleArray {
    /// Builds the trie from `(key, value)` pairs. Keys must be non-empty;
    /// for duplicate keys the last value wins.
    pub(crate) fn build(entries: &[(&[u8], u32)]) -> DoubleArray {
        let mut keys: Vec<(&[u8], u32)> = entries.iter().filter(|(k, _)| !k.is_empty()).copied().collect();
        // Stable sort keeps insertion order among duplicates; keep the last.
        keys.sort_by(|a, b| a.0.cmp(b.0));
        let mut dedup: Vec<(&[u8], u32)> = Vec::with_capacity(keys.len());
        for (k, v) in keys {
            match dedup.last_mut() {
                Some(last) if last.0 == k => last.1 = v,
                _ => dedup.push((k, v)),
            }
        }
        let mut b = Builder::new();
        // Depth-first construction with an explicit stack of (node, range, depth).
        let mut stack = vec![(0u32, 0usize, dedup.len(), 0usize)];
        let mut labels: Vec<u8> = Vec::with_capacity(256);
        let mut starts: Vec<usize> = Vec::with_capacity(257);
        while let Some((node, lo, hi, depth)) = stack.pop() {
            let mut i = lo;
            if i < hi && dedup[i].0.len() == depth {
                b.values[node as usize] = dedup[i].1;
                i += 1;
            }
            if i == hi {
                continue;
            }
            labels.clear();
            starts.clear();
            for (j, (k, _)) in dedup.iter().enumerate().take(hi).skip(i) {
                let c = k[depth];
                if labels.last() != Some(&c) {
                    labels.push(c);
                    starts.push(j);
                }
            }
            starts.push(hi);
            let base = b.find_base(&labels);
            b.slots[node as usize].base = base;
            for (n, &c) in labels.iter().enumerate() {
                let child = base + c as u32;
                b.slots[child as usize].check = node;
                stack.push((child, starts[n], starts[n + 1], depth + 1));
            }
        }
        let used = b.slots.iter().rposition(|s| s.check != FREE).map_or(1, |p| p + 1);
        b.slots.truncate(used);
        b.values.truncate(used);
        b.slots.shrink_to_fit();
        b.values.shrink_to_fit();
        DoubleArray {
            slots: b.slots,
            values: b.values,
        }
    }

    /// Calls `f(len, value)` for every key that is a prefix of `bytes`, in
    /// increasing length.
    #[inline]
    pub(crate) fn common_prefixes(&self, bytes: &[u8], mut f: impl FnMut(usize, u32)) {
        let slots = &self.slots[..];
        let mut node = 0u32;
        for (i, &c) in bytes.iter().enumerate() {
            let next = slots[node as usize].base.wrapping_add(c as u32);
            match slots.get(next as usize) {
                Some(s) if s.check == node => node = next,
                _ => return,
            }
            let v = self.values[node as usize];
            if v != NO_VALUE {
                f(i + 1, v);
            }
        }
    }

    /// Value stored for exactly `key`.
    pub(crate) fn get(&self, key: &[u8]) -> Option<u32> {
        let mut node = 0u32;
        for &c in key {
            let next = self.slots[node as usize].base.wrapping_add(c as u32);
            match self.slots.get(next as usize) {
                Some(s) if s.check == node => node = next,
                _ => return None,
            }
        }
        let v = self.values[node as usize];
        (v != NO_VALUE && !key.is_empty()).then_some(v)
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.slots.len() * std::mem::size_of::<Slot>() + self.values.len() * 4
    }
}

const NIL: u32 = u32::MAX;

/// Construction state: the slots plus a doubly linked list of free slots,
/// so a base search only visits free slots.
struct Builder {
    slots: Vec<Slot>,
    values: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    head: u32,
    tail: u32,
}

impl Builder {
    fn new() -> Builder {
        let mut b = Builder {
            slots: Vec::new(),
            values: Vec::new(),
            next: Vec::new(),
            prev: Vec::new(),
            head: NIL,
            tail: NIL,
        };
        b.grow(1 << 16);
        b.occupy(0); // the root
        b
    }

    /// Appends `n` free slots at the end of the array and of the free list.
    fn grow(&mut self, n: usize) {
        let old = self.slots.len();
        let new = old + n;
        self.slots.resize(new, Slot { base: 0, check: FREE });
        self.values.resize(new, NO_VALUE);
        self.next.resize(new, NIL);
        self.prev.resize(new, NIL);
        for i in old..new {
            let i = i as u32;
            self.prev[i as usize] = self.tail;
            if self.tail == NIL {
                self.head = i;
            } else {
                self.next[self.tail as usize] = i;
            }
            self.tail = i;
        }
    }

    fn occupy(&mut self, i: usize) {
        let (p, n) = (self.prev[i], self.next[i]);
        if p == NIL {
            self.head = n;
        } else {
            self.next[p as usize] = n;
        }
        if n == NIL {
            self.tail = p;
        } else {
            self.prev[n as usize] = p;
        }
        self.slots[i].check = 0;
    }

    /// Lowest base (in free-list order) such that every `base + label` is
    /// free; marks those slots as used.
    fn find_base(&mut self, labels: &[u8]) -> u32 {
        let first = labels[0] as usize;
        let mut pos = self.head;
        loop {
            if pos == NIL {
                let start = self.slots.len();
                self.grow(self.slots.len().max(1 << 16));
                pos = start as u32;
            }
            let p = pos as usize;
            if p > first {
                let base = p - first;
                if base + 256 > self.slots.len() {
                    // Room for every label; the new slots join the free list.
                    self.grow(base + 256 - self.slots.len() + (1 << 16));
                }
                if labels[1..].iter().all(|&c| self.slots[base + c as usize].check == FREE) {
                    for &c in labels {
                        self.occupy(base + c as usize);
                    }
                    return base as u32;
                }
            }
            pos = self.next[p];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefixes_and_exact() {
        let keys: Vec<(&[u8], u32)> = vec![
            (b"a", 1),
            (b"ab", 2),
            (b"abc", 3),
            (b"b", 4),
            (b"abd", 5),
            (b"ab", 6),
            ("\u{2581}".as_bytes(), 7),
            ("\u{2581}x".as_bytes(), 8),
        ];
        let t = DoubleArray::build(&keys);
        let mut got = Vec::new();
        t.common_prefixes(b"abcd", |l, v| got.push((l, v)));
        assert_eq!(got, [(1, 1), (2, 6), (3, 3)]);
        assert_eq!(t.get(b"abd"), Some(5));
        assert_eq!(t.get(b"ab"), Some(6));
        assert_eq!(t.get(b"abx"), None);
        assert_eq!(t.get(b""), None);
        assert_eq!(t.get("\u{2581}x".as_bytes()), Some(8));
        let mut got = Vec::new();
        t.common_prefixes("\u{2581}xy".as_bytes(), |l, v| got.push((l, v)));
        assert_eq!(got, [(3, 7), (4, 8)]);
        let mut got = Vec::new();
        t.common_prefixes(b"zzz", |l, v| got.push((l, v)));
        assert!(got.is_empty());
    }

    #[test]
    fn many_random_keys() {
        // Deterministic pseudo-random keys over a small alphabet.
        let mut x = 0x2545F4914F6CDD1Du64;
        let mut owned = Vec::new();
        for i in 0..20000u32 {
            let mut k = Vec::new();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            for j in 0..(1 + x % 9) {
                k.push(b"abcdefgh\xe2\x96\x81"[((x >> (j * 4)) % 11) as usize]);
            }
            owned.push((k, i));
        }
        let keys: Vec<(&[u8], u32)> = owned.iter().map(|(k, v)| (k.as_slice(), *v)).collect();
        let t = DoubleArray::build(&keys);
        let mut last = std::collections::HashMap::new();
        for (k, v) in &owned {
            last.insert(k.clone(), *v);
        }
        for (k, v) in &last {
            assert_eq!(t.get(k), Some(*v));
        }
    }
}
