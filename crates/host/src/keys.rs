//! API and MCP keys: random secrets shown once, stored as SHA-256 hashes.
//!
//! A key looks like `gy_api_<32 hex>` or `gy_mcp_<32 hex>`; the store keeps
//! its name, group, creation time and the hash, never the secret.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Group {
    Api,
    Mcp,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyRecord {
    pub name: String,
    pub group: Group,
    pub created_at: String,
    pub sha256: String,
    /// First characters of the secret, to tell keys apart in listings.
    pub hint: String,
}

pub struct KeyStore {
    path: PathBuf,
    keys: Mutex<Vec<KeyRecord>>,
}

impl KeyStore {
    pub fn open(path: &Path) -> KeyStore {
        let keys = std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        KeyStore { path: path.to_path_buf(), keys: Mutex::new(keys) }
    }

    pub fn list(&self, group: Group) -> Vec<KeyRecord> {
        self.keys.lock().unwrap().iter().filter(|k| k.group == group).cloned().collect()
    }

    /// Create a key; returns the secret (shown once).
    pub fn add(&self, group: Group, name: &str, now: String) -> std::io::Result<String> {
        let mut raw = [0u8; 16];
        random_bytes(&mut raw)?;
        let hex: String = raw.iter().map(|b| format!("{b:02x}")).collect();
        let secret = format!("gy_{}_{hex}", if group == Group::Api { "api" } else { "mcp" });
        let rec = KeyRecord { name: name.to_string(), group, created_at: now, sha256: hex_of(&sha256(secret.as_bytes())), hint: secret[..11].to_string() };
        let mut keys = self.keys.lock().unwrap();
        keys.push(rec);
        self.save(&keys)?;
        Ok(secret)
    }

    /// Remove every key of `group` named `name`; returns how many.
    pub fn remove(&self, group: Group, name: &str) -> std::io::Result<usize> {
        let mut keys = self.keys.lock().unwrap();
        let before = keys.len();
        keys.retain(|k| !(k.group == group && k.name == name));
        let n = before - keys.len();
        self.save(&keys)?;
        Ok(n)
    }

    /// The group a presented secret belongs to, if it is a known key.
    pub fn verify(&self, secret: &str) -> Option<Group> {
        self.verify_named(secret).map(|(g, _)| g)
    }

    /// The group and name of the key `secret`, if it is one.
    pub fn verify_named(&self, secret: &str) -> Option<(Group, String)> {
        let h = hex_of(&sha256(secret.as_bytes()));
        self.keys.lock().unwrap().iter().find(|k| constant_time_eq(k.sha256.as_bytes(), h.as_bytes())).map(|k| (k.group, k.name.clone()))
    }

    fn save(&self, keys: &[KeyRecord]) -> std::io::Result<()> {
        let bytes = serde_json::to_vec_pretty(keys).map_err(std::io::Error::other)?;
        crate::paths::write_atomic(&self.path, &bytes)
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

pub fn hex_of(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Cryptographically secure random bytes from the operating system.
pub fn random_bytes(out: &mut [u8]) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Security::Cryptography::{BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom};
        // SAFETY: valid output buffer of the given length; no algorithm handle
        // is needed with the system-preferred RNG flag.
        let st = unsafe { BCryptGenRandom(std::ptr::null_mut(), out.as_mut_ptr(), out.len() as u32, BCRYPT_USE_SYSTEM_PREFERRED_RNG) };
        if st != 0 {
            return Err(std::io::Error::other(format!("BCryptGenRandom failed: {st:#x}")));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        use std::io::Read;
        std::fs::File::open("/dev/urandom")?.read_exact(out)
    }
}

/// SHA-256 (FIPS 180-4), for key hashes and stable names.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
        0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
        0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, c) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    let mut out = [0u8; 32];
    for (i, x) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_vectors() {
        assert_eq!(hex_of(&sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex_of(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let long = vec![b'a'; 1000];
        assert_eq!(hex_of(&sha256(&long)), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    }

    #[test]
    fn keys_roundtrip() {
        let p = std::env::temp_dir().join(format!("gy-keys-{}.json", std::process::id()));
        let s = KeyStore::open(&p);
        let k = s.add(Group::Mcp, "cursor", "now".into()).unwrap();
        assert!(k.starts_with("gy_mcp_") && k.len() == 39);
        assert_eq!(s.verify(&k), Some(Group::Mcp));
        assert_eq!(s.verify("gy_mcp_nope"), None);
        assert_eq!(KeyStore::open(&p).list(Group::Mcp).len(), 1);
        assert_eq!(s.remove(Group::Mcp, "cursor").unwrap(), 1);
        assert_eq!(s.verify(&k), None);
        let _ = std::fs::remove_file(p);
    }
}
