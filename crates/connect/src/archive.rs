//! Unpacking connector code packages: GitHub Release zips and npm
//! tarballs (gzip + tar, read here), with the reference's limits — at most
//! 20 000 entries and 500 MiB unpacked, regular files and directories
//! only, no entry outside the destination.

use flate2::read::GzDecoder;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

/// Largest code package (zip or tarball) accepted.
pub const MAX_PACKAGE_BYTES: u64 = 100 << 20;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_entries: usize,
    pub max_unpacked: u64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { max_entries: 20_000, max_unpacked: 500 << 20 }
    }
}

/// The relative path an entry name stands for, or an error when it would
/// leave the destination.
fn safe_rel(name: &str) -> Result<PathBuf, String> {
    let unsafe_name = || format!("unsafe entry name `{name}`");
    if name.starts_with('/') || name.starts_with('\\') || name.contains('\0') {
        return Err(unsafe_name());
    }
    let mut out = PathBuf::new();
    for part in name.split(['/', '\\']) {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." || part.contains(':') {
            return Err(unsafe_name());
        }
        for c in Path::new(part).components() {
            if !matches!(c, Component::Normal(_)) {
                return Err(unsafe_name());
            }
        }
        out.push(part);
    }
    Ok(out)
}

struct Budget {
    limits: Limits,
    entries: usize,
    bytes: u64,
}

impl Budget {
    fn entry(&mut self) -> Result<(), String> {
        self.entries += 1;
        if self.entries > self.limits.max_entries {
            return Err(format!("the package has more than {} entries", self.limits.max_entries));
        }
        Ok(())
    }

    /// Copy at most the remaining budget; fail when the entry is larger.
    fn copy(&mut self, r: &mut dyn Read, dest: &Path) -> Result<(), String> {
        if let Some(dir) = dest.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        }
        let mut f = std::fs::File::create(dest).map_err(|e| format!("create {}: {e}", dest.display()))?;
        let left = self.limits.max_unpacked - self.bytes;
        let n = io::copy(&mut r.take(left + 1), &mut f).map_err(|e| format!("write {}: {e}", dest.display()))?;
        if n > left {
            return Err(format!("the package is larger than {} bytes unpacked", self.limits.max_unpacked));
        }
        self.bytes += n;
        Ok(())
    }
}

/// Unpack a zip whose root is the connector directory.
pub fn extract_zip(file: &Path, dest: &Path, limits: Limits) -> Result<(), String> {
    let f = std::fs::File::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| format!("not a ZIP archive: {e}"))?;
    if z.len() > limits.max_entries {
        return Err(format!("the package has more than {} entries", limits.max_entries));
    }
    let mut budget = Budget { limits, entries: 0, bytes: 0 };
    for i in 0..z.len() {
        budget.entry()?;
        let (name, is_dir, method, symlink, encrypted) = {
            let e = z.by_index_raw(i).map_err(|e| format!("zip entry {i}: {e}"))?;
            (e.name().to_string(), e.is_dir(), e.compression(), e.is_symlink(), e.encrypted())
        };
        if encrypted {
            return Err(format!("`{name}` is an encrypted entry"));
        }
        if symlink {
            return Err(format!("`{name}` is a symbolic link entry"));
        }
        if !matches!(method, zip::CompressionMethod::Stored | zip::CompressionMethod::Deflated) {
            return Err(format!("`{name}` uses compression method {method}; only stored and deflate are supported"));
        }
        let rel = safe_rel(&name)?;
        if rel.as_os_str().is_empty() {
            continue;
        }
        let out = dest.join(&rel);
        if is_dir {
            std::fs::create_dir_all(&out).map_err(|e| format!("create {}: {e}", out.display()))?;
            continue;
        }
        let mut e = z.by_index(i).map_err(|e| format!("zip entry `{name}`: {e}"))?;
        budget.copy(&mut e, &out)?;
    }
    Ok(())
}

/// Unpack an npm tarball: every entry must be under `package/`, which is
/// stripped.
pub fn extract_npm_tgz(file: &Path, dest: &Path, limits: Limits) -> Result<(), String> {
    extract_tgz_under(file, dest, limits, Some("package"))
}

/// Unpack a gzip-compressed tarball as is (same limits and checks).
pub fn extract_tgz(file: &Path, dest: &Path, limits: Limits) -> Result<(), String> {
    extract_tgz_under(file, dest, limits, None)
}

fn extract_tgz_under(file: &Path, dest: &Path, limits: Limits, prefix: Option<&str>) -> Result<(), String> {
    let f = std::fs::File::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
    let mut tar = TarReader::new(GzDecoder::new(io::BufReader::new(f)));
    let mut budget = Budget { limits, entries: 0, bytes: 0 };
    while let Some(h) = tar.next_header()? {
        budget.entry()?;
        let rel = safe_rel(&h.path)?;
        let mut comps = rel.components();
        if let Some(prefix) = prefix
            && comps.next().and_then(|c| c.as_os_str().to_str()) != Some(prefix)
        {
            return Err(format!("entry `{}` is not under {prefix}/", h.path));
        }
        let inner: PathBuf = comps.collect();
        match h.kind {
            EntryKind::Dir => {
                if !inner.as_os_str().is_empty() {
                    std::fs::create_dir_all(dest.join(&inner)).map_err(|e| format!("create {}: {e}", inner.display()))?;
                }
                tar.skip_data(&h)?;
            }
            EntryKind::File => {
                if inner.as_os_str().is_empty() {
                    return Err(format!("entry `{}` has no file name", h.path));
                }
                let mut data = tar.data(&h);
                budget.copy(&mut data, &dest.join(&inner))?;
                let rest = data.limit();
                tar.finish_data(&h, rest)?;
            }
            EntryKind::Other(t) => return Err(format!("`{}` is not a regular file or directory (tar type {:?})", h.path, t as char)),
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryKind {
    File,
    Dir,
    Other(u8),
}

#[derive(Debug)]
struct Header {
    path: String,
    size: u64,
    kind: EntryKind,
}

/// A minimal ustar/pax/GNU tar reader: regular files and directories,
/// long names from pax `path` records and GNU `L` entries.
struct TarReader<R: Read> {
    r: R,
}

fn octal(field: &[u8]) -> Result<u64, String> {
    // GNU base-256 for large sizes.
    if field.first().is_some_and(|b| b & 0x80 != 0) {
        let mut n: u64 = (field[0] & 0x7f) as u64;
        for &b in &field[1..] {
            n = n.checked_mul(256).ok_or("tar size overflow")? | b as u64;
        }
        return Ok(n);
    }
    let s: String = field.iter().take_while(|&&b| b != 0).map(|&b| b as char).collect();
    let s = s.trim();
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|_| format!("bad tar number {s:?}"))
}

fn cstr(field: &[u8]) -> String {
    String::from_utf8_lossy(&field[..field.iter().position(|&b| b == 0).unwrap_or(field.len())]).into_owned()
}

fn padded(size: u64) -> u64 {
    size.div_ceil(512) * 512
}

impl<R: Read> TarReader<R> {
    fn new(r: R) -> Self {
        TarReader { r }
    }

    fn read_block(&mut self) -> Result<Option<[u8; 512]>, String> {
        let mut b = [0u8; 512];
        let mut n = 0;
        while n < 512 {
            match self.r.read(&mut b[n..]) {
                Ok(0) if n == 0 => return Ok(None),
                Ok(0) => return Err("truncated tar archive".into()),
                Ok(k) => n += k,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(format!("reading the tarball: {e}")),
            }
        }
        Ok(Some(b))
    }

    fn read_exact_vec(&mut self, size: u64) -> Result<Vec<u8>, String> {
        if size > 1 << 20 {
            return Err("tar extended header too large".into());
        }
        let mut v = vec![0u8; padded(size) as usize];
        self.r.read_exact(&mut v).map_err(|e| format!("reading the tarball: {e}"))?;
        v.truncate(size as usize);
        Ok(v)
    }

    fn next_header(&mut self) -> Result<Option<Header>, String> {
        let mut long_name: Option<String> = None;
        loop {
            let Some(b) = self.read_block()? else { return Ok(None) };
            if b.iter().all(|&x| x == 0) {
                return Ok(None);
            }
            let sum: u64 = b.iter().enumerate().map(|(i, &x)| if (148..156).contains(&i) { 32 } else { x as u64 }).sum();
            if octal(&b[148..156])? != sum {
                return Err("tar header checksum mismatch".into());
            }
            let size = octal(&b[124..136])?;
            let typeflag = b[156];
            match typeflag {
                b'x' => {
                    let data = self.read_exact_vec(size)?;
                    if let Some(p) = pax_path(&data) {
                        long_name = Some(p);
                    }
                    continue;
                }
                b'g' => {
                    self.read_exact_vec(size)?;
                    continue;
                }
                b'L' => {
                    let data = self.read_exact_vec(size)?;
                    long_name = Some(cstr(&data));
                    continue;
                }
                _ => {}
            }
            let path = match long_name.take() {
                Some(p) => p,
                None => {
                    let name = cstr(&b[0..100]);
                    let prefix = if &b[257..262] == b"ustar" { cstr(&b[345..500]) } else { String::new() };
                    if prefix.is_empty() { name } else { format!("{prefix}/{name}") }
                }
            };
            let kind = match typeflag {
                b'0' | 0 | b'7' => EntryKind::File,
                b'5' => EntryKind::Dir,
                t => EntryKind::Other(t),
            };
            return Ok(Some(Header { path, size, kind }));
        }
    }

    fn data(&mut self, h: &Header) -> io::Take<&mut R> {
        (&mut self.r).take(h.size)
    }

    /// After reading the data of `h` (with `rest` bytes unread), skip the
    /// rest and the padding.
    fn finish_data(&mut self, h: &Header, rest: u64) -> Result<(), String> {
        let skip = rest + (padded(h.size) - h.size);
        io::copy(&mut (&mut self.r).take(skip), &mut io::sink()).map_err(|e| format!("reading the tarball: {e}"))?;
        Ok(())
    }

    fn skip_data(&mut self, h: &Header) -> Result<(), String> {
        self.finish_data(h, h.size)
    }
}

/// The `path` record of a pax extended header (`<len> path=<value>\n`).
fn pax_path(data: &[u8]) -> Option<String> {
    let mut rest = data;
    while !rest.is_empty() {
        let sp = rest.iter().position(|&b| b == b' ')?;
        let len: usize = std::str::from_utf8(&rest[..sp]).ok()?.parse().ok()?;
        if len > rest.len() || len <= sp + 1 {
            return None;
        }
        let rec = &rest[sp + 1..len - 1];
        if let Some(v) = rec.strip_prefix(b"path=") {
            return Some(String::from_utf8_lossy(v).into_owned());
        }
        rest = &rest[len..];
    }
    None
}

/// Write the regular files `files` (relative to `root`, `/`-separated in
/// the archive) as a gzip-compressed ustar archive at `dest`. Names longer
/// than ustar's 100 bytes are split into its prefix field.
pub fn write_tgz(dest: &Path, root: &Path, files: &[PathBuf]) -> Result<(), String> {
    use std::io::Write;
    let f = std::fs::File::create(dest).map_err(|e| format!("create {}: {e}", dest.display()))?;
    let mut gz = flate2::write::GzEncoder::new(io::BufWriter::new(f), flate2::Compression::fast());
    for rel in files {
        let name = rel.to_string_lossy().replace('\\', "/");
        let path = root.join(rel);
        let size = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?.len();
        gz.write_all(&ustar_header(&name, size)?).map_err(|e| e.to_string())?;
        let mut src = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let n = io::copy(&mut src, &mut gz).map_err(|e| e.to_string())?;
        if n != size {
            return Err(format!("{} changed while being packed", path.display()));
        }
        let pad = (padded(size) - size) as usize;
        gz.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
    }
    gz.write_all(&[0u8; 1024]).map_err(|e| e.to_string())?;
    gz.finish().and_then(|mut w| w.flush()).map_err(|e| e.to_string())
}

fn ustar_header(name: &str, size: u64) -> Result<[u8; 512], String> {
    let mut b = [0u8; 512];
    let (prefix, base) = if name.len() <= 100 {
        ("", name)
    } else {
        // Split at a '/' so that the prefix fits 155 bytes and the rest 100.
        let cut = name.char_indices().filter(|&(i, c)| c == '/' && i <= 155 && name.len() - i - 1 <= 100).map(|(i, _)| i).next_back();
        match cut {
            Some(i) => (&name[..i], &name[i + 1..]),
            None => return Err(format!("name too long for a tar archive: {name}")),
        }
    };
    b[..base.len()].copy_from_slice(base.as_bytes());
    b[100..108].copy_from_slice(b"0000644\0");
    b[108..116].copy_from_slice(b"0000000\0");
    b[116..124].copy_from_slice(b"0000000\0");
    b[124..136].copy_from_slice(format!("{size:011o}\0").as_bytes());
    b[136..148].copy_from_slice(b"00000000000\0");
    b[156] = b'0';
    b[257..263].copy_from_slice(b"ustar\0");
    b[263..265].copy_from_slice(b"00");
    b[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
    b[148..156].copy_from_slice(b"        ");
    let sum: u64 = b.iter().map(|&x| u64::from(x)).sum();
    b[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    Ok(b)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;

    /// A tar header block for tests.
    pub fn tar_header(name: &str, size: u64, typeflag: u8) -> [u8; 512] {
        let mut b = [0u8; 512];
        b[..name.len()].copy_from_slice(name.as_bytes());
        b[100..108].copy_from_slice(b"0000644\0");
        b[124..136].copy_from_slice(format!("{size:011o}\0").as_bytes());
        b[136..148].copy_from_slice(b"00000000000\0");
        b[156] = typeflag;
        b[257..263].copy_from_slice(b"ustar\0");
        b[263..265].copy_from_slice(b"00");
        b[148..156].copy_from_slice(b"        ");
        let sum: u64 = b.iter().map(|&x| x as u64).sum();
        b[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        b
    }

    /// A gzip-compressed tarball of `(name, data, typeflag)` entries.
    pub fn tgz(entries: &[(&str, &[u8], u8)]) -> Vec<u8> {
        let mut tar = Vec::new();
        for (name, data, t) in entries {
            if name.len() > 100 {
                let rec = format!("path={name}\n");
                let mut len = rec.len() + 3;
                if format!("{len} {rec}").len() != len {
                    len += 1;
                }
                let pax = format!("{len} {rec}");
                tar.extend_from_slice(&tar_header("PaxHeader", pax.len() as u64, b'x'));
                tar.extend_from_slice(pax.as_bytes());
                tar.resize(padded(tar.len() as u64) as usize, 0);
                tar.extend_from_slice(&tar_header("long", data.len() as u64, *t));
            } else {
                tar.extend_from_slice(&tar_header(name, data.len() as u64, *t));
            }
            tar.extend_from_slice(data);
            tar.resize(padded(tar.len() as u64) as usize, 0);
        }
        tar.extend_from_slice(&[0u8; 1024]);
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gz.write_all(&tar).unwrap();
        gz.finish().unwrap()
    }

    pub fn zip_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut w = zip::ZipWriter::new(io::Cursor::new(Vec::new()));
        for (name, data) in entries {
            w.start_file(*name, zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored)).unwrap();
            w.write_all(data).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gy-archive-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn names() {
        assert_eq!(safe_rel("a/b/./c.ts").unwrap(), PathBuf::from("a").join("b").join("c.ts"));
        for bad in ["../x", "a/../../x", "/etc/passwd", "C:/x", "\\\\srv\\x"] {
            assert!(safe_rel(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn npm_tarball() {
        let d = dir("tgz");
        let long = format!("package/{}/deep.txt", "n".repeat(120));
        let t = tgz(&[("package/", b"", b'5'), ("package/package.json", b"{\"name\":\"x\"}", b'0'), ("package/lib/main.js", b"export default 1;", b'0'), (&long, b"deep", b'0')]);
        std::fs::write(d.join("p.tgz"), &t).unwrap();
        let out = d.join("out");
        extract_npm_tgz(&d.join("p.tgz"), &out, Limits::default()).unwrap();
        assert_eq!(std::fs::read_to_string(out.join("package.json")).unwrap(), "{\"name\":\"x\"}");
        assert_eq!(std::fs::read_to_string(out.join("lib/main.js")).unwrap(), "export default 1;");
        assert_eq!(std::fs::read_to_string(out.join("n".repeat(120)).join("deep.txt")).unwrap(), "deep");

        let check = |entries: &[(&str, &[u8], u8)], limits: Limits| {
            std::fs::write(d.join("b.tgz"), tgz(entries)).unwrap();
            let o = d.join("bad");
            let _ = std::fs::remove_dir_all(&o);
            extract_npm_tgz(&d.join("b.tgz"), &o, limits).unwrap_err()
        };
        assert!(check(&[("other/x", b"1", b'0')], Limits::default()).contains("not under package/"));
        assert!(check(&[("package/../../x", b"1", b'0')], Limits::default()).contains("unsafe"));
        assert!(check(&[("package/link", b"", b'2')], Limits::default()).contains("not a regular file"));
        assert!(check(&[("package/a", b"1", b'0'), ("package/b", b"2", b'0')], Limits { max_entries: 1, max_unpacked: 100 }).contains("entries"));
        assert!(check(&[("package/a", &[7u8; 100], b'0')], Limits { max_entries: 10, max_unpacked: 99 }).contains("unpacked"));

        // Plain tarballs keep their layout ("./" prefixes are harmless).
        std::fs::write(d.join("plain.tgz"), tgz(&[("./", b"", b'5'), ("./lib/libx.so", b"elf", b'0'), ("VERSION", b"1", b'0')])).unwrap();
        extract_tgz(&d.join("plain.tgz"), &d.join("plain"), Limits::default()).unwrap();
        assert_eq!(std::fs::read(d.join("plain/lib/libx.so")).unwrap(), b"elf");
        assert_eq!(std::fs::read(d.join("plain/VERSION")).unwrap(), b"1");
        // Our own writer round-trips, long names included.
        let src = d.join("src");
        let long = format!("{}/{}", "d".repeat(120), "f".repeat(90));
        for (rel, body) in [("a.txt", "alpha"), ("sub/b.bin", "beta"), (long.as_str(), "long")] {
            std::fs::create_dir_all(src.join(rel).parent().unwrap()).unwrap();
            std::fs::write(src.join(rel), body).unwrap();
        }
        let rels: Vec<PathBuf> = ["a.txt", "sub/b.bin", long.as_str()].iter().map(PathBuf::from).collect();
        write_tgz(&d.join("mine.tgz"), &src, &rels).unwrap();
        extract_tgz(&d.join("mine.tgz"), &d.join("mine"), Limits::default()).unwrap();
        assert_eq!(std::fs::read_to_string(d.join("mine/sub/b.bin")).unwrap(), "beta");
        assert_eq!(std::fs::read_to_string(d.join("mine").join(&long)).unwrap(), "long");
        std::fs::write(d.join("evil.tgz"), tgz(&[("../x", b"1", b'0')])).unwrap();
        assert!(extract_tgz(&d.join("evil.tgz"), &d.join("evil"), Limits::default()).unwrap_err().contains("unsafe"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn zip_packages() {
        let d = dir("zip");
        std::fs::write(d.join("ok.zip"), zip_of(&[("manifest.json", b"{}"), ("lib/main.js", b"1")])).unwrap();
        extract_zip(&d.join("ok.zip"), &d.join("out"), Limits::default()).unwrap();
        assert_eq!(std::fs::read(d.join("out/lib/main.js")).unwrap(), b"1");
        std::fs::write(d.join("bad.zip"), zip_of(&[("../evil", b"x")])).unwrap();
        assert!(extract_zip(&d.join("bad.zip"), &d.join("out2"), Limits::default()).unwrap_err().contains("unsafe"));
        std::fs::write(d.join("big.zip"), zip_of(&[("a", &[1u8; 64])])).unwrap();
        assert!(extract_zip(&d.join("big.zip"), &d.join("out3"), Limits { max_entries: 5, max_unpacked: 10 }).unwrap_err().contains("unpacked"));
        std::fs::write(d.join("junk.zip"), b"not a zip").unwrap();
        assert!(extract_zip(&d.join("junk.zip"), &d.join("out4"), Limits::default()).unwrap_err().contains("not a ZIP"));
        let _ = std::fs::remove_dir_all(d);
    }
}
