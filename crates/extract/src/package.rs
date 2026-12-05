//! Zip containers (OOXML, OpenDocument, EPUB, HWPX) with decompression
//! limits, plus Open Packaging Conventions relationships.
//!
//! Limits: at most [`MAX_INFLATE`] decompressed bytes per document across
//! all entries, entries whose declared size exceeds the remaining budget are
//! refused up front, and an entry that inflates past 32 MiB at a ratio above
//! [`MAX_RATIO`]:1 is treated as a bomb. Deflate cannot exceed ~1032:1, so the
//! ratio check only fires on hostile or corrupt input.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Cursor, Read, Seek};

use quick_xml::Reader;
use quick_xml::events::Event;
use zip::ZipArchive;
use zip::read::ZipFile;

use crate::error::{Error, LimitExceeded, Result};
use crate::xml;

pub(crate) const MAX_INFLATE: u64 = 512 << 20;
const RATIO_FLOOR: u64 = 32 << 20;
const MAX_RATIO: u64 = 250;
const MAX_ENTRIES: usize = 100_000;

pub(crate) type XmlReader<'a> = Reader<Box<dyn BufRead + 'a>>;

pub(crate) struct Package<R: Read + Seek> {
    zip: ZipArchive<R>,
    budget: u64,
    lower: Option<HashMap<String, String>>,
}

/// A decompressing entry reader that enforces the package limits.
pub(crate) struct Entry<'a, R: Read> {
    file: ZipFile<'a, R>,
    budget: &'a mut u64,
    read: u64,
    compressed: u64,
}

impl<R: Read> Read for Entry<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(buf)?;
        let n64 = n as u64;
        if n64 > *self.budget {
            return Err(io::Error::other(LimitExceeded(
                "decompressed size limit (512 MiB) exceeded",
            )));
        }
        *self.budget -= n64;
        self.read += n64;
        if self.read > RATIO_FLOOR && self.read / self.compressed.max(1) > MAX_RATIO {
            return Err(io::Error::other(LimitExceeded(
                "suspicious compression ratio",
            )));
        }
        Ok(n)
    }
}

impl<R: Read + Seek> Package<R> {
    pub(crate) fn open(r: R) -> Result<Self> {
        let zip = ZipArchive::new(r)?;
        if zip.len() > MAX_ENTRIES {
            return Err(Error::TooLarge(format!("{} zip entries", zip.len())));
        }
        Ok(Package {
            zip,
            budget: MAX_INFLATE,
            lower: None,
        })
    }

    /// Entry index by name: exact, then case-insensitive with `\` as `/`
    /// (OPC part names are case-insensitive).
    pub(crate) fn index(&mut self, name: &str) -> Option<usize> {
        let name = name.trim_start_matches('/');
        if let Some(i) = self.zip.index_for_name(name) {
            return Some(i);
        }
        if self.lower.is_none() {
            let mut m = HashMap::new();
            for n in self.zip.file_names() {
                let key = n
                    .replace('\\', "/")
                    .trim_start_matches('/')
                    .to_ascii_lowercase();
                m.entry(key).or_insert_with(|| n.to_owned());
            }
            self.lower = Some(m);
        }
        let key = name.replace('\\', "/").to_ascii_lowercase();
        let actual = self.lower.as_ref()?.get(&key)?.clone();
        self.zip.index_for_name(&actual)
    }

    pub(crate) fn names(&self) -> Vec<String> {
        self.zip.file_names().map(str::to_owned).collect()
    }

    fn entry(&mut self, idx: usize) -> Result<Entry<'_, R>> {
        let Package { zip, budget, .. } = self;
        let file = zip.by_index(idx)?;
        if file.size() > *budget {
            return Err(Error::TooLarge(format!(
                "entry {} declares {} bytes",
                file.name(),
                file.size()
            )));
        }
        let compressed = file.compressed_size();
        Ok(Entry {
            file,
            budget,
            read: 0,
            compressed,
        })
    }

    /// Reads a whole entry (`None` if absent).
    pub(crate) fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>> {
        let Some(idx) = self.index(name) else {
            return Ok(None);
        };
        let mut e = self.entry(idx)?;
        let mut v = Vec::with_capacity(e.file.size().min(64 << 20) as usize);
        e.read_to_end(&mut v)?;
        Ok(Some(v))
    }

    /// A streaming XML reader over an entry (`None` if absent). Parts in
    /// UTF-16 or a declared legacy encoding are transcoded in memory.
    pub(crate) fn xml(&mut self, name: &str) -> Result<Option<XmlReader<'_>>> {
        let Some(idx) = self.index(name) else {
            return Ok(None);
        };
        let e = self.entry(idx)?;
        let mut br = BufReader::with_capacity(64 * 1024, e);
        let head = br.fill_buf()?;
        let src: Box<dyn BufRead + '_> = if xml::needs_transcoding(head) {
            let mut all = Vec::new();
            br.read_to_end(&mut all)?;
            Box::new(Cursor::new(xml::to_utf8(all)))
        } else {
            if head.starts_with(&[0xEF, 0xBB, 0xBF]) {
                br.consume(3);
            }
            Box::new(br)
        };
        Ok(Some(xml::reader(src)))
    }

    /// Relationships of `part` (empty when the part has none).
    pub(crate) fn rels(&mut self, part: &str) -> Result<Vec<Rel>> {
        let path = rels_path(part);
        let mut out = Vec::new();
        let Some(mut rd) = self.xml(&path)? else {
            return Ok(out);
        };
        let mut buf = Vec::new();
        while let Some(ev) = xml::next(&mut rd, &mut buf)? {
            if let Event::Start(e) | Event::Empty(e) = &ev {
                if xml::local(e.name().as_ref()) != b"Relationship" {
                    continue;
                }
                let id = xml::attr(e, b"Id").unwrap_or_default();
                let typ = xml::attr(e, b"Type").unwrap_or_default();
                let target = xml::attr(e, b"Target").unwrap_or_default();
                let external =
                    xml::attr(e, b"TargetMode").is_some_and(|m| m.eq_ignore_ascii_case("external"));
                let target = if external {
                    target
                } else {
                    resolve(part, &target)
                };
                out.push(Rel {
                    id,
                    typ,
                    target,
                    external,
                });
                if out.len() > 1_000_000 {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// The target of the package-level relationship whose type ends with
    /// `type_suffix`.
    pub(crate) fn root_target(&mut self, type_suffix: &str) -> Result<Option<String>> {
        Ok(self
            .rels("")?
            .into_iter()
            .find(|r| r.typ.ends_with(type_suffix))
            .map(|r| r.target))
    }

    /// `dc:title` from the OOXML core properties.
    pub(crate) fn core_title(&mut self) -> Result<Option<String>> {
        let part = self
            .root_target("/core-properties")?
            .unwrap_or_else(|| "docProps/core.xml".to_owned());
        self.element_text(&part, b"title")
    }

    /// The text of the first element with local name `name` in `part`.
    pub(crate) fn element_text(&mut self, part: &str, name: &[u8]) -> Result<Option<String>> {
        let Some(mut rd) = self.xml(part)? else {
            return Ok(None);
        };
        let mut buf = Vec::new();
        let mut inside = false;
        let mut text = String::new();
        while let Some(ev) = xml::next(&mut rd, &mut buf)? {
            match &ev {
                Event::Start(e) if xml::local(e.name().as_ref()) == name => inside = true,
                Event::End(e) if inside && xml::local(e.name().as_ref()) == name => break,
                ev if inside => {
                    if let Some(t) = xml::event_text(ev) {
                        text.push_str(&t);
                    }
                }
                _ => {}
            }
            if text.len() > 4096 {
                break;
            }
        }
        let t = text.split_whitespace().collect::<Vec<_>>().join(" ");
        Ok(if t.is_empty() { None } else { Some(t) })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Rel {
    pub(crate) id: String,
    pub(crate) typ: String,
    pub(crate) target: String,
    pub(crate) external: bool,
}

/// `word/document.xml` → `word/_rels/document.xml.rels`; `""` → `_rels/.rels`.
pub(crate) fn rels_path(part: &str) -> String {
    match part.rfind('/') {
        Some(i) => format!("{}_rels/{}.rels", &part[..=i], &part[i + 1..]),
        None => format!("_rels/{part}.rels"),
    }
}

/// Resolves a relative reference against the part that contains it.
pub(crate) fn resolve(base_part: &str, target: &str) -> String {
    let target = percent_decode(target.split('#').next().unwrap_or(""));
    let target = target.replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    let joined;
    let path = if let Some(abs) = target.strip_prefix('/') {
        abs
    } else {
        let dir = base_part.rfind('/').map_or("", |i| &base_part[..i]);
        joined = if dir.is_empty() {
            target.clone()
        } else {
            format!("{dir}/{target}")
        };
        &joined
    };
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

pub(crate) fn percent_decode(s: &str) -> String {
    if !s.contains('%') {
        return s.to_owned();
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3])
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok());
            if let Some(v) = hex {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_targets() {
        assert_eq!(
            resolve("word/document.xml", "media/a.png"),
            "word/media/a.png"
        );
        assert_eq!(
            resolve("ppt/slides/slide1.xml", "../notesSlides/n1.xml"),
            "ppt/notesSlides/n1.xml"
        );
        assert_eq!(resolve("", "word/document.xml"), "word/document.xml");
        assert_eq!(resolve("a/b.xml", "/xl/x.xml"), "xl/x.xml");
        assert_eq!(
            resolve("OEBPS/c.opf", "Text/ch%201.xhtml#frag"),
            "OEBPS/Text/ch 1.xhtml"
        );
        assert_eq!(
            rels_path("word/document.xml"),
            "word/_rels/document.xml.rels"
        );
        assert_eq!(rels_path(""), "_rels/.rels");
    }

    #[test]
    fn percent() {
        assert_eq!(percent_decode("a%20b%e4%b8%ad%"), "a b中%");
    }
}
