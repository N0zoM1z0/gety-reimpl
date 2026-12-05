//! Built-in file types and their policies.
//!
//! The reference ships a fixed registry of document types (see
//! `docs/reverse-engineering/04-search.md`): each type has extensions and
//! three user-overridable switches — `enabled` (file-system connectors
//! index files of this type at all), `ocr` (images inside documents of this
//! type are recognised) and `semantic` (the content goes into the embedding
//! index). Everything else on disk is ignored by file-system connectors.

use std::fmt;

/// A built-in document type. Serialised in lower case (`text`, `pdf`, …),
/// the keys of `file_type_policies` in the settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum FileType {
    Text = 1,
    Markdown = 2,
    Pdf = 3,
    Word = 4,
    PowerPoint = 5,
    Excel = 6,
    Html = 7,
    Wps = 8,
    Hwp = 9,
    Image = 10,
}

/// Switches of one type; see the module documentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypePolicy {
    pub enabled: bool,
    pub ocr: bool,
    pub semantic: bool,
}

struct Descriptor {
    ty: FileType,
    id: &'static str,
    label: &'static str,
    extensions: &'static [&'static str],
    defaults: TypePolicy,
}

const fn p(enabled: bool, ocr: bool, semantic: bool) -> TypePolicy {
    TypePolicy { enabled, ocr, semantic }
}

const REGISTRY: &[Descriptor] = &[
    Descriptor { ty: FileType::Text, id: "text", label: "Text", extensions: &["txt"], defaults: p(true, true, false) },
    Descriptor { ty: FileType::Markdown, id: "markdown", label: "Markdown", extensions: &["md"], defaults: p(true, true, true) },
    Descriptor { ty: FileType::Pdf, id: "pdf", label: "PDF", extensions: &["pdf"], defaults: p(true, true, true) },
    Descriptor { ty: FileType::Word, id: "word", label: "Word", extensions: &["docx", "doc"], defaults: p(true, true, true) },
    Descriptor {
        ty: FileType::PowerPoint,
        id: "powerpoint",
        label: "PowerPoint",
        extensions: &["pptx", "ppt"],
        defaults: p(true, true, true),
    },
    Descriptor { ty: FileType::Excel, id: "excel", label: "Excel", extensions: &["xlsx", "xls"], defaults: p(true, true, true) },
    Descriptor { ty: FileType::Html, id: "html", label: "HTML", extensions: &["html", "htm"], defaults: p(true, true, false) },
    Descriptor { ty: FileType::Wps, id: "wps", label: "WPS", extensions: &["wps"], defaults: p(true, true, true) },
    Descriptor { ty: FileType::Hwp, id: "hwp", label: "HWP", extensions: &["hwpx", "hwp"], defaults: p(true, true, true) },
    Descriptor {
        ty: FileType::Image,
        id: "image",
        label: "Image",
        extensions: &["jpg", "jpeg", "png", "tiff", "tif", "bmp", "webp", "gif", "avif"],
        defaults: p(true, true, true),
    },
];

impl FileType {
    pub const ALL: [FileType; 10] = [
        FileType::Text,
        FileType::Markdown,
        FileType::Pdf,
        FileType::Word,
        FileType::PowerPoint,
        FileType::Excel,
        FileType::Html,
        FileType::Wps,
        FileType::Hwp,
        FileType::Image,
    ];

    fn descriptor(self) -> &'static Descriptor {
        &REGISTRY[self as usize - 1]
    }

    /// Stable lower-case id (`text`, `pdf`, …).
    pub fn id(self) -> &'static str {
        self.descriptor().id
    }

    pub fn label(self) -> &'static str {
        self.descriptor().label
    }

    /// Extensions without the dot, lower case.
    pub fn extensions(self) -> &'static [&'static str] {
        self.descriptor().extensions
    }

    pub fn defaults(self) -> TypePolicy {
        self.descriptor().defaults
    }

    pub fn from_id(id: &str) -> Option<FileType> {
        REGISTRY.iter().find(|d| d.id == id).map(|d| d.ty)
    }

    pub fn from_u8(v: u8) -> Option<FileType> {
        FileType::ALL.get((v as usize).wrapping_sub(1)).copied()
    }

    /// The type of an extension (any case, without the dot).
    pub fn from_extension(ext: &str) -> Option<FileType> {
        if ext.is_empty() || ext.len() > 5 {
            return None;
        }
        let mut buf = [0u8; 5];
        for (b, c) in buf.iter_mut().zip(ext.bytes()) {
            *b = c.to_ascii_lowercase();
        }
        let lower = &buf[..ext.len()];
        REGISTRY.iter().find(|d| d.extensions.iter().any(|e| e.as_bytes() == lower)).map(|d| d.ty)
    }

    /// The type of a file name (by its last extension).
    pub fn from_name(name: &str) -> Option<FileType> {
        let dot = name.rfind('.')?;
        FileType::from_extension(&name[dot + 1..])
    }
}

impl fmt::Display for FileType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// Effective policies: built-in defaults plus sparse user overrides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Policies {
    table: [TypePolicy; 10],
}

impl Default for Policies {
    fn default() -> Self {
        Policies { table: FileType::ALL.map(|t| t.defaults()) }
    }
}

impl Policies {
    pub fn get(&self, t: FileType) -> TypePolicy {
        self.table[t as usize - 1]
    }

    /// Apply an override; `None` fields inherit the built-in default.
    pub fn set(&mut self, t: FileType, enabled: Option<bool>, ocr: Option<bool>, semantic: Option<bool>) {
        let d = t.defaults();
        self.table[t as usize - 1] =
            TypePolicy { enabled: enabled.unwrap_or(d.enabled), ocr: ocr.unwrap_or(d.ocr), semantic: semantic.unwrap_or(d.semantic) };
    }

    /// Bit set of enabled types (bit = type value).
    pub fn enabled_mask(&self) -> u32 {
        FileType::ALL.iter().filter(|&&t| self.get(t).enabled).fold(0, |m, &t| m | 1 << t as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_is_consistent() {
        for (i, d) in REGISTRY.iter().enumerate() {
            assert_eq!(d.ty as usize, i + 1);
            assert_eq!(FileType::from_u8(d.ty as u8), Some(d.ty));
            assert_eq!(FileType::from_id(d.id), Some(d.ty));
            for e in d.extensions {
                assert_eq!(FileType::from_extension(e), Some(d.ty));
            }
        }
        assert_eq!(FileType::from_u8(0), None);
        assert_eq!(FileType::from_u8(11), None);
    }

    #[test]
    fn names_and_policies() {
        assert_eq!(FileType::from_name("Report.DOCX"), Some(FileType::Word));
        assert_eq!(FileType::from_name("a.tar.gz"), None);
        assert_eq!(FileType::from_name("notes.md"), Some(FileType::Markdown));
        assert_eq!(FileType::from_name("main.rs"), None);
        assert_eq!(FileType::from_name("README"), None);
        let mut p = Policies::default();
        assert!(!p.get(FileType::Text).semantic && p.get(FileType::Markdown).semantic);
        assert_eq!(p.enabled_mask().count_ones(), 10);
        p.set(FileType::Image, Some(false), None, None);
        assert!(!p.get(FileType::Image).enabled && p.get(FileType::Image).ocr);
        assert_eq!(p.enabled_mask() & (1 << FileType::Image as u32), 0);
    }
}
