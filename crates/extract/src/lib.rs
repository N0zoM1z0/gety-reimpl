//! Text extraction for gety-reimpl: turns files into searchable text.
//!
//! The output mirrors what the reference stores per document: the extracted
//! `content` (UTF-8, capped at [`Options::max_bytes`], 10 MiB by default),
//! its `content_format` (`plaintext` or `markdown`), page ranges for paged
//! formats and, for spreadsheets, anchors that map ranges of the text back
//! to `(sheet, row, column)`.
//!
//! # Design
//!
//! - **Streaming.** XML parts are pulled through quick-xml straight out of
//!   the zip decompressor; no DOM is built. HTML goes through a small
//!   lenient tokenizer. Every converter writes into a capped buffer and
//!   stops parsing once the cap is reached ([`Extracted::truncated`]).
//! - **Robust.** Nothing recurses on input structure (element stacks are
//!   explicit and bounded), zip entries are inflated under a 512 MiB
//!   per-document budget with a compression-ratio check, legacy compound
//!   files are walked with cycle and bounds checks, and the public entry
//!   points catch panics and report them as [`Error::Internal`].
//! - **No link-time native dependencies.** PDF text comes from PDFium,
//!   loaded at runtime from [`Options::pdfium`], `GY_PDFIUM` or next to the
//!   executable; all PDFium calls are serialised through one global lock.
//!
//! # Per-format rules
//!
//! | Kind | Format | Rules |
//! | --- | --- | --- |
//! | Text (txt, csv, json, source code, … see [`EXTENSIONS`]) | plaintext | BOM, UTF-8, BOM-less UTF-16 heuristics, then `chardetng`; CRLF/CR → LF; binary (NUL bytes, many control bytes) → [`Error::Binary`] |
//! | Markdown | markdown | decoded like text, kept as written apart from the normalisation below |
//! | HTML/XHTML | markdown | headings, paragraphs, line breaks, nested lists, links `[text](url)`, emphasis, code and `pre` fences, blockquotes, GFM tables (nested tables flattened), image alt text; `script`/`style`/`noscript`/`template`/`head` skipped, `<title>` → [`Extracted::title`]; entities decoded; whitespace collapsed like a browser |
//! | DOCX | markdown | paragraphs, headings (style names `heading N`/`Title`, outline levels, `basedOn` chains), numbered/bulleted lists from `numbering.xml`, GFM tables (`gridSpan`), hyperlinks (relationships and `HYPERLINK` fields), breaks, text boxes (fallback copies skipped), footnotes and endnotes appended as `[^n]:`; field instructions and deleted text ignored; headers/footers not included |
//! | PPTX | markdown | one page per slide in `presentation.xml` order; title placeholders as `#` headings, other text frames as paragraphs, tables, groups; speaker notes appended inside the slide's page |
//! | XLSX/XLSM | plaintext | per sheet a line with the sheet name, then rows as tab-separated cells; shared/inline strings, numbers (15 significant digits), dates when the cell style is a date format, booleans, cached formula results; one [`CellAnchor`] per non-empty cell; hidden sheets are kept |
//! | ODT / ODP | markdown | as DOCX / PPTX from `content.xml` (`text:h` levels, lists, tables, links, notes, frames, `presentation:notes`); flat XML (`.fodt`, `.fodp`) too |
//! | ODS | plaintext | as XLSX; repeated rows/columns expanded within limits |
//! | RTF | plaintext | groups, control words, `\uN` with `\ucN` fallbacks, `\'hh` in the font's or `\ansicpg` code page, ignorable destinations skipped, `\title` → title |
//! | EPUB | markdown | spine order XHTML → Markdown, one page per spine item; `dc:title` |
//! | PDF | plaintext | PDFium `FPDFText_*` per page, pages joined by blank lines, one [`Page`] each; `Title` metadata |
//! | DOC / WPS | plaintext | Word 97+ binary (also Kingsoft `.wps`): FIB → CLX piece table (compressed and Unicode pieces), cells tab-separated and table rows ended from the PAPX `sprmPFTtp` marks, field instructions skipped, footnotes, endnotes and text boxes appended, headers and comments left out |
//! | PPT | markdown | PowerPoint 97+ binary (also Kingsoft `.dps`): persist directory → slide list order, one page per slide, title text as headings, outline and shape text, notes; without a usable persist chain all non-master text on one page |
//! | XLS | plaintext | BIFF8 (BIFF5 best effort; also Kingsoft `.et`): SST across `CONTINUE`, LABELSST, LABEL, NUMBER, RK, MULRK, FORMULA results, BOOLERR, sheet names, date formats; anchors like XLSX |
//! | HWPX | markdown | sections in manifest order: paragraphs, tables, line breaks |
//!
//! HWP 5 binary and XLSB return [`Error::Unsupported`]. Files whose content
//! does not match their extension are routed by signature (a `.doc` that is
//! really RTF, HTML or DOCX; an encrypted OOXML package inside a compound
//! file is reported as [`Error::Encrypted`]).
//!
//! Markdown output is written for search and previews: special characters
//! in document text are not escaped, except `|` inside table cells. All
//! Markdown content (`.md` files and converted documents) is normalised the
//! way the reference stores it: whitespace-only lines become empty, runs of
//! more than two blank lines collapse to two, and whitespace-only content
//! becomes empty (page ranges are remapped accordingly).

use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

mod cfb;
mod doc;
mod docx;
mod entities;
mod epub;
mod error;
mod html;
mod hwp;
mod hwpx;
mod kind;
mod md;
mod odf;
mod output;
mod package;
mod pdf;
mod ppt;
mod pptx;
mod rtf;
mod sheet;
mod text;
mod xls;
mod xlsx;
mod xml;

pub use error::{Error, Result};
pub use kind::{EXTENSIONS, Kind, kind_for_extension};
pub use pdf::{PageImage, PageView, PdfOutline, pdf_outline, pdfium_available, render_page, render_view, textless_pages};

/// How the extracted text is to be interpreted (the reference's
/// `content_format` column).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContentFormat {
    Plaintext,
    Markdown,
}

impl ContentFormat {
    /// The value stored in `content_format`.
    pub fn as_str(self) -> &'static str {
        match self {
            ContentFormat::Plaintext => "plaintext",
            ContentFormat::Markdown => "markdown",
        }
    }
}

/// A page (PDF page, slide, EPUB spine item): `number` is 1-based, `range`
/// is a byte range in [`Extracted::text`] (separators excluded).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page {
    pub number: u32,
    pub range: Range<usize>,
}

/// Maps a byte range of a spreadsheet's text back to its cell. `sheet` is
/// the 0-based position in workbook order, `row` and `column` are 0-based
/// (`A1` is row 0, column 0).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellAnchor {
    pub range: Range<usize>,
    pub sheet: u32,
    pub row: u32,
    pub column: u32,
}

/// The result of an extraction.
#[derive(Clone, Debug)]
pub struct Extracted {
    pub text: String,
    pub format: ContentFormat,
    pub pages: Vec<Page>,
    pub anchors: Vec<CellAnchor>,
    /// Document title from metadata (`<title>`, `dc:title`, PDF `Title`…).
    pub title: Option<String>,
    /// The text was cut at `max_bytes` (or the input was cut short).
    pub truncated: bool,
}

/// Extraction settings.
#[derive(Clone, Debug)]
pub struct Options {
    /// Cap on [`Extracted::text`] in bytes; the text ends on a char boundary.
    pub max_bytes: usize,
    /// PDFium library file or the directory holding it. Falls back to the
    /// `GY_PDFIUM` environment variable, then to the executable's directory.
    pub pdfium: Option<PathBuf>,
}

/// The reference's content cap.
pub const DEFAULT_MAX_BYTES: usize = 10 * 1024 * 1024;

impl Default for Options {
    fn default() -> Self {
        Options {
            max_bytes: DEFAULT_MAX_BYTES,
            pdfium: None,
        }
    }
}

/// Upper bound on input read into memory for non-streamed formats.
const MAX_INPUT: u64 = 512 << 20;

const CFB_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

/// Extracts a file, choosing the extractor from its extension.
pub fn extract_file(path: &Path, opts: &Options) -> Result<Extracted> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let kind = kind_for_extension(ext)
        .ok_or_else(|| Error::Unsupported(format!("no extractor for extension {ext:?}")))?;
    extract_file_as(kind, path, opts)
}

/// Extracts a file with an explicit extractor.
pub fn extract_file_as(kind: Kind, path: &Path, opts: &Options) -> Result<Extracted> {
    let file = std::fs::File::open(path)?;
    extract_reader(
        kind,
        std::io::BufReader::with_capacity(64 * 1024, file),
        opts,
    )
}

/// Extracts an in-memory document.
pub fn extract_bytes(kind: Kind, data: &[u8], opts: &Options) -> Result<Extracted> {
    extract_reader(kind, std::io::Cursor::new(data), opts)
}

/// Extracts from any seekable reader.
pub fn extract_reader<R: Read + Seek>(kind: Kind, reader: R, opts: &Options) -> Result<Extracted> {
    match catch_unwind(AssertUnwindSafe(|| dispatch(kind, reader, opts))) {
        Ok(r) => r,
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panic".to_owned());
            Err(Error::Internal(msg))
        }
    }
}

/// Reads up to `limit` bytes; the flag tells whether input remained.
fn read_limited<R: Read>(r: &mut R, limit: u64) -> Result<(Vec<u8>, bool)> {
    let mut v = Vec::new();
    r.take(limit).read_to_end(&mut v)?;
    let mut probe = [0u8; 1];
    let more = v.len() as u64 == limit && r.read(&mut probe)? > 0;
    Ok((v, more))
}

fn sniff<R: Read + Seek>(r: &mut R) -> Result<[u8; 8]> {
    let mut magic = [0u8; 8];
    let mut n = 0;
    while n < magic.len() {
        let k = r.read(&mut magic[n..])?;
        if k == 0 {
            break;
        }
        n += k;
    }
    r.seek(SeekFrom::Start(0))?;
    Ok(magic)
}

pub(crate) fn finish_md(md: md::Md, kind: Kind, title: Option<String>) -> Extracted {
    let (text, truncated, pages) = md.finish();
    let (text, map) = md::normalize(text);
    let pages = pages
        .into_iter()
        .map(|p| Page {
            number: p.number,
            range: map.map(p.range.start)..map.map(p.range.end),
        })
        .collect();
    Extracted {
        text,
        format: kind.format(),
        pages,
        anchors: Vec::new(),
        title,
        truncated,
    }
}

fn plain(data: &[u8], cut: bool, format: ContentFormat, opts: &Options) -> Result<Extracted> {
    let decoded = text::decode(data)?;
    let normalized = text::normalize_newlines(&decoded);
    let mut out = output::Output::new(opts.max_bytes);
    out.push_str(&normalized);
    if cut {
        out.mark_truncated();
    }
    let text = match format {
        ContentFormat::Markdown => md::normalize(out.text).0,
        ContentFormat::Plaintext => out.text,
    };
    Ok(Extracted {
        text,
        format,
        pages: Vec::new(),
        anchors: Vec::new(),
        title: None,
        truncated: out.truncated,
    })
}

fn html_doc(data: &[u8], cut: bool, kind: Kind, opts: &Options) -> Extracted {
    let src = html::decode_bytes(data);
    let mut md = md::Md::new(opts.max_bytes);
    let title = html::convert(&src, &mut md);
    if cut {
        md.mark_truncated();
    }
    finish_md(md, kind, title)
}

fn looks_like_markup(data: &[u8]) -> bool {
    let head: Vec<u8> = data.iter().take(1024).map(u8::to_ascii_lowercase).collect();
    let trimmed = head
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&head[..0], |i| &head[i..]);
    let trimmed = trimmed.strip_prefix(b"\xef\xbb\xbf").unwrap_or(trimmed);
    trimmed.starts_with(b"<!doctype html")
        || trimmed.starts_with(b"<html")
        || (trimmed.starts_with(b"<?xml") && head.windows(5).any(|w| w == b"<html"))
}

fn dispatch<R: Read + Seek>(kind: Kind, mut r: R, opts: &Options) -> Result<Extracted> {
    let magic = sniff(&mut r)?;
    let is_zip = magic.starts_with(b"PK\x03\x04") || magic.starts_with(b"PK\x05\x06");
    let is_cfb = magic == CFB_MAGIC;
    let is_rtf = magic.starts_with(b"{\\rtf");
    match kind {
        Kind::Hwp => {
            if !is_cfb {
                return Err(Error::Malformed("hwp: not a compound file (HWP 3 and older are not supported)".into()));
            }
            let (data, _) = read_limited(&mut r, MAX_INPUT)?;
            hwp::extract(&cfb::Cfb::parse(&data)?, opts)
        }
        Kind::Xlsb => Err(Error::Unsupported("Excel binary workbooks (xlsb)".into())),
        Kind::Text | Kind::Markdown => {
            let limit = (opts.max_bytes as u64)
                .saturating_mul(4)
                .saturating_add(16)
                .min(MAX_INPUT);
            let (data, cut) = read_limited(&mut r, limit)?;
            plain(&data, cut, kind.format(), opts)
        }
        Kind::Html => {
            let (data, cut) = read_limited(&mut r, MAX_INPUT)?;
            Ok(html_doc(&data, cut, kind, opts))
        }
        Kind::Rtf => {
            let (data, cut) = read_limited(&mut r, MAX_INPUT)?;
            rtf::extract(&data, cut, opts)
        }
        Kind::Pdf => pdf::extract(r, opts),
        Kind::Docx | Kind::Pptx | Kind::Xlsx | Kind::Epub | Kind::Hwpx => {
            if is_zip {
                let mut pkg = package::Package::open(r)?;
                return match kind {
                    Kind::Docx => docx::extract(&mut pkg, opts),
                    Kind::Pptx => pptx::extract(&mut pkg, opts),
                    Kind::Xlsx => xlsx::extract(&mut pkg, opts),
                    Kind::Epub => epub::extract(&mut pkg, opts),
                    _ => hwpx::extract(&mut pkg, opts),
                };
            }
            if is_cfb {
                let (data, _) = read_limited(&mut r, MAX_INPUT)?;
                let legacy = match kind {
                    Kind::Docx => Kind::Doc,
                    Kind::Pptx => Kind::Ppt,
                    Kind::Xlsx => Kind::Xls,
                    _ => {
                        return Err(Error::Malformed(
                            "compound file where a zip was expected".into(),
                        ));
                    }
                };
                return legacy_cfb(legacy, &data, opts);
            }
            Err(Error::Malformed("not a zip container".into()))
        }
        Kind::Odt | Kind::Ods | Kind::Odp => {
            if is_zip {
                let mut pkg = package::Package::open(r)?;
                return odf::extract_zip(kind, &mut pkg, opts);
            }
            let (data, _) = read_limited(&mut r, MAX_INPUT)?;
            odf::extract_flat(kind, data, opts)
        }
        Kind::Doc | Kind::Xls | Kind::Ppt => {
            if is_zip {
                let modern = match kind {
                    Kind::Doc => Kind::Docx,
                    Kind::Xls => Kind::Xlsx,
                    _ => Kind::Pptx,
                };
                return dispatch(modern, r, opts);
            }
            let (data, cut) = read_limited(&mut r, MAX_INPUT)?;
            if is_cfb {
                return legacy_cfb(kind, &data, opts);
            }
            if is_rtf {
                return rtf::extract(&data, cut, opts);
            }
            if looks_like_markup(&data) {
                return Ok(html_doc(&data, cut, Kind::Html, opts));
            }
            plain(&data, cut, ContentFormat::Plaintext, opts)
        }
    }
}

fn legacy_cfb(kind: Kind, data: &[u8], opts: &Options) -> Result<Extracted> {
    let file = cfb::Cfb::parse(data)?;
    if file.find("EncryptedPackage").is_some() || file.find("EncryptionInfo").is_some() {
        return Err(Error::Encrypted);
    }
    match kind {
        Kind::Doc => doc::extract(&file, opts),
        Kind::Xls => xls::extract(&file, opts),
        _ => ppt::extract(&file, opts),
    }
}
