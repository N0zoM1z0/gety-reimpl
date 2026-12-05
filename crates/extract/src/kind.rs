//! Document kinds and the file-extension table.

use crate::ContentFormat;

/// The extractor a document goes through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Kind {
    /// Plain text, configuration and source code.
    Text,
    /// Markdown, stored as-is.
    Markdown,
    /// HTML or XHTML, converted to Markdown.
    Html,
    /// Word 2007+ (WordprocessingML).
    Docx,
    /// PowerPoint 2007+ (PresentationML).
    Pptx,
    /// Excel 2007+ (SpreadsheetML, also macro-enabled and templates).
    Xlsx,
    /// OpenDocument text (zipped or flat XML).
    Odt,
    /// OpenDocument spreadsheet (zipped or flat XML).
    Ods,
    /// OpenDocument presentation (zipped or flat XML).
    Odp,
    /// Rich Text Format.
    Rtf,
    /// EPUB 2/3 e-book.
    Epub,
    /// PDF, through PDFium loaded at runtime.
    Pdf,
    /// Word 97-2003 binary (also Kingsoft WPS Writer `.wps`).
    Doc,
    /// Excel 97-2003 binary (BIFF8; BIFF5 best effort; Kingsoft `.et`).
    Xls,
    /// PowerPoint 97-2003 binary (also Kingsoft `.dps`).
    Ppt,
    /// Hancom Office HWPX (zip + OWPML XML).
    Hwpx,
    /// Hancom Office HWP 5 binary: not supported yet.
    Hwp,
    /// Excel binary workbook: not supported.
    Xlsb,
}

impl Kind {
    /// The `content_format` the extracted text is stored with.
    pub fn format(self) -> ContentFormat {
        match self {
            Kind::Text | Kind::Xlsx | Kind::Ods | Kind::Xls | Kind::Rtf | Kind::Pdf | Kind::Doc => {
                ContentFormat::Plaintext
            }
            Kind::Markdown
            | Kind::Html
            | Kind::Docx
            | Kind::Pptx
            | Kind::Odt
            | Kind::Odp
            | Kind::Epub
            | Kind::Ppt
            | Kind::Hwpx
            | Kind::Hwp
            | Kind::Xlsb => ContentFormat::Markdown,
        }
    }

    /// Whether this crate can extract the kind at all.
    pub fn is_supported(self) -> bool {
        !matches!(self, Kind::Hwp | Kind::Xlsb)
    }

    /// Kinds whose `pages` are filled (PDF pages, slides, EPUB spine items).
    pub fn is_paged(self) -> bool {
        matches!(
            self,
            Kind::Pdf | Kind::Pptx | Kind::Odp | Kind::Ppt | Kind::Epub
        )
    }

    /// Kinds that produce [`CellAnchor`](crate::CellAnchor)s.
    pub fn is_spreadsheet(self) -> bool {
        matches!(self, Kind::Xlsx | Kind::Ods | Kind::Xls)
    }
}

/// Every extension this crate recognises, lower case, sorted for binary
/// search. Source code and configuration files map to [`Kind::Text`]; note
/// that the reference only indexes the content of `txt`, `md` and `html`
/// (plus the document formats) under its default file-type policies, so
/// whether code files are extracted is the caller's policy decision.
#[rustfmt::skip]
pub const EXTENSIONS: &[(&str, Kind)] = &[
    ("1st", Kind::Text), ("adoc", Kind::Text), ("ahk", Kind::Text),
    ("applescript", Kind::Text), ("asc", Kind::Text), ("asciidoc", Kind::Text),
    ("asm", Kind::Text), ("astro", Kind::Text), ("atom", Kind::Text), ("au3", Kind::Text),
    ("avsc", Kind::Text), ("awk", Kind::Text), ("bas", Kind::Text), ("bash", Kind::Text),
    ("bat", Kind::Text), ("bazel", Kind::Text), ("bib", Kind::Text), ("bzl", Kind::Text),
    ("c", Kind::Text), ("c++", Kind::Text), ("cc", Kind::Text), ("cfg", Kind::Text),
    ("cjs", Kind::Text), ("clj", Kind::Text), ("cljc", Kind::Text), ("cljs", Kind::Text),
    ("cls", Kind::Text), ("cmake", Kind::Text), ("cmd", Kind::Text), ("conf", Kind::Text),
    ("config", Kind::Text), ("cpp", Kind::Text), ("creole", Kind::Text), ("cs", Kind::Text),
    ("csh", Kind::Text), ("csproj", Kind::Text), ("css", Kind::Text), ("csv", Kind::Text),
    ("csx", Kind::Text), ("cts", Kind::Text), ("cu", Kind::Text), ("cuh", Kind::Text),
    ("cxx", Kind::Text), ("d", Kind::Text), ("dart", Kind::Text), ("diff", Kind::Text),
    ("diz", Kind::Text), ("doc", Kind::Doc), ("docm", Kind::Docx), ("docx", Kind::Docx),
    ("dot", Kind::Doc), ("dotm", Kind::Docx), ("dotx", Kind::Docx), ("dpr", Kind::Text),
    ("dps", Kind::Ppt), ("dpt", Kind::Ppt), ("dtd", Kind::Text), ("dtx", Kind::Text),
    ("editorconfig", Kind::Text), ("edn", Kind::Text), ("el", Kind::Text), ("elm", Kind::Text),
    ("eml", Kind::Text), ("env", Kind::Text), ("epub", Kind::Epub), ("erl", Kind::Text),
    ("et", Kind::Xls), ("ett", Kind::Xls), ("ex", Kind::Text), ("exs", Kind::Text),
    ("f", Kind::Text), ("f03", Kind::Text), ("f90", Kind::Text), ("f95", Kind::Text),
    ("fish", Kind::Text), ("fodp", Kind::Odp), ("fods", Kind::Ods), ("fodt", Kind::Odt),
    ("for", Kind::Text), ("fs", Kind::Text), ("fsi", Kind::Text), ("fsproj", Kind::Text),
    ("fsx", Kind::Text), ("gemspec", Kind::Text), ("geojson", Kind::Text),
    ("gitattributes", Kind::Text), ("gitignore", Kind::Text), ("gitmodules", Kind::Text),
    ("glsl", Kind::Text), ("gn", Kind::Text), ("gni", Kind::Text), ("go", Kind::Text),
    ("gpx", Kind::Text), ("gql", Kind::Text), ("gradle", Kind::Text), ("graphql", Kind::Text),
    ("groovy", Kind::Text), ("h", Kind::Text), ("h++", Kind::Text), ("hcl", Kind::Text),
    ("hh", Kind::Text), ("hlsl", Kind::Text), ("hpp", Kind::Text), ("hrl", Kind::Text),
    ("hs", Kind::Text), ("htm", Kind::Html), ("html", Kind::Html), ("http", Kind::Text),
    ("hwp", Kind::Hwp), ("hwpx", Kind::Hwpx), ("hxx", Kind::Text), ("ics", Kind::Text),
    ("inf", Kind::Text), ("ini", Kind::Text), ("inl", Kind::Text), ("ino", Kind::Text),
    ("ipp", Kind::Text), ("java", Kind::Text), ("jl", Kind::Text), ("js", Kind::Text),
    ("json", Kind::Text), ("json5", Kind::Text), ("jsonc", Kind::Text), ("jsonl", Kind::Text),
    ("jsx", Kind::Text), ("kml", Kind::Text), ("ksh", Kind::Text), ("kt", Kind::Text),
    ("kts", Kind::Text), ("latex", Kind::Text), ("less", Kind::Text), ("lhs", Kind::Text),
    ("lisp", Kind::Text), ("lock", Kind::Text), ("log", Kind::Text), ("lrc", Kind::Text),
    ("lsp", Kind::Text), ("ltx", Kind::Text), ("lua", Kind::Text), ("m", Kind::Text),
    ("mak", Kind::Text), ("manifest", Kind::Text), ("markdown", Kind::Markdown),
    ("mbox", Kind::Text), ("md", Kind::Markdown), ("mdown", Kind::Markdown),
    ("mdtext", Kind::Markdown), ("mdtxt", Kind::Markdown), ("mdwn", Kind::Markdown),
    ("me", Kind::Text), ("mediawiki", Kind::Text), ("metal", Kind::Text), ("mjs", Kind::Text),
    ("mk", Kind::Text), ("mkd", Kind::Markdown), ("mkdn", Kind::Markdown), ("ml", Kind::Text),
    ("mli", Kind::Text), ("mm", Kind::Text), ("mts", Kind::Text), ("nasm", Kind::Text),
    ("ndjson", Kind::Text), ("nfo", Kind::Text), ("nim", Kind::Text), ("nix", Kind::Text),
    ("npmrc", Kind::Text), ("nuspec", Kind::Text), ("odp", Kind::Odp), ("ods", Kind::Ods),
    ("odt", Kind::Odt), ("opml", Kind::Text), ("org", Kind::Text), ("otp", Kind::Odp),
    ("ots", Kind::Ods), ("ott", Kind::Odt), ("out", Kind::Text), ("pas", Kind::Text),
    ("patch", Kind::Text), ("pdf", Kind::Pdf), ("php", Kind::Text), ("phtml", Kind::Text),
    ("pl", Kind::Text), ("plist", Kind::Text), ("pm", Kind::Text), ("po", Kind::Text),
    ("pod", Kind::Text), ("pod6", Kind::Text), ("pot", Kind::Text), ("potm", Kind::Pptx),
    ("potx", Kind::Pptx), ("pp", Kind::Text), ("pps", Kind::Ppt), ("ppsm", Kind::Pptx),
    ("ppsx", Kind::Pptx), ("ppt", Kind::Ppt), ("pptm", Kind::Pptx), ("pptx", Kind::Pptx),
    ("prisma", Kind::Text), ("prop", Kind::Text), ("properties", Kind::Text),
    ("props", Kind::Text), ("proto", Kind::Text), ("ps1", Kind::Text), ("psd1", Kind::Text),
    ("psm1", Kind::Text), ("psv", Kind::Text), ("py", Kind::Text), ("pyi", Kind::Text),
    ("pyw", Kind::Text), ("pyx", Kind::Text), ("r", Kind::Text), ("rake", Kind::Text),
    ("rb", Kind::Text), ("readme", Kind::Text), ("reg", Kind::Text), ("rest", Kind::Text),
    ("resx", Kind::Text), ("rkt", Kind::Text), ("rmd", Kind::Text), ("rs", Kind::Text),
    ("rss", Kind::Text), ("rst", Kind::Text), ("rtf", Kind::Rtf), ("s", Kind::Text),
    ("sass", Kind::Text), ("sbv", Kind::Text), ("sc", Kind::Text), ("scala", Kind::Text),
    ("scm", Kind::Text), ("scss", Kind::Text), ("sed", Kind::Text), ("sh", Kind::Text),
    ("shader", Kind::Text), ("shtm", Kind::Html), ("shtml", Kind::Html), ("sol", Kind::Text),
    ("sql", Kind::Text), ("srt", Kind::Text), ("ss", Kind::Text), ("strings", Kind::Text),
    ("sty", Kind::Text), ("styl", Kind::Text), ("sub", Kind::Text), ("svelte", Kind::Text),
    ("swift", Kind::Text), ("t", Kind::Text), ("tab", Kind::Text), ("targets", Kind::Text),
    ("tcc", Kind::Text), ("tcl", Kind::Text), ("tex", Kind::Text), ("text", Kind::Text),
    ("textile", Kind::Text), ("tf", Kind::Text), ("tfvars", Kind::Text),
    ("thrift", Kind::Text), ("toml", Kind::Text), ("ts", Kind::Text), ("tsv", Kind::Text),
    ("tsx", Kind::Text), ("txt", Kind::Text), ("vb", Kind::Text), ("vbproj", Kind::Text),
    ("vbs", Kind::Text), ("vcf", Kind::Text), ("vcxproj", Kind::Text), ("vim", Kind::Text),
    ("vtt", Kind::Text), ("vue", Kind::Text), ("wgsl", Kind::Text), ("wiki", Kind::Text),
    ("wps", Kind::Doc), ("wpt", Kind::Doc), ("xaml", Kind::Text), ("xht", Kind::Html),
    ("xhtml", Kind::Html), ("xls", Kind::Xls), ("xlsb", Kind::Xlsb), ("xlsm", Kind::Xlsx),
    ("xlsx", Kind::Xlsx), ("xlt", Kind::Xls), ("xltm", Kind::Xlsx), ("xltx", Kind::Xlsx),
    ("xml", Kind::Text), ("xsd", Kind::Text), ("xsl", Kind::Text), ("xslt", Kind::Text),
    ("yaml", Kind::Text), ("yml", Kind::Text), ("zig", Kind::Text), ("zsh", Kind::Text),
];

/// Maps a file extension (with or without the leading dot, any case) to
/// its extractor.
pub fn kind_for_extension(ext: &str) -> Option<Kind> {
    let ext = ext.strip_prefix('.').unwrap_or(ext);
    if ext.is_empty() || ext.len() > 16 {
        return None;
    }
    let mut buf = [0u8; 16];
    let lower = &mut buf[..ext.len()];
    lower.copy_from_slice(ext.as_bytes());
    lower.make_ascii_lowercase();
    let lower = std::str::from_utf8(lower).ok()?;
    EXTENSIONS
        .binary_search_by(|(e, _)| (*e).cmp(lower))
        .ok()
        .map(|i| EXTENSIONS[i].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_sorted_and_unique() {
        for w in EXTENSIONS.windows(2) {
            assert!(w[0].0 < w[1].0, "{} !< {}", w[0].0, w[1].0);
        }
        for (e, _) in EXTENSIONS {
            assert_eq!(*e, e.to_ascii_lowercase());
        }
    }

    #[test]
    fn lookup() {
        assert_eq!(kind_for_extension("TXT"), Some(Kind::Text));
        assert_eq!(kind_for_extension(".Docx"), Some(Kind::Docx));
        assert_eq!(kind_for_extension("md"), Some(Kind::Markdown));
        assert_eq!(kind_for_extension("wps"), Some(Kind::Doc));
        assert_eq!(kind_for_extension("png"), None);
        assert_eq!(kind_for_extension(""), None);
        assert_eq!(kind_for_extension("ä"), None);
    }
}
