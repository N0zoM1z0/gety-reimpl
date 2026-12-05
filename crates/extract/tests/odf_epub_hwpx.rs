mod common;

use common::{run, zip_str};
use gy_extract::{ContentFormat, Kind};

const NS: &str = r#"xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0" xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:dc="http://purl.org/dc/elements/1.1/""#;

fn meta(title: &str) -> String {
    format!(
        "<office:document-meta {NS}><office:meta><dc:title>{title}</dc:title></office:meta></office:document-meta>"
    )
}

const ODT_BODY: &str = r#"<office:body><office:text>
<text:sequence-decls><text:sequence-decl text:name="Table"/></text:sequence-decls>
<text:h text:outline-level="1">Chapter   One</text:h>
<text:p>Plain<text:s text:c="3"/>spaced<text:tab/>tabbed <text:span>span</text:span><text:line-break/>broken <text:a xlink:href="https://odf.example/">a link</text:a>.</text:p>
<text:list text:style-name="L1">
 <text:list-item><text:p>first</text:p>
  <text:list><text:list-item><text:p>inner bullet</text:p></text:list-item></text:list>
 </text:list-item>
 <text:list-item><text:p>second</text:p></text:list-item>
</text:list>
<text:list text:style-name="L2"><text:list-item><text:p>bullet</text:p></text:list-item></text:list>
<table:table table:name="T"><table:table-column/><table:table-row><table:table-cell><text:p>a</text:p></table:table-cell><table:table-cell table:number-columns-spanned="2"><text:p>b</text:p></table:table-cell><table:covered-table-cell/></table:table-row>
<table:table-row><table:table-cell><text:p>c</text:p></table:table-cell><table:table-cell/><table:table-cell><text:p>d</text:p></table:table-cell></table:table-row></table:table>
<text:p>Noted<text:note text:note-class="footnote"><text:note-citation>1</text:note-citation><text:note-body><text:p>The note body.</text:p></text:note-body></text:note> text.<office:annotation><text:p>comment</text:p></office:annotation></text:p>
<text:p><draw:frame draw:name="f"><draw:text-box><text:p>Boxed text</text:p></draw:text-box></draw:frame>after box</text:p>
<text:h text:outline-level="2">Sub</text:h>
</office:text></office:body>"#;

const AUTO_STYLES: &str = r#"<office:automatic-styles><text:list-style style:name="L1"><text:list-level-style-number text:level="1" style:num-format="1"/><text:list-level-style-bullet text:level="2"/></text:list-style><style:style style:name="P1"><style:text-properties/></style:style></office:automatic-styles>"#;

fn odt_entries() -> Vec<(&'static str, String)> {
    let content = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?><office:document-content {NS}>{AUTO_STYLES}{ODT_BODY}</office:document-content>"
    );
    let styles = format!(
        "<office:document-styles {NS}><office:styles><text:list-style style:name=\"L2\"><text:list-level-style-bullet text:level=\"1\"/></text:list-style></office:styles><office:master-styles><style:master-page><style:header><text:p>Header text</text:p></style:header></style:master-page></office:master-styles></office:document-styles>"
    );
    vec![
        (
            "mimetype",
            "application/vnd.oasis.opendocument.text".to_owned(),
        ),
        ("content.xml", content),
        ("styles.xml", styles),
        ("meta.xml", meta("ODT  Title")),
    ]
}

fn odt() -> Vec<u8> {
    common::zip_entries(&odt_entries())
}

#[test]
fn odf_epub_fuzz() {
    let odt = odt_entries();
    common::fuzz(Kind::Odt, &common::zip_entries(&odt));
    common::fuzz_part(Kind::Odt, &odt, "content.xml");
    common::fuzz_part(Kind::Odt, &odt, "styles.xml");
    let ep = epub_entries();
    common::fuzz(Kind::Epub, &common::zip_entries(&ep));
    for part in [
        "META-INF/container.xml",
        "OEBPS/content.opf",
        "OEBPS/Text/ch 1.xhtml",
    ] {
        common::fuzz_part(Kind::Epub, &ep, part);
    }
    let flat = format!("<office:document {NS}>{AUTO_STYLES}{ODT_BODY}</office:document>");
    common::fuzz(Kind::Odt, flat.as_bytes());
}

const ODT_EXPECTED: &[&str] = &[
    "# Chapter One",
    "",
    "Plain   spaced\ttabbed span",
    "broken [a link](https://odf.example/).",
    "",
    "1. first",
    "   - inner bullet",
    "2. second",
    "",
    "- bullet",
    "",
    "| a | b |  |",
    "| --- | --- | --- |",
    "| c |  | d |",
    "",
    "Noted[^1] text.",
    "",
    "Boxed text",
    "",
    "after box",
    "",
    "## Sub",
    "",
    "[^1]: The note body.",
];

#[test]
fn odt_to_markdown() {
    let e = run(Kind::Odt, &odt());
    assert_eq!(e.format, ContentFormat::Markdown);
    assert_eq!(e.title.as_deref(), Some("ODT Title"));
    assert_eq!(e.text, ODT_EXPECTED.join("\n"));
}

#[test]
fn flat_odt() {
    let flat = format!(
        "<?xml version=\"1.0\"?><office:document {NS} office:mimetype=\"application/vnd.oasis.opendocument.text\"><office:meta><dc:title>Flat</dc:title></office:meta><office:styles><text:list-style style:name=\"L2\"><text:list-level-style-bullet text:level=\"1\"/></text:list-style></office:styles>{AUTO_STYLES}<office:master-styles><style:master-page><style:footer><text:p>Footer</text:p></style:footer></style:master-page></office:master-styles>{ODT_BODY}</office:document>"
    );
    let e = run(Kind::Odt, flat.as_bytes());
    assert_eq!(e.title.as_deref(), Some("Flat"));
    assert_eq!(e.text, ODT_EXPECTED.join("\n"));
}

#[test]
fn ods_cells_and_repeats() {
    let content = format!(
        "<office:document-content {NS}><office:body><office:spreadsheet><table:named-expressions/>\
<table:table table:name=\"Budget\"><table:table-column table:number-columns-repeated=\"3\"/>\
<table:table-row><table:table-cell office:value-type=\"string\"><text:p>Item</text:p></table:table-cell><table:table-cell><text:p>Cost</text:p></table:table-cell></table:table-row>\
<table:table-row table:number-rows-repeated=\"2\"><table:table-cell table:number-columns-repeated=\"2\" office:value-type=\"float\" office:value=\"5\"><text:p>5</text:p></table:table-cell></table:table-row>\
<table:table-row table:number-rows-repeated=\"1048570\"><table:table-cell table:number-columns-repeated=\"1024\"/></table:table-row>\
<table:table-row><table:table-cell table:number-columns-repeated=\"3\"/><table:table-cell office:value-type=\"date\" office:date-value=\"2024-02-29\"/><table:table-cell><text:p>two</text:p><text:p>paras<text:s text:c=\"2\"/>x</text:p><office:annotation><text:p>note</text:p></office:annotation></table:table-cell></table:table-row>\
</table:table><table:table table:name=\"Second\"><table:table-row><table:table-cell><text:p>z</text:p></table:table-cell></table:table-row></table:table>\
</office:spreadsheet></office:body></office:document-content>"
    );
    let data = zip_str(&[
        ("content.xml", &content),
        ("meta.xml", &meta("Sheet title")),
    ]);
    let e = run(Kind::Ods, &data);
    assert_eq!(e.format, ContentFormat::Plaintext);
    assert_eq!(
        e.text,
        "Budget\nItem\tCost\n5\t5\n5\t5\n\t\t\t2024-02-29\ttwo paras  x\n\nSecond\nz"
    );
    let last = e
        .anchors
        .iter()
        .find(|a| &e.text[a.range.clone()] == "2024-02-29")
        .unwrap();
    assert_eq!((last.sheet, last.row, last.column), (0, 1_048_573, 3));
    let z = e.anchors.last().unwrap();
    assert_eq!((z.sheet, z.row, z.column), (1, 0, 0));
    assert_eq!(e.title.as_deref(), Some("Sheet title"));
}

#[test]
fn odp_pages_titles_and_notes() {
    let content = format!(
        "<office:document-content {NS}><office:body><office:presentation>\
<draw:page draw:name=\"p1\"><draw:frame presentation:class=\"title\"><draw:text-box><text:p>Welcome</text:p><text:p>deck</text:p></draw:text-box></draw:frame>\
<draw:frame presentation:class=\"outline\"><draw:text-box><text:list><text:list-item><text:p>point one</text:p></text:list-item></text:list></draw:text-box></draw:frame>\
<draw:custom-shape><text:p>shape text</text:p></draw:custom-shape>\
<presentation:notes><draw:page-thumbnail/><draw:frame presentation:class=\"notes\"><draw:text-box><text:p>notes one</text:p></draw:text-box></draw:frame></presentation:notes></draw:page>\
<draw:page draw:name=\"p2\"><draw:frame presentation:class=\"title\"><draw:text-box><text:p>Second</text:p></draw:text-box></draw:frame></draw:page>\
</office:presentation></office:body></office:document-content>"
    );
    let e = run(Kind::Odp, &zip_str(&[("content.xml", &content)]));
    assert_eq!(
        e.text,
        "# Welcome deck\n\n- point one\n\nshape text\n\nnotes one\n\n# Second"
    );
    assert_eq!(e.pages.len(), 2);
    assert_eq!(
        &e.text[e.pages[0].range.clone()],
        "# Welcome deck\n\n- point one\n\nshape text\n\nnotes one"
    );
    assert_eq!(&e.text[e.pages[1].range.clone()], "# Second");
}

fn epub() -> Vec<u8> {
    common::zip_entries(&epub_entries())
}

fn epub_entries() -> Vec<(&'static str, String)> {
    let container = r#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#;
    let opf = r#"<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>An  E-book</dc:title></metadata>
<manifest><item id="c1" href="Text/ch%201.xhtml" media-type="application/xhtml+xml"/><item id="c2" href="Text/ch2.xhtml" media-type="application/xhtml+xml"/><item id="css" href="s.css" media-type="text/css"/><item id="img" href="i.svg" media-type="image/svg+xml"/></manifest>
<spine><itemref idref="c2"/><itemref idref="img"/><itemref idref="c1"/></spine></package>"#;
    let ch1 = r#"<?xml version="1.0" encoding="UTF-8"?><html xmlns="http://www.w3.org/1999/xhtml"><head><title>ignored</title></head><body><h1>Chapter 1</h1><p>It was a dark night.</p></body></html>"#;
    let ch2 = r#"<html><body><h2>Prologue</h2><p>Before <em>everything</em>.</p></body></html>"#;
    [
        ("mimetype", "application/epub+zip"),
        ("META-INF/container.xml", container),
        ("OEBPS/content.opf", opf),
        ("OEBPS/Text/ch 1.xhtml", ch1),
        ("OEBPS/Text/ch2.xhtml", ch2),
        ("OEBPS/s.css", "p{}"),
    ]
    .into_iter()
    .map(|(n, s)| (n, s.to_owned()))
    .collect()
}

#[test]
fn epub_spine_order() {
    let e = run(Kind::Epub, &epub());
    assert_eq!(e.title.as_deref(), Some("An E-book"));
    assert_eq!(
        e.text,
        "## Prologue\n\nBefore *everything*.\n\n# Chapter 1\n\nIt was a dark night."
    );
    assert_eq!(e.pages.len(), 2);
    assert_eq!(e.pages[0].number, 1);
    assert_eq!(e.pages[1].number, 3);
    assert_eq!(
        &e.text[e.pages[1].range.clone()],
        "# Chapter 1\n\nIt was a dark night."
    );
}

#[test]
fn epub_with_encrypted_content() {
    let mut entries: Vec<(String, String)> = Vec::new();
    let enc = r#"<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" xmlns:enc="http://www.w3.org/2001/04/xmlenc#"><enc:EncryptedData><enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/><enc:CipherData><enc:CipherReference URI="OEBPS/Text/ch2.xhtml"/></enc:CipherData></enc:EncryptedData></encryption>"#;
    let base = epub();
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(base)).unwrap();
    for i in 0..archive.len() {
        let mut f = archive.by_index(i).unwrap();
        let mut s = String::new();
        std::io::Read::read_to_string(&mut f, &mut s).unwrap();
        entries.push((f.name().to_owned(), s));
    }
    entries.push(("META-INF/encryption.xml".into(), enc.into()));
    let refs: Vec<(&str, &str)> = entries
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let r = gy_extract::extract_bytes(Kind::Epub, &zip_str(&refs), &common::opts());
    assert!(matches!(r, Err(gy_extract::Error::Encrypted)));
}

#[test]
fn hwpx_sections() {
    let hpf = r#"<?xml version="1.0"?><opf:package xmlns:opf="http://www.idpf.org/2007/opf/"><opf:metadata><opf:title>한글 문서</opf:title></opf:metadata><opf:manifest><opf:item id="header" href="Contents/header.xml" media-type="application/xml"/><opf:item id="section0" href="Contents/section0.xml" media-type="application/xml"/><opf:item id="section1" href="Contents/section1.xml" media-type="application/xml"/></opf:manifest><opf:spine><opf:itemref idref="header"/><opf:itemref idref="section1"/><opf:itemref idref="section0"/></opf:spine></opf:package>"#;
    let hp = r#"xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph" xmlns:hs="http://www.hancom.co.kr/hwpml/2011/section""#;
    let s0 = format!(
        "<hs:sec {hp}><hp:p><hp:run><hp:secPr><hp:grid/></hp:secPr><hp:t>안녕하세요</hp:t></hp:run><hp:run><hp:t> world<hp:tab/>tab</hp:t></hp:run><hp:linesegarray><hp:lineseg/></hp:linesegarray></hp:p>\
<hp:p><hp:run><hp:tbl><hp:tr><hp:tc><hp:subList><hp:p><hp:run><hp:t>A</hp:t></hp:run></hp:p></hp:subList><hp:cellSpan colSpan=\"1\"/></hp:tc><hp:tc><hp:subList><hp:p><hp:run><hp:t>B</hp:t></hp:run></hp:p></hp:subList></hp:tc></hp:tr></hp:tbl></hp:run><hp:run><hp:t>after table</hp:t></hp:run></hp:p></hs:sec>"
    );
    let s1 =
        format!("<hs:sec {hp}><hp:p><hp:run><hp:t>First section</hp:t></hp:run></hp:p></hs:sec>");
    let data = zip_str(&[
        ("mimetype", "application/hwp+zip"),
        ("Contents/content.hpf", hpf),
        ("Contents/header.xml", "<hh:head/>"),
        ("Contents/section0.xml", &s0),
        ("Contents/section1.xml", &s1),
    ]);
    let e = run(Kind::Hwpx, &data);
    assert_eq!(e.title.as_deref(), Some("한글 문서"));
    assert_eq!(
        e.text,
        "First section\n\n안녕하세요 world\ttab\n\n| A | B |\n| --- | --- |\n\nafter table"
    );
}
