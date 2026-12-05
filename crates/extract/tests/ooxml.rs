mod common;

use common::{run, zip_entries, zip_str};
use gy_extract::{ContentFormat, Kind};

const W: &str = r#"xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" xmlns:v="urn:schemas-microsoft-com:vml""#;

const ROOT_RELS: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
</Relationships>"#;

const CORE: &str = r#"<?xml version="1.0" encoding="UTF-8"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Quarterly  Report</dc:title><dc:creator>Someone</dc:creator></cp:coreProperties>"#;

fn p(text: &str) -> String {
    format!("<w:p><w:r><w:t xml:space=\"preserve\">{text}</w:t></w:r></w:p>")
}

fn styled(style: &str, text: &str) -> String {
    format!(
        "<w:p><w:pPr><w:pStyle w:val=\"{style}\"/><w:rPr><w:b/></w:rPr></w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"
    )
}

fn item(num: u32, lvl: u32, text: &str) -> String {
    format!(
        "<w:p><w:pPr><w:pStyle w:val=\"ListParagraph\"/><w:numPr><w:ilvl w:val=\"{lvl}\"/><w:numId w:val=\"{num}\"/></w:numPr></w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"
    )
}

fn docx_entries() -> Vec<(&'static str, String)> {
    let body = [
        styled("Title", "Document Title"),
        styled("Heading1", "Introduction"),
        "<w:p><w:pPr><w:tabs><w:tab w:val=\"left\" w:pos=\"720\"/></w:tabs></w:pPr><w:r><w:rPr><w:b/></w:rPr><w:t>Bold</w:t></w:r><w:r><w:t xml:space=\"preserve\"> start</w:t><w:tab/><w:t>after tab</w:t><w:br/><w:t>next line</w:t></w:r></w:p>".to_owned(),
        "<w:p><w:r><w:t xml:space=\"preserve\">See </w:t></w:r><w:hyperlink r:id=\"rId9\"><w:r><w:t>Example</w:t></w:r></w:hyperlink><w:r><w:t xml:space=\"preserve\"> and </w:t></w:r><w:r><w:fldChar w:fldCharType=\"begin\"/></w:r><w:r><w:instrText xml:space=\"preserve\"> HYPERLINK \"https://field.example/\" </w:instrText></w:r><w:r><w:fldChar w:fldCharType=\"separate\"/></w:r><w:r><w:t>field link</w:t></w:r><w:r><w:fldChar w:fldCharType=\"end\"/></w:r><w:r><w:t xml:space=\"preserve\">, page </w:t></w:r><w:fldSimple w:instr=\" PAGE \"><w:r><w:t>7</w:t></w:r></w:fldSimple><w:r><w:fldChar w:fldCharType=\"begin\"/></w:r><w:r><w:instrText>NUMPAGES</w:instrText></w:r><w:r><w:fldChar w:fldCharType=\"separate\"/></w:r><w:r><w:t>/9</w:t></w:r><w:r><w:fldChar w:fldCharType=\"end\"/></w:r></w:p>".to_owned(),
        item(1, 0, "Bullet one"),
        item(1, 1, "Nested first"),
        item(1, 1, "Nested second"),
        item(1, 0, "Bullet two"),
        item(2, 0, "Step one"),
        item(2, 0, "Step two"),
        p("Between lists"),
        "<w:tbl><w:tblPr><w:tblW w:w=\"0\"/></w:tblPr><w:tblGrid><w:gridCol/><w:gridCol/></w:tblGrid>\
<w:tr><w:tc><w:tcPr><w:tcW w:w=\"1\"/></w:tcPr><w:p><w:r><w:t>H1</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>H|2</w:t></w:r></w:p></w:tc></w:tr>\
<w:tr><w:tc><w:tcPr><w:gridSpan w:val=\"2\"/></w:tcPr><w:p><w:r><w:t>wide</w:t></w:r></w:p><w:p><w:r><w:t>cell</w:t></w:r></w:p></w:tc></w:tr></w:tbl>".to_owned(),
        "<w:p><w:r><w:t xml:space=\"preserve\">Anchor </w:t></w:r><w:r><mc:AlternateContent><mc:Choice Requires=\"wps\"><w:drawing><wps:wsp><wps:txbx><w:txbxContent><w:p><w:r><w:t>Text box content</w:t></w:r></w:p></w:txbxContent></wps:txbx></wps:wsp></w:drawing></mc:Choice><mc:Fallback><w:pict><v:shape><v:textbox><w:txbxContent><w:p><w:r><w:t>Text box content</w:t></w:r></w:p></w:txbxContent></v:textbox></v:shape></w:pict></mc:Fallback></mc:AlternateContent></w:r><w:r><w:t>paragraph</w:t></w:r></w:p>".to_owned(),
        "<w:p><w:r><w:t xml:space=\"preserve\">Kept </w:t></w:r><w:del w:id=\"1\"><w:r><w:delText>deleted </w:delText></w:r></w:del><w:ins w:id=\"2\"><w:r><w:t>inserted</w:t></w:r></w:ins><w:r><w:t xml:space=\"preserve\"> note</w:t></w:r><w:r><w:footnoteReference w:id=\"1\"/></w:r><w:r><w:endnoteReference w:id=\"2\"/></w:r></w:p>".to_owned(),
        "<w:p><w:pPr><w:outlineLvl w:val=\"2\"/></w:pPr><w:r><w:t>Outline three</w:t></w:r></w:p>".to_owned(),
        styled("MyHeading", "Custom heading"),
        "<w:p/>".to_owned(),
        "<w:sdt><w:sdtPr><w:alias w:val=\"x\"/><w:placeholder><w:docPart w:val=\"y\"/></w:placeholder></w:sdtPr><w:sdtContent><w:p><w:r><w:t>In control</w:t></w:r></w:p></w:sdtContent></w:sdt>".to_owned(),
        "<w:sectPr><w:pgSz w:w=\"12240\"/></w:sectPr>".to_owned(),
    ]
    .concat();
    let document = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><w:document {W}><w:body>{body}</w:body></w:document>"
    );
    let styles = format!(
        "<w:styles {W}><w:docDefaults/><w:latentStyles><w:lsdException w:name=\"heading 1\"/></w:latentStyles>\
<w:style w:type=\"paragraph\" w:styleId=\"Normal\"><w:name w:val=\"Normal\"/></w:style>\
<w:style w:type=\"paragraph\" w:styleId=\"Title\"><w:name w:val=\"Title\"/><w:basedOn w:val=\"Normal\"/></w:style>\
<w:style w:type=\"paragraph\" w:styleId=\"Heading1\"><w:name w:val=\"heading 1\"/><w:pPr><w:outlineLvl w:val=\"0\"/></w:pPr></w:style>\
<w:style w:type=\"paragraph\" w:styleId=\"Heading2\"><w:name w:val=\"heading 2\"/></w:style>\
<w:style w:type=\"paragraph\" w:styleId=\"MyHeading\"><w:name w:val=\"My Heading\"/><w:basedOn w:val=\"Heading2\"/></w:style>\
<w:style w:type=\"paragraph\" w:styleId=\"ListParagraph\"><w:name w:val=\"List Paragraph\"/></w:style></w:styles>"
    );
    let numbering = format!(
        "<w:numbering {W}>\
<w:abstractNum w:abstractNumId=\"0\"><w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"bullet\"/></w:lvl><w:lvl w:ilvl=\"1\"><w:start w:val=\"1\"/><w:numFmt w:val=\"decimal\"/></w:lvl></w:abstractNum>\
<w:abstractNum w:abstractNumId=\"1\"><w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"lowerLetter\"/></w:lvl></w:abstractNum>\
<w:num w:numId=\"1\"><w:abstractNumId w:val=\"0\"/></w:num>\
<w:num w:numId=\"2\"><w:abstractNumId w:val=\"1\"/><w:lvlOverride w:ilvl=\"0\"><w:startOverride w:val=\"5\"/></w:lvlOverride></w:num></w:numbering>"
    );
    let footnotes = format!(
        "<w:footnotes {W}><w:footnote w:type=\"separator\" w:id=\"-1\"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>\
<w:footnote w:id=\"1\"><w:p><w:r><w:footnoteRef/></w:r><w:r><w:t xml:space=\"preserve\"> Footnote text.</w:t></w:r></w:p><w:p><w:r><w:t>Second footnote para.</w:t></w:r></w:p></w:footnote></w:footnotes>"
    );
    let endnotes = format!(
        "<w:endnotes {W}><w:endnote w:id=\"2\"><w:p><w:r><w:t>Endnote text.</w:t></w:r></w:p></w:endnote></w:endnotes>"
    );
    let rels = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" Target="footnotes.xml"/>
<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/endnotes" Target="endnotes.xml"/>
<Relationship Id="rId9" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="https://example.com/" TargetMode="External"/>
</Relationships>"#;
    vec![
        ("[Content_Types].xml", "<Types/>".to_owned()),
        ("_rels/.rels", ROOT_RELS.to_owned()),
        ("docProps/core.xml", CORE.to_owned()),
        ("word/document.xml", document),
        ("word/styles.xml", styles),
        ("word/numbering.xml", numbering),
        ("word/footnotes.xml", footnotes),
        ("word/endnotes.xml", endnotes),
        ("word/_rels/document.xml.rels", rels.to_owned()),
    ]
}

fn docx() -> Vec<u8> {
    zip_entries(&docx_entries())
}

#[test]
fn docx_to_markdown() {
    let e = run(Kind::Docx, &docx());
    assert_eq!(e.format, ContentFormat::Markdown);
    assert_eq!(e.title.as_deref(), Some("Quarterly Report"));
    let expected = [
        "# Document Title",
        "",
        "# Introduction",
        "",
        "Bold start\tafter tab",
        "next line",
        "",
        "See [Example](https://example.com/) and [field link](https://field.example/), page 7/9",
        "",
        "- Bullet one",
        "  1. Nested first",
        "  2. Nested second",
        "- Bullet two",
        "5. Step one",
        "6. Step two",
        "",
        "Between lists",
        "",
        "| H1 | H\\|2 |",
        "| --- | --- |",
        "| wide cell |  |",
        "",
        "Text box content",
        "",
        "Anchor paragraph",
        "",
        "Kept inserted note[^1][^e2]",
        "",
        "### Outline three",
        "",
        "## Custom heading",
        "",
        "In control",
        "",
        "[^1]: Footnote text.",
        "",
        "    Second footnote para.",
        "",
        "[^e2]: Endnote text.",
    ]
    .join("\n");
    assert_eq!(e.text, expected);
}

const P: &str = r#"xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main""#;

fn shape(ph: Option<&str>, paras: &[&str]) -> String {
    let ph = ph.map_or(String::new(), |t| format!("<p:ph type=\"{t}\"/>"));
    let paras: String = paras.iter().map(|t| format!("<a:p><a:pPr lvl=\"0\"/><a:r><a:rPr lang=\"en-US\"/><a:t>{t}</a:t></a:r><a:endParaRPr/></a:p>")).collect();
    format!(
        "<p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"x\"/><p:cNvSpPr/><p:nvPr>{ph}</p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{paras}</p:txBody></p:sp>"
    )
}

fn slide(shapes: &str) -> String {
    format!(
        "<?xml version=\"1.0\"?><p:sld {P}><p:cSld><p:spTree><p:nvGrpSpPr/><p:grpSpPr/>{shapes}</p:spTree></p:cSld></p:sld>"
    )
}

fn pptx() -> Vec<u8> {
    zip_entries(&pptx_entries())
}

fn pptx_entries() -> Vec<(&'static str, String)> {
    let s1 = slide(&[
        shape(Some("title"), &["First", "Slide"]),
        shape(None, &["Body text", "Second line"]),
        "<p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tblGrid/><a:tr><a:tc><a:txBody><a:p><a:r><a:t>c1</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>c2</a:t></a:r></a:p></a:txBody></a:tc></a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame>".to_owned(),
        shape(Some("sldNum"), &["3"]),
        "<p:sp><p:nvSpPr><p:nvPr/></p:nvSpPr><p:txBody><a:p><a:r><a:rPr><a:hlinkClick r:id=\"rId5\"/></a:rPr><a:t>linked</a:t></a:r><a:br/><a:r><a:t>after break</a:t></a:r></a:p></p:txBody></p:sp>".to_owned(),
    ]
    .concat());
    let s2 = slide(
        &[
            shape(Some("ctrTitle"), &["Opening 中文"]),
            "<p:grpSp><p:grpSpPr/>".to_owned(),
            shape(Some("body"), &["Grouped"]),
            "</p:grpSp>".to_owned(),
        ]
        .concat(),
    );
    let notes = format!(
        "<p:notes {P}><p:cSld><p:spTree>{}{}</p:spTree></p:cSld></p:notes>",
        shape(Some("sldImg"), &[]),
        shape(Some("body"), &["Speaker notes here"])
    );
    let pres = format!(
        "<p:presentation {P}><p:sldIdLst><p:sldId id=\"257\" r:id=\"rId3\"/><p:sldId id=\"256\" r:id=\"rId2\"/></p:sldIdLst></p:presentation>"
    );
    let pres_rels = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide2.xml"/>
</Relationships>"#;
    let s1_rels = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide1.xml"/>
<Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="https://example.org/" TargetMode="External"/>
</Relationships>"#;
    let root = ROOT_RELS.replace("word/document.xml", "ppt/presentation.xml");
    vec![
        ("_rels/.rels", root),
        ("docProps/core.xml", CORE.to_owned()),
        ("ppt/presentation.xml", pres),
        ("ppt/_rels/presentation.xml.rels", pres_rels.to_owned()),
        ("ppt/slides/slide1.xml", s1),
        ("ppt/slides/slide2.xml", s2),
        ("ppt/slides/_rels/slide1.xml.rels", s1_rels.to_owned()),
        ("ppt/notesSlides/notesSlide1.xml", notes),
    ]
}

#[test]
fn pptx_slides_in_presentation_order() {
    let e = run(Kind::Pptx, &pptx());
    let expected = [
        "# Opening 中文",
        "",
        "Grouped",
        "",
        "# First Slide",
        "",
        "Body text",
        "",
        "Second line",
        "",
        "| c1 | c2 |",
        "| --- | --- |",
        "",
        "[linked](https://example.org/)",
        "after break",
        "",
        "Speaker notes here",
    ]
    .join("\n");
    assert_eq!(e.text, expected);
    assert_eq!(e.pages.len(), 2);
    assert_eq!(e.pages[0].number, 1);
    assert_eq!(
        &e.text[e.pages[0].range.clone()],
        "# Opening 中文\n\nGrouped"
    );
    assert!(e.text[e.pages[1].range.clone()].starts_with("# First Slide"));
    assert!(e.text[e.pages[1].range.clone()].ends_with("Speaker notes here"));
    assert_eq!(e.title.as_deref(), Some("Quarterly Report"));
}

fn xlsx() -> Vec<u8> {
    zip_entries(&xlsx_entries())
}

fn xlsx_entries() -> Vec<(&'static str, String)> {
    let workbook = r#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><workbookPr date1904="0"/><sheets><sheet name="Data" sheetId="1" r:id="rId1"/><sheet name="Hidden &amp; more" sheetId="2" state="hidden" r:id="rId2"/></sheets></workbook>"#;
    let wb_rels = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="/xl/worksheets/sheet2.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"#;
    let sst = r#"<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="4" uniqueCount="4"><si><t>Name</t></si><si><t>Amount</t></si><si><r><rPr><b/></rPr><t>Rich </t></r><r><t>text</t></r><rPh><t>PHONETIC</t></rPh></si><si><t>multi
line_x000D_tab	x</t></si></sst>"#;
    let styles = r#"<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy\-mm\-dd"/></numFmts><cellStyleXfs count="1"><xf numFmtId="0"/></cellStyleXfs><cellXfs count="4"><xf numFmtId="0"/><xf numFmtId="164"/><xf numFmtId="14"/><xf numFmtId="20"/></cellXfs></styleSheet>"#;
    let sheet1 = r#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>1234.5</v></c><c r="D2" t="b"><v>1</v></c></row>
<row r="4"><c r="A4" t="inlineStr"><is><t>inline</t></is></c><c r="B4" s="1"><v>45292</v></c><c r="C4" s="2"><v>45292.25</v></c><c r="E4" s="3"><v>0.5</v></c></row>
<row r="5"><c r="A5" t="str"><f>CONCAT("a","b")</f><v>ab</v></c><c r="B5"><f>1/3</f><v>0.33333333333333331</v></c><c r="C5" t="e"><v>#DIV/0!</v></c><c r="D5" t="s"><v>3</v></c><c r="E5"/></row>
<row><c t="s"><v>0</v></c><c><v>-7</v></c></row>
</sheetData></worksheet>"#;
    let sheet2 = r#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="3"><c r="C3"><v>42</v></c></row></sheetData></worksheet>"#;
    let root = ROOT_RELS.replace("word/document.xml", "xl/workbook.xml");
    [
        ("_rels/.rels", root.as_str()),
        ("docProps/core.xml", CORE),
        ("xl/workbook.xml", workbook),
        ("xl/_rels/workbook.xml.rels", wb_rels),
        ("xl/sharedStrings.xml", sst),
        ("xl/styles.xml", styles),
        ("xl/worksheets/sheet1.xml", sheet1),
        ("xl/worksheets/sheet2.xml", sheet2),
    ]
    .into_iter()
    .map(|(n, s)| (n, s.to_owned()))
    .collect()
}

#[test]
fn ooxml_fuzz() {
    for (kind, entries, parts) in [
        (
            Kind::Docx,
            docx_entries(),
            &[
                "word/document.xml",
                "word/styles.xml",
                "word/numbering.xml",
                "word/footnotes.xml",
            ][..],
        ),
        (
            Kind::Pptx,
            pptx_entries(),
            &[
                "ppt/presentation.xml",
                "ppt/slides/slide1.xml",
                "ppt/slides/_rels/slide1.xml.rels",
            ][..],
        ),
        (
            Kind::Xlsx,
            xlsx_entries(),
            &[
                "xl/workbook.xml",
                "xl/sharedStrings.xml",
                "xl/styles.xml",
                "xl/worksheets/sheet1.xml",
            ][..],
        ),
    ] {
        common::fuzz(kind, &zip_entries(&entries));
        for part in parts {
            common::fuzz_part(kind, &entries, part);
        }
    }
}

#[test]
fn docx_truncates_at_cap() {
    let para = "<w:p><w:r><w:t>The quick brown fox jumps over the lazy dog. 敏捷的棕色狐狸。</w:t></w:r></w:p>";
    let doc = format!(
        "<w:document {W}><w:body>{}</w:body></w:document>",
        para.repeat(5000)
    );
    let data = zip_str(&[("word/document.xml", &doc)]);
    let opts = gy_extract::Options {
        max_bytes: 1000,
        ..gy_extract::Options::default()
    };
    let e = gy_extract::extract_bytes(Kind::Docx, &data, &opts).unwrap();
    assert!(e.truncated);
    assert!(
        e.text.len() <= 1000 && e.text.len() > 900,
        "{}",
        e.text.len()
    );
    let e = run(Kind::Docx, &data);
    assert!(!e.truncated);
    assert_eq!(e.text.matches("lazy dog").count(), 5000);
}

#[test]
fn xlsx_cells_and_anchors() {
    let e = run(Kind::Xlsx, &xlsx());
    assert_eq!(e.format, ContentFormat::Plaintext);
    let expected = "Data\n\
Name\tAmount\n\
Rich text\t1234.5\t\tTRUE\n\
inline\t2024-01-01\t2024-01-01\t\t12:00:00\n\
ab\t0.333333333333333\t#DIV/0!\tmulti line tab x\n\
Name\t-7\n\n\
Hidden & more\n\
\t\t42";
    assert_eq!(e.text, expected);
    assert_eq!(e.anchors.len(), 16);
    for a in &e.anchors {
        assert!(!e.text[a.range.clone()].is_empty());
    }
    let find = |s: &str| {
        e.anchors
            .iter()
            .find(|a| &e.text[a.range.clone()] == s)
            .unwrap()
    };
    let a = find("1234.5");
    assert_eq!((a.sheet, a.row, a.column), (0, 1, 1));
    let a = find("TRUE");
    assert_eq!((a.sheet, a.row, a.column), (0, 1, 3));
    let a = find("-7");
    assert_eq!((a.sheet, a.row, a.column), (0, 5, 1));
    let a = find("42");
    assert_eq!((a.sheet, a.row, a.column), (1, 2, 2));
}

#[test]
fn ooxml_misrouted_and_missing_parts() {
    // A .doc that is really a DOCX is routed by signature.
    let e = run(Kind::Doc, &docx());
    assert!(e.text.starts_with("# Document Title"));
    // A package without the main part is malformed, not a panic.
    let empty = zip_str(&[("_rels/.rels", ROOT_RELS)]);
    assert!(gy_extract::extract_bytes(Kind::Docx, &empty, &common::opts()).is_err());
    let e = run(
        Kind::Xlsx,
        &zip_str(&[(
            "xl/worksheets/sheet1.xml",
            "<worksheet><sheetData><row><c><v>1</v></c></row></sheetData></worksheet>",
        )]),
    );
    assert_eq!(e.text, "sheet1\n1");
}
