//! Extraction throughput on generated documents.
//!
//! ```text
//! cargo run --release -p gy-extract --example bench [-- <scale>]
//! ```
//!
//! Builds a large DOCX, XLSX and HTML document in memory (scale 1: about
//! 40 MB of WordprocessingML, 60 MB of SpreadsheetML, 30 MB of HTML),
//! extracts each a few times without an output cap and reports the best
//! run as MB/s of decompressed markup and of produced text.

use std::io::{Cursor, Write};
use std::time::{Duration, Instant};

use gy_extract::{Kind, Options, extract_bytes};
use zip::write::SimpleFileOptions;

const WORDS: &[&str] = &[
    "galaxy",
    "telescope",
    "budget",
    "quarterly",
    "report",
    "the",
    "of",
    "and",
    "search",
    "index",
    "document",
    "extraction",
    "数据",
    "检索",
    "文本",
    "東京",
    "검색",
    "café",
    "naïve",
    "résumé",
    "throughput",
    "segment",
    "posting",
    "vector",
    "query",
    "ranking",
    "fusion",
    "snippet",
    "highlight",
    "tokenizer",
    "a",
    "to",
    "in",
];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize
    }

    fn sentence(&mut self, words: usize) -> String {
        let mut s = String::new();
        for i in 0..words {
            if i > 0 {
                s.push(' ');
            }
            s.push_str(WORDS[self.next() % WORDS.len()]);
            if self.next() % 7 == 0 {
                s.push_str(&(self.next() % 10_000).to_string());
            }
        }
        s
    }
}

fn zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let o = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for (name, data) in entries {
        w.start_file(*name, o).expect("zip entry");
        w.write_all(data).expect("zip write");
    }
    w.finish().expect("zip finish").into_inner()
}

fn docx(paragraphs: usize) -> (Vec<u8>, usize) {
    let mut rng = Lcg(1);
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>"#,
    );
    for i in 0..paragraphs {
        if i % 50 == 0 {
            xml.push_str("<w:p><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr><w:r><w:t>");
            xml.push_str(&rng.sentence(4));
            xml.push_str("</w:t></w:r></w:p>");
        }
        xml.push_str("<w:p><w:pPr><w:spacing w:after=\"120\"/></w:pPr><w:r><w:rPr><w:rFonts w:ascii=\"Calibri\"/><w:sz w:val=\"22\"/></w:rPr><w:t xml:space=\"preserve\">");
        xml.push_str(&rng.sentence(12));
        xml.push_str("</w:t></w:r><w:r><w:rPr><w:b/></w:rPr><w:t xml:space=\"preserve\"> ");
        xml.push_str(&rng.sentence(6));
        xml.push_str("</w:t></w:r></w:p>");
        if i % 400 == 399 {
            xml.push_str("<w:tbl>");
            for _ in 0..5 {
                xml.push_str("<w:tr>");
                for _ in 0..4 {
                    xml.push_str("<w:tc><w:tcPr><w:tcW w:w=\"2000\"/></w:tcPr><w:p><w:r><w:t>");
                    xml.push_str(&rng.sentence(2));
                    xml.push_str("</w:t></w:r></w:p></w:tc>");
                }
                xml.push_str("</w:tr>");
            }
            xml.push_str("</w:tbl>");
        }
    }
    xml.push_str("</w:body></w:document>");
    let styles = r#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style></w:styles>"#;
    let len = xml.len();
    (
        zip(&[
            ("word/document.xml", xml.as_bytes()),
            ("word/styles.xml", styles.as_bytes()),
        ]),
        len,
    )
}

fn xlsx(rows: usize) -> (Vec<u8>, usize) {
    let mut rng = Lcg(2);
    let unique = 20_000;
    let mut sst =
        String::from(r#"<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">"#);
    for _ in 0..unique {
        sst.push_str("<si><t>");
        sst.push_str(&rng.sentence(3));
        sst.push_str("</t></si>");
    }
    sst.push_str("</sst>");
    let mut sheet = String::from(
        r#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>"#,
    );
    for r in 1..=rows {
        sheet.push_str(&format!("<row r=\"{r}\">"));
        for (c, col) in ["A", "B", "C", "D", "E", "F", "G", "H"].iter().enumerate() {
            match c % 4 {
                0 | 1 => sheet.push_str(&format!(
                    "<c r=\"{col}{r}\" t=\"s\"><v>{}</v></c>",
                    rng.next() % unique
                )),
                2 => sheet.push_str(&format!(
                    "<c r=\"{col}{r}\"><v>{}.{}</v></c>",
                    rng.next() % 100_000,
                    rng.next() % 100
                )),
                _ => sheet.push_str(&format!(
                    "<c r=\"{col}{r}\" s=\"1\"><v>{}</v></c>",
                    40_000 + rng.next() % 10_000
                )),
            }
        }
        sheet.push_str("</row>");
    }
    sheet.push_str("</sheetData></worksheet>");
    let styles = r#"<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><cellXfs><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>"#;
    let workbook = r#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>"#;
    let rels = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#;
    let len = sheet.len() + sst.len();
    let data = zip(&[
        ("xl/workbook.xml", workbook.as_bytes()),
        ("xl/_rels/workbook.xml.rels", rels.as_bytes()),
        ("xl/sharedStrings.xml", sst.as_bytes()),
        ("xl/styles.xml", styles.as_bytes()),
        ("xl/worksheets/sheet1.xml", sheet.as_bytes()),
    ]);
    (data, len)
}

fn html(sections: usize) -> Vec<u8> {
    let mut rng = Lcg(3);
    let mut s = String::from(
        "<!DOCTYPE html><html><head><title>Bench</title><style>p{margin:0}</style></head><body>",
    );
    for i in 0..sections {
        s.push_str(&format!("<h2 id=\"s{i}\">{}</h2>", rng.sentence(4)));
        s.push_str(&format!(
            "<p class=\"x\">{} <a href=\"https://example.com/{i}\">{}</a> <b>{}</b> &amp; {}</p>",
            rng.sentence(14),
            rng.sentence(2),
            rng.sentence(2),
            rng.sentence(8)
        ));
        s.push_str(&format!(
            "<ul><li>{}</li><li>{}</li></ul>",
            rng.sentence(5),
            rng.sentence(5)
        ));
        if i % 20 == 0 {
            s.push_str(&format!(
                "<table><tr><td>{}</td><td>{}</td></tr></table>",
                rng.sentence(2),
                rng.sentence(2)
            ));
        }
    }
    s.push_str("</body></html>");
    s.into_bytes()
}

fn bench(label: &str, kind: Kind, data: &[u8], markup_len: usize) {
    let opts = Options {
        max_bytes: usize::MAX,
        ..Options::default()
    };
    let mut best = Duration::MAX;
    let mut text_len = 0;
    let runs: usize = std::env::var("GY_BENCH_RUNS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3)
        .max(1);
    for _ in 0..runs {
        let t = Instant::now();
        let e = extract_bytes(kind, data, &opts).expect("extraction");
        best = best.min(t.elapsed());
        text_len = e.text.len();
    }
    let secs = best.as_secs_f64();
    let mb = |n: usize| n as f64 / 1e6;
    println!(
        "{label:<5} file {:>7.1} MB  markup {:>7.1} MB  text {:>6.1} MB  {:>7.1} ms  {:>6.0} MB/s markup  {:>6.0} MB/s text",
        mb(data.len()),
        mb(markup_len),
        mb(text_len),
        secs * 1e3,
        mb(markup_len) / secs,
        mb(text_len) / secs
    );
}

fn main() {
    let scale: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    // Optional second argument: only run formats whose name contains it.
    let only = std::env::args().nth(2).unwrap_or_default();
    if "docx".contains(only.as_str()) {
        let (d, dlen) = docx(100_000 * scale);
        bench("docx", Kind::Docx, &d, dlen);
    }
    if "xlsx".contains(only.as_str()) {
        let (x, xlen) = xlsx(150_000 * scale);
        bench("xlsx", Kind::Xlsx, &x, xlen);
    }
    if "html".contains(only.as_str()) {
        let h = html(60_000 * scale);
        bench("html", Kind::Html, &h, h.len());
    }
}
