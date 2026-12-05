mod common;

use std::time::{Duration, Instant};

use common::{Rng, no_internal, opts, zip_str};
use gy_extract::{Error, Kind, Options, extract_bytes, extract_file};

const ALL: [Kind; 18] = [
    Kind::Text,
    Kind::Markdown,
    Kind::Html,
    Kind::Docx,
    Kind::Pptx,
    Kind::Xlsx,
    Kind::Odt,
    Kind::Ods,
    Kind::Odp,
    Kind::Rtf,
    Kind::Epub,
    Kind::Pdf,
    Kind::Doc,
    Kind::Xls,
    Kind::Ppt,
    Kind::Hwpx,
    Kind::Hwp,
    Kind::Xlsb,
];

#[test]
fn garbage_for_every_kind() {
    let mut rng = Rng(42);
    let mut inputs: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0],
        b"PK\x03\x04".to_vec(),
        b"PK\x05\x06".to_vec(),
        b"{\\rtf1".to_vec(),
    ];
    inputs.push([0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1].to_vec());
    for len in [16usize, 600, 5000] {
        inputs.push((0..len).map(|_| rng.next() as u8).collect());
        let mut cfb = vec![0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];
        cfb.extend((0..len).map(|_| rng.next() as u8));
        inputs.push(cfb);
        let mut z = b"PK\x03\x04".to_vec();
        z.extend((0..len).map(|_| rng.next() as u8));
        inputs.push(z);
    }
    for kind in ALL {
        for data in &inputs {
            no_internal(&extract_bytes(kind, data, &opts()));
        }
    }
}

#[test]
fn missing_file_is_io_error() {
    let r = extract_file(std::path::Path::new("/nonexistent/dir/file.txt"), &opts());
    assert!(matches!(r, Err(Error::Io(_))));
}

fn stored(name: &str, data: &str) -> Vec<u8> {
    common::zip_stored(&[(name, data.as_bytes())])
}

fn timed<T>(limit: Duration, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let r = f();
    assert!(t.elapsed() < limit, "took {:?}", t.elapsed());
    r
}

#[test]
fn deep_html_nesting() {
    let n = 100_000;
    let cases = [
        format!("{}deep{}", "<div>".repeat(n), "</div>".repeat(n)),
        format!("{}item", "<ul><li>".repeat(n)),
        format!("{}cell", "<table><tr><td>".repeat(20_000)),
        format!("{}x{}", "<b><i>".repeat(n), "</em>".repeat(n)),
        format!("{}q", "<blockquote>".repeat(n)),
        format!("<pre>{}</pre>", "<pre>".repeat(n)),
        format!("<p {}>x", "a=\"&&&&\" ".repeat(n)),
        "&".repeat(500_000),
        "<!--".repeat(n),
    ];
    for c in &cases {
        let r = timed(Duration::from_secs(20), || {
            extract_bytes(Kind::Html, c.as_bytes(), &opts())
        });
        no_internal(&r);
        assert!(r.is_ok());
    }
    let e = extract_bytes(Kind::Html, cases[0].as_bytes(), &opts()).unwrap();
    assert_eq!(e.text, "deep");
}

#[test]
fn deep_xml_nesting() {
    let w = r#"xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main""#;
    let n = 100_000;
    let docs = [
        format!(
            "<w:document {w}><w:body>{}<w:p><w:r><w:t>deep</w:t></w:r></w:p>{}</w:body></w:document>",
            "<w:sdt><w:sdtContent>".repeat(n),
            "</w:sdtContent></w:sdt>".repeat(n)
        ),
        format!(
            "<w:document {w}><w:body>{}<w:p><w:r><w:t>cell</w:t></w:r></w:p>",
            "<w:tbl><w:tr><w:tc>".repeat(20_000)
        ),
        format!(
            "<w:document {w}><w:body>{}x",
            "<w:p><w:r><w:txbxContent>".repeat(n)
        ),
        format!(
            "<w:document {w}><w:body><w:p>{}</w:p>",
            "<w:r><w:fldChar w:fldCharType=\"begin\"/></w:r>".repeat(n)
        ),
        format!(
            "<w:document {w}><w:body><w:p><w:hyperlink w:anchor=\"a\">{}",
            "<w:hyperlink r:id=\"x\">".repeat(n)
        ),
    ];
    for d in &docs {
        let data = stored("word/document.xml", d);
        let r = timed(Duration::from_secs(20), || {
            extract_bytes(Kind::Docx, &data, &opts())
        });
        no_internal(&r);
    }
    let data = stored("word/document.xml", &docs[0]);
    assert_eq!(
        extract_bytes(Kind::Docx, &data, &opts()).unwrap().text,
        "deep"
    );
    let odf = format!(
        "<office:document-content xmlns:office=\"o\" xmlns:text=\"t\"><office:body><office:text>{}<text:p>x</text:p></office:text></office:body></office:document-content>",
        "<text:list><text:list-item>".repeat(n)
    );
    let r = timed(Duration::from_secs(20), || {
        extract_bytes(Kind::Odt, &stored("content.xml", &odf), &opts())
    });
    no_internal(&r);
}

#[test]
fn deep_rtf_groups() {
    let src = format!(
        "{{\\rtf1 {}deep{}}}",
        "{".repeat(1_000_000),
        "}".repeat(1_000_000)
    );
    let e = timed(Duration::from_secs(20), || {
        extract_bytes(Kind::Rtf, src.as_bytes(), &opts())
    })
    .unwrap();
    assert_eq!(e.text, "deep");
}

/// A zip whose central directory claims a 3.75 GB entry is refused up front.
#[test]
fn declared_size_bomb() {
    let mut data = zip_str(&[("word/document.xml", "<w:document/>")]);
    let cd = data.windows(4).rposition(|w| w == b"PK\x01\x02").unwrap();
    data[cd + 24..cd + 28].copy_from_slice(&0xF000_0000u32.to_le_bytes());
    let r = extract_bytes(Kind::Docx, &data, &opts());
    assert!(
        matches!(r, Err(Error::TooLarge(_)) | Err(Error::Malformed(_))),
        "{r:?}"
    );
}

/// 48 MiB of spaces deflate to a few dozen KiB: the ratio check stops it.
#[test]
fn compression_ratio_bomb() {
    let mut doc = String::from("<w:document><w:body><w:p><w:r><w:t>");
    doc.push_str(&" ".repeat(48 << 20));
    doc.push_str("</w:t></w:r></w:p></w:body></w:document>");
    let data = zip_str(&[("word/document.xml", &doc)]);
    assert!(data.len() < 1 << 20);
    let r = timed(Duration::from_secs(60), || {
        extract_bytes(Kind::Docx, &data, &opts())
    });
    assert!(matches!(r, Err(Error::TooLarge(_))), "{r:?}");
}

#[test]
fn output_cap_everywhere() {
    let opts = Options {
        max_bytes: 64,
        ..Options::default()
    };
    let long = "word ".repeat(10_000);
    let html = format!("<p>{long}</p><table><tr><td>{long}</td></tr></table>");
    let e = extract_bytes(Kind::Html, html.as_bytes(), &opts).unwrap();
    assert!(e.truncated && e.text.len() <= 64);
    let rtf = format!("{{\\rtf1 {long}}}");
    let e = extract_bytes(Kind::Rtf, rtf.as_bytes(), &opts).unwrap();
    assert!(e.truncated && e.text.len() <= 64);
    let opts = Options {
        max_bytes: 0,
        ..Options::default()
    };
    let e = extract_bytes(Kind::Text, b"abc", &opts).unwrap();
    assert!(e.truncated && e.text.is_empty());
}
