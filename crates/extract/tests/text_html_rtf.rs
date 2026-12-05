mod common;

use common::run;
use gy_extract::{
    ContentFormat, Error, Kind, Options, extract_bytes, extract_file, kind_for_extension,
};

#[test]
fn utf8_with_crlf() {
    let e = run(Kind::Text, b"line one\r\nline two\rthree\n");
    assert_eq!(e.text, "line one\nline two\nthree\n");
    assert_eq!(e.format, ContentFormat::Plaintext);
    assert!(!e.truncated);
}

#[test]
fn boms_and_utf16() {
    let mut le = vec![0xFF, 0xFE];
    le.extend(common::utf16("Grüße, 世界\r\n"));
    assert_eq!(run(Kind::Text, &le).text, "Grüße, 世界\n");
    let be: Vec<u8> = [0xFE, 0xFF]
        .into_iter()
        .chain("BE text".encode_utf16().flat_map(|u| u.to_be_bytes()))
        .collect();
    assert_eq!(run(Kind::Text, &be).text, "BE text");
    let no_bom = common::utf16("plain ascii in utf-16 without a bom");
    assert_eq!(
        run(Kind::Text, &no_bom).text,
        "plain ascii in utf-16 without a bom"
    );
    assert_eq!(run(Kind::Text, b"\xEF\xBB\xBFbom").text, "bom");
}

#[test]
fn legacy_encodings() {
    let cases: [(&'static encoding_rs::Encoding, &str); 6] = [
        (
            encoding_rs::GBK,
            "这是一个用于检测编码的中文文本文件，包含一些常见的词语和标点符号。",
        ),
        (
            encoding_rs::BIG5,
            "這是一個用於檢測編碼的繁體中文文字檔案，包含一些常見的詞語。",
        ),
        (
            encoding_rs::SHIFT_JIS,
            "これは文字コードを判定するための日本語のテキストファイルです。",
        ),
        (
            encoding_rs::EUC_KR,
            "이것은 인코딩을 감지하기 위한 한국어 텍스트 파일입니다. 감사합니다.",
        ),
        (
            encoding_rs::WINDOWS_1251,
            "Это русский текст для проверки определения кодировки файла.",
        ),
        (
            encoding_rs::WINDOWS_1252,
            "Ceci est un texte français, déjà très légèrement accentué: à é è ç ù.",
        ),
    ];
    for (enc, s) in cases {
        let (bytes, _, _) = enc.encode(s);
        assert_eq!(run(Kind::Text, &bytes).text, s, "{}", enc.name());
    }
}

#[test]
fn binary_is_rejected() {
    let mut data = b"MZ\x90\0\x03\0\0\0\x04\0\0\0\xff\xff\0\0".to_vec();
    data.extend(std::iter::repeat_n(0u8, 200));
    assert!(matches!(
        extract_bytes(Kind::Text, &data, &Options::default()),
        Err(Error::Binary)
    ));
    let ctl: Vec<u8> = (0..400u32).map(|i| (i % 31 + 1) as u8).collect();
    assert!(matches!(
        extract_bytes(Kind::Text, &ctl, &Options::default()),
        Err(Error::Binary)
    ));
}

#[test]
fn empty_and_truncation() {
    let e = run(Kind::Text, b"");
    assert_eq!(e.text, "");
    let opts = Options {
        max_bytes: 10,
        ..Options::default()
    };
    let e = extract_bytes(Kind::Text, "aaaaaaaaé€€€".as_bytes(), &opts).unwrap();
    assert!(e.truncated);
    assert_eq!(e.text, "aaaaaaaaé");
    let big = "x".repeat(1000);
    let opts = Options {
        max_bytes: 100,
        ..Options::default()
    };
    let e = extract_bytes(Kind::Text, big.as_bytes(), &opts).unwrap();
    assert!(e.truncated);
    assert_eq!(e.text.len(), 100);
}

#[test]
fn markdown_is_kept() {
    let src = "# Title\r\n\r\n- item *em*\n";
    let e = run(Kind::Markdown, src.as_bytes());
    assert_eq!(e.text, "# Title\n\n- item *em*\n");
    assert_eq!(e.format, ContentFormat::Markdown);
    // The reference's normalisation: whitespace-only lines emptied, more
    // than two blank lines collapsed, whitespace-only content dropped.
    let e = run(Kind::Markdown, b"a\n  \t\nb\r\n\r\n\r\n\r\n\r\nc   \n");
    assert_eq!(e.text, "a\n\nb\n\n\nc   \n");
    assert_eq!(run(Kind::Markdown, b" \n\t\n  ").text, "");
    // Converted Markdown gets the same treatment (here from a `pre` block).
    let e = run(Kind::Html, b"<pre>x\n   \n\n\n\n\ny</pre>");
    assert_eq!(e.text, "```\nx\n\n\ny\n```");
    // Plain text is left alone.
    assert_eq!(run(Kind::Text, b"a\n \n\n\n\nb").text, "a\n \n\n\n\nb");
}

#[test]
fn files_by_extension() {
    let dir = std::env::temp_dir().join(format!("gy-extract-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("note.TXT");
    std::fs::write(&p, "from disk").unwrap();
    assert_eq!(
        extract_file(&p, &Options::default()).unwrap().text,
        "from disk"
    );
    let p = dir.join("page.htm");
    std::fs::write(&p, "<title>T</title><p>Hi</p>").unwrap();
    let e = extract_file(&p, &Options::default()).unwrap();
    assert_eq!((e.text.as_str(), e.title.as_deref()), ("Hi", Some("T")));
    let p = dir.join("image.png");
    std::fs::write(&p, "x").unwrap();
    assert!(matches!(
        extract_file(&p, &Options::default()),
        Err(Error::Unsupported(_))
    ));
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(kind_for_extension("hwp"), Some(Kind::Hwp));
    assert!(matches!(
        extract_bytes(Kind::Hwp, b"x", &Options::default()),
        Err(Error::Unsupported(_))
    ));
}

const PAGE: &str = r##"<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Sample &amp; Test</title>
<style>body { color: red }</style><script>var x = "<p>not text</p>";</script></head>
<body>
<nav><a href="#top">Skip</a></nav>
<h1>Main   Heading</h1>
<p>First <strong>bold</strong>, <em>italic</em> and <code>code()</code>.<br>Second line &mdash; &#x4E2D;&#25991; &nbsp;&copy;</p>
<p>A <a href="https://example.com/a b">link text</a> and <a href="javascript:void(0)">js</a>.</p>
<ul>
  <li>One
  <li>Two
    <ol start="3"><li>Three</li><li>Four <ul><li>Deep</li></ul></li></ol>
  </li>
  <li><p>Para in item</p><p>Second para</p></li>
</ul>
<blockquote><p>Quoted text</p><ul><li>quoted item</li></ul></blockquote>
<pre><code>fn main() {
    println!("hi");
}</code></pre>
<table>
  <thead><tr><th>Name</th><th>Value</th></tr></thead>
  <tbody><tr><td>a | b</td><td>1</td></tr><tr><td colspan="2">span</td></tr>
  <tr><td>nested <table><tr><td>in</td><td>ner</td></tr></table></td><td>2</td></tr></tbody>
</table>
<img src="x.png" alt="An image"><noscript>no script</noscript><template><p>tpl</p></template>
<svg><text>svg text</text></svg>
<dl><dt>Term</dt><dd>Definition</dd></dl>
<hr>
<p>The end</p>
</body></html>"##;

#[test]
fn html_to_markdown() {
    let e = run(Kind::Html, PAGE.as_bytes());
    assert_eq!(e.title.as_deref(), Some("Sample & Test"));
    assert_eq!(e.format, ContentFormat::Markdown);
    let expected = [
        "Skip",
        "",
        "# Main Heading",
        "",
        "First **bold**, *italic* and `code()`.",
        "Second line \u{2014} 中文  \u{a9}",
        "",
        "A [link text](<https://example.com/a b>) and js.",
        "",
        "- One",
        "- Two",
        "  3. Three",
        "  4. Four",
        "     - Deep",
        "- Para in item",
        "",
        "  Second para",
        "",
        "> Quoted text",
        "",
        "> - quoted item",
        "",
        "```",
        "fn main() {",
        "    println!(\"hi\");",
        "}",
        "```",
        "",
        "| Name | Value |",
        "| --- | --- |",
        "| a \\| b | 1 |",
        "| span |  |",
        "| nested in ner | 2 |",
        "",
        "An image",
        "",
        "Term",
        "",
        "Definition",
        "",
        "---",
        "",
        "The end",
    ]
    .join("\n");
    assert_eq!(e.text, expected);
}

#[test]
fn html_malformed_and_legacy_charset() {
    let e = run(
        Kind::Html,
        b"<p>unclosed <b>bold <i>both</p><p>next</b> &lt;tag&gt; &unknown; 3 < 4 <td>x",
    );
    // A stray cell outside any table only ends the paragraph.
    assert_eq!(
        e.text,
        "unclosed **bold *both***\n\nnext <tag> &unknown; 3 < 4\n\nx"
    );
    let mut doc = b"<html><head><meta http-equiv=\"Content-Type\" content=\"text/html; charset=shift_jis\"></head><body><p>".to_vec();
    doc.extend_from_slice(&encoding_rs::SHIFT_JIS.encode("日本語のページ").0);
    assert_eq!(run(Kind::Html, &doc).text, "日本語のページ");
    let e = run(Kind::Html, b"<?xml version=\"1.0\" encoding=\"utf-8\"?><html xmlns=\"http://www.w3.org/1999/xhtml\"><body><p>x<![CDATA[ y ]]></p><p/></body></html>");
    assert_eq!(e.text, "x y");
}

#[test]
fn text_html_rtf_fuzz() {
    common::fuzz(Kind::Html, PAGE.as_bytes());
    common::fuzz(
        Kind::Text,
        &common::utf16("some utf-16 text without a byte order mark"),
    );
    let rtf = "{%rtf1%ansi%ansicpg936{%fonttbl{%f0%fcharset134 SimSun;}}{%info{%title t}}%f0 %'d6%'d0%par{%field{%*%fldinst x}{%fldrslt y}}%uc1%u20013?%bin2 ab}";
    common::fuzz(Kind::Rtf, rtf.replace('%', "\\").as_bytes());
}

fn rtf(s: &str) -> gy_extract::Extracted {
    // `%` stands for a backslash so the fixtures stay readable.
    run(Kind::Rtf, s.replace('%', "\\").as_bytes())
}

#[test]
fn rtf_text_and_codepages() {
    let e = rtf(
        "{%rtf1%ansi%ansicpg1251%deff0{%fonttbl{%f0%fswiss%fcharset204 Arial;}{%f1%fcharset0 Times;}}\
{%info{%title %'cf%'f0%'e8%'e2%'e5%'f2}{%author Someone}}\
{%*%generator Writer 1.0;}%pard%f0 %'cf%'f0%'e8%'e2%'e5%'f2 %b world%b0%par\
%pard{%field{%*%fldinst HYPERLINK \"x\"}{%fldrslt Link}}%tab end%line next%par\
{%pict%pngblip 89504e47}{%header Header text}Tail%~nbsp%emdash x}",
    );
    assert_eq!(e.title.as_deref(), Some("Привет"));
    assert_eq!(e.text, "Привет world\nLink\tend\nnext\nTail nbsp\u{2014}x");
}

#[test]
fn rtf_unicode_and_skipping() {
    let e = rtf(
        "{%rtf1%ansi%uc1 caf%u233? %uc2%u20013%'3f%'3f%u25991%'3f%'3f {%upr{ansi}{%*%ud{wide}}} %bin3 {}x end}",
    );
    assert_eq!(e.text, "café 中文 wide  end");
    assert!(extract_bytes(Kind::Rtf, b"not rtf", &Options::default()).is_err());
    let e =
        rtf("{%rtf1%ansi%ansicpg932{%fonttbl{%f0%fcharset128 MS Mincho;}}%f0 %'93%'fa%'96%'7b}");
    assert_eq!(e.text, "日本");
}
