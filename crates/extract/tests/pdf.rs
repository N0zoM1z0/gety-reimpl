//! PDF tests need a PDFium build. They look for `GY_PDFIUM`, then for
//! `re-cache/pdfium/lib/libpdfium.so` (or the platform's name) in any
//! ancestor of the crate directory — the bblanchon/pdfium-binaries release
//! unpacked there — and are skipped when neither exists.

mod common;

use std::path::PathBuf;

use gy_extract::{Error, Kind, Options, extract_bytes, extract_file};

fn pdfium() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("GY_PDFIUM") {
        return Some(PathBuf::from(p));
    }
    let name = if cfg!(windows) {
        "bin/pdfium.dll"
    } else if cfg!(target_os = "macos") {
        "lib/libpdfium.dylib"
    } else {
        "lib/libpdfium.so"
    };
    let mut dir = Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    while let Some(d) = dir {
        let candidate = d.join("re-cache/pdfium").join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        dir = d.parent().map(PathBuf::from);
    }
    None
}

fn opts() -> Option<Options> {
    match pdfium() {
        Some(p) => Some(Options {
            pdfium: Some(p),
            ..Options::default()
        }),
        None => {
            eprintln!(
                "PDFium not found (set GY_PDFIUM or unpack pdfium-binaries into re-cache/pdfium); skipping"
            );
            None
        }
    }
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)")
}

/// A minimal PDF with one Helvetica text object per line, a page per entry.
fn pdf(pages: &[&[&str]], title: &str) -> Vec<u8> {
    let n = pages.len();
    let mut objs: Vec<Vec<u8>> = Vec::new();
    objs.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 5 + 2 * i)).collect();
    objs.push(format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")).into_bytes());
    objs.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );
    objs.push(
        format!(
            "<< /Title ({}) /Producer (gy-extract tests) >>",
            escape(title)
        )
        .into_bytes(),
    );
    for (i, lines) in pages.iter().enumerate() {
        objs.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
                6 + 2 * i
            )
            .into_bytes(),
        );
        let mut content = String::from("BT /F1 18 Tf 72 720 Td 24 TL\n");
        for line in *lines {
            content.push_str(&format!("({}) Tj T*\n", escape(line)));
        }
        content.push_str("ET\n");
        objs.push(
            format!(
                "<< /Length {} >>\nstream\n{content}endstream",
                content.len()
            )
            .into_bytes(),
        );
    }
    let mut out = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn sample() -> Vec<u8> {
    pdf(
        &[
            &["Hello PDF page one", "Second line (with parens)"],
            &[],
            &["Third page text"],
        ],
        "Sample PDF",
    )
}

#[test]
fn pdf_pages_text_and_title() {
    let Some(opts) = opts() else {
        return;
    };
    let e = extract_bytes(Kind::Pdf, &sample(), &opts).unwrap();
    assert_eq!(e.title.as_deref(), Some("Sample PDF"));
    assert_eq!(
        e.text,
        "Hello PDF page one\nSecond line (with parens)\n\nThird page text"
    );
    assert_eq!(e.pages.len(), 3);
    assert_eq!(
        &e.text[e.pages[0].range.clone()],
        "Hello PDF page one\nSecond line (with parens)"
    );
    assert!(e.pages[1].range.is_empty());
    assert_eq!(&e.text[e.pages[2].range.clone()], "Third page text");
    assert_eq!(e.pages[2].number, 3);
}

#[test]
fn pdf_from_file_and_threads() {
    let Some(opts) = opts() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("gy-extract-pdf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("doc.pdf");
    std::fs::write(&path, sample()).unwrap();
    let e = extract_file(&path, &opts).unwrap();
    assert!(e.text.starts_with("Hello PDF page one"));
    let handles: Vec<_> = (0..4)
        .map(|i| {
            let opts = opts.clone();
            let path = path.clone();
            std::thread::spawn(move || {
                for _ in 0..5 {
                    let e = if i % 2 == 0 {
                        extract_file(&path, &opts).unwrap()
                    } else {
                        extract_bytes(Kind::Pdf, &sample(), &opts).unwrap()
                    };
                    assert_eq!(e.pages.len(), 3);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn pdf_truncation_and_garbage() {
    let Some(opts) = opts() else {
        return;
    };
    let small = Options {
        max_bytes: 8,
        ..opts.clone()
    };
    let e = extract_bytes(Kind::Pdf, &sample(), &small).unwrap();
    assert!(e.truncated);
    assert_eq!(e.text, "Hello PD");
    let r = extract_bytes(Kind::Pdf, b"%PDF-1.4 this is not a pdf", &opts);
    assert!(matches!(r, Err(Error::Malformed(_))), "{r:?}");
    let data = sample();
    for cut in (0..data.len()).step_by(37) {
        let r = extract_bytes(Kind::Pdf, &data[..cut], &opts);
        common::no_internal(&r);
    }
}

#[test]
fn pdf_without_library_is_an_error_not_a_panic() {
    let r = extract_bytes(Kind::Pdf, &sample(), &Options::default());
    // Another test may already have loaded PDFium into this process.
    assert!(
        matches!(r, Ok(_) | Err(Error::PdfiumUnavailable(_))),
        "{r:?}"
    );
}

#[test]
fn scanned_pages_are_found_and_rendered() {
    let Some(opts) = opts() else {
        return;
    };
    let path = std::env::temp_dir().join(format!("gy-pdf-render-{}.pdf", std::process::id()));
    std::fs::write(&path, sample()).unwrap();
    // Page 2 has no text layer.
    assert_eq!(gy_extract::textless_pages(&path, &opts, 1, 10).unwrap(), vec![2]);
    let img = gy_extract::render_page(&path, &opts, 1, 72.0, 4000).unwrap();
    assert_eq!((img.page, img.rgb.len()), (1, img.width as usize * img.height as usize * 3));
    assert!(img.width > 100 && img.height > 100, "{}x{}", img.width, img.height);
    // White page with some dark text pixels.
    let dark = img.rgb.chunks_exact(3).filter(|p| p[0] < 128).count();
    assert!(dark > 50 && dark < img.rgb.len() / 3 / 4, "{dark}");
    // The long side is capped.
    let small = gy_extract::render_page(&path, &opts, 1, 300.0, 500).unwrap();
    assert!(small.width.max(small.height) <= 500);
    assert!(gy_extract::render_page(&path, &opts, 9, 72.0, 500).is_err());
    let _ = std::fs::remove_file(path);
}
