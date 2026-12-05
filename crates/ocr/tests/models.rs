//! End-to-end tests with the PP-OCRv5 mobile models on the synthetic cases
//! of `tools/ocr/cases.py`, and agreement with the Python reference
//! pipeline (`tools/ocr/reference.py run`).
//!
//! ```text
//! re-cache/venv/bin/python tools/ocr/cases.py --out re-cache/ocr-cases
//! re-cache/venv/bin/python tools/ocr/reference.py run --out re-cache/ocr-runs re-cache/ocr-cases/*.*
//! cargo test -p gy-ocr --release --test models -- --nocapture --test-threads 1
//! ```
//!
//! Models: `GY_TEST_OCR_DET_V5`, `GY_TEST_OCR_REC_V5`, `GY_TEST_OCR_REC_YML`
//! or `re-cache/models/PP-OCRv5_mobile_{det,rec}/` in the workspace or any
//! directory above it (so worktrees find the main checkout's cache). Cases:
//! `GY_TEST_OCR_CASES` / `re-cache/ocr-cases`, reference runs
//! `GY_TEST_OCR_RUNS` / `re-cache/ocr-runs`. Missing files skip the tests;
//! debug builds skip them too (inference is very slow without
//! optimisation) unless `GY_TEST_OCR_DEBUG=1`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use gy_ocr::{Image, Line, Ocr, decode_image, text_of};

/// `re-cache/<rel>` in the workspace or the nearest directory above it.
fn re_cache(rel: &str) -> Option<PathBuf> {
    let mut dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    loop {
        let p = dir.join("re-cache").join(rel);
        if p.exists() {
            return Some(p);
        }
        if !dir.pop() {
            return None;
        }
    }
}

fn path(env: &str, rel: &str) -> Option<PathBuf> {
    let p = std::env::var_os(env).map(PathBuf::from).or_else(|| re_cache(rel));
    match p {
        Some(p) if p.exists() => Some(p),
        _ => {
            eprintln!("skipping: {rel} not found (set {env})");
            None
        }
    }
}

fn enabled() -> bool {
    if cfg!(debug_assertions) && std::env::var_os("GY_TEST_OCR_DEBUG").is_none() {
        eprintln!("skipping: model tests need --release (or GY_TEST_OCR_DEBUG=1)");
        return false;
    }
    true
}

fn ocr() -> Option<&'static Ocr> {
    static OCR: OnceLock<Option<Ocr>> = OnceLock::new();
    OCR.get_or_init(|| {
        let det = path("GY_TEST_OCR_DET_V5", "models/PP-OCRv5_mobile_det/inference.onnx")?;
        let rec = path("GY_TEST_OCR_REC_V5", "models/PP-OCRv5_mobile_rec/inference.onnx")?;
        let yml = path("GY_TEST_OCR_REC_YML", "models/PP-OCRv5_mobile_rec/inference.yml")?;
        Some(Ocr::load(&det, &rec, &yml, 2).expect("load models"))
    })
    .as_ref()
}

struct Case {
    name: String,
    image: PathBuf,
    kind: String,
    expected: String,
    items: Vec<String>,
}

fn cases() -> Vec<Case> {
    let Some(dir) = path("GY_TEST_OCR_CASES", "ocr-cases") else { return Vec::new() };
    let mut out = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    files.sort();
    for f in &files {
        let Some(name) = f.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".expected.txt")) else { continue };
        let Some(image) = files.iter().find(|p| {
            p.file_stem().and_then(|s| s.to_str()) == Some(name) && !p.to_string_lossy().ends_with(".txt") && p.extension().is_some_and(|e| e != "kind")
        }) else {
            continue;
        };
        let read = |suffix: &str| std::fs::read_to_string(dir.join(format!("{name}{suffix}"))).unwrap_or_default();
        out.push(Case {
            name: name.to_string(),
            image: image.clone(),
            kind: read(".kind").trim().to_string(),
            expected: normalize(&read(".expected.txt")),
            items: read(".items.txt").lines().map(normalize).filter(|s| !s.is_empty()).collect(),
        });
    }
    out
}

fn is_cjk(c: char) -> bool {
    c as u32 > 0x2E7F
}

/// Collapses whitespace and drops spaces next to CJK characters (the
/// recogniser rarely emits them; the expected texts have them).
fn normalize(s: &str) -> String {
    let mut rows = Vec::new();
    for row in s.lines() {
        let mut out = String::new();
        for w in row.split_whitespace() {
            let cjk_edge = out.chars().last().is_none_or(is_cjk) || w.chars().next().is_none_or(is_cjk);
            if !cjk_edge {
                out.push(' ');
            }
            out.push_str(w);
        }
        if !out.is_empty() {
            rows.push(out);
        }
    }
    rows.join("\n")
}

fn levenshtein(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            cur.push((prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + usize::from(ca != cb)));
        }
        prev = cur;
    }
    prev[b.len()]
}

type Quad = [(f32, f32); 4];

fn area(p: &[(f32, f32)]) -> f32 {
    let mut s = 0.0;
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        s += a.0 * b.1 - a.1 * b.0;
    }
    s.abs() / 2.0
}

/// IoU of two convex quads (Sutherland-Hodgman clipping).
fn iou(a: &Quad, b: &Quad) -> f32 {
    let orient = |p: &Quad| {
        let mut s = 0.0;
        for i in 0..4 {
            s += p[i].0 * p[(i + 1) % 4].1 - p[i].1 * p[(i + 1) % 4].0;
        }
        s
    };
    let mut poly: Vec<(f32, f32)> = a.to_vec();
    let sign = if orient(b) >= 0.0 { 1.0 } else { -1.0 };
    for i in 0..4 {
        let (p, q) = (b[i], b[(i + 1) % 4]);
        let side = |r: (f32, f32)| sign * ((q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0));
        let mut next = Vec::new();
        for j in 0..poly.len() {
            let (c, d) = (poly[j], poly[(j + 1) % poly.len()]);
            let (sc, sd) = (side(c), side(d));
            if sc >= 0.0 {
                next.push(c);
            }
            if (sc >= 0.0) != (sd >= 0.0) {
                let t = sc / (sc - sd);
                next.push((c.0 + t * (d.0 - c.0), c.1 + t * (d.1 - c.1)));
            }
        }
        poly = next;
        if poly.is_empty() {
            return 0.0;
        }
    }
    let inter = area(&poly);
    let union = area(a) + area(b) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn read_tsv(p: &Path) -> Option<Vec<Line>> {
    let s = std::fs::read_to_string(p).ok()?;
    Some(
        s.lines()
            .filter(|l| !l.is_empty())
            .map(|l| {
                let mut f = l.splitn(3, '\t');
                let corners: Vec<(f32, f32)> = f
                    .next()
                    .unwrap()
                    .split(';')
                    .map(|c| {
                        let (x, y) = c.split_once(',').unwrap();
                        (x.parse().unwrap(), y.parse().unwrap())
                    })
                    .collect();
                let score = f.next().unwrap().parse().unwrap();
                Line { text: f.next().unwrap_or("").to_string(), score, quad: [corners[0], corners[1], corners[2], corners[3]] }
            })
            .collect(),
    )
}

fn run(ocr: &Ocr, case: &Case) -> (Image, Vec<Line>) {
    let img = decode_image(&std::fs::read(&case.image).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", case.name));
    let lines = ocr.recognize(&img).unwrap_or_else(|e| panic!("{}: {e}", case.name));
    (img, lines)
}

#[test]
fn synthetic_cases() {
    if !enabled() {
        return;
    }
    let Some(ocr) = ocr() else { return };
    let cases = cases();
    let (mut chars, mut edits, mut items, mut found) = (0, 0, 0, 0);
    let mut failures = Vec::new();
    for case in &cases {
        let t = std::time::Instant::now();
        let (img, lines) = run(ocr, case);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let got = normalize(&text_of(&lines));
        let e = levenshtein(&got, &case.expected);
        let f = case.items.iter().filter(|i| got.contains(i.as_str())).count();
        let cer = e as f64 / case.expected.chars().count().max(1) as f64;
        eprintln!(
            "{:<16} {:<6} {:>5}x{:<5} {:>7.0} ms  CER {:>6.2}%  items {f}/{}",
            case.name,
            case.kind,
            img.width,
            img.height,
            ms,
            cer * 100.0,
            case.items.len()
        );
        // Lines come back in reading order and inside the image.
        for l in &lines {
            assert!(l.score >= 0.5 && !l.text.trim().is_empty());
            assert!(l.quad.iter().all(|&(x, y)| x >= 0.0 && y >= 0.0 && x < img.width as f32 && y < img.height as f32));
        }
        match case.kind.as_str() {
            "exact" if got != case.expected => failures.push(format!("{}: got {got:?}, expected {:?}", case.name, case.expected)),
            "fuzzy" if cer > 0.15 || (f as f64) < 0.8 * case.items.len() as f64 => {
                failures.push(format!("{}: CER {cer:.3}, items {f}/{}: {got:?}", case.name, case.items.len()))
            }
            _ => {}
        }
        if case.kind != "hard" {
            chars += case.expected.chars().count();
            edits += e;
            items += case.items.len();
            found += f;
        }
    }
    if !cases.is_empty() {
        eprintln!("total: {} cases, CER {:.2}%, items {found}/{items}", cases.len(), 100.0 * edits as f64 / chars.max(1) as f64);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn agrees_with_python_reference() {
    if !enabled() {
        return;
    }
    let Some(ocr) = ocr() else { return };
    let Some(runs) = path("GY_TEST_OCR_RUNS", "ocr-runs") else { return };
    let (mut total, mut matched, mut same, mut iou_sum) = (0, 0, 0, 0.0);
    for case in cases() {
        let Some(want) = read_tsv(&runs.join(format!("{}.ref.tsv", case.name))) else { continue };
        let (_, got) = run(ocr, &case);
        let (mut m, mut s) = (0, 0);
        for w in &want {
            let best = got.iter().map(|g| (iou(&w.quad, &g.quad), g)).max_by(|a, b| a.0.total_cmp(&b.0));
            match best {
                Some((v, g)) if v >= 0.5 => {
                    m += 1;
                    iou_sum += v;
                    s += usize::from(g.text == w.text);
                }
                _ => {}
            }
        }
        eprintln!("{:<16} matched {m}/{} identical text {s}/{m}", case.name, want.len());
        assert_eq!(m, want.len(), "{}: reference lines without a matching box", case.name);
        assert_eq!(got.len(), want.len(), "{}: line count differs from the reference", case.name);
        total += want.len();
        matched += m;
        same += s;
    }
    if total == 0 {
        eprintln!("skipping: no reference runs (tools/ocr/reference.py run)");
        return;
    }
    let mean_iou = iou_sum / matched as f32;
    eprintln!("agreement: {matched}/{total} lines matched, identical text {same}/{matched}, mean IoU {mean_iou:.3}");
    assert!(mean_iou > 0.9, "mean IoU {mean_iou}");
    assert!(same as f64 >= 0.9 * matched as f64, "identical text {same}/{matched}");
}

#[test]
fn threads_and_concurrent_calls_agree() {
    if !enabled() {
        return;
    }
    let Some(ocr) = ocr() else { return };
    let Some(case) = cases().into_iter().find(|c| c.name == "en_paragraph") else { return };
    let (img, lines) = run(ocr, &case);
    // Concurrent calls on one engine give the same result.
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..2).map(|_| s.spawn(|| ocr.recognize(&img).unwrap())).collect();
        for h in hs {
            assert_eq!(h.join().unwrap(), lines);
        }
    });
    // So does a single-threaded engine.
    let det = path("GY_TEST_OCR_DET_V5", "models/PP-OCRv5_mobile_det/inference.onnx").unwrap();
    let rec = path("GY_TEST_OCR_REC_V5", "models/PP-OCRv5_mobile_rec/inference.onnx").unwrap();
    let yml = path("GY_TEST_OCR_REC_YML", "models/PP-OCRv5_mobile_rec/inference.yml").unwrap();
    let one = Ocr::load(&det, &rec, &yml, 1).unwrap();
    assert_eq!(one.recognize(&img).unwrap(), lines);
    one.release_buffers();
}

#[test]
fn blank_and_tiny_images() {
    if !enabled() {
        return;
    }
    let Some(ocr) = ocr() else { return };
    for (w, h) in [(1, 1), (7, 300), (640, 480)] {
        let img = Image::from_rgb(w, h, vec![255; (w * h * 3) as usize]).unwrap();
        assert!(ocr.recognize(&img).unwrap().is_empty(), "{w}x{h}");
    }
}

#[test]
fn bad_configuration_is_rejected() {
    if !enabled() {
        return;
    }
    let Some(det) = path("GY_TEST_OCR_DET_V5", "models/PP-OCRv5_mobile_det/inference.onnx") else { return };
    let Some(rec) = path("GY_TEST_OCR_REC_V5", "models/PP-OCRv5_mobile_rec/inference.onnx") else { return };
    // The detector's yml has no character dictionary.
    let det_yml = det.with_file_name("inference.yml");
    if det_yml.exists() {
        assert!(matches!(Ocr::load(&det, &rec, &det_yml, 1), Err(gy_ocr::Error::Config(_))));
    }
    // A dictionary that does not fit the recogniser's classes.
    let dir = std::env::temp_dir().join(format!("gy-ocr-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let yml = dir.join("small.yml");
    std::fs::write(&yml, "PostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - a\n  - b\n").unwrap();
    assert!(matches!(Ocr::load(&det, &rec, &yml, 1), Err(gy_ocr::Error::Config(_))));
    std::fs::remove_dir_all(&dir).ok();
}
