//! Runs gy-ocr on image files: prints the text, timings and optionally
//! writes one TSV per image for `tools/ocr/reference.py compare`.
//!
//! ```text
//! cargo run --release -p gy-ocr --example ocr -- [--threads N] [--iters N]
//!     [--tsv DIR] [--quiet] [--models DIR] [--det-short-side N]
//!     [--det-min-side N] [--rec-batch N] [--keep-mb N] IMAGE...
//! ```
//!
//! Models: `--models DIR` (containing `PP-OCRv5_mobile_det/` and
//! `PP-OCRv5_mobile_rec/`), else `GY_TEST_OCR_DET_V5` / `GY_TEST_OCR_REC_V5`
//! / `GY_TEST_OCR_REC_YML`, else the nearest `re-cache/models` above the
//! current directory. TSV rows: `x0,y0;x1,y1;x2,y2;x3,y3<TAB>score<TAB>text`
//! in reading order. With `--iters N` each image is recognised N times and
//! the median and minimum wall times are printed.

use std::path::{Path, PathBuf};
use std::time::Instant;

use gy_ocr::{Ocr, Params, decode_image, text_of};

fn find_models() -> Option<PathBuf> {
    let mut dir = std::env::current_dir().ok()?;
    loop {
        let m = dir.join("re-cache/models");
        if m.join("PP-OCRv5_mobile_det/inference.onnx").exists() {
            return Some(m);
        }
        if !dir.pop() {
            return None;
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut threads, mut iters, mut tsv, mut quiet, mut models) = (1usize, 1usize, None::<PathBuf>, false, None::<PathBuf>);
    let (mut det_short_side, mut det_min_side, mut rec_batch, mut keep_mb) = (None::<u32>, None::<u32>, None::<usize>, None::<usize>);
    let mut images = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let mut val = || {
            i += 1;
            args.get(i).cloned().ok_or("missing option value")
        };
        match arg {
            "--threads" => threads = val()?.parse()?,
            "--iters" => iters = val()?.parse()?,
            "--tsv" => tsv = Some(PathBuf::from(val()?)),
            "--models" => models = Some(PathBuf::from(val()?)),
            "--quiet" => quiet = true,
            "--det-short-side" => det_short_side = Some(val()?.parse()?),
            "--det-min-side" => det_min_side = Some(val()?.parse()?),
            "--rec-batch" => rec_batch = Some(val()?.parse()?),
            "--keep-mb" => keep_mb = Some(val()?.parse()?),
            a => images.push(PathBuf::from(a)),
        }
        i += 1;
    }
    if images.is_empty() {
        return Err("usage: ocr [--threads N] [--iters N] [--tsv DIR] [--quiet] [--models DIR] IMAGE...".into());
    }
    let models = models.or_else(find_models);
    let pick = |env: &str, rel: &str| -> Result<PathBuf, String> {
        std::env::var_os(env)
            .map(PathBuf::from)
            .or_else(|| models.as_ref().map(|m| m.join(rel)))
            .ok_or_else(|| format!("model not found: set {env} or --models"))
    };
    let det = pick("GY_TEST_OCR_DET_V5", "PP-OCRv5_mobile_det/inference.onnx")?;
    let rec = pick("GY_TEST_OCR_REC_V5", "PP-OCRv5_mobile_rec/inference.onnx")?;
    let yml = pick("GY_TEST_OCR_REC_YML", "PP-OCRv5_mobile_rec/inference.yml")?;
    let t0 = Instant::now();
    let mut params = Params::with_threads(threads);
    let det_yml = det.with_file_name("inference.yml");
    if det_yml.is_file() {
        params.read_det_yml(&det_yml)?;
    }
    params.det_max_short_side = det_short_side.unwrap_or(params.det_max_short_side);
    params.det_min_side = det_min_side.unwrap_or(params.det_min_side);
    params.rec_batch = rec_batch.unwrap_or(params.rec_batch);
    params.keep_buffers = keep_mb.map_or(params.keep_buffers, |mb| mb << 20);
    let ocr = Ocr::load_with(&det, &rec, &yml, params)?;
    eprintln!("loaded in {:.0} ms ({threads} threads)", t0.elapsed().as_secs_f64() * 1e3);
    for path in &images {
        let bytes = std::fs::read(path)?;
        let t = Instant::now();
        let img = match decode_image(&bytes) {
            Ok(img) => img,
            Err(e) => {
                eprintln!("{}: {e}", path.display());
                continue;
            }
        };
        let decode_ms = t.elapsed().as_secs_f64() * 1e3;
        let mut times = Vec::new();
        let mut lines = Vec::new();
        for _ in 0..iters.max(1) {
            let t = Instant::now();
            lines = ocr.recognize(&img)?;
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        let t = Instant::now();
        let boxes = ocr.detect(&img)?.len();
        let det_ms = t.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "{}: {}x{} decode {decode_ms:.1} ms, recognize median {:.1} ms min {:.1} ms (detection alone {det_ms:.1} ms, {boxes} boxes), {} lines",
            path.display(),
            img.width,
            img.height,
            times[times.len() / 2],
            times[0],
            lines.len()
        );
        if !quiet {
            println!("{}", text_of(&lines));
        }
        if let Some(dir) = &tsv {
            std::fs::create_dir_all(dir)?;
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("image");
            let mut out = String::new();
            for l in &lines {
                let q: Vec<String> = l.quad.iter().map(|(x, y)| format!("{x},{y}")).collect();
                out.push_str(&format!("{}\t{:.5}\t{}\n", q.join(";"), l.score, l.text.replace(['\t', '\n'], " ")));
            }
            std::fs::write(Path::new(dir).join(format!("{stem}.rs.tsv")), out)?;
        }
    }
    Ok(())
}
