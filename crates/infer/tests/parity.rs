//! Parity against ONNX Runtime on real models.
//!
//! Reference outputs come from `tools/infer/make_cases.py` (see its
//! docstring); models are located through environment variables with
//! defaults under `re-cache/models/`. Missing models or cases skip the test
//! instead of failing it. Run with
//! `cargo test -p gy-infer --release --test parity -- --nocapture --test-threads 1`
//! to see the numbers.

mod common;

use std::path::PathBuf;

use common::*;
use gy_infer::{Model, Options, Tensor};

/// How a suite's outputs are compared.
#[derive(Clone, Copy)]
enum Check {
    /// Embeddings: minimum cosine per row (sentence outputs) or per valid
    /// token (token outputs), and of the mean-pooled token outputs.
    ///
    /// f32 models must reach 0.9999. Dynamically quantised models use a
    /// floor measured on ORT itself: per-tensor activation quantisation
    /// turns 1-ulp float differences into quantisation steps, so ORT at
    /// ORT_ENABLE_BASIC vs ORT_ENABLE_ALL already disagrees down to 0.994
    /// (sentence) and 0.961 (single tokens) on these cases, and a 1-ulp
    /// change of the LayerNorm weights moves ORT by as much. Kernel-level
    /// exactness of the quantised path is asserted by `tests/trace.rs`.
    Embedding { row: f64, token: f64 },
    /// OCR detection maps: max abs diff <= tol.
    Map(f32),
    /// OCR recognition: identical argmax per step, max abs diff <= tol.
    Argmax(f32),
}

/// Thresholds for dynamically quantised encoders (see [`Check`]).
const QUANTIZED: Check = Check::Embedding { row: 0.99, token: 0.93 };

fn suite(env: &str, default: PathBuf, cases: &str, check: Check) {
    let Some(path) = model_path(env, &default) else { return };
    let cases = load_cases(cases);
    if cases.is_empty() {
        return;
    }
    let threads = std::env::var("GY_TEST_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let t0 = std::time::Instant::now();
    let model = Model::load_with(&path, Options::with_threads(threads)).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    eprintln!("{}: loaded in {:.0} ms, {} plan steps", path.display(), t0.elapsed().as_secs_f64() * 1e3, model.plan_len());
    let mut worst_cos = 1f64;
    let mut worst_abs = 0f32;
    for case in &cases {
        let inputs: Vec<(&str, Tensor)> = case.inputs.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
        let got = model.run(&inputs).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let mask = case.inputs.iter().find(|(n, _)| n == "attention_mask").and_then(|(_, t)| t.as_i64().map(<[i64]>::to_vec));
        for (name, want) in &case.outputs {
            let (_, g) = got.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("{}: output {name} missing", case.name));
            assert_eq!(g.shape(), want.shape(), "{}: {name} shape", case.name);
            let (gv, wv) = (g.as_f32().expect("f32 output"), want.as_f32().expect("f32 reference"));
            let mad = max_abs_diff(gv, wv);
            worst_abs = worst_abs.max(mad);
            match check {
                Check::Embedding { row, token } => {
                    let d = *want.shape().last().unwrap();
                    let rows = gv.len() / d;
                    let tokens = want.shape().len() == 3;
                    let valid = |r: usize| !tokens || mask.as_ref().is_none_or(|m| m[r] != 0);
                    let mut min_cos = 1f64;
                    for r in (0..rows).filter(|&r| valid(r)) {
                        min_cos = min_cos.min(cosine(&gv[r * d..(r + 1) * d], &wv[r * d..(r + 1) * d]));
                    }
                    let mut line = format!("min cosine {min_cos:.7}");
                    if tokens {
                        // Mean pooling over valid tokens (how e5 is used).
                        let seq = want.shape()[1];
                        let mut pooled_min = 1f64;
                        for b in 0..want.shape()[0] {
                            let (mut pg, mut pw) = (vec![0f32; d], vec![0f32; d]);
                            for t in (0..seq).filter(|&t| valid(b * seq + t)) {
                                let r = (b * seq + t) * d;
                                pg.iter_mut().zip(&gv[r..r + d]).for_each(|(a, v)| *a += v);
                                pw.iter_mut().zip(&wv[r..r + d]).for_each(|(a, v)| *a += v);
                            }
                            pooled_min = pooled_min.min(cosine(&pg, &pw));
                        }
                        line += &format!(", mean-pooled {pooled_min:.7}");
                        worst_cos = worst_cos.min(pooled_min);
                        assert!(pooled_min >= row, "{}: {name} pooled cosine {pooled_min}", case.name);
                        assert!(min_cos >= token, "{}: {name} token cosine {min_cos}", case.name);
                    } else {
                        worst_cos = worst_cos.min(min_cos);
                        assert!(min_cos >= row, "{}: {name} cosine {min_cos}", case.name);
                    }
                    eprintln!("  {:<12} {name:<20} {:?}: {line}, max abs diff {mad:.2e}", case.name, want.shape());
                }
                Check::Map(tol) => {
                    eprintln!("  {:<12} {name:<20} {:?}: max abs diff {mad:.2e}", case.name, want.shape());
                    assert!(mad <= tol, "{}: {name} max abs diff {mad}", case.name);
                }
                Check::Argmax(tol) => {
                    let c = *want.shape().last().unwrap();
                    let argmax = |v: &[f32]| -> Vec<usize> {
                        v.chunks(c).map(|r| r.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0).collect()
                    };
                    let (ga, wa) = (argmax(gv), argmax(wv));
                    let same = ga.iter().zip(&wa).filter(|(a, b)| a == b).count();
                    eprintln!("  {:<12} {name:<20} {:?}: max abs diff {mad:.2e}, argmax equal {same}/{}", case.name, want.shape(), wa.len());
                    assert_eq!(ga, wa, "{}: argmax differs", case.name);
                    assert!(mad <= tol, "{}: {name} max abs diff {mad}", case.name);
                }
            }
        }
    }
    eprintln!("summary: {} cases, worst sentence/pooled cosine {worst_cos:.7}, worst max abs diff {worst_abs:.2e}", cases.len());
}

#[test]
fn gety_embed_v0() {
    suite("GY_TEST_GETY_EMBED", PathBuf::from(GETY_EMBED_DEFAULT), "gety-embed", QUANTIZED);
}

#[test]
fn gety_embed_v0_external_data() {
    let default = PathBuf::from(GETY_EMBED_DEFAULT).with_extension("onnx.mapped").join("model_uint8.onnx");
    suite("GY_TEST_GETY_EMBED_MAPPED", default, "gety-embed", QUANTIZED);
}

#[test]
fn e5_small_quantized() {
    suite("GY_TEST_E5", models_dir().join("multilingual-e5-small/onnx/model_quantized.onnx"), "e5-quantized", QUANTIZED);
}

#[test]
fn e5_small_f32() {
    suite("GY_TEST_E5_F32", models_dir().join("multilingual-e5-small/onnx/model.onnx"), "e5-f32", Check::Embedding { row: 0.9999, token: 0.9999 });
}

#[test]
fn ppocr_v4_det() {
    suite("GY_TEST_OCR_DET", models_dir().join("rapidocr/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx"), "ocr-det-v4", Check::Map(1e-3));
}

#[test]
fn ppocr_v4_rec() {
    suite("GY_TEST_OCR_REC", models_dir().join("rapidocr/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"), "ocr-rec-v4", Check::Argmax(1e-3));
}

#[test]
fn ppocr_v5_det() {
    suite("GY_TEST_OCR_DET_V5", models_dir().join("PP-OCRv5_mobile_det/inference.onnx"), "ocr-det-v5", Check::Map(1e-3));
}

#[test]
fn ppocr_v5_rec() {
    suite("GY_TEST_OCR_REC_V5", models_dir().join("PP-OCRv5_mobile_rec/inference.onnx"), "ocr-rec-v5", Check::Argmax(1e-3));
}

/// Results do not depend on the thread count (all reductions run in a
/// fixed order).
#[test]
fn deterministic_across_threads() {
    let Some(path) = model_path("GY_TEST_E5", &models_dir().join("multilingual-e5-small/onnx/model_quantized.onnx")) else { return };
    let cases = load_cases("e5-quantized");
    let Some(case) = cases.iter().find(|c| c.name == "b4_s128").or(cases.first()) else { return };
    let inputs: Vec<(&str, Tensor)> = case.inputs.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    let a = Model::load_with(&path, Options::with_threads(1)).unwrap().run(&inputs).unwrap();
    let b = Model::load_with(&path, Options::with_threads(3)).unwrap().run(&inputs).unwrap();
    assert_eq!(a, b);
}
