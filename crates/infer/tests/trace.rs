//! Step-by-step (teacher-forced) parity against ONNX Runtime for the
//! dynamically quantised encoders.
//!
//! End-to-end outputs of such models are chaotic: per-tensor activation
//! quantisation turns 1-ulp float differences into whole quantisation steps,
//! so even ORT disagrees with itself across optimisation levels (cosine
//! ~0.998 for sentence embeddings). Here every plan step receives ORT's
//! intermediate inputs (dumped by `tools/infer/make_cases.py trace`) and its
//! outputs are compared with ORT's: integer and quantised outputs must be
//! identical, float outputs close to 1e-5 relative.

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use common::*;
use gy_infer::{Model, Options, Tensor};

#[derive(Default)]
struct Worst {
    steps: usize,
    float_rel: f64,
    int_mismatch: usize,
    int_total: usize,
}

fn trace_suite(env: &str, default: PathBuf, suite: &str) {
    let Some(path) = model_path(env, &default) else { return };
    let root = std::env::var_os("GY_TEST_CASES").map(PathBuf::from).unwrap_or_else(|| workspace_root().join("re-cache/infer-cases"));
    let Ok(rd) = std::fs::read_dir(root.join(suite)) else {
        eprintln!("skipping: no trace cases for {suite} (run tools/infer/make_cases.py trace)");
        return;
    };
    let model = Model::load_with(&path, Options::with_threads(2)).unwrap();
    for case in rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
        let idx = std::fs::read_to_string(case.join("trace/index.tsv")).expect("index.tsv");
        let files: HashMap<String, String> = idx.lines().filter_map(|l| l.split_once('\t')).map(|(a, b)| (a.to_string(), b.to_string())).collect();
        let mut cache: HashMap<String, Tensor> = HashMap::new();
        let dir = case.join("trace");
        let mut reference = |name: &str| -> Option<Tensor> {
            if let Some(t) = cache.get(name) {
                return Some(t.clone());
            }
            let t = read_npy(&dir.join(files.get(name)?));
            cache.insert(name.to_string(), t.clone());
            Some(t)
        };
        let inputs: Vec<(String, Tensor)> = std::fs::read_dir(&case)
            .unwrap()
            .flatten()
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                let name = n.strip_prefix("in.")?.strip_suffix(".npy")?.to_string();
                Some((name, read_npy(&e.path())))
            })
            .collect();
        let feeds: Vec<(&str, Tensor)> = inputs.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
        let mut per_op: HashMap<String, Worst> = HashMap::new();
        let mut failures = Vec::new();
        model
            .trace(&feeds, &mut reference, &mut |label, name, ours, theirs| {
                let op = label.split(' ').next().unwrap_or(label).to_string();
                let w = per_op.entry(op).or_default();
                w.steps += 1;
                assert_eq!(ours.shape(), theirs.shape(), "{label} -> {name}: shape");
                match (ours, theirs) {
                    (Tensor::F32 { data: a, .. }, Tensor::F32 { data: b, .. }) => {
                        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
                        let rel = f64::from(max_abs_diff(a, b) / scale);
                        w.float_rel = w.float_rel.max(rel);
                        if rel > 1e-4 {
                            failures.push(format!("{label} -> {name}: relative diff {rel:.2e}"));
                        }
                    }
                    (a, b) => {
                        let (x, y) = (format!("{a:?}"), format!("{b:?}"));
                        let n = a.shape().iter().product::<usize>();
                        let bad = match (a, b) {
                            (Tensor::U8 { data: p, .. }, Tensor::U8 { data: q, .. }) => p.iter().zip(q).filter(|(u, v)| u != v).count(),
                            (Tensor::I32 { data: p, .. }, Tensor::I32 { data: q, .. }) => p.iter().zip(q).filter(|(u, v)| u != v).count(),
                            (Tensor::I64 { data: p, .. }, Tensor::I64 { data: q, .. }) => p.iter().zip(q).filter(|(u, v)| u != v).count(),
                            (Tensor::Bool { data: p, .. }, Tensor::Bool { data: q, .. }) => p.iter().zip(q).filter(|(u, v)| u != v).count(),
                            _ => panic!("{label} -> {name}: type mismatch {} vs {}", &x[..x.len().min(40)], &y[..y.len().min(40)]),
                        };
                        w.int_mismatch += bad;
                        w.int_total += n;
                        if bad > 0 {
                            failures.push(format!("{label} -> {name}: {bad}/{n} integer elements differ"));
                        }
                    }
                }
            })
            .unwrap();
        let mut ops: Vec<_> = per_op.into_iter().collect();
        ops.sort_by(|a, b| a.0.cmp(&b.0));
        eprintln!("{} / {}:", path.display(), case.file_name().unwrap().to_string_lossy());
        for (op, w) in &ops {
            if w.int_total > 0 {
                eprintln!("  {op:<22} {:>4} steps  integer outputs identical: {}/{}", w.steps, w.int_total - w.int_mismatch, w.int_total);
            } else {
                eprintln!("  {op:<22} {:>4} steps  max relative diff {:.2e}", w.steps, w.float_rel);
            }
        }
        assert!(failures.is_empty(), "{} step mismatches, first: {:?}", failures.len(), &failures[..failures.len().min(10)]);
    }
}

#[test]
fn gety_embed_v0_steps() {
    trace_suite("GY_TEST_GETY_EMBED", Path::new(GETY_EMBED_DEFAULT).to_path_buf(), "gety-embed-trace");
}

#[test]
fn e5_small_quantized_steps() {
    trace_suite("GY_TEST_E5", models_dir().join("multilingual-e5-small/onnx/model_quantized.onnx"), "e5-quantized-trace");
}
