//! Helpers shared by the integration tests and examples: `.npy` I/O and
//! model/case discovery.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use gy_infer::Tensor;

/// Reads a little-endian, C-order `.npy` file.
pub fn read_npy(path: &Path) -> Tensor {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&b[..6], b"\x93NUMPY", "{}: not an npy file", path.display());
    let (hlen, start) = if b[6] == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
    };
    let header = std::str::from_utf8(&b[start..start + hlen]).expect("ascii header");
    assert!(!header.contains("'fortran_order': True"), "Fortran-order arrays are not supported");
    let descr = header.split("'descr':").nth(1).and_then(|s| s.split('\'').nth(1)).expect("descr");
    let shape_s = header.split("'shape':").nth(1).and_then(|s| s.split('(').nth(1)).and_then(|s| s.split(')').next()).expect("shape");
    let shape: Vec<usize> = shape_s.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse().expect("dim")).collect();
    let data = &b[start + hlen..];
    match descr {
        "<f4" => Tensor::F32 { shape, data: data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() },
        "<i8" => Tensor::I64 { shape, data: data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect() },
        "<i4" => Tensor::I32 { shape, data: data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect() },
        "|u1" => Tensor::U8 { shape, data: data.to_vec() },
        "|b1" => Tensor::Bool { shape, data: data.iter().map(|&x| x != 0).collect() },
        d => panic!("{}: unsupported dtype {d}", path.display()),
    }
}

pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Model path from `env` or the default; `None` (test skipped) if absent.
pub fn model_path(env: &str, default: &Path) -> Option<PathBuf> {
    let p = std::env::var_os(env).map(PathBuf::from).unwrap_or_else(|| default.to_path_buf());
    if p.exists() {
        Some(p)
    } else {
        eprintln!("skipping: {} not found (set {env})", p.display());
        None
    }
}

pub const GETY_EMBED_DEFAULT: &str = "/mnt/c/Users/USER/AppData/Roaming/ai.gety/data/models/gety-ai/gety-embed-v0/424f41cb36776481b7e2c9f619ca7ce5d5351fe0/onnx/model_uint8.onnx";

pub fn models_dir() -> PathBuf {
    workspace_root().join("re-cache/models")
}

/// One parity case: inputs and reference outputs.
pub struct Case {
    pub name: String,
    pub inputs: Vec<(String, Tensor)>,
    pub outputs: Vec<(String, Tensor)>,
}

/// Loads every case directory under `cases/<suite>` (`GY_TEST_CASES`
/// overrides the root). Empty if none were generated.
pub fn load_cases(suite: &str) -> Vec<Case> {
    let root = std::env::var_os("GY_TEST_CASES").map(PathBuf::from).unwrap_or_else(|| workspace_root().join("re-cache/infer-cases"));
    let dir = root.join(suite);
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("skipping: no cases in {} (run tools/infer/make_cases.py)", dir.display());
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    dirs.into_iter()
        .map(|d| {
            let mut inputs = Vec::new();
            let mut outputs = Vec::new();
            let mut files: Vec<PathBuf> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.path()).collect();
            files.sort();
            for f in files {
                let fname = f.file_name().unwrap().to_string_lossy().into_owned();
                let Some(stem) = fname.strip_suffix(".npy") else { continue };
                if let Some(n) = stem.strip_prefix("in.") {
                    inputs.push((n.to_string(), read_npy(&f)));
                } else if let Some(n) = stem.strip_prefix("out.") {
                    outputs.push((n.to_string(), read_npy(&f)));
                }
            }
            Case { name: d.file_name().unwrap().to_string_lossy().into_owned(), inputs, outputs }
        })
        .collect()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += f64::from(x) * f64::from(y);
        aa += f64::from(x) * f64::from(x);
        bb += f64::from(y) * f64::from(y);
    }
    if aa == 0.0 && bb == 0.0 {
        return 1.0;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}
