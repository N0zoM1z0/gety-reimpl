//! Runs a model on the inputs of a parity case directory and writes the
//! outputs next to them as `ours.<name>.npy` (for comparisons in Python).
//!
//! ```text
//! cargo run --release -p gy-infer --example run -- MODEL CASE_DIR [THREADS]
//! ```

#[path = "../tests/common/mod.rs"]
mod common;

use std::io::Write;
use std::path::Path;

use gy_infer::{Model, Options, Tensor};

fn write_npy(path: &Path, t: &Tensor) -> std::io::Result<()> {
    let (descr, bytes): (&str, Vec<u8>) = match t {
        Tensor::F32 { data, .. } => ("<f4", data.iter().flat_map(|v| v.to_le_bytes()).collect()),
        Tensor::I64 { data, .. } => ("<i8", data.iter().flat_map(|v| v.to_le_bytes()).collect()),
        Tensor::I32 { data, .. } => ("<i4", data.iter().flat_map(|v| v.to_le_bytes()).collect()),
        Tensor::U8 { data, .. } => ("|u1", data.clone()),
        Tensor::I8 { data, .. } => ("|i1", data.iter().map(|&v| v as u8).collect()),
        Tensor::Bool { data, .. } => ("|b1", data.iter().map(|&v| u8::from(v)).collect()),
    };
    let shape: Vec<String> = t.shape().iter().map(ToString::to_string).collect();
    let shape = if shape.len() == 1 { format!("({},)", shape[0]) } else { format!("({})", shape.join(", ")) };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = std::fs::File::create(path)?;
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.write_all(&bytes)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(model), Some(case)) = (args.first(), args.get(1)) else {
        return Err("usage: run MODEL CASE_DIR [THREADS]".into());
    };
    let threads = args.get(2).map_or(Ok(1), |t| t.parse())?;
    let model = Model::load_with(model, Options::with_threads(threads))?;
    let mut inputs = Vec::new();
    for e in std::fs::read_dir(case)? {
        let p = e?.path();
        let name = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if let Some(n) = name.strip_prefix("in.").and_then(|n| n.strip_suffix(".npy")) {
            inputs.push((n.to_string(), common::read_npy(&p)));
        }
    }
    let feeds: Vec<(&str, Tensor)> = inputs.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    for (name, t) in model.run(&feeds)? {
        let p = Path::new(case).join(format!("ours.{name}.npy"));
        write_npy(&p, &t)?;
        println!("{} {:?}", p.display(), t.shape());
    }
    Ok(())
}
