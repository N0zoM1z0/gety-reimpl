//! Latency benchmark for gy-infer.
//!
//! ```text
//! cargo run --release -p gy-infer --example bench -- MODEL \
//!     [--threads 1,4] [--shapes 1x256,8x128] [--image 1x3x640x640] \
//!     [--iters 20] [--warmup 3] [--keep-mb N]
//! ```
//!
//! Text encoders get random token ids (`input_ids`, `attention_mask` = 1,
//! `token_type_ids` = 0) for every `BATCHxSEQ` shape; models with one float
//! input get a deterministic pattern of the `--image` shape. Prints the
//! median and minimum wall time per run. `tools/infer/ort_bench.py` measures
//! ONNX Runtime the same way. `--keep-mb` sets [`Options::keep_buffers`]
//! (buffers retained between runs; ORT's arena retains its peak).

use std::time::Instant;

use gy_infer::{DataType, Model, Options, Tensor};

fn parse_list<T: std::str::FromStr>(s: &str) -> Vec<T> {
    s.split(',').filter_map(|x| x.trim().parse().ok()).collect()
}

fn dims(s: &str) -> Vec<usize> {
    s.split('x').map(|d| d.parse().expect("dimension")).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_path = args.first().ok_or("usage: bench MODEL [--threads 1,4] [--shapes 1x256,8x128] [--image NxCxHxW] [--iters N] [--warmup N]")?;
    let mut threads = vec![1usize, 4];
    let mut shapes = vec![vec![1usize, 256], vec![8, 128]];
    let mut image: Option<Vec<usize>> = None;
    let mut iters = 20usize;
    let mut warmup = 3usize;
    let mut keep_mb: Option<usize> = None;
    let mut i = 1;
    while i < args.len() {
        let v = args.get(i + 1).ok_or("missing option value")?;
        match args[i].as_str() {
            "--threads" => threads = parse_list(v),
            "--shapes" => shapes = v.split(',').map(dims).collect(),
            "--image" => image = Some(dims(v)),
            "--iters" => iters = v.parse()?,
            "--warmup" => warmup = v.parse()?,
            "--keep-mb" => keep_mb = Some(v.parse()?),
            o => return Err(format!("unknown option {o}").into()),
        }
        i += 2;
    }
    for &t in &threads {
        let t0 = Instant::now();
        let mut opts = Options::with_threads(t);
        if let Some(mb) = keep_mb {
            opts.keep_buffers = mb << 20;
        }
        let model = Model::load_with(model_path, opts)?;
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let names: Vec<String> = model.inputs().iter().map(|v| v.name.clone()).collect();
        let feeds: Vec<(String, Vec<(String, Tensor)>)> = if names.iter().any(|n| n == "input_ids") {
            shapes
                .iter()
                .map(|s| {
                    let (b, l) = (s[0], s[1]);
                    let mut seed = 0x9e37_79b9u32;
                    let ids: Vec<i64> = (0..b * l)
                        .map(|j| {
                            seed ^= seed << 13;
                            seed ^= seed >> 17;
                            seed ^= seed << 5;
                            if j % l == 0 { 0 } else if j % l == l - 1 { 2 } else { 5 + i64::from(seed % 30_000) }
                        })
                        .collect();
                    let mut f = vec![("input_ids".to_string(), Tensor::I64 { shape: vec![b, l], data: ids })];
                    for n in &names {
                        match n.as_str() {
                            "attention_mask" => f.push((n.clone(), Tensor::I64 { shape: vec![b, l], data: vec![1; b * l] })),
                            "token_type_ids" => f.push((n.clone(), Tensor::I64 { shape: vec![b, l], data: vec![0; b * l] })),
                            _ => {}
                        }
                    }
                    (format!("{b}x{l}"), f)
                })
                .collect()
        } else {
            let shape = image.clone().ok_or("this model needs --image NxCxHxW")?;
            let input = &model.inputs()[0];
            if input.dtype != Some(DataType::F32) {
                return Err("only float image inputs are supported".into());
            }
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n).map(|j| ((j % 251) as f32 / 125.0) - 1.0).collect();
            vec![(shape.iter().map(ToString::to_string).collect::<Vec<_>>().join("x"), vec![(input.name.clone(), Tensor::F32 { shape, data })])]
        };
        for (label, feed) in &feeds {
            let inputs: Vec<(&str, Tensor)> = feed.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
            for _ in 0..warmup {
                model.run(&inputs)?;
            }
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                model.run(&inputs)?;
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "gy-infer threads={t} shape={label}: median {:.2} ms, min {:.2} ms (load {load_ms:.0} ms)",
                times[times.len() / 2],
                times[0]
            );
        }
    }
    Ok(())
}
