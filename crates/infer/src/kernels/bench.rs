//! Kernel throughput probes (ignored by default):
//! `cargo test -p gy-infer --release --lib kernel_throughput -- --ignored --nocapture`

use std::time::Instant;

use super::igemm::{IOut, PackedBi, igemm};
use super::math::{Act, EOp, softmax_row};
use super::sgemm::{AOp, BOp, Epilogue, MatRef, sgemm};
use crate::ops::quant::{dynamic_qparams, quantize_u8};
use crate::par::Par;

fn best(mut f: impl FnMut()) -> f64 {
    (0..25)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore]
fn kernel_throughput() {
    let (m, k, n) = (256usize, 384usize, 1536usize);
    let a: Vec<u8> = (0..m * k).map(|i| (i * 7 % 251) as u8).collect();
    let b: Vec<u8> = (0..k * n).map(|i| (i * 13 % 253) as u8).collect();
    let pb = PackedBi::new(&b, k, n, true, &[128], &Par::serial());
    let mut out = vec![0f32; m * n];
    let scale = [0.01f32];
    let s = best(|| igemm(&Par::serial(), m, &a, 3, &pb, IOut::F32 { out: &mut out, scale: &scale, bias: None, post: &[] }));
    eprintln!("igemm {m}x{k}x{n}: {:.2} ms, {:.0} GOP/s", s * 1e3, 2.0 * (m * k * n) as f64 / s / 1e9);
    let s = best(|| igemm(&Par::serial(), m, &a, 3, &pb, IOut::F32 { out: &mut out, scale: &scale, bias: None, post: &[EOp::Act(Act::Gelu)] }));
    eprintln!("igemm+gelu {m}x{k}x{n}: {:.2} ms", s * 1e3);

    let af: Vec<f32> = (0..m * 32).map(|i| (i as f32 * 0.1).sin()).collect();
    let bf: Vec<f32> = (0..32 * m).map(|i| (i as f32 * 0.3).cos()).collect();
    let mut c = vec![0f32; m * m];
    let s = best(|| {
        for _ in 0..12 {
            sgemm(&Par::serial(), m, m, 32, AOp::Mat(MatRef::row_major(&af, 32)), BOp::Mat(MatRef::row_major(&bf, m)), &mut c, m, false, &Epilogue::NONE)
        }
    });
    eprintln!("sgemm 12x {m}x32x{m}: {:.2} ms, {:.0} GFLOP/s", s * 1e3, 12.0 * 2.0 * (m * m * 32) as f64 / s / 1e9);

    let x: Vec<f32> = (0..m * n).map(|i| (i as f32 * 0.37).sin()).collect();
    let mut q = vec![0u8; m * n];
    let s1 = best(|| {
        std::hint::black_box(dynamic_qparams(&x));
    });
    let (sc, z) = dynamic_qparams(&x);
    let s2 = best(|| quantize_u8(&x, sc, z, &mut q));
    eprintln!("dql {} elems: minmax {:.3} ms, quantize {:.3} ms", x.len(), s1 * 1e3, s2 * 1e3);

    let mut rows: Vec<f32> = x.iter().chain(&x).copied().collect();
    let s = best(|| {
        for r in rows.chunks_mut(256) {
            softmax_row(r);
        }
    });
    eprintln!("softmax 3072 rows x 256: {:.3} ms", s * 1e3);
}
