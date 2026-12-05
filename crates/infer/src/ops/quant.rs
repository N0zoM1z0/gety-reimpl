//! Quantisation operators: `DynamicQuantizeLinear`, `DequantizeLinear`,
//! `QuantizeLinear`, `MatMulInteger` and the fused dynamic-quantised linear
//! layer the planner builds from
//! `MatMulInteger → Cast → Mul(scale) [→ Add(bias)] [→ activation]`.

use std::sync::Arc;

use super::Ctx;
use crate::error::{Error, Result, shape_err};
use crate::kernels::igemm::{IOut, PackedBi, igemm};
use crate::kernels::math::EOp;
#[cfg(target_arch = "x86_64")]
use crate::kernels::{Isa, isa};
use crate::par::SyncPtr;
use crate::tensor::{DataType, Val, norm_axis};

/// Quantisation parameters of `DynamicQuantizeLinear` (u8): the range is
/// extended to include 0, `scale = (max - min) / 255` (1 if the range is
/// empty) and the zero point is `round_half_even(clamp(-min / scale))`.
pub(crate) fn dynamic_qparams(x: &[f32]) -> (f32, u8) {
    let (lo, hi) = crate::kernels::math::min_max_with_zero(x);
    qparams_from_range(lo, hi)
}

fn qparams_from_range(lo: f32, hi: f32) -> (f32, u8) {
    let scale = if hi == lo { 1.0 } else { (hi - lo) / 255.0 };
    let zp = (0.0 - lo / scale).clamp(0.0, 255.0).round_ties_even() as u8;
    (scale, zp)
}

/// `q = clamp(round_half_even(x / scale) + zp, 0, 255)`.
pub(crate) fn quantize_u8(x: &[f32], scale: f32, zp: u8, out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 {
        // SAFETY: AVX2 detected at runtime.
        unsafe { avx2::quantize_u8(x, scale, zp, out) };
        return;
    }
    for (o, &v) in out.iter_mut().zip(x) {
        *o = ((v / scale).round_ties_even() + f32::from(zp)).clamp(0.0, 255.0) as u8;
    }
}

pub(crate) fn dynamic_quantize_linear(ctx: &mut Ctx<'_, '_>, x: &Val) -> Result<Vec<Val>> {
    let xs = x.f32()?;
    let (scale, zp) = if xs.len() >= (1 << 17) && ctx.par.threads() > 1 {
        let parts = std::sync::Mutex::new(Vec::new());
        ctx.par.for_ranges(xs.len(), 1 << 15, &|r| {
            let mm = crate::kernels::math::min_max_with_zero(&xs[r]);
            parts.lock().unwrap_or_else(|e| e.into_inner()).push(mm);
        });
        let parts = parts.into_inner().unwrap_or_else(|e| e.into_inner());
        let lo = parts.iter().map(|p| p.0).fold(0f32, f32::min);
        let hi = parts.iter().map(|p| p.1).fold(0f32, f32::max);
        qparams_from_range(lo, hi)
    } else {
        dynamic_qparams(xs)
    };
    let mut q = ctx.pool.alloc::<u8>(&x.shape);
    let qd = q.data();
    let n = xs.len();
    if n >= (1 << 16) && ctx.par.threads() > 1 {
        let qp = SyncPtr::new(qd);
        ctx.par.for_ranges(n, 1 << 14, &|r| {
            // SAFETY: disjoint ranges.
            quantize_u8(&xs[r.clone()], scale, zp, unsafe { qp.slice(r.start, r.len()) });
        });
    } else {
        quantize_u8(xs, scale, zp, qd);
    }
    Ok(vec![q.into_val(), Val::scalar(scale), Val::scalar(zp)])
}

/// Splits a tensor into `(outer, axis_len, inner)` for per-axis parameters.
fn axis_split(shape: &[usize], params: usize, axis: i64) -> Result<(usize, usize, usize)> {
    if params == 1 {
        return Ok((1, 1, shape.iter().product()));
    }
    let ax = norm_axis(axis, shape.len())?;
    if shape[ax] != params {
        return Err(shape_err!("per-axis quantisation: {params} parameters for dim {}", shape[ax]));
    }
    Ok((shape[..ax].iter().product(), params, shape[ax + 1..].iter().product()))
}

pub(crate) fn dequantize_linear(ctx: &mut Ctx<'_, '_>, x: &Val, scale: &Val, zp: Option<&Val>, axis: i64) -> Result<Val> {
    let s = scale.f32()?;
    let z: Vec<i64> = match zp {
        Some(z) => z.to_i64_vec()?,
        None => vec![0; s.len()],
    };
    if z.len() != s.len() {
        return Err(shape_err!("DequantizeLinear: scale/zero point size mismatch"));
    }
    let (outer, mid, inner) = axis_split(&x.shape, s.len(), axis)?;
    let mut out = ctx.pool.alloc::<f32>(&x.shape);
    let o = out.data();
    macro_rules! deq {
        ($t:ty) => {{
            let xs = x.as_slice::<$t>();
            for a in 0..outer {
                for m in 0..mid {
                    let (sc, zz) = (s[m], z[m] as i32);
                    let base = (a * mid + m) * inner;
                    for i in base..base + inner {
                        o[i] = (xs[i] as i32 - zz) as f32 * sc;
                    }
                }
            }
        }};
    }
    match x.dt {
        DataType::U8 => deq!(u8),
        DataType::I8 => deq!(i8),
        DataType::I32 => deq!(i32),
        dt => return Err(Error::Unsupported(format!("DequantizeLinear on {dt:?}"))),
    }
    Ok(out.into_val())
}

pub(crate) fn quantize_linear(ctx: &mut Ctx<'_, '_>, x: &Val, scale: &Val, zp: Option<&Val>, axis: i64) -> Result<Val> {
    let xs = x.f32()?;
    let s = scale.f32()?;
    let (dt, z): (DataType, Vec<i64>) = match zp {
        Some(z) => (z.dt, z.to_i64_vec()?),
        None => (DataType::U8, vec![0; s.len()]),
    };
    let (outer, mid, inner) = axis_split(&x.shape, s.len(), axis)?;
    let (lo, hi) = match dt {
        DataType::U8 => (0.0, 255.0),
        DataType::I8 => (-128.0, 127.0),
        dt => return Err(Error::Unsupported(format!("QuantizeLinear to {dt:?}"))),
    };
    let mut out = ctx.pool.alloc::<u8>(&x.shape).with_dtype(dt);
    let o = out.data();
    for a in 0..outer {
        for m in 0..mid {
            let base = (a * mid + m) * inner;
            for i in base..base + inner {
                let q = ((xs[i] / s[m]).round_ties_even() + z[m] as f32).clamp(lo, hi);
                o[i] = if dt == DataType::U8 { q as u8 } else { q as i8 as u8 };
            }
        }
    }
    Ok(out.into_val())
}

/// Reads a `u8` or `i8` activation matrix as `u8` plus a zero point,
/// shifting `i8` data by +128 (which leaves `a - a_zp` unchanged).
fn activation_u8<'a>(a: &'a Val, zp: Option<&Val>, tmp: &'a mut Vec<u8>) -> Result<(&'a [u8], i32)> {
    let z = match zp {
        Some(z) => {
            let v = z.to_i64_vec()?;
            if v.len() != 1 {
                return Err(Error::Unsupported("MatMulInteger with per-row A zero points".into()));
            }
            v[0] as i32
        }
        None => 0,
    };
    match a.dt {
        DataType::U8 => Ok((a.bytes(), z)),
        DataType::I8 => {
            tmp.clear();
            tmp.extend(a.bytes().iter().map(|&b| b ^ 0x80));
            Ok((&tmp[..], z + 128))
        }
        dt => Err(shape_err!("MatMulInteger: A must be u8/i8, got {dt:?}")),
    }
}

/// Packs a runtime or constant `B` for the integer GEMM.
pub(crate) fn pack_b(b: &Val, zp: Option<&Val>, par: &crate::par::Par<'_>) -> Result<PackedBi> {
    if b.rank() != 2 {
        return Err(Error::Unsupported(format!("MatMulInteger with B of shape {:?}", b.shape)));
    }
    let (k, n) = (b.shape[0], b.shape[1]);
    let b_u8 = match b.dt {
        DataType::U8 => true,
        DataType::I8 => false,
        dt => return Err(shape_err!("MatMulInteger: B must be u8/i8, got {dt:?}")),
    };
    let zps: Vec<i32> = match zp {
        Some(z) => z.to_i64_vec()?.into_iter().map(|v| v as i32).collect(),
        None => vec![0],
    };
    if zps.len() != 1 && zps.len() != n {
        return Err(shape_err!("MatMulInteger: {} B zero points for {n} columns", zps.len()));
    }
    Ok(PackedBi::new(b.bytes(), k, n, b_u8, &zps, par))
}

/// Shape bookkeeping shared by the integer matmuls: A is `[..., M, K]`.
fn rows_of(a: &Val, k: usize) -> Result<(usize, Vec<usize>)> {
    if a.rank() < 1 || *a.shape.last().expect("rank >= 1") != k {
        return Err(shape_err!("integer MatMul: A {:?} does not match K = {k}", a.shape));
    }
    let m = a.numel() / k.max(1);
    let lead = a.shape[..a.rank() - 1].to_vec();
    Ok((if k == 0 { a.shape[..a.rank() - 1].iter().product() } else { m }, lead))
}

/// `MatMulInteger` with a 2-D B (packed at load if constant).
pub(crate) fn matmul_integer(
    ctx: &mut Ctx<'_, '_>,
    a: &Val,
    b: &Val,
    a_zp: Option<&Val>,
    b_zp: Option<&Val>,
    packed: Option<&Arc<PackedBi>>,
) -> Result<Val> {
    let own;
    let pb = match packed {
        Some(p) => p.as_ref(),
        None => {
            own = pack_b(b, b_zp, ctx.par)?;
            &own
        }
    };
    let (m, mut shape) = rows_of(a, pb.k)?;
    shape.push(pb.n);
    let mut tmp = Vec::new();
    let (ad, azp) = activation_u8(a, a_zp, &mut tmp)?;
    let mut out = ctx.pool.alloc::<i32>(&shape);
    igemm(ctx.par, m, ad, azp, pb, IOut::I32(out.data()));
    Ok(out.into_val())
}

/// Fused dynamic-quantised linear layer:
/// `post((MatMulInteger(xq, W, x_zp, w_zp) as f32) * scale + bias)`.
pub(crate) struct QLinear {
    pub w: Arc<PackedBi>,
    pub bias: Option<Vec<f32>>,
    /// Fused element-wise epilogue.
    pub post: Vec<EOp>,
}

impl QLinear {
    pub fn run(&self, ctx: &mut Ctx<'_, '_>, xq: &Val, x_zp: Option<&Val>, scale: &Val) -> Result<Val> {
        let (m, mut shape) = rows_of(xq, self.w.k)?;
        shape.push(self.w.n);
        let s = scale.f32()?;
        if s.len() != 1 && s.len() != self.w.n {
            return Err(shape_err!("quantised linear: scale has {} values for {} columns", s.len(), self.w.n));
        }
        let mut tmp = Vec::new();
        let (ad, azp) = activation_u8(xq, x_zp, &mut tmp)?;
        let mut out = ctx.pool.alloc::<f32>(&shape);
        igemm(
            ctx.par,
            m,
            ad,
            azp,
            &self.w,
            IOut::F32 { out: out.data(), scale: s, bias: self.bias.as_deref(), post: &self.post },
        );
        Ok(out.into_val())
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Vectorised `quantize_u8` (`vcvtps2dq` rounds half to even under the
    /// default MXCSR mode).
    ///
    /// # Safety
    /// Requires AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_u8(x: &[f32], scale: f32, zp: u8, out: &mut [u8]) {
        let n = x.len().min(out.len());
        let s = _mm256_set1_ps(scale);
        let z = _mm256_set1_epi32(i32::from(zp));
        let lo = _mm256_setzero_si256();
        let hi = _mm256_set1_epi32(255);
        let mut i = 0;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` keeps both accesses in bounds.
            unsafe {
                let v = _mm256_div_ps(_mm256_loadu_ps(x.as_ptr().add(i)), s);
                let q = _mm256_add_epi32(_mm256_cvtps_epi32(v), z);
                let q = _mm256_min_epi32(_mm256_max_epi32(q, lo), hi);
                let mut lanes = [0i32; 8];
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), q);
                for (t, &l) in lanes.iter().enumerate() {
                    *out.get_unchecked_mut(i + t) = l as u8;
                }
            }
            i += 8;
        }
        for j in i..n {
            out[j] = ((x[j] / scale).round_ties_even() + f32::from(zp)).clamp(0.0, 255.0) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::test_ctx;

    #[test]
    fn dynamic_quantize_matches_spec() {
        test_ctx(|ctx| {
            // Example from the ONNX operator documentation.
            let x = Val::from_slice::<f32>(&[6], &[0., 2., -3., -2.5, 1.34, 0.5]);
            let r = dynamic_quantize_linear(ctx, &x).unwrap();
            assert!((r[1].as_slice::<f32>()[0] - 0.019_607_844).abs() < 1e-9);
            assert_eq!(r[2].as_slice::<u8>(), &[153]);
            assert_eq!(r[0].as_slice::<u8>(), &[153, 255, 0, 26, 221, 179]);
            let x = Val::from_slice::<f32>(&[3], &[0., 0., 0.]);
            let r = dynamic_quantize_linear(ctx, &x).unwrap();
            assert_eq!(r[0].as_slice::<u8>(), &[0, 0, 0]);
            // A long vector exercises the SIMD path.
            let xs: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
            let (s, z) = dynamic_qparams(&xs);
            let mut q = vec![0u8; xs.len()];
            quantize_u8(&xs, s, z, &mut q);
            for (i, &v) in xs.iter().enumerate() {
                let want = ((v / s).round_ties_even() + f32::from(z)).clamp(0.0, 255.0) as u8;
                assert_eq!(q[i], want);
            }
        });
    }

    /// One scale and zero point cover the whole tensor, batch included: the
    /// same row quantises differently next to a row with a wider range
    /// (ONNX/ORT semantics that embedding parity depends on).
    #[test]
    fn dynamic_quantize_is_per_tensor_across_the_batch() {
        crate::par::with_pool(3, |par| {
            let mut pool = crate::tensor::Pool::default();
            let mut ctx = Ctx { pool: &mut pool, par };
            let row: Vec<f32> = (0..200_000).map(|i| (i as f32 * 0.01).sin()).collect();
            let alone = dynamic_quantize_linear(&mut ctx, &Val::from_slice(&[1, row.len()], &row)).unwrap();
            let mut two = row.clone();
            two.extend(row.iter().map(|v| v * 4.0));
            let batch = dynamic_quantize_linear(&mut ctx, &Val::from_slice(&[2, row.len()], &two)).unwrap();
            let (sa, sb) = (alone[1].as_slice::<f32>()[0], batch[1].as_slice::<f32>()[0]);
            assert!((sb / sa - 4.0).abs() < 1e-3, "batch scale must cover both rows: {sa} vs {sb}");
            assert_ne!(&batch[0].as_slice::<u8>()[..row.len()], alone[0].as_slice::<u8>());
            // The parallel min/max agrees with the serial reference.
            assert_eq!((sb, batch[2].as_slice::<u8>()[0]), dynamic_qparams(&two));
        });
    }

    #[test]
    fn dequantize_and_matmul_integer() {
        test_ctx(|ctx| {
            let x = Val::from_slice::<u8>(&[2, 2], &[0, 10, 20, 255]);
            let d = dequantize_linear(ctx, &x, &Val::scalar(0.5f32), Some(&Val::scalar(10u8)), 1).unwrap();
            assert_eq!(d.as_slice::<f32>(), &[-5., 0., 5., 122.5]);
            let pc = dequantize_linear(
                ctx,
                &x,
                &Val::from_slice::<f32>(&[2], &[1., 2.]),
                Some(&Val::from_slice::<u8>(&[2], &[0, 10])),
                1,
            )
            .unwrap();
            assert_eq!(pc.as_slice::<f32>(), &[0., 0., 20., 490.]);
            // ONNX MatMulInteger example.
            let a = Val::from_slice::<u8>(&[4, 3], &[11, 7, 3, 10, 6, 2, 9, 5, 1, 8, 4, 0]);
            let b = Val::from_slice::<u8>(&[3, 2], &[1, 4, 2, 5, 3, 6]);
            let y = matmul_integer(ctx, &a, &b, Some(&Val::scalar(12u8)), Some(&Val::scalar(0u8)), None).unwrap();
            assert_eq!(y.as_slice::<i32>(), &[-38, -83, -44, -98, -50, -113, -56, -128]);
            let q = quantize_linear(ctx, &Val::from_slice::<f32>(&[3], &[-1., 0.6, 300.]), &Val::scalar(1f32), Some(&Val::scalar(1u8)), 1).unwrap();
            assert_eq!(q.as_slice::<u8>(), &[0, 2, 255]);
        });
    }
}
