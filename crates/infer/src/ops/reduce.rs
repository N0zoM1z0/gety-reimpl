//! Reductions, softmax and normalisation operators.

use super::Ctx;
use crate::error::{Error, Result, shape_err};
use crate::kernels::math;
use crate::par::SyncPtr;
use crate::tensor::{DataType, Val, norm_axis};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReduceKind {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
    L1,
    L2,
    SumSquare,
}

impl ReduceKind {
    pub fn from_name(op: &str) -> Option<Self> {
        Some(match op {
            "ReduceSum" => Self::Sum,
            "ReduceMean" => Self::Mean,
            "ReduceMax" => Self::Max,
            "ReduceMin" => Self::Min,
            "ReduceProd" => Self::Prod,
            "ReduceL1" => Self::L1,
            "ReduceL2" => Self::L2,
            "ReduceSumSquare" => Self::SumSquare,
            _ => return None,
        })
    }
}

/// Reduces `x` over `axes` (all axes if `None`/empty and not
/// `noop_with_empty_axes`). Axes must form a contiguous range; values are
/// accumulated in f64.
pub(crate) fn reduce(
    ctx: &mut Ctx<'_, '_>,
    x: &Val,
    kind: ReduceKind,
    axes: Option<&[i64]>,
    keepdims: bool,
    noop_with_empty_axes: bool,
) -> Result<Val> {
    let r = x.rank();
    let mut ax: Vec<usize> = match axes {
        Some(a) if !a.is_empty() => a.iter().map(|&v| norm_axis(v, r)).collect::<Result<_>>()?,
        _ if noop_with_empty_axes => return Ok(x.clone()),
        _ => (0..r).collect(),
    };
    ax.sort_unstable();
    ax.dedup();
    let int = match x.dt {
        DataType::F32 => false,
        DataType::I64 if matches!(kind, ReduceKind::Sum | ReduceKind::Max | ReduceKind::Min | ReduceKind::Prod) => true,
        dt => return Err(Error::Unsupported(format!("{kind:?} on {dt:?}"))),
    };
    let (a0, a1) = match (ax.first(), ax.last()) {
        (Some(&a), Some(&b)) if b - a + 1 == ax.len() => (a, b + 1),
        (None, None) => (0, 0),
        _ => return Err(Error::Unsupported(format!("reduction over non-contiguous axes {ax:?}"))),
    };
    let outer: usize = x.shape[..a0].iter().product();
    let red: usize = x.shape[a0..a1].iter().product();
    let inner: usize = x.shape[a1..].iter().product();
    let mut out_shape = Vec::new();
    for (i, &d) in x.shape.iter().enumerate() {
        if i >= a0 && i < a1 {
            if keepdims {
                out_shape.push(1);
            }
        } else {
            out_shape.push(d);
        }
    }
    if int {
        let xs = x.as_slice::<i64>();
        let mut out = ctx.pool.alloc::<i64>(&out_shape);
        let o = out.data();
        for oi in 0..outer {
            for ii in 0..inner {
                let mut acc: i64 = match kind {
                    ReduceKind::Max => i64::MIN,
                    ReduceKind::Min => i64::MAX,
                    ReduceKind::Prod => 1,
                    _ => 0,
                };
                for ri in 0..red {
                    let v = xs[(oi * red + ri) * inner + ii];
                    acc = match kind {
                        ReduceKind::Max => acc.max(v),
                        ReduceKind::Min => acc.min(v),
                        ReduceKind::Prod => acc.wrapping_mul(v),
                        _ => acc.wrapping_add(v),
                    };
                }
                o[oi * inner + ii] = acc;
            }
        }
        return Ok(out.into_val());
    }
    let xs = x.as_slice::<f32>();
    let mut out = ctx.pool.alloc::<f32>(&out_shape);
    let op = SyncPtr::new(out.data());
    let body = |range: std::ops::Range<usize>| {
        let mut acc = vec![0f64; inner];
        for oi in range {
            let init = match kind {
                ReduceKind::Max => f64::NEG_INFINITY,
                ReduceKind::Min => f64::INFINITY,
                ReduceKind::Prod => 1.0,
                _ => 0.0,
            };
            acc.iter_mut().for_each(|a| *a = init);
            for ri in 0..red {
                let row = &xs[(oi * red + ri) * inner..][..inner];
                for (a, &v) in acc.iter_mut().zip(row) {
                    let v = f64::from(v);
                    *a = match kind {
                        ReduceKind::Sum | ReduceKind::Mean => *a + v,
                        ReduceKind::Max => a.max(v),
                        ReduceKind::Min => a.min(v),
                        ReduceKind::Prod => *a * v,
                        ReduceKind::L1 => *a + v.abs(),
                        ReduceKind::L2 | ReduceKind::SumSquare => *a + v * v,
                    };
                }
            }
            // SAFETY: each outer index owns `inner` outputs.
            let o = unsafe { op.slice(oi * inner, inner) };
            for (d, &a) in o.iter_mut().zip(&acc) {
                *d = match kind {
                    ReduceKind::Mean => (a / red as f64) as f32,
                    ReduceKind::L2 => a.sqrt() as f32,
                    _ => a as f32,
                };
            }
        }
    };
    if xs.len() >= (1 << 16) && ctx.par.threads() > 1 && outer > 1 {
        ctx.par.for_ranges(outer, 1, &body);
    } else {
        body(0..outer);
    }
    Ok(out.into_val())
}

/// Softmax. `legacy` (opset < 13) normalises over the flattened block of
/// all dimensions from `axis` on; otherwise over the single axis.
pub(crate) fn softmax(ctx: &mut Ctx<'_, '_>, x: &Val, axis: i64, legacy: bool, log: bool) -> Result<Val> {
    let xs = x.f32()?;
    let r = x.rank();
    let ax = norm_axis(axis, r)?;
    let (outer, n, inner) = if legacy {
        (x.shape[..ax].iter().product::<usize>(), x.shape[ax..].iter().product::<usize>(), 1)
    } else {
        (x.shape[..ax].iter().product::<usize>(), x.shape[ax], x.shape[ax + 1..].iter().product::<usize>())
    };
    let mut out = ctx.pool.alloc::<f32>(&x.shape);
    let o = out.data();
    o.copy_from_slice(xs);
    if inner == 1 {
        let op = SyncPtr::new(o);
        let body = |range: std::ops::Range<usize>| {
            for row in range {
                // SAFETY: rows are disjoint.
                let v = unsafe { op.slice(row * n, n) };
                math::softmax_row(v);
                if log {
                    v.iter_mut().for_each(|e| *e = e.ln());
                }
            }
        };
        if xs.len() >= (1 << 15) && ctx.par.threads() > 1 {
            ctx.par.for_ranges(outer, (4096 / n.max(1)).max(1), &body);
        } else {
            body(0..outer);
        }
    } else {
        let mut tmp = vec![0f32; n];
        for oi in 0..outer {
            for ii in 0..inner {
                for k in 0..n {
                    tmp[k] = o[(oi * n + k) * inner + ii];
                }
                math::softmax_row(&mut tmp);
                for k in 0..n {
                    o[(oi * n + k) * inner + ii] = if log { tmp[k].ln() } else { tmp[k] };
                }
            }
        }
    }
    Ok(out.into_val())
}

/// Fused attention-score softmax over the last axis:
/// `softmax((x [/ div]) + mask)`, with the same operation order as the
/// separate `Div → Add → Softmax` nodes it replaces. `mask` broadcasts to
/// `x`. Returns `None` if the shapes do not allow the fused path (the
/// caller then runs the nodes one by one).
pub(crate) fn masked_softmax(ctx: &mut Ctx<'_, '_>, x: &Val, mask: &Val, div: Option<f32>, axis: i64) -> Result<Option<Val>> {
    let xs = x.f32()?;
    let ms = mask.f32()?;
    let r = x.rank();
    if r == 0 || norm_axis(axis, r)? != r - 1 || mask.rank() > r {
        return Ok(None);
    }
    // Mask strides over x's dims (0 where broadcast).
    let pad = r - mask.rank();
    let mut mst = vec![0usize; r];
    let mut acc = 1usize;
    for d in (0..r).rev() {
        let md = if d >= pad { mask.shape[d - pad] } else { 1 };
        if md == x.shape[d] {
            mst[d] = if md == 1 { 0 } else { acc };
        } else if md != 1 {
            return Ok(None);
        }
        acc *= md;
    }
    let n = x.shape[r - 1];
    let rows = if n == 0 { 0 } else { xs.len() / n };
    let mut out = ctx.pool.alloc::<f32>(&x.shape);
    let op = SyncPtr::new(out.data());
    let (outer_dims, inner_stride) = (&x.shape[..r - 1], mst[r - 1]);
    let body = |range: std::ops::Range<usize>| {
        for row in range {
            let mut rem = row;
            let mut moff = 0;
            for d in (0..r - 1).rev() {
                moff += (rem % outer_dims[d]) * mst[d];
                rem /= outer_dims[d];
            }
            // SAFETY: rows are disjoint.
            let v = unsafe { op.slice(row * n, n) };
            let src = &xs[row * n..(row + 1) * n];
            match (div, inner_stride) {
                (Some(c), 1) => v.iter_mut().zip(src).zip(&ms[moff..moff + n]).for_each(|((o, &a), &m)| *o = a / c + m),
                (None, 1) => v.iter_mut().zip(src).zip(&ms[moff..moff + n]).for_each(|((o, &a), &m)| *o = a + m),
                (Some(c), _) => v.iter_mut().zip(src).for_each(|(o, &a)| *o = a / c + ms[moff]),
                (None, _) => v.iter_mut().zip(src).for_each(|(o, &a)| *o = a + ms[moff]),
            }
            math::softmax_row(v);
        }
    };
    if xs.len() >= (1 << 15) && ctx.par.threads() > 1 {
        ctx.par.for_ranges(rows, (4096 / n.max(1)).max(1), &body);
    } else {
        body(0..rows);
    }
    Ok(Some(out.into_val()))
}

/// `LayerNormalization` over the trailing dims from `axis` (gamma/beta
/// already expanded to the normalised size).
pub(crate) fn layer_norm(
    ctx: &mut Ctx<'_, '_>,
    x: &Val,
    axis: i64,
    eps: f32,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
) -> Result<Val> {
    let xs = x.f32()?;
    let ax = norm_axis(axis, x.rank())?;
    let n: usize = x.shape[ax..].iter().product();
    if gamma.is_some_and(|g| g.len() != n) || beta.is_some_and(|b| b.len() != n) {
        return Err(shape_err!("LayerNormalization: scale/bias size does not match {n}"));
    }
    let rows = if n == 0 { 0 } else { xs.len() / n };
    let mut out = ctx.pool.alloc::<f32>(&x.shape);
    let op = SyncPtr::new(out.data());
    let body = |range: std::ops::Range<usize>| {
        for row in range {
            // SAFETY: rows are disjoint.
            let o = unsafe { op.slice(row * n, n) };
            math::layer_norm_row(&xs[row * n..(row + 1) * n], o, gamma, beta, eps);
        }
    };
    if xs.len() >= (1 << 15) && ctx.par.threads() > 1 {
        ctx.par.for_ranges(rows, (8192 / n.max(1)).max(1), &body);
    } else {
        body(0..rows);
    }
    Ok(out.into_val())
}

/// Per-channel affine `y = x * a[c] + b[c]` over `[N, C, ...]` (inference
/// BatchNormalization with precomputed coefficients).
pub(crate) fn channel_affine(ctx: &mut Ctx<'_, '_>, x: &Val, a: &[f32], b: &[f32]) -> Result<Val> {
    let xs = x.f32()?;
    if x.rank() < 2 || x.shape[1] != a.len() {
        return Err(shape_err!("BatchNormalization: input {:?} vs {} channels", x.shape, a.len()));
    }
    let c = a.len();
    let hw: usize = x.shape[2..].iter().product();
    let mut out = ctx.pool.alloc::<f32>(&x.shape);
    let o = out.data();
    for (blk, (dst, src)) in o.chunks_mut(hw.max(1)).zip(xs.chunks(hw.max(1))).enumerate() {
        let ch = blk % c;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s * a[ch] + b[ch];
        }
    }
    Ok(out.into_val())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::test_ctx;

    #[test]
    fn reductions() {
        test_ctx(|ctx| {
            let x = Val::from_slice::<f32>(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
            let s = reduce(ctx, &x, ReduceKind::Sum, Some(&[1]), false, false).unwrap();
            assert_eq!(s.shape, vec![2]);
            assert_eq!(s.as_slice::<f32>(), &[6., 15.]);
            let m = reduce(ctx, &x, ReduceKind::Mean, Some(&[0]), true, false).unwrap();
            assert_eq!(m.shape, vec![1, 3]);
            assert_eq!(m.as_slice::<f32>(), &[2.5, 3.5, 4.5]);
            let l2 = reduce(ctx, &x, ReduceKind::L2, Some(&[-1]), true, false).unwrap();
            assert!((l2.as_slice::<f32>()[0] - 14f32.sqrt()).abs() < 1e-6);
            let all = reduce(ctx, &x, ReduceKind::Max, None, false, false).unwrap();
            assert_eq!(all.shape, Vec::<usize>::new());
            assert_eq!(all.as_slice::<f32>(), &[6.]);
            let noop = reduce(ctx, &x, ReduceKind::Sum, Some(&[]), true, true).unwrap();
            assert_eq!(noop.shape, vec![2, 3]);
            let i = Val::from_slice::<i64>(&[3], &[4, 5, 6]);
            assert_eq!(reduce(ctx, &i, ReduceKind::Prod, None, false, false).unwrap().as_slice::<i64>(), &[120]);
        });
    }

    #[test]
    fn softmax_axes() {
        test_ctx(|ctx| {
            let x = Val::from_slice::<f32>(&[2, 2], &[0., 0., 1., 1.]);
            let s = softmax(ctx, &x, 0, false, false).unwrap();
            let v = s.as_slice::<f32>();
            assert!((v[0] - 0.268_941_43).abs() < 1e-6 && (v[2] - 0.731_058_6).abs() < 1e-6);
            let l = softmax(ctx, &x, 0, true, false).unwrap();
            let e = std::f32::consts::E;
            assert!((l.as_slice::<f32>()[0] - 1.0 / (2.0 + 2.0 * e)).abs() < 1e-6);
            let s1 = softmax(ctx, &x, -1, false, false).unwrap();
            assert_eq!(s1.as_slice::<f32>(), &[0.5, 0.5, 0.5, 0.5]);
        });
    }

    #[test]
    fn layer_norm_and_affine() {
        test_ctx(|ctx| {
            let x = Val::from_slice::<f32>(&[2, 2], &[1., 3., -1., 1.]);
            let y = layer_norm(ctx, &x, -1, 0.0, Some(&[2., 2.]), Some(&[1., 1.])).unwrap();
            assert_eq!(y.as_slice::<f32>(), &[-1., 3., -1., 3.]);
            let x = Val::from_slice::<f32>(&[1, 2, 2], &[1., 2., 3., 4.]);
            let y = channel_affine(ctx, &x, &[2., 3.], &[0., 1.]).unwrap();
            assert_eq!(y.as_slice::<f32>(), &[2., 4., 10., 13.]);
        });
    }
}
