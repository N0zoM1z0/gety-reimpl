//! Shape and data-movement operators. They work on element-sized byte
//! chunks, so one implementation serves every element type; pure view
//! changes (Reshape, Squeeze, Unsqueeze, Flatten, Identity) share the input
//! buffer without copying.

use super::Ctx;
use super::elementwise::Bcast;
use crate::error::{Error, Result, shape_err};
use crate::par::SyncPtr;
use crate::tensor::{DataType, Val, norm_axis, strides};

/// `Shape` with optional `start`/`end` (opset 15).
pub(crate) fn shape_op(x: &Val, start: i64, end: Option<i64>) -> Val {
    let r = x.rank() as i64;
    let clampi = |v: i64| if v < 0 { (v + r).max(0) } else { v.min(r) };
    let s = clampi(start) as usize;
    let e = clampi(end.unwrap_or(r)) as usize;
    let dims: Vec<i64> = x.shape[s..e.max(s)].iter().map(|&d| d as i64).collect();
    Val::from_slice(&[dims.len()], &dims)
}

/// Resolves a `Reshape` target (0 copies the input dim unless `allowzero`,
/// -1 is inferred).
pub(crate) fn reshape_shape(input: &[usize], target: &[i64], allowzero: bool) -> Result<Vec<usize>> {
    let total: usize = input.iter().product();
    let mut out = Vec::with_capacity(target.len());
    let mut infer = None;
    for (i, &t) in target.iter().enumerate() {
        match t {
            -1 => {
                if infer.replace(i).is_some() {
                    return Err(shape_err!("Reshape: more than one -1 in {target:?}"));
                }
                out.push(1);
            }
            0 if !allowzero => {
                let d = *input.get(i).ok_or_else(|| shape_err!("Reshape: 0 at {i} beyond input rank"))?;
                out.push(d);
            }
            t if t >= 0 => out.push(t as usize),
            t => return Err(shape_err!("Reshape: invalid dim {t}")),
        }
    }
    if let Some(i) = infer {
        let known: usize = out.iter().product();
        if known == 0 || total % known != 0 {
            return Err(shape_err!("Reshape: cannot infer -1 for {input:?} -> {target:?}"));
        }
        out[i] = total / known;
    }
    if out.iter().product::<usize>() != total {
        return Err(shape_err!("Reshape: {input:?} -> {target:?} changes the element count"));
    }
    Ok(out)
}

pub(crate) fn unsqueeze_shape(input: &[usize], axes: &[i64]) -> Result<Vec<usize>> {
    let r = input.len() + axes.len();
    let mut ax: Vec<usize> = axes.iter().map(|&a| norm_axis(a, r)).collect::<Result<_>>()?;
    ax.sort_unstable();
    if ax.windows(2).any(|w| w[0] == w[1]) {
        return Err(shape_err!("Unsqueeze: duplicate axes {axes:?}"));
    }
    let mut out = Vec::with_capacity(r);
    let mut it = input.iter();
    for i in 0..r {
        if ax.binary_search(&i).is_ok() {
            out.push(1);
        } else {
            out.push(*it.next().ok_or_else(|| shape_err!("Unsqueeze: bad axes"))?);
        }
    }
    Ok(out)
}

pub(crate) fn squeeze_shape(input: &[usize], axes: Option<&[i64]>) -> Result<Vec<usize>> {
    match axes {
        None => Ok(input.iter().copied().filter(|&d| d != 1).collect()),
        Some(axes) => {
            let ax: Vec<usize> = axes.iter().map(|&a| norm_axis(a, input.len())).collect::<Result<_>>()?;
            for &a in &ax {
                if input[a] != 1 {
                    return Err(shape_err!("Squeeze: dim {a} of {input:?} is not 1"));
                }
            }
            Ok(input.iter().enumerate().filter(|(i, _)| !ax.contains(i)).map(|(_, &d)| d).collect())
        }
    }
}

/// Copies `x` into a new buffer laid out as `out_shape`, where output
/// element `idx` comes from input offset `Σ idx[d] * src_strides[d]`
/// (strides in elements, possibly negative) plus `base`.
fn strided_copy(ctx: &mut Ctx<'_, '_>, x: &Val, out_shape: &[usize], src_strides: &[isize], base: isize) -> Val {
    let es = x.dt.size();
    let n: usize = out_shape.iter().product();
    let mut out = ctx.pool.alloc::<u8>(&[n * es]);
    if n > 0 {
        // Collapse: drop size-1 dims, merge dims contiguous in the source.
        let mut dims: Vec<(usize, isize)> = Vec::new();
        for (&d, &s) in out_shape.iter().zip(src_strides) {
            if d == 1 {
                continue;
            }
            if let Some(last) = dims.last_mut() {
                if last.1 == s * d as isize {
                    last.0 *= d;
                    last.1 = s;
                    continue;
                }
            }
            dims.push((d, s));
        }
        let (inner, istride) = dims.pop().unwrap_or((1, 1));
        let src = x.bytes();
        let rows = n / inner;
        let dst = SyncPtr::new(out.data());
        let body = |range: std::ops::Range<usize>| {
            for row in range {
                let mut rem = row;
                let mut off = base;
                for &(d, s) in dims.iter().rev() {
                    off += (rem % d) as isize * s;
                    rem /= d;
                }
                // SAFETY: each row writes its own `inner * es` bytes.
                let o = unsafe { dst.slice(row * inner * es, inner * es) };
                if istride == 1 {
                    let s0 = off as usize * es;
                    o.copy_from_slice(&src[s0..s0 + inner * es]);
                } else {
                    match es {
                        4 => {
                            for i in 0..inner {
                                let s0 = (off + i as isize * istride) as usize * 4;
                                o[i * 4..i * 4 + 4].copy_from_slice(&src[s0..s0 + 4]);
                            }
                        }
                        _ => {
                            for i in 0..inner {
                                let s0 = (off + i as isize * istride) as usize * es;
                                o[i * es..i * es + es].copy_from_slice(&src[s0..s0 + es]);
                            }
                        }
                    }
                }
            }
        };
        if n * es >= (1 << 18) && ctx.par.threads() > 1 && rows > 1 {
            ctx.par.for_ranges(rows, (4096 / (inner * es)).max(1), &body);
        } else {
            body(0..rows);
        }
    }
    let mut v = out.into_val();
    v.dt = x.dt;
    v.shape = out_shape.to_vec();
    v
}

pub(crate) fn transpose(ctx: &mut Ctx<'_, '_>, x: &Val, perm: Option<&[i64]>) -> Result<Val> {
    let r = x.rank();
    let perm: Vec<usize> = match perm {
        Some(p) => p.iter().map(|&a| norm_axis(a, r)).collect::<Result<_>>()?,
        None => (0..r).rev().collect(),
    };
    let mut seen = vec![false; r];
    if perm.len() != r || perm.iter().any(|&p| std::mem::replace(&mut seen[p], true)) {
        return Err(shape_err!("Transpose: invalid perm {perm:?} for rank {r}"));
    }
    let st = strides(&x.shape);
    let out_shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
    let src: Vec<isize> = perm.iter().map(|&p| st[p] as isize).collect();
    if perm.iter().enumerate().all(|(i, &p)| i == p || x.shape[p] == 1) {
        return Ok(x.reshaped(out_shape));
    }
    Ok(strided_copy(ctx, x, &out_shape, &src, 0))
}

/// `Slice` with resolved parameters: per listed axis `(start, end, step)`.
pub(crate) fn slice(ctx: &mut Ctx<'_, '_>, x: &Val, starts: &[i64], ends: &[i64], axes: Option<&[i64]>, steps: Option<&[i64]>) -> Result<Val> {
    let r = x.rank();
    if starts.len() != ends.len() {
        return Err(shape_err!("Slice: starts/ends length mismatch"));
    }
    let axes: Vec<usize> = match axes {
        Some(a) => a.iter().map(|&a| norm_axis(a, r)).collect::<Result<_>>()?,
        None => (0..starts.len()).collect(),
    };
    let st = strides(&x.shape);
    let mut out_shape = x.shape.clone();
    let mut src: Vec<isize> = st.iter().map(|&s| s as isize).collect();
    let mut base = 0isize;
    for (i, &ax) in axes.iter().enumerate() {
        let dim = x.shape[ax] as i64;
        let step = steps.map_or(1, |s| s[i]);
        if step == 0 {
            return Err(shape_err!("Slice: step 0"));
        }
        let norm = |v: i64| if v < 0 { v.saturating_add(dim) } else { v };
        let (start, end) = if step > 0 {
            (norm(starts[i]).clamp(0, dim), norm(ends[i]).clamp(0, dim))
        } else {
            (norm(starts[i]).clamp(0, (dim - 1).max(0)), norm(ends[i]).clamp(-1, dim - 1))
        };
        let len = if step > 0 {
            if end > start { (end - start + step - 1) / step } else { 0 }
        } else if start > end {
            (start - end + (-step) - 1) / (-step)
        } else {
            0
        };
        out_shape[ax] = len as usize;
        if len > 0 {
            base += start as isize * st[ax] as isize;
        }
        src[ax] = st[ax] as isize * step as isize;
    }
    if out_shape == x.shape && src.iter().zip(&st).all(|(&a, &b)| a == b as isize) {
        return Ok(x.clone());
    }
    Ok(strided_copy(ctx, x, &out_shape, &src, base))
}

pub(crate) fn concat(ctx: &mut Ctx<'_, '_>, xs: &[&Val], axis: i64) -> Result<Val> {
    let first = xs.first().ok_or_else(|| shape_err!("Concat without inputs"))?;
    let r = first.rank();
    let ax = norm_axis(axis, r)?;
    let mut out_shape = first.shape.clone();
    out_shape[ax] = 0;
    for x in xs {
        if x.rank() != r || x.dt != first.dt {
            return Err(shape_err!("Concat: mismatched inputs"));
        }
        for d in 0..r {
            if d != ax && x.shape[d] != first.shape[d] {
                return Err(shape_err!("Concat: shapes {:?} and {:?} differ off axis {ax}", first.shape, x.shape));
            }
        }
        out_shape[ax] += x.shape[ax];
    }
    let es = first.dt.size();
    let outer: usize = first.shape[..ax].iter().product();
    let n: usize = out_shape.iter().product();
    let mut out = ctx.pool.alloc::<u8>(&[n * es]);
    let o = out.data();
    let row: usize = out_shape[ax..].iter().product::<usize>() * es;
    let mut col = 0usize;
    for x in xs {
        let chunk = x.shape[ax..].iter().product::<usize>() * es;
        let src = x.bytes();
        for i in 0..outer {
            o[i * row + col..i * row + col + chunk].copy_from_slice(&src[i * chunk..(i + 1) * chunk]);
        }
        col += chunk;
    }
    let mut v = out.into_val();
    v.dt = first.dt;
    v.shape = out_shape;
    Ok(v)
}

pub(crate) fn gather(ctx: &mut Ctx<'_, '_>, x: &Val, idx: &Val, axis: i64) -> Result<Val> {
    let ax = norm_axis(axis, x.rank())?;
    let indices = idx.to_i64_vec()?;
    let dim = x.shape[ax] as i64;
    let mut out_shape: Vec<usize> = x.shape[..ax].to_vec();
    out_shape.extend_from_slice(&idx.shape);
    out_shape.extend_from_slice(&x.shape[ax + 1..]);
    let es = x.dt.size();
    let outer: usize = x.shape[..ax].iter().product();
    let inner: usize = x.shape[ax + 1..].iter().product::<usize>() * es;
    let src = x.bytes();
    let n: usize = out_shape.iter().product();
    let mut out = ctx.pool.alloc::<u8>(&[n * es]);
    let o = out.data();
    let mut w = 0;
    for i in 0..outer {
        for &j in &indices {
            let j = if j < 0 { j + dim } else { j };
            if j < 0 || j >= dim {
                return Err(shape_err!("Gather: index {j} out of range for dim {dim}"));
            }
            let s = (i * dim as usize + j as usize) * inner;
            o[w..w + inner].copy_from_slice(&src[s..s + inner]);
            w += inner;
        }
    }
    let mut v = out.into_val();
    v.dt = x.dt;
    v.shape = out_shape;
    Ok(v)
}

/// `Expand`: broadcasts `x` to the broadcast of its shape with `target`.
pub(crate) fn expand(ctx: &mut Ctx<'_, '_>, x: &Val, target: &[i64]) -> Result<Val> {
    let t: Vec<usize> = target
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| shape_err!("Expand: negative dim {d}")))
        .collect::<Result<_>>()?;
    let plan = Bcast::new(&[&x.shape, &t])?;
    if plan.shape == x.shape {
        return Ok(x.clone());
    }
    broadcast_to(ctx, x, &plan.shape)
}

/// Materialises `x` broadcast to `shape`.
pub(crate) fn broadcast_to(ctx: &mut Ctx<'_, '_>, x: &Val, shape: &[usize]) -> Result<Val> {
    let r = shape.len();
    if x.rank() > r {
        return Err(shape_err!("cannot broadcast {:?} to {shape:?}", x.shape));
    }
    let pad = r - x.rank();
    let st = strides(&x.shape);
    let mut src = vec![0isize; r];
    for i in 0..r {
        if i >= pad {
            let d = x.shape[i - pad];
            if d == shape[i] {
                src[i] = st[i - pad] as isize;
            } else if d != 1 {
                return Err(shape_err!("cannot broadcast {:?} to {shape:?}", x.shape));
            }
        }
    }
    Ok(strided_copy(ctx, x, shape, &src, 0))
}

pub(crate) fn constant_of_shape(ctx: &mut Ctx<'_, '_>, shape: &[i64], value: &Val) -> Result<Val> {
    let s: Vec<usize> = shape
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| shape_err!("ConstantOfShape: negative dim {d}")))
        .collect::<Result<_>>()?;
    let es = value.dt.size();
    let n: usize = s.iter().product();
    let mut out = ctx.pool.alloc::<u8>(&[n * es]);
    let pat = value.bytes();
    if pat.len() != es {
        return Err(shape_err!("ConstantOfShape: value must have one element"));
    }
    for c in out.data().chunks_exact_mut(es) {
        c.copy_from_slice(pat);
    }
    let mut v = out.into_val();
    v.dt = value.dt;
    v.shape = s;
    Ok(v)
}

pub(crate) fn split(ctx: &mut Ctx<'_, '_>, x: &Val, axis: i64, sizes: Option<&[i64]>, n_out: usize) -> Result<Vec<Val>> {
    let ax = norm_axis(axis, x.rank())?;
    let dim = x.shape[ax];
    let sizes: Vec<usize> = match sizes {
        Some(s) => s.iter().map(|&v| v.max(0) as usize).collect(),
        None => {
            let chunk = dim.div_ceil(n_out.max(1));
            (0..n_out).map(|i| chunk.min(dim.saturating_sub(i * chunk))).collect()
        }
    };
    if sizes.iter().sum::<usize>() != dim {
        return Err(shape_err!("Split: sizes {sizes:?} do not sum to {dim}"));
    }
    let mut out = Vec::new();
    let mut start = 0i64;
    for &s in &sizes {
        out.push(slice(ctx, x, &[start], &[start + s as i64], Some(&[ax as i64]), None)?);
        start += s as i64;
    }
    Ok(out)
}

/// Constant-mode `Pad` (`pads` = all begins then all ends).
pub(crate) fn pad_constant(ctx: &mut Ctx<'_, '_>, x: &Val, pads: &[i64], value: f32) -> Result<Val> {
    let r = x.rank();
    if pads.len() != 2 * r || pads.iter().any(|&p| p < 0) {
        return Err(Error::Unsupported(format!("Pad with pads {pads:?}")));
    }
    if x.dt != DataType::F32 {
        return Err(Error::Unsupported("Pad on non-float tensors".into()));
    }
    let out_shape: Vec<usize> = (0..r).map(|i| x.shape[i] + pads[i] as usize + pads[r + i] as usize).collect();
    let mut out = ctx.pool.alloc::<f32>(&out_shape);
    let o = out.data();
    o.fill(value);
    let src = x.as_slice::<f32>();
    let ist = strides(&x.shape);
    let ost = strides(&out_shape);
    let inner = *x.shape.last().unwrap_or(&1);
    let rows = if inner == 0 { 0 } else { src.len() / inner };
    for row in 0..rows {
        let mut rem = row * inner;
        let mut off = 0;
        for d in 0..r {
            let i = rem / ist[d];
            rem %= ist[d];
            off += (i + pads[d] as usize) * ost[d];
        }
        o[off..off + inner].copy_from_slice(&src[row * inner..row * inner + inner]);
    }
    Ok(out.into_val())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::test_ctx;

    fn iota(shape: &[usize]) -> Val {
        let n: usize = shape.iter().product();
        Val::from_slice(shape, &(0..n).map(|i| i as f32).collect::<Vec<_>>())
    }

    #[test]
    fn reshape_rules() {
        assert_eq!(reshape_shape(&[2, 3, 4], &[0, -1], false).unwrap(), vec![2, 12]);
        assert_eq!(reshape_shape(&[2, 3, 4], &[-1], false).unwrap(), vec![24]);
        assert!(reshape_shape(&[2, 3], &[-1, -1], false).is_err());
        assert!(reshape_shape(&[2, 3], &[4, 2], false).is_err());
        assert_eq!(reshape_shape(&[0, 3], &[0, 3], true).unwrap(), vec![0, 3]);
        assert_eq!(unsqueeze_shape(&[3, 4], &[0, -1]).unwrap(), vec![1, 3, 4, 1]);
        assert_eq!(squeeze_shape(&[1, 3, 1], Some(&[0])).unwrap(), vec![3, 1]);
        assert_eq!(squeeze_shape(&[1, 3, 1], None).unwrap(), vec![3]);
        assert!(squeeze_shape(&[2, 3], Some(&[0])).is_err());
    }

    #[test]
    fn transpose_and_slice() {
        test_ctx(|ctx| {
            let x = iota(&[2, 3, 4]);
            let t = transpose(ctx, &x, Some(&[2, 0, 1])).unwrap();
            assert_eq!(t.shape, vec![4, 2, 3]);
            let tv = t.as_slice::<f32>();
            // t[k][i][j] = x[i][j][k]
            assert_eq!(tv[3 + 2], 12. + 2. * 4.);
            assert_eq!(tv[3 * 6 + 1], 4. + 3.);
            let s = slice(ctx, &x, &[1, -1], &[i64::MAX, 0], Some(&[1, 2]), Some(&[1, -2])).unwrap();
            assert_eq!(s.shape, vec![2, 2, 2]);
            assert_eq!(s.as_slice::<f32>(), &[7., 5., 11., 9., 19., 17., 23., 21.]);
            let e = slice(ctx, &x, &[5], &[10], Some(&[1]), None).unwrap();
            assert_eq!(e.shape, vec![2, 0, 4]);
        });
    }

    #[test]
    fn concat_gather_expand() {
        test_ctx(|ctx| {
            let a = iota(&[2, 2]);
            let b = Val::from_slice::<f32>(&[2, 1], &[9., 8.]);
            let c = concat(ctx, &[&a, &b], 1).unwrap();
            assert_eq!(c.as_slice::<f32>(), &[0., 1., 9., 2., 3., 8.]);
            let idx = Val::from_slice::<i64>(&[2, 1], &[-1, 0]);
            let g = gather(ctx, &iota(&[3, 2]), &idx, 0).unwrap();
            assert_eq!(g.shape, vec![2, 1, 2]);
            assert_eq!(g.as_slice::<f32>(), &[4., 5., 0., 1.]);
            assert!(gather(ctx, &iota(&[3, 2]), &Val::from_slice::<i64>(&[1], &[3]), 0).is_err());
            let e = expand(ctx, &Val::from_slice::<i64>(&[2, 1], &[1, 2]), &[1, 3]).unwrap();
            assert_eq!(e.shape, vec![2, 3]);
            assert_eq!(e.as_slice::<i64>(), &[1, 1, 1, 2, 2, 2]);
            let z = constant_of_shape(ctx, &[2, 2], &Val::scalar(7i64)).unwrap();
            assert_eq!(z.as_slice::<i64>(), &[7; 4]);
            let parts = split(ctx, &iota(&[5]), 0, Some(&[2, 3]), 2).unwrap();
            assert_eq!(parts[1].as_slice::<f32>(), &[2., 3., 4.]);
            let p = pad_constant(ctx, &iota(&[1, 2]), &[0, 1, 0, 2], -1.0).unwrap();
            assert_eq!(p.shape, vec![1, 5]);
            assert_eq!(p.as_slice::<f32>(), &[-1., 0., 1., -1., -1.]);
            let s = shape_op(&iota(&[2, 3, 4]), -2, None);
            assert_eq!(s.as_slice::<i64>(), &[3, 4]);
        });
    }
}
