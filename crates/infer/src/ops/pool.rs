//! Pooling: `MaxPool`, `AveragePool`, `GlobalAveragePool`, `GlobalMaxPool`.

use super::Ctx;
use super::conv::Window;
use crate::error::{Error, Result, shape_err};
use crate::par::SyncPtr;
use crate::tensor::Val;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolKind {
    Max,
    Avg { count_include_pad: bool },
}

pub(crate) struct PoolOp {
    pub kind: PoolKind,
    pub win: Window,
    pub ceil_mode: bool,
}

impl PoolOp {
    pub fn run(&self, ctx: &mut Ctx<'_, '_>, x: &Val) -> Result<Val> {
        let xd = x.f32()?;
        let (n, c, h, w) = match x.shape[..] {
            [n, c, h, w] => (n, c, h, w),
            [n, c, l] => (n, c, 1, l),
            _ => return Err(Error::Unsupported(format!("pooling input {:?}", x.shape))),
        };
        let ([oh, ow], pads) = self.win.output(h, w, self.ceil_mode)?;
        let out_shape = if x.rank() == 3 { vec![n, c, ow] } else { vec![n, c, oh, ow] };
        let mut out = ctx.pool.alloc::<f32>(&out_shape);
        let op = SyncPtr::new(out.data());
        let [kh, kw] = self.win.kernel;
        let [sh, sw] = self.win.strides;
        let [dh, dw] = self.win.dilations;
        let body = |r: std::ops::Range<usize>| {
            for plane in r {
                let src = &xd[plane * h * w..][..h * w];
                // SAFETY: each plane is written by one task.
                let dst = unsafe { op.slice(plane * oh * ow, oh * ow) };
                for oy in 0..oh {
                    for ox in 0..ow {
                        let y0 = (oy * sh) as isize - pads[0] as isize;
                        let x0 = (ox * sw) as isize - pads[1] as isize;
                        let v = match self.kind {
                            PoolKind::Max => {
                                let mut m = f32::NEG_INFINITY;
                                for i in 0..kh {
                                    let y = y0 + (i * dh) as isize;
                                    if y < 0 || y as usize >= h {
                                        continue;
                                    }
                                    for j in 0..kw {
                                        let xx = x0 + (j * dw) as isize;
                                        if xx >= 0 && (xx as usize) < w {
                                            m = m.max(src[y as usize * w + xx as usize]);
                                        }
                                    }
                                }
                                m
                            }
                            PoolKind::Avg { count_include_pad } => {
                                let y1 = (y0 + kh as isize).min((h + pads[2]) as isize);
                                let x1 = (x0 + kw as isize).min((w + pads[3]) as isize);
                                let padded = ((y1 - y0) * (x1 - x0)) as f32;
                                let (ys, ye) = (y0.max(0) as usize, (y1.min(h as isize)).max(0) as usize);
                                let (xs, xe) = (x0.max(0) as usize, (x1.min(w as isize)).max(0) as usize);
                                let mut s = 0f32;
                                for y in ys..ye {
                                    for xx in xs..xe {
                                        s += src[y * w + xx];
                                    }
                                }
                                let cnt = if count_include_pad { padded } else { (ye.saturating_sub(ys) * xe.saturating_sub(xs)) as f32 };
                                if cnt > 0.0 { s / cnt } else { 0.0 }
                            }
                        };
                        dst[oy * ow + ox] = v;
                    }
                }
            }
        };
        if ctx.par.threads() > 1 && n * c * oh * ow * kh * kw >= (1 << 16) {
            ctx.par.for_ranges(n * c, 1, &body);
        } else {
            body(0..n * c);
        }
        Ok(out.into_val())
    }
}

/// Global pooling over all spatial dims: `[N, C, ...] -> [N, C, 1, ...]`.
pub(crate) fn global_pool(ctx: &mut Ctx<'_, '_>, x: &Val, max: bool) -> Result<Val> {
    let xd = x.f32()?;
    if x.rank() < 3 {
        return Err(shape_err!("global pooling needs [N, C, ...], got {:?}", x.shape));
    }
    let planes = x.shape[0] * x.shape[1];
    let hw: usize = x.shape[2..].iter().product();
    let mut shape = x.shape.clone();
    shape[2..].iter_mut().for_each(|d| *d = 1);
    let mut out = ctx.pool.alloc::<f32>(&shape);
    let o = out.data();
    for p in 0..planes {
        let s = &xd[p * hw..(p + 1) * hw];
        o[p] = if max {
            s.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        } else {
            (s.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64) as f32
        };
    }
    Ok(out.into_val())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::conv::AutoPad;
    use crate::ops::test_ctx;

    #[test]
    fn pools() {
        test_ctx(|ctx| {
            let x = Val::from_slice::<f32>(&[1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]);
            let win = Window::new(&[2, 2], Some(&[1, 1]), None, None, AutoPad::NotSet).unwrap();
            let mp = PoolOp { kind: PoolKind::Max, win: win.clone(), ceil_mode: false }.run(ctx, &x).unwrap();
            assert_eq!(mp.as_slice::<f32>(), &[5., 6., 8., 9.]);
            let ap = PoolOp { kind: PoolKind::Avg { count_include_pad: false }, win, ceil_mode: false }.run(ctx, &x).unwrap();
            assert_eq!(ap.as_slice::<f32>(), &[3., 4., 6., 7.]);
            let padded = Window::new(&[3, 3], Some(&[2, 2]), None, Some(&[1, 1, 1, 1]), AutoPad::NotSet).unwrap();
            let a0 = PoolOp { kind: PoolKind::Avg { count_include_pad: false }, win: padded.clone(), ceil_mode: false }.run(ctx, &x).unwrap();
            assert_eq!(a0.as_slice::<f32>(), &[3., 4., 6., 7.]);
            let a1 = PoolOp { kind: PoolKind::Avg { count_include_pad: true }, win: padded, ceil_mode: false }.run(ctx, &x).unwrap();
            assert_eq!(a1.as_slice::<f32>()[0], 12. / 9.);
            let g = global_pool(ctx, &x, false).unwrap();
            assert_eq!(g.shape, vec![1, 1, 1, 1]);
            assert_eq!(g.as_slice::<f32>(), &[5.]);
        });
    }
}
