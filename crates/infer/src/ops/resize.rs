//! `Resize` (opset 10+) and `Upsample`: nearest and (bi)linear modes on the
//! last two dimensions, every ONNX coordinate transformation mode except
//! `tf_crop_and_resize`.

use super::Ctx;
use crate::error::{Error, Result, shape_err};
use crate::tensor::Val;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Coord {
    HalfPixel,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
    TfHalfPixelForNn,
    HalfPixelSymmetric,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Nearest {
    RoundPreferFloor,
    RoundPreferCeil,
    Floor,
    Ceil,
}

pub(crate) struct ResizeOp {
    pub mode: Mode,
    pub coord: Coord,
    pub nearest: Nearest,
}

impl ResizeOp {
    pub fn parse(mode: &str, coord: &str, nearest: &str) -> Result<Self> {
        let mode = match mode {
            "nearest" => Mode::Nearest,
            "linear" | "bilinear" => Mode::Linear,
            m => return Err(Error::Unsupported(format!("Resize mode {m}"))),
        };
        let coord = match coord {
            "half_pixel" => Coord::HalfPixel,
            "pytorch_half_pixel" => Coord::PytorchHalfPixel,
            "align_corners" => Coord::AlignCorners,
            "asymmetric" => Coord::Asymmetric,
            "tf_half_pixel_for_nn" => Coord::TfHalfPixelForNn,
            "half_pixel_symmetric" => Coord::HalfPixelSymmetric,
            c => return Err(Error::Unsupported(format!("Resize coordinate mode {c}"))),
        };
        let nearest = match nearest {
            "round_prefer_floor" => Nearest::RoundPreferFloor,
            "round_prefer_ceil" => Nearest::RoundPreferCeil,
            "floor" => Nearest::Floor,
            "ceil" => Nearest::Ceil,
            n => return Err(Error::Unsupported(format!("Resize nearest mode {n}"))),
        };
        Ok(Self { mode, coord, nearest })
    }

    /// Source coordinate of output index `o` for one axis.
    fn source(&self, o: usize, scale: f32, in_len: usize, out_len: usize) -> f32 {
        let o = o as f32;
        match self.coord {
            Coord::HalfPixel => (o + 0.5) / scale - 0.5,
            Coord::HalfPixelSymmetric => {
                let adj = out_len as f32 / (scale * in_len as f32);
                let center = in_len as f32 / 2.0;
                center * (1.0 - adj) + (o + 0.5) / scale - 0.5
            }
            Coord::PytorchHalfPixel => {
                if out_len > 1 {
                    (o + 0.5) / scale - 0.5
                } else {
                    0.0
                }
            }
            Coord::AlignCorners => {
                if out_len > 1 {
                    o * (in_len as f32 - 1.0) / (out_len as f32 - 1.0)
                } else {
                    0.0
                }
            }
            Coord::Asymmetric => o / scale,
            Coord::TfHalfPixelForNn => (o + 0.5) / scale,
        }
    }

    fn nearest_index(&self, s: f32, in_len: usize) -> usize {
        let i = match self.nearest {
            Nearest::RoundPreferFloor => {
                if s.fract() == 0.5 { s.floor() } else { s.round() }
            }
            Nearest::RoundPreferCeil => s.round(),
            Nearest::Floor => s.floor(),
            Nearest::Ceil => s.ceil(),
        };
        (i.max(0.0) as usize).min(in_len - 1)
    }

    /// Resizes `x` to `out_shape`; `scales` are the per-axis scales used
    /// for the coordinate transform.
    pub fn run(&self, ctx: &mut Ctx<'_, '_>, x: &Val, scales: Option<&[f32]>, sizes: Option<&[i64]>) -> Result<Val> {
        let xd = x.f32()?;
        let r = x.rank();
        let (out_shape, scales): (Vec<usize>, Vec<f32>) = match (sizes, scales) {
            (Some(sz), _) if !sz.is_empty() => {
                if sz.len() != r {
                    return Err(shape_err!("Resize: sizes rank mismatch"));
                }
                let o: Vec<usize> = sz.iter().map(|&v| v.max(0) as usize).collect();
                let s = o.iter().zip(&x.shape).map(|(&o, &i)| if i == 0 { 1.0 } else { o as f32 / i as f32 }).collect();
                (o, s)
            }
            (_, Some(sc)) if !sc.is_empty() => {
                if sc.len() != r {
                    return Err(shape_err!("Resize: scales rank mismatch"));
                }
                let o = x.shape.iter().zip(sc).map(|(&i, &s)| (i as f32 * s).floor() as usize).collect();
                (o, sc.to_vec())
            }
            _ => return Err(shape_err!("Resize needs scales or sizes")),
        };
        if r < 2 || out_shape[..r - 2] != x.shape[..r - 2] {
            return Err(Error::Unsupported(format!("Resize of {:?} to {out_shape:?} (only the last two dims)", x.shape)));
        }
        let (h, w) = (x.shape[r - 2], x.shape[r - 1]);
        let (oh, ow) = (out_shape[r - 2], out_shape[r - 1]);
        let planes: usize = x.shape[..r - 2].iter().product();
        let mut out = ctx.pool.alloc::<f32>(&out_shape);
        let o = out.data();
        if h == 0 || w == 0 || oh == 0 || ow == 0 {
            return Ok(out.into_val());
        }
        let (sh, sw) = (scales[r - 2], scales[r - 1]);
        match self.mode {
            Mode::Nearest => {
                let ys: Vec<usize> = (0..oh).map(|y| self.nearest_index(self.source(y, sh, h, oh), h)).collect();
                let xs: Vec<usize> = (0..ow).map(|x| self.nearest_index(self.source(x, sw, w, ow), w)).collect();
                for p in 0..planes {
                    let src = &xd[p * h * w..(p + 1) * h * w];
                    let dst = &mut o[p * oh * ow..(p + 1) * oh * ow];
                    for (y, &sy) in ys.iter().enumerate() {
                        let srow = &src[sy * w..(sy + 1) * w];
                        for (d, &sx) in dst[y * ow..(y + 1) * ow].iter_mut().zip(&xs) {
                            *d = srow[sx];
                        }
                    }
                }
            }
            Mode::Linear => {
                let taps = |len: usize, out_len: usize, scale: f32| -> Vec<(usize, usize, f32)> {
                    (0..out_len)
                        .map(|i| {
                            let s = self.source(i, scale, len, out_len).clamp(0.0, (len - 1) as f32);
                            let i0 = s.floor() as usize;
                            let i1 = (i0 + 1).min(len - 1);
                            (i0, i1, s - i0 as f32)
                        })
                        .collect()
                };
                let ty = taps(h, oh, sh);
                let tx = taps(w, ow, sw);
                for p in 0..planes {
                    let src = &xd[p * h * w..(p + 1) * h * w];
                    let dst = &mut o[p * oh * ow..(p + 1) * oh * ow];
                    for (y, &(y0, y1, fy)) in ty.iter().enumerate() {
                        for (x, &(x0, x1, fx)) in tx.iter().enumerate() {
                            let a = src[y0 * w + x0] * (1.0 - fx) + src[y0 * w + x1] * fx;
                            let b = src[y1 * w + x0] * (1.0 - fx) + src[y1 * w + x1] * fx;
                            dst[y * ow + x] = a * (1.0 - fy) + b * fy;
                        }
                    }
                }
            }
        }
        Ok(out.into_val())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::test_ctx;

    #[test]
    fn nearest_and_linear() {
        test_ctx(|ctx| {
            let x = Val::from_slice::<f32>(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
            let up = ResizeOp::parse("nearest", "asymmetric", "floor").unwrap();
            let y = up.run(ctx, &x, Some(&[1., 1., 2., 2.]), None).unwrap();
            assert_eq!(y.shape, vec![1, 1, 4, 4]);
            assert_eq!(&y.as_slice::<f32>()[..8], &[1., 1., 2., 2., 1., 1., 2., 2.]);
            let lin = ResizeOp::parse("linear", "align_corners", "round_prefer_floor").unwrap();
            let y = lin.run(ctx, &x, None, Some(&[1, 1, 3, 3])).unwrap();
            assert_eq!(y.as_slice::<f32>(), &[1., 1.5, 2., 2., 2.5, 3., 3., 3.5, 4.]);
            let hp = ResizeOp::parse("linear", "half_pixel", "round_prefer_floor").unwrap();
            let y = hp.run(ctx, &x, Some(&[1., 1., 2., 2.]), None).unwrap();
            assert_eq!(&y.as_slice::<f32>()[..4], &[1., 1.25, 1.75, 2.]);
        });
    }
}
