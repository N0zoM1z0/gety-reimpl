//! `MatMul` (numpy semantics, batched broadcasting) and `Gemm`, both on the
//! f32 GEMM with optional pre-packed weights and a fused bias/activation
//! epilogue.

use std::sync::Arc;

use super::Ctx;
use super::elementwise::Bcast;
use crate::error::{Result, shape_err};
use crate::kernels::math::Act;
use crate::kernels::sgemm::{AOp, BOp, Bias, Epilogue, MatRef, PackedB, sgemm};
use crate::par::{Par, SyncPtr};
use crate::tensor::Val;

/// MatMul parameters fixed at plan time.
#[derive(Default)]
pub(crate) struct MatMulOp {
    /// Constant 2-D B packed at load.
    pub packed_b: Option<Arc<PackedB>>,
    /// Fused per-column bias (`MatMul → Add`).
    pub bias: Option<Vec<f32>>,
    pub act: Option<Act>,
}

impl MatMulOp {
    fn epilogue(&self) -> Epilogue<'_> {
        Epilogue {
            bias: self.bias.as_deref().map_or(Bias::None, Bias::Col),
            act: self.act.unwrap_or(Act::None),
        }
    }

    pub fn run(&self, ctx: &mut Ctx<'_, '_>, a: &Val, b: Option<&Val>) -> Result<Val> {
        let ad = a.f32()?;
        let epi = self.epilogue();
        // 2-D (or packed) B: fold all leading dims of A into M.
        let (k, n, b2) = match (&self.packed_b, b) {
            (Some(p), _) => (p.k, p.n, None),
            (None, Some(b)) if b.rank() == 2 => (b.shape[0], b.shape[1], Some(b)),
            (None, Some(b)) => return self.batched(ctx, a, b, &epi),
            (None, None) => return Err(shape_err!("MatMul without B")),
        };
        let (m, mut shape) = match a.rank() {
            0 => return Err(shape_err!("MatMul on a scalar")),
            1 => (1, vec![]),
            _ => (a.numel() / k.max(1), a.shape[..a.rank() - 1].to_vec()),
        };
        if *a.shape.last().expect("rank >= 1") != k {
            return Err(shape_err!("MatMul: {:?} x [{k}, {n}]", a.shape));
        }
        let m = if k == 0 { a.shape[..a.rank() - 1].iter().product() } else { m };
        shape.push(n);
        let mut out = ctx.pool.alloc::<f32>(&shape);
        let bop = match (&self.packed_b, b2) {
            (Some(p), _) => BOp::Packed(p),
            (None, Some(b)) => BOp::Mat(MatRef::row_major(b.f32()?, n)),
            _ => unreachable!(),
        };
        sgemm(ctx.par, m, n, k, AOp::Mat(MatRef::row_major(ad, k)), bop, out.data(), n, false, &epi);
        Ok(out.into_val())
    }

    /// General batched MatMul with broadcasting batch dimensions.
    fn batched(&self, ctx: &mut Ctx<'_, '_>, a: &Val, b: &Val, epi: &Epilogue<'_>) -> Result<Val> {
        let (ad, bd) = (a.f32()?, b.f32()?);
        let a_shape: Vec<usize> = if a.rank() == 1 { vec![1, a.shape[0]] } else { a.shape.clone() };
        let b_shape: Vec<usize> = if b.rank() == 1 { vec![b.shape[0], 1] } else { b.shape.clone() };
        let (ar, br) = (a_shape.len(), b_shape.len());
        let (m, k) = (a_shape[ar - 2], a_shape[ar - 1]);
        let (k2, n) = (b_shape[br - 2], b_shape[br - 1]);
        if k != k2 {
            return Err(shape_err!("MatMul: {:?} x {:?}", a.shape, b.shape));
        }
        let plan = Bcast::new(&[&a_shape[..ar - 2], &b_shape[..br - 2]])?;
        let batch = plan.numel();
        let mut shape = plan.shape.clone();
        if a.rank() > 1 {
            shape.push(m);
        }
        if b.rank() > 1 {
            shape.push(n);
        }
        let mut out = ctx.pool.alloc::<f32>(&shape);
        let op = SyncPtr::new(out.data());
        // Batch index -> (A offset, B offset) in matrices.
        let offsets = |bi: usize| {
            let (row, i) = (bi / plan.inner, bi % plan.inner);
            let mut offs = [0usize; 2];
            plan.offsets(row, &mut offs);
            (offs[0] + i * plan.inner_stride(0), offs[1] + i * plan.inner_stride(1))
        };
        let one = |par: &Par<'_>, bi: usize| {
            let (ao, bo) = offsets(bi);
            let am = MatRef::row_major(&ad[ao * m * k..(ao + 1) * m * k], k);
            let bm = MatRef::row_major(&bd[bo * k * n..(bo + 1) * k * n], n);
            // SAFETY: each batch item owns its own m x n output block.
            let c = unsafe { op.slice(bi * m * n, m * n) };
            sgemm(par, m, n, k, AOp::Mat(am), BOp::Mat(bm), c, n, false, epi);
        };
        let par = ctx.par;
        if batch >= par.threads() && par.threads() > 1 && batch > 1 {
            let serial = Par::serial();
            par.run(batch, &|bi| one(&serial, bi));
        } else {
            for bi in 0..batch {
                one(par, bi);
            }
        }
        Ok(out.into_val())
    }
}

/// `Gemm`: `alpha * op(A) · op(B) + beta * C`.
pub(crate) struct GemmOp {
    pub alpha: f32,
    pub beta: f32,
    pub trans_a: bool,
    pub trans_b: bool,
    pub packed_b: Option<Arc<PackedB>>,
    pub act: Option<Act>,
}

impl GemmOp {
    pub fn run(&self, ctx: &mut Ctx<'_, '_>, a: &Val, b: &Val, c: Option<&Val>) -> Result<Val> {
        let ad = a.f32()?;
        if a.rank() != 2 {
            return Err(shape_err!("Gemm: A must be 2-D, got {:?}", a.shape));
        }
        let (m, k) = if self.trans_a { (a.shape[1], a.shape[0]) } else { (a.shape[0], a.shape[1]) };
        let am = if self.trans_a { MatRef { data: ad, rs: 1, cs: m } } else { MatRef::row_major(ad, k) };
        let bop;
        let n;
        if let Some(p) = &self.packed_b {
            n = p.n;
            if p.k != k {
                return Err(shape_err!("Gemm: K mismatch"));
            }
            bop = BOp::Packed(p);
        } else {
            let bd = b.f32()?;
            if b.rank() != 2 {
                return Err(shape_err!("Gemm: B must be 2-D"));
            }
            let (kb, nb) = if self.trans_b { (b.shape[1], b.shape[0]) } else { (b.shape[0], b.shape[1]) };
            if kb != k {
                return Err(shape_err!("Gemm: {:?} x {:?}", a.shape, b.shape));
            }
            n = nb;
            bop = BOp::Mat(if self.trans_b { MatRef { data: bd, rs: 1, cs: k } } else { MatRef::row_major(bd, n) });
        }
        let mut out = ctx.pool.alloc::<f32>(&[m, n]);
        let o = out.data();
        // Bias fast path: alpha == beta == 1 and C is a row vector.
        let row_bias = match c {
            Some(c) if self.alpha == 1.0 && self.beta == 1.0 && c.numel() == n && (c.rank() <= 1 || c.shape[0] == 1) => {
                Some(c.f32()?)
            }
            _ => None,
        };
        let epi = Epilogue {
            bias: row_bias.map_or(Bias::None, Bias::Col),
            act: if c.is_none() || row_bias.is_some() { self.act.unwrap_or(Act::None) } else { Act::None },
        };
        sgemm(ctx.par, m, n, k, AOp::Mat(am), bop, o, n, false, &epi);
        if row_bias.is_none() {
            if self.alpha != 1.0 {
                o.iter_mut().for_each(|v| *v *= self.alpha);
            }
            if let Some(c) = c {
                let cb = super::shape::broadcast_to(ctx, c, &[m, n])?;
                let cs = cb.f32()?;
                o.iter_mut().zip(cs).for_each(|(v, &cv)| *v += self.beta * cv);
                if let Some(act) = self.act {
                    crate::kernels::math::act_inplace(o, act);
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
    fn matmul_shapes() {
        test_ctx(|ctx| {
            let op = MatMulOp::default();
            let a = Val::from_slice::<f32>(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
            let b = Val::from_slice::<f32>(&[3, 1], &[1., 1., 1.]);
            let y = op.run(ctx, &a, Some(&b)).unwrap();
            assert_eq!(y.shape, vec![2, 1]);
            assert_eq!(y.as_slice::<f32>(), &[6., 15.]);
            // 1-D x 2-D, 2-D x 1-D, batched broadcast.
            let v = Val::from_slice::<f32>(&[3], &[1., 0., -1.]);
            let y = op.run(ctx, &v, Some(&Val::from_slice::<f32>(&[3, 2], &[1., 2., 3., 4., 5., 6.]))).unwrap();
            assert_eq!(y.shape, vec![2]);
            assert_eq!(y.as_slice::<f32>(), &[-4., -4.]);
            let y = op.run(ctx, &a, Some(&v)).unwrap();
            assert_eq!(y.shape, vec![2]);
            assert_eq!(y.as_slice::<f32>(), &[-2., -2.]);
            let a3 = Val::from_slice::<f32>(&[2, 1, 2], &[1., 2., 3., 4.]);
            let b3 = Val::from_slice::<f32>(&[1, 2, 2, 1], &[1., 1., 2., 0.]);
            let y = op.run(ctx, &a3, Some(&b3)).unwrap();
            assert_eq!(y.shape, vec![1, 2, 1, 1]);
            assert_eq!(y.as_slice::<f32>(), &[3., 6.]);
            assert!(op.run(ctx, &a, Some(&a)).is_err());
        });
    }

    #[test]
    fn gemm_variants() {
        test_ctx(|ctx| {
            let a = Val::from_slice::<f32>(&[2, 2], &[1., 2., 3., 4.]);
            let b = Val::from_slice::<f32>(&[2, 2], &[1., 0., 0., 1.]);
            let c = Val::from_slice::<f32>(&[2], &[10., 20.]);
            let g = GemmOp { alpha: 1.0, beta: 1.0, trans_a: true, trans_b: false, packed_b: None, act: None };
            assert_eq!(g.run(ctx, &a, &b, Some(&c)).unwrap().as_slice::<f32>(), &[11., 23., 12., 24.]);
            let g = GemmOp { alpha: 2.0, beta: 0.5, trans_a: false, trans_b: true, packed_b: None, act: None };
            assert_eq!(g.run(ctx, &a, &b, Some(&c)).unwrap().as_slice::<f32>(), &[7., 14., 11., 18.]);
        });
    }
}
