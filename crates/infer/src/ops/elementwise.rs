//! Element-wise operators with numpy-style broadcasting: arithmetic,
//! comparisons, `Where`, unary math, activations, `Clip` and `Cast`.
//!
//! Broadcasting is planned by collapsing the output into the fewest
//! dimensions whose input strides are uniform; the innermost dimension is
//! then a tight loop with each input either contiguous or a broadcast
//! scalar, so `[N,C,H,W] * [1,C,1,1]` and `[B,S,D] + [D]` both run as
//! simple vectorisable loops. Large outputs are split across threads.

use super::Ctx;
use crate::error::{Error, Result, shape_err};
use crate::kernels::math::{self, Act, EOp};
use crate::par::SyncPtr;
use crate::tensor::{DataType, Pod, Val, broadcast_shapes};

/// Collapsed broadcast iteration plan for N inputs.
pub(crate) struct Bcast {
    /// Output shape.
    pub shape: Vec<usize>,
    /// Collapsed outer dimensions (the last collapsed dim is `inner`).
    outer: Vec<usize>,
    /// Per input: strides of the outer dims.
    ostr: Vec<Vec<usize>>,
    /// Length of the innermost loop.
    pub inner: usize,
    /// Per input: stride of the innermost loop (0 or 1).
    istr: Vec<usize>,
}

impl Bcast {
    pub fn new(shapes: &[&[usize]]) -> Result<Self> {
        let mut out: Vec<usize> = Vec::new();
        for s in shapes {
            out = broadcast_shapes(&out, s)?;
        }
        let r = out.len();
        // Per-input strides over the output dims (0 where broadcast).
        let mut strides: Vec<Vec<usize>> = shapes
            .iter()
            .map(|s| {
                let pad = r - s.len();
                let mut st = vec![0usize; r];
                let mut acc = 1usize;
                for i in (0..r).rev() {
                    let d = if i >= pad { s[i - pad] } else { 1 };
                    st[i] = if d == 1 { 0 } else { acc };
                    acc *= d;
                }
                st
            })
            .collect();
        // Drop size-1 output dims, then merge mergeable neighbours.
        let mut dims: Vec<usize> = Vec::new();
        let mut keep: Vec<Vec<usize>> = vec![Vec::new(); shapes.len()];
        for i in 0..r {
            if out[i] == 1 {
                continue;
            }
            let mergeable = !dims.is_empty()
                && strides.iter().zip(&keep).all(|(st, k)| *k.last().expect("nonempty") == st[i] * out[i]);
            if mergeable {
                *dims.last_mut().expect("nonempty") *= out[i];
                for (k, st) in keep.iter_mut().zip(&strides) {
                    *k.last_mut().expect("nonempty") = st[i];
                }
            } else {
                dims.push(out[i]);
                for (k, st) in keep.iter_mut().zip(&strides) {
                    k.push(st[i]);
                }
            }
        }
        strides.clear();
        let (inner, istr) = match dims.pop() {
            Some(d) => (d, keep.iter_mut().map(|k| k.pop().expect("nonempty")).collect()),
            None => (1, vec![0; shapes.len()]),
        };
        Ok(Self { shape: out, outer: dims, ostr: keep, inner, istr })
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn rows(&self) -> usize {
        self.outer.iter().product()
    }

    /// Input offsets of the first element of outer row `row`.
    #[inline]
    pub fn offsets(&self, row: usize, out: &mut [usize]) {
        out.iter_mut().for_each(|o| *o = 0);
        let mut rem = row;
        for d in (0..self.outer.len()).rev() {
            let idx = rem % self.outer[d];
            rem /= self.outer[d];
            for (o, st) in out.iter_mut().zip(&self.ostr) {
                *o += idx * st[d];
            }
        }
    }

    pub fn inner_stride(&self, input: usize) -> usize {
        self.istr[input]
    }
}

/// Splits the rows of a broadcast plan over threads when the output is big.
fn for_rows(ctx: &Ctx<'_, '_>, b: &Bcast, f: &(dyn Fn(std::ops::Range<usize>) + Sync)) {
    let rows = b.rows();
    if b.numel() < (1 << 16) || ctx.par.threads() <= 1 {
        f(0..rows);
    } else {
        let min_rows = ((1 << 14) / b.inner.max(1)).max(1);
        ctx.par.for_ranges(rows, min_rows, f);
    }
}

/// Generic broadcasting binary map `out = f(a, b)`.
pub(crate) fn binary_map<A: Pod, B: Pod, O: Pod>(
    ctx: &mut Ctx<'_, '_>,
    a: &Val,
    b: &Val,
    out_dt: DataType,
    f: impl Fn(A, B) -> O + Sync,
) -> Result<Val> {
    let plan = Bcast::new(&[&a.shape, &b.shape])?;
    let (ad, bd) = (a.as_slice::<A>(), b.as_slice::<B>());
    let mut out = ctx.pool.alloc::<O>(&plan.shape).with_dtype(out_dt);
    let inner = plan.inner;
    let (sa, sb) = (plan.inner_stride(0), plan.inner_stride(1));
    let op = SyncPtr::new(out.data());
    for_rows(ctx, &plan, &|rows| {
        let mut offs = [0usize; 2];
        for row in rows {
            plan.offsets(row, &mut offs);
            // SAFETY: each row owns a disjoint `inner`-sized range of the output.
            let o = unsafe { op.slice(row * inner, inner) };
            match (sa, sb) {
                (1, 1) => {
                    let (x, y) = (&ad[offs[0]..offs[0] + inner], &bd[offs[1]..offs[1] + inner]);
                    for i in 0..inner {
                        o[i] = f(x[i], y[i]);
                    }
                }
                (1, 0) => {
                    let (x, y) = (&ad[offs[0]..offs[0] + inner], bd[offs[1]]);
                    for i in 0..inner {
                        o[i] = f(x[i], y);
                    }
                }
                (0, 1) => {
                    let (x, y) = (ad[offs[0]], &bd[offs[1]..offs[1] + inner]);
                    for i in 0..inner {
                        o[i] = f(x, y[i]);
                    }
                }
                _ => {
                    let v = f(ad[offs[0]], bd[offs[1]]);
                    o.iter_mut().for_each(|x| *x = v);
                }
            }
        }
    });
    Ok(out.into_val())
}

/// Binary operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
    Equal,
    Less,
    Greater,
    LessOrEqual,
    GreaterOrEqual,
    And,
    Or,
    Xor,
    Mod { fmod: bool },
}

impl BinOp {
    pub fn from_name(op: &str) -> Option<Self> {
        Some(match op {
            "Add" | "Sum" => Self::Add,
            "Sub" => Self::Sub,
            "Mul" => Self::Mul,
            "Div" => Self::Div,
            "Pow" => Self::Pow,
            "Max" => Self::Max,
            "Min" => Self::Min,
            "Equal" => Self::Equal,
            "Less" => Self::Less,
            "Greater" => Self::Greater,
            "LessOrEqual" => Self::LessOrEqual,
            "GreaterOrEqual" => Self::GreaterOrEqual,
            "And" => Self::And,
            "Or" => Self::Or,
            "Xor" => Self::Xor,
            _ => return None,
        })
    }

    fn is_compare(self) -> bool {
        matches!(self, Self::Equal | Self::Less | Self::Greater | Self::LessOrEqual | Self::GreaterOrEqual)
    }

    pub fn run(self, ctx: &mut Ctx<'_, '_>, a: &Val, b: &Val) -> Result<Val> {
        use BinOp::*;
        if matches!(self, And | Or | Xor) {
            if a.dt != DataType::Bool || b.dt != DataType::Bool {
                return Err(shape_err!("{self:?} expects bool inputs"));
            }
            return match self {
                And => binary_map::<u8, u8, u8>(ctx, a, b, DataType::Bool, |x, y| x & y),
                Or => binary_map::<u8, u8, u8>(ctx, a, b, DataType::Bool, |x, y| x | y),
                _ => binary_map::<u8, u8, u8>(ctx, a, b, DataType::Bool, |x, y| x ^ y),
            };
        }
        if self == Pow {
            // The exponent may have a different type than the base.
            if a.dt == DataType::F32 {
                let b32;
                let b = if b.dt == DataType::F32 {
                    b
                } else {
                    b32 = cast(ctx, b, DataType::F32)?;
                    &b32
                };
                if b.numel() == 1 {
                    let e = b.as_slice::<f32>()[0];
                    if e == 2.0 {
                        return binary_map::<f32, f32, f32>(ctx, a, b, DataType::F32, |x, _| x * x);
                    }
                    if e == 0.5 {
                        return binary_map::<f32, f32, f32>(ctx, a, b, DataType::F32, |x, _| x.sqrt());
                    }
                }
                return binary_map::<f32, f32, f32>(ctx, a, b, DataType::F32, f32::powf);
            }
            if a.dt == DataType::I64 {
                let b = cast(ctx, b, DataType::I64)?;
                return binary_map::<i64, i64, i64>(ctx, a, &b, DataType::I64, |x, y| x.pow(y.clamp(0, 63) as u32));
            }
            return Err(Error::Unsupported(format!("Pow on {:?}", a.dt)));
        }
        if a.dt != b.dt {
            return Err(shape_err!("{self:?}: mismatched input types {:?} and {:?}", a.dt, b.dt));
        }
        macro_rules! arith {
            ($t:ty, $div:expr, $rem:expr) => {
                match self {
                    Add => binary_map::<$t, $t, $t>(ctx, a, b, a.dt, |x, y| x + y),
                    Sub => binary_map::<$t, $t, $t>(ctx, a, b, a.dt, |x, y| x - y),
                    Mul => binary_map::<$t, $t, $t>(ctx, a, b, a.dt, |x, y| x * y),
                    Div => binary_map::<$t, $t, $t>(ctx, a, b, a.dt, $div),
                    Max => binary_map::<$t, $t, $t>(ctx, a, b, a.dt, |x, y| if y > x { y } else { x }),
                    Min => binary_map::<$t, $t, $t>(ctx, a, b, a.dt, |x, y| if y < x { y } else { x }),
                    Equal => binary_map::<$t, $t, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x == y)),
                    Less => binary_map::<$t, $t, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x < y)),
                    Greater => binary_map::<$t, $t, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x > y)),
                    LessOrEqual => binary_map::<$t, $t, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x <= y)),
                    GreaterOrEqual => {
                        binary_map::<$t, $t, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x >= y))
                    }
                    Mod { .. } => binary_map::<$t, $t, $t>(ctx, a, b, a.dt, $rem),
                    _ => unreachable!(),
                }
            };
        }
        let fmod = matches!(self, Mod { fmod: true });
        match a.dt {
            DataType::F32 => arith!(f32, |x, y| x / y, |x: f32, y: f32| {
                let r = x % y;
                if fmod || r == 0.0 || (r < 0.0) == (y < 0.0) { r } else { r + y }
            }),
            DataType::I64 => arith!(i64, |x: i64, y: i64| if y == 0 { 0 } else { x.wrapping_div(y) }, |x: i64, y: i64| {
                if y == 0 {
                    return 0;
                }
                let r = x.wrapping_rem(y);
                if fmod || r == 0 || (r < 0) == (y < 0) { r } else { r + y }
            }),
            DataType::I32 => arith!(i32, |x: i32, y: i32| if y == 0 { 0 } else { x.wrapping_div(y) }, |x: i32, y: i32| {
                if y == 0 {
                    return 0;
                }
                let r = x.wrapping_rem(y);
                if fmod || r == 0 || (r < 0) == (y < 0) { r } else { r + y }
            }),
            DataType::Bool | DataType::U8 if self.is_compare() => match self {
                Equal => binary_map::<u8, u8, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x == y)),
                Less => binary_map::<u8, u8, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x < y)),
                Greater => binary_map::<u8, u8, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x > y)),
                LessOrEqual => binary_map::<u8, u8, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x <= y)),
                _ => binary_map::<u8, u8, u8>(ctx, a, b, DataType::Bool, |x, y| u8::from(x >= y)),
            },
            dt => Err(Error::Unsupported(format!("{self:?} on {dt:?}"))),
        }
    }
}

/// `Where(cond, x, y)` with three-way broadcasting.
pub(crate) fn where_op(ctx: &mut Ctx<'_, '_>, c: &Val, x: &Val, y: &Val) -> Result<Val> {
    if c.dt != DataType::Bool {
        return Err(shape_err!("Where condition must be bool"));
    }
    if x.dt != y.dt {
        return Err(shape_err!("Where branches have different types"));
    }
    let plan = Bcast::new(&[&c.shape, &x.shape, &y.shape])?;
    let es = x.dt.size();
    let (cd, xd, yd) = (c.bytes(), x.bytes(), y.bytes());
    let mut out = ctx.pool.alloc::<u8>(&[plan.numel() * es]);
    let o = out.data();
    let mut offs = [0usize; 3];
    let inner = plan.inner;
    for row in 0..plan.rows() {
        plan.offsets(row, &mut offs);
        for i in 0..inner {
            let ci = offs[0] + i * plan.inner_stride(0);
            let src = if cd[ci] != 0 {
                let xi = offs[1] + i * plan.inner_stride(1);
                &xd[xi * es..xi * es + es]
            } else {
                let yi = offs[2] + i * plan.inner_stride(2);
                &yd[yi * es..yi * es + es]
            };
            let oi = row * inner + i;
            o[oi * es..oi * es + es].copy_from_slice(src);
        }
    }
    let mut v = out.into_val();
    v.dt = x.dt;
    v.shape = plan.shape;
    Ok(v)
}

/// Unary operators on floats (and a few on integers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnOp {
    Sqrt,
    Erf,
    Exp,
    Log,
    Neg,
    Abs,
    Reciprocal,
    Tanh,
    Floor,
    Ceil,
    Round,
    Not,
    Sin,
    Cos,
}

impl UnOp {
    pub fn from_name(op: &str) -> Option<Self> {
        Some(match op {
            "Sqrt" => Self::Sqrt,
            "Erf" => Self::Erf,
            "Exp" => Self::Exp,
            "Log" => Self::Log,
            "Neg" => Self::Neg,
            "Abs" => Self::Abs,
            "Reciprocal" => Self::Reciprocal,
            "Tanh" => Self::Tanh,
            "Floor" => Self::Floor,
            "Ceil" => Self::Ceil,
            "Round" => Self::Round,
            "Not" => Self::Not,
            "Sin" => Self::Sin,
            "Cos" => Self::Cos,
            _ => return None,
        })
    }

    pub fn run(self, ctx: &mut Ctx<'_, '_>, x: &Val) -> Result<Val> {
        match (self, x.dt) {
            (UnOp::Not, DataType::Bool) => return unary_map::<u8, u8>(ctx, x, DataType::Bool, |v| v ^ 1),
            (UnOp::Neg, DataType::I64) => return unary_map::<i64, i64>(ctx, x, DataType::I64, |v| v.wrapping_neg()),
            (UnOp::Abs, DataType::I64) => return unary_map::<i64, i64>(ctx, x, DataType::I64, |v| v.wrapping_abs()),
            (_, DataType::F32) => {}
            (op, dt) => return Err(Error::Unsupported(format!("{op:?} on {dt:?}"))),
        }
        let f: fn(f32) -> f32 = match self {
            UnOp::Sqrt => f32::sqrt,
            UnOp::Erf => math::erf,
            UnOp::Exp => f32::exp,
            UnOp::Log => f32::ln,
            UnOp::Neg => |v| -v,
            UnOp::Abs => f32::abs,
            UnOp::Reciprocal => |v| 1.0 / v,
            UnOp::Tanh => f32::tanh,
            UnOp::Floor => f32::floor,
            UnOp::Ceil => f32::ceil,
            UnOp::Round => f32::round_ties_even,
            UnOp::Sin => f32::sin,
            UnOp::Cos => f32::cos,
            UnOp::Not => unreachable!(),
        };
        unary_map::<f32, f32>(ctx, x, DataType::F32, f)
    }
}

/// Generic unary map, split across threads for large tensors.
pub(crate) fn unary_map<I: Pod, O: Pod>(
    ctx: &mut Ctx<'_, '_>,
    x: &Val,
    dt: DataType,
    f: impl Fn(I) -> O + Sync,
) -> Result<Val> {
    let xs = x.as_slice::<I>();
    let mut out = ctx.pool.alloc::<O>(&x.shape).with_dtype(dt);
    let op = SyncPtr::new(out.data());
    let n = xs.len();
    let body = |r: std::ops::Range<usize>| {
        // SAFETY: ranges are disjoint parts of the output.
        let o = unsafe { op.slice(r.start, r.len()) };
        for (d, &s) in o.iter_mut().zip(&xs[r]) {
            *d = f(s);
        }
    };
    if n >= (1 << 16) && ctx.par.threads() > 1 {
        ctx.par.for_ranges(n, 1 << 14, &body);
    } else {
        body(0..n);
    }
    Ok(out.into_val())
}

/// Applies a fused element-wise program to a float tensor. A rank below
/// `min_rank` is raised with leading 1s (the broadcast with a `[1]`
/// constant the program replaced).
pub(crate) fn pointwise(ctx: &mut Ctx<'_, '_>, x: &Val, ops: &[EOp], min_rank: usize) -> Result<Val> {
    let xs = x.f32()?;
    let mut shape = x.shape.clone();
    while shape.len() < min_rank {
        shape.insert(0, 1);
    }
    let mut out = ctx.pool.alloc::<f32>(&shape);
    let o = out.data();
    o.copy_from_slice(xs);
    let n = o.len();
    let op = SyncPtr::new(o);
    let body = |r: std::ops::Range<usize>| {
        // SAFETY: ranges are disjoint parts of the output.
        math::apply_ops(unsafe { op.slice(r.start, r.len()) }, ops);
    };
    if n >= (1 << 15) && ctx.par.threads() > 1 {
        ctx.par.for_ranges(n, 1 << 13, &body);
    } else {
        body(0..n);
    }
    Ok(out.into_val())
}

/// `Clip` with optional bounds (f32, i64 or i32 input).
pub(crate) fn clip(ctx: &mut Ctx<'_, '_>, x: &Val, lo: Option<f64>, hi: Option<f64>) -> Result<Val> {
    match x.dt {
        DataType::F32 => {
            let lo = lo.map_or(f32::NEG_INFINITY, |v| v as f32);
            let hi = hi.map_or(f32::INFINITY, |v| v as f32);
            pointwise(ctx, x, &[EOp::Act(Act::Clip { lo, hi })], 0)
        }
        DataType::I64 => {
            let lo = lo.map_or(i64::MIN, |v| v as i64);
            let hi = hi.map_or(i64::MAX, |v| v as i64);
            unary_map::<i64, i64>(ctx, x, DataType::I64, |v| v.max(lo).min(hi))
        }
        DataType::I32 => {
            let lo = lo.map_or(i32::MIN, |v| v as i32);
            let hi = hi.map_or(i32::MAX, |v| v as i32);
            unary_map::<i32, i32>(ctx, x, DataType::I32, |v| v.max(lo).min(hi))
        }
        dt => Err(Error::Unsupported(format!("Clip on {dt:?}"))),
    }
}

/// Element type conversion (`Cast`). Float to integer truncates toward
/// zero and saturates; anything to bool is `!= 0`.
pub(crate) fn cast(ctx: &mut Ctx<'_, '_>, x: &Val, to: DataType) -> Result<Val> {
    if x.dt == to {
        return Ok(x.clone());
    }
    macro_rules! from_ints {
        ($src:ty) => {{
            let s = x.as_slice::<$src>();
            match to {
                DataType::F32 => unary_map::<$src, f32>(ctx, x, to, |v| v as f32),
                DataType::F64 => unary_map::<$src, f64>(ctx, x, to, |v| v as f64),
                DataType::I64 => unary_map::<$src, i64>(ctx, x, to, |v| v as i64),
                DataType::I32 => unary_map::<$src, i32>(ctx, x, to, |v| v as i32),
                DataType::U8 => unary_map::<$src, u8>(ctx, x, to, |v| v as u8),
                DataType::I8 => unary_map::<$src, i8>(ctx, x, to, |v| v as i8),
                DataType::Bool => unary_map::<$src, u8>(ctx, x, to, |v| u8::from(v != (0 as $src))),
                _ => {
                    let _ = s;
                    Err(Error::Unsupported(format!("Cast {:?} -> {to:?}", x.dt)))
                }
            }
        }};
    }
    match x.dt {
        DataType::F32 => from_ints!(f32),
        DataType::F64 => from_ints!(f64),
        DataType::I64 => from_ints!(i64),
        DataType::I32 => from_ints!(i32),
        DataType::U8 | DataType::Bool => from_ints!(u8),
        DataType::I8 => from_ints!(i8),
        dt => Err(Error::Unsupported(format!("Cast from {dt:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::test_ctx;

    fn f(shape: &[usize], data: &[f32]) -> Val {
        Val::from_slice(shape, data)
    }

    #[test]
    fn broadcast_add_variants() {
        test_ctx(|ctx| {
            // [2,3] + [3]
            let a = f(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
            let b = f(&[3], &[10., 20., 30.]);
            let r = BinOp::Add.run(ctx, &a, &b).unwrap();
            assert_eq!(r.shape, vec![2, 3]);
            assert_eq!(r.as_slice::<f32>(), &[11., 22., 33., 14., 25., 36.]);
            // [2,1] - [1,3]
            let a = f(&[2, 1], &[1., 2.]);
            let b = f(&[1, 3], &[1., 2., 3.]);
            let r = BinOp::Sub.run(ctx, &a, &b).unwrap();
            assert_eq!(r.shape, vec![2, 3]);
            assert_eq!(r.as_slice::<f32>(), &[0., -1., -2., 1., 0., -1.]);
            // scalar * [2,2,2] and channel broadcast [1,2,1]
            let a = f(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
            let s = f(&[], &[2.]);
            assert_eq!(BinOp::Mul.run(ctx, &s, &a).unwrap().as_slice::<f32>(), &[2., 4., 6., 8., 10., 12., 14., 16.]);
            let c = f(&[1, 2, 1], &[1., 10.]);
            assert_eq!(BinOp::Mul.run(ctx, &a, &c).unwrap().as_slice::<f32>(), &[1., 2., 30., 40., 5., 6., 70., 80.]);
            // incompatible
            assert!(BinOp::Add.run(ctx, &f(&[2], &[1., 2.]), &f(&[3], &[1., 2., 3.])).is_err());
            // empty
            let e = BinOp::Add.run(ctx, &f(&[0, 3], &[]), &f(&[3], &[1., 2., 3.])).unwrap();
            assert_eq!(e.shape, vec![0, 3]);
        });
    }

    #[test]
    fn comparisons_where_and_cast() {
        test_ctx(|ctx| {
            let a = Val::from_slice::<i64>(&[3], &[1, -1, 5]);
            let m1 = Val::from_slice::<i64>(&[], &[-1]);
            let eq = BinOp::Equal.run(ctx, &a, &m1).unwrap();
            assert_eq!(eq.dt, DataType::Bool);
            assert_eq!(eq.bytes(), &[0, 1, 0]);
            let ones = Val::from_slice::<i64>(&[1], &[1]);
            let w = where_op(ctx, &eq, &ones, &a).unwrap();
            assert_eq!(w.as_slice::<i64>(), &[1, 1, 5]);
            let c = cast(ctx, &f(&[3], &[1.7, -1.7, 0.0]), DataType::I64).unwrap();
            assert_eq!(c.as_slice::<i64>(), &[1, -1, 0]);
            let b = cast(ctx, &f(&[3], &[1.7, -1.7, 0.0]), DataType::Bool).unwrap();
            assert_eq!(b.bytes(), &[1, 1, 0]);
            let d = BinOp::Div.run(ctx, &Val::from_slice::<i64>(&[2], &[7, -7]), &Val::scalar(2i64)).unwrap();
            assert_eq!(d.as_slice::<i64>(), &[3, -3]);
        });
    }

    #[test]
    fn pow_and_unary() {
        test_ctx(|ctx| {
            let x = f(&[3], &[-2., 0.5, 3.]);
            let p = BinOp::Pow.run(ctx, &x, &Val::scalar(2f32)).unwrap();
            assert_eq!(p.as_slice::<f32>(), &[4., 0.25, 9.]);
            let p3 = BinOp::Pow.run(ctx, &x, &Val::scalar(3i64)).unwrap();
            assert_eq!(p3.as_slice::<f32>(), &[-8., 0.125, 27.]);
            let s = UnOp::Sqrt.run(ctx, &f(&[2], &[4., 9.])).unwrap();
            assert_eq!(s.as_slice::<f32>(), &[2., 3.]);
            let e = UnOp::Erf.run(ctx, &f(&[1], &[0.0])).unwrap();
            assert_eq!(e.as_slice::<f32>(), &[0.0]);
            let c = clip(ctx, &f(&[3], &[-1., 0.5, 9.]), Some(0.0), Some(6.0)).unwrap();
            assert_eq!(c.as_slice::<f32>(), &[0., 0.5, 6.]);
        });
    }

    #[test]
    fn large_parallel_broadcast() {
        crate::par::with_pool(4, |par| {
            let mut pool = crate::tensor::Pool::default();
            let mut ctx = Ctx { pool: &mut pool, par };
            let n = 3 * 70_000;
            let a = f(&[3, 70_000], &(0..n).map(|i| i as f32).collect::<Vec<_>>());
            let b = f(&[3, 1], &[1., 2., 3.]);
            let r = BinOp::Mul.run(&mut ctx, &a, &b).unwrap();
            let r = r.as_slice::<f32>();
            assert_eq!(r[69_999], 69_999.0);
            assert_eq!(r[70_000], 140_000.0);
            assert_eq!(r[n - 1], (n - 1) as f32 * 3.0);
        });
    }
}
