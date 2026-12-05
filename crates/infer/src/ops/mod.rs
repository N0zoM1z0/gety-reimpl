//! Operator registry: attribute parsing (opset aware), the [`Op`] enum the
//! planner rewrites, and dispatch to the implementations.

pub(crate) mod conv;
pub(crate) mod elementwise;
pub(crate) mod matmul;
pub(crate) mod pool;
pub(crate) mod quant;
pub(crate) mod reduce;
pub(crate) mod resize;
pub(crate) mod shape;

use std::sync::Arc;

use crate::error::{Error, Result, shape_err};
use crate::kernels::igemm::PackedBi;
use crate::kernels::math::{Act, EOp};
use crate::par::Par;
use crate::tensor::{DataType, Pool, Val};
use conv::{AutoPad, ConvOp, ConvTransposeOp, Window};
use elementwise::{BinOp, UnOp};
use matmul::{GemmOp, MatMulOp};
use pool::{PoolKind, PoolOp};
use quant::QLinear;
use reduce::ReduceKind;
use resize::ResizeOp;

/// Per-run execution context handed to operators.
pub(crate) struct Ctx<'a, 'p> {
    pub pool: &'a mut Pool,
    pub par: &'a Par<'p>,
}

/// A decoded node attribute.
#[derive(Clone, Debug)]
pub(crate) enum Attr {
    Float(f32),
    Int(i64),
    Str(String),
    Tensor(Val),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Other,
}

/// A node's attributes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Attrs(pub Vec<(String, Attr)>);

impl Attrs {
    fn get(&self, name: &str) -> Option<&Attr> {
        self.0.iter().find(|(n, _)| n == name).map(|(_, a)| a)
    }

    pub fn has(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    pub fn int(&self, name: &str, default: i64) -> Result<i64> {
        match self.get(name) {
            None => Ok(default),
            Some(Attr::Int(v)) => Ok(*v),
            Some(a) => Err(Error::Graph(format!("attribute {name} should be an int, got {a:?}"))),
        }
    }

    pub fn float(&self, name: &str, default: f32) -> Result<f32> {
        match self.get(name) {
            None => Ok(default),
            Some(Attr::Float(v)) => Ok(*v),
            Some(Attr::Int(v)) => Ok(*v as f32),
            Some(a) => Err(Error::Graph(format!("attribute {name} should be a float, got {a:?}"))),
        }
    }

    pub fn string(&self, name: &str, default: &str) -> Result<String> {
        match self.get(name) {
            None => Ok(default.to_string()),
            Some(Attr::Str(v)) => Ok(v.clone()),
            Some(a) => Err(Error::Graph(format!("attribute {name} should be a string, got {a:?}"))),
        }
    }

    pub fn ints(&self, name: &str) -> Result<Option<Vec<i64>>> {
        match self.get(name) {
            None => Ok(None),
            Some(Attr::Ints(v)) => Ok(Some(v.clone())),
            Some(Attr::Int(v)) => Ok(Some(vec![*v])),
            Some(a) => Err(Error::Graph(format!("attribute {name} should be ints, got {a:?}"))),
        }
    }

    pub fn floats(&self, name: &str) -> Result<Option<Vec<f32>>> {
        match self.get(name) {
            None => Ok(None),
            Some(Attr::Floats(v)) => Ok(Some(v.clone())),
            Some(a) => Err(Error::Graph(format!("attribute {name} should be floats, got {a:?}"))),
        }
    }

    pub fn tensor(&self, name: &str) -> Option<&Val> {
        match self.get(name) {
            Some(Attr::Tensor(v)) => Some(v),
            _ => None,
        }
    }
}

/// `(starts, ends, axes)` of an opset < 10 `Slice`.
pub(crate) type SliceAttrs = (Vec<i64>, Vec<i64>, Option<Vec<i64>>);

/// An executable operator with its parameters.
pub(crate) enum Op {
    Identity,
    Binary(BinOp),
    Unary(UnOp),
    /// Fused element-wise program; outputs have at least `min_rank` dims.
    Pointwise { ops: Vec<EOp>, min_rank: usize },
    Clip { lo: Option<f32>, hi: Option<f32> },
    Cast(DataType),
    Where,
    Shape { start: i64, end: Option<i64> },
    Size,
    Reshape { allowzero: bool },
    Flatten { axis: i64 },
    Squeeze { axes: Option<Vec<i64>> },
    Unsqueeze { axes: Option<Vec<i64>> },
    Transpose { perm: Option<Vec<i64>> },
    Concat { axis: i64 },
    /// Opset < 10 carries starts/ends/axes as attributes.
    Slice { attrs: Option<SliceAttrs> },
    Gather { axis: i64 },
    Expand,
    ConstantOfShape { value: Val },
    Split { axis: i64, split: Option<Vec<i64>> },
    Pad { pads: Option<Vec<i64>>, value: f32 },
    Reduce { kind: ReduceKind, axes: Option<Vec<i64>>, keepdims: bool, noop_empty: bool },
    Softmax { axis: i64, legacy: bool, log: bool },
    /// `Softmax([Div(x, div) →] Add(·, mask))` fused by the planner; inputs
    /// `[x, mask]`.
    MaskedSoftmax { axis: i64, legacy: bool, div: Option<f32> },
    LayerNorm { axis: i64, eps: f32, gamma: Option<Vec<f32>>, beta: Option<Vec<f32>> },
    BatchNorm { eps: f32, coef: Option<(Vec<f32>, Vec<f32>)> },
    MatMul(MatMulOp),
    Gemm(GemmOp),
    Conv(ConvOp),
    ConvTranspose(ConvTransposeOp),
    Pool(PoolOp),
    GlobalPool { max: bool },
    Resize(ResizeOp),
    /// `Upsample` (opset 7 carries the scales as an attribute).
    Upsample { op: ResizeOp, scales: Option<Vec<f32>> },
    DynamicQuantizeLinear,
    DequantizeLinear { axis: i64 },
    QuantizeLinear { axis: i64 },
    MatMulInteger { packed: Option<Arc<PackedBi>> },
    QLinear(QLinear),
}

impl Op {
    /// A single activation.
    pub fn act(a: Act) -> Op {
        Op::Pointwise { ops: vec![EOp::Act(a)], min_rank: 0 }
    }

    /// Builds an operator from an ONNX node (default domain).
    pub fn build(op_type: &str, a: &Attrs, opset: i64) -> Result<Op> {
        if let Some(b) = BinOp::from_name(op_type) {
            return Ok(Op::Binary(b));
        }
        if let Some(u) = UnOp::from_name(op_type) {
            return Ok(Op::Unary(u));
        }
        if let Some(kind) = ReduceKind::from_name(op_type) {
            // Axes moved from attribute to input in opset 13 (ReduceSum) and
            // 18 (the others).
            return Ok(Op::Reduce {
                kind,
                axes: a.ints("axes")?,
                keepdims: a.int("keepdims", 1)? != 0,
                noop_empty: a.int("noop_with_empty_axes", 0)? != 0,
            });
        }
        let window = |a: &Attrs| -> Result<Window> {
            let kernel = a.ints("kernel_shape")?.ok_or_else(|| Error::Graph("missing kernel_shape".into()))?;
            Window::new(
                &kernel,
                a.ints("strides")?.as_deref(),
                a.ints("dilations")?.as_deref(),
                a.ints("pads")?.as_deref(),
                AutoPad::parse(&a.string("auto_pad", "NOTSET")?)?,
            )
        };
        Ok(match op_type {
            "Identity" | "Dropout" => Op::Identity,
            "Mod" => Op::Binary(BinOp::Mod { fmod: a.int("fmod", 0)? != 0 }),
            "Relu" => Op::act(Act::Relu),
            "Sigmoid" => Op::act(Act::Sigmoid),
            "HardSigmoid" => Op::act(Act::HardSigmoid { alpha: a.float("alpha", 0.2)?, beta: a.float("beta", 0.5)? }),
            "HardSwish" => Op::act(Act::HardSigmoidMul { alpha: 1.0 / 6.0, beta: 0.5 }),
            "Clip" => Op::Clip {
                lo: if a.has("min") { Some(a.float("min", 0.0)?) } else { None },
                hi: if a.has("max") { Some(a.float("max", 0.0)?) } else { None },
            },
            "Cast" => {
                let to = a.int("to", 0)?;
                Op::Cast(DataType::from_onnx(to as i32).ok_or_else(|| Error::Unsupported(format!("Cast to type {to}")))?)
            }
            "Where" => Op::Where,
            "Shape" => Op::Shape { start: a.int("start", 0)?, end: if a.has("end") { Some(a.int("end", 0)?) } else { None } },
            "Size" => Op::Size,
            "Reshape" => Op::Reshape { allowzero: a.int("allowzero", 0)? != 0 },
            "Flatten" => Op::Flatten { axis: a.int("axis", 1)? },
            "Squeeze" => Op::Squeeze { axes: a.ints("axes")? },
            "Unsqueeze" => Op::Unsqueeze { axes: a.ints("axes")? },
            "Transpose" => Op::Transpose { perm: a.ints("perm")? },
            "Concat" => Op::Concat { axis: a.int("axis", 0)? },
            "Slice" => Op::Slice {
                attrs: if opset < 10 {
                    let s = a.ints("starts")?.ok_or_else(|| Error::Graph("Slice: missing starts".into()))?;
                    let e = a.ints("ends")?.ok_or_else(|| Error::Graph("Slice: missing ends".into()))?;
                    Some((s, e, a.ints("axes")?))
                } else {
                    None
                },
            },
            "Gather" => Op::Gather { axis: a.int("axis", 0)? },
            "Expand" => Op::Expand,
            "ConstantOfShape" => Op::ConstantOfShape {
                value: a.tensor("value").cloned().unwrap_or_else(|| Val::from_slice::<f32>(&[1], &[0.0])),
            },
            "Split" => Op::Split { axis: a.int("axis", 0)?, split: a.ints("split")? },
            "Pad" => {
                let mode = a.string("mode", "constant")?;
                if mode != "constant" {
                    return Err(Error::Unsupported(format!("Pad mode {mode}")));
                }
                Op::Pad { pads: a.ints("pads")?, value: a.float("value", 0.0)? }
            }
            "Softmax" | "LogSoftmax" => Op::Softmax {
                axis: a.int("axis", if opset < 13 { 1 } else { -1 })?,
                legacy: opset < 13,
                log: op_type == "LogSoftmax",
            },
            "LayerNormalization" => {
                if a.int("stash_type", 1)? != 1 {
                    return Err(Error::Unsupported("LayerNormalization stash_type".into()));
                }
                Op::LayerNorm { axis: a.int("axis", -1)?, eps: a.float("epsilon", 1e-5)?, gamma: None, beta: None }
            }
            "BatchNormalization" => {
                if a.int("training_mode", 0)? != 0 {
                    return Err(Error::Unsupported("BatchNormalization training mode".into()));
                }
                Op::BatchNorm { eps: a.float("epsilon", 1e-5)?, coef: None }
            }
            "MatMul" => Op::MatMul(MatMulOp::default()),
            "Gemm" => Op::Gemm(GemmOp {
                alpha: a.float("alpha", 1.0)?,
                beta: a.float("beta", 1.0)?,
                trans_a: a.int("transA", 0)? != 0,
                trans_b: a.int("transB", 0)? != 0,
                packed_b: None,
                post: Vec::new(),
            }),
            "Conv" => Op::Conv(ConvOp {
                win: window(a)?,
                group: a.int("group", 1)?.max(1) as usize,
                w_shape: None,
                weights: None,
                bias: None,
                post: Vec::new(),
            }),
            "ConvTranspose" => {
                let op = a.ints("output_padding")?.unwrap_or_default();
                let output_padding = match op[..] {
                    [] => [0, 0],
                    [w] => [0, w as usize],
                    [h, w] => [h as usize, w as usize],
                    _ => return Err(Error::Unsupported("3-D ConvTranspose".into())),
                };
                Op::ConvTranspose(ConvTransposeOp {
                    win: window(a)?,
                    group: a.int("group", 1)?.max(1) as usize,
                    output_padding,
                    output_shape: a.ints("output_shape")?.map(|v| v.iter().map(|&d| d as usize).collect()),
                    w_shape: None,
                    weights: None,
                    bias: None,
                    post: Vec::new(),
                })
            }
            "MaxPool" | "AveragePool" => {
                if op_type == "MaxPool" && a.int("storage_order", 0)? != 0 {
                    return Err(Error::Unsupported("MaxPool storage_order".into()));
                }
                Op::Pool(PoolOp {
                    kind: if op_type == "MaxPool" {
                        PoolKind::Max
                    } else {
                        PoolKind::Avg { count_include_pad: a.int("count_include_pad", 0)? != 0 }
                    },
                    win: window(a)?,
                    ceil_mode: a.int("ceil_mode", 0)? != 0,
                })
            }
            "GlobalAveragePool" => Op::GlobalPool { max: false },
            "GlobalMaxPool" => Op::GlobalPool { max: true },
            "Resize" => {
                if opset < 11 {
                    Op::Resize(ResizeOp::parse(&a.string("mode", "nearest")?, "asymmetric", "floor")?)
                } else {
                    if a.int("antialias", 0)? != 0 || a.has("axes") {
                        return Err(Error::Unsupported("Resize antialias/axes".into()));
                    }
                    let mode = a.string("mode", "nearest")?;
                    Op::Resize(ResizeOp::parse(
                        &mode,
                        &a.string("coordinate_transformation_mode", "half_pixel")?,
                        &a.string("nearest_mode", "round_prefer_floor")?,
                    )?)
                }
            }
            "Upsample" => Op::Upsample {
                op: ResizeOp::parse(&a.string("mode", "nearest")?, "asymmetric", "floor")?,
                scales: a.floats("scales")?,
            },
            "DynamicQuantizeLinear" => Op::DynamicQuantizeLinear,
            "DequantizeLinear" => Op::DequantizeLinear { axis: a.int("axis", 1)? },
            "QuantizeLinear" => Op::QuantizeLinear { axis: a.int("axis", 1)? },
            "MatMulInteger" => Op::MatMulInteger { packed: None },
            other => return Err(Error::Unsupported(format!("operator {other}"))),
        })
    }

    /// Short name used in profiles and errors.
    pub fn name(&self) -> &'static str {
        match self {
            Op::Identity => "Identity",
            Op::Binary(_) => "Binary",
            Op::Unary(_) => "Unary",
            Op::Pointwise { .. } => "Pointwise",
            Op::Clip { .. } => "Clip",
            Op::Cast(_) => "Cast",
            Op::Where => "Where",
            Op::Shape { .. } => "Shape",
            Op::Size => "Size",
            Op::Reshape { .. } => "Reshape",
            Op::Flatten { .. } => "Flatten",
            Op::Squeeze { .. } => "Squeeze",
            Op::Unsqueeze { .. } => "Unsqueeze",
            Op::Transpose { .. } => "Transpose",
            Op::Concat { .. } => "Concat",
            Op::Slice { .. } => "Slice",
            Op::Gather { .. } => "Gather",
            Op::Expand => "Expand",
            Op::ConstantOfShape { .. } => "ConstantOfShape",
            Op::Split { .. } => "Split",
            Op::Pad { .. } => "Pad",
            Op::Reduce { .. } => "Reduce",
            Op::Softmax { .. } => "Softmax",
            Op::MaskedSoftmax { .. } => "MaskedSoftmax",
            Op::LayerNorm { .. } => "LayerNorm",
            Op::BatchNorm { .. } => "BatchNorm",
            Op::MatMul(_) => "MatMul",
            Op::Gemm(_) => "Gemm",
            Op::Conv(_) => "Conv",
            Op::ConvTranspose(_) => "ConvTranspose",
            Op::Pool(_) => "Pool",
            Op::GlobalPool { .. } => "GlobalPool",
            Op::Resize(_) | Op::Upsample { .. } => "Resize",
            Op::DynamicQuantizeLinear => "DynamicQuantizeLinear",
            Op::DequantizeLinear { .. } => "DequantizeLinear",
            Op::QuantizeLinear { .. } => "QuantizeLinear",
            Op::MatMulInteger { .. } => "MatMulInteger",
            Op::QLinear(_) => "QLinear",
        }
    }

    /// Executes the operator.
    pub fn run(&self, ctx: &mut Ctx<'_, '_>, ins: &[Option<&Val>], n_out: usize) -> Result<Vec<Val>> {
        let x = |i: usize| -> Result<&Val> {
            ins.get(i).copied().flatten().ok_or_else(|| shape_err!("{}: missing input {i}", self.name()))
        };
        let opt = |i: usize| -> Option<&Val> { ins.get(i).copied().flatten() };
        let ints_in = |i: usize| -> Result<Option<Vec<i64>>> { opt(i).map(Val::to_i64_vec).transpose() };
        let one = |v: Val| Ok(vec![v]);
        match self {
            Op::Identity => one(x(0)?.clone()),
            Op::Binary(b) => {
                // Variadic Sum/Max/Min fold left.
                let mut acc = b.run(ctx, x(0)?, x(1)?)?;
                for i in 2..ins.len() {
                    acc = b.run(ctx, &acc, x(i)?)?;
                }
                one(acc)
            }
            Op::Unary(u) => one(u.run(ctx, x(0)?)?),
            Op::Pointwise { ops, min_rank } => one(elementwise::pointwise(ctx, x(0)?, ops, *min_rank)?),
            Op::Clip { lo, hi } => {
                let scalar = |i: usize| -> Result<Option<f64>> {
                    match opt(i) {
                        Some(v) => Ok(v.to_f64_vec()?.first().copied()),
                        None => Ok(None),
                    }
                };
                let lo = scalar(1)?.or(lo.map(f64::from));
                let hi = scalar(2)?.or(hi.map(f64::from));
                one(elementwise::clip(ctx, x(0)?, lo, hi)?)
            }
            Op::Cast(to) => one(elementwise::cast(ctx, x(0)?, *to)?),
            Op::Where => one(elementwise::where_op(ctx, x(0)?, x(1)?, x(2)?)?),
            Op::Shape { start, end } => one(shape::shape_op(x(0)?, *start, *end)),
            Op::Size => one(Val::scalar(x(0)?.numel() as i64)),
            Op::Reshape { allowzero } => {
                let v = x(0)?;
                let t = x(1)?.to_i64_vec()?;
                one(v.reshaped(shape::reshape_shape(&v.shape, &t, *allowzero)?))
            }
            Op::Flatten { axis } => {
                let v = x(0)?;
                let ax = if *axis < 0 { *axis + v.rank() as i64 } else { *axis };
                if ax < 0 || ax as usize > v.rank() {
                    return Err(shape_err!("Flatten: axis {axis} out of range"));
                }
                let outer: usize = v.shape[..ax as usize].iter().product();
                one(v.reshaped(vec![outer, v.numel() / outer.max(1)]))
            }
            Op::Squeeze { axes } => {
                let v = x(0)?;
                let axes = match axes {
                    Some(a) => Some(a.clone()),
                    None => ints_in(1)?,
                };
                one(v.reshaped(shape::squeeze_shape(&v.shape, axes.as_deref())?))
            }
            Op::Unsqueeze { axes } => {
                let v = x(0)?;
                let axes = match axes {
                    Some(a) => a.clone(),
                    None => x(1)?.to_i64_vec()?,
                };
                one(v.reshaped(shape::unsqueeze_shape(&v.shape, &axes)?))
            }
            Op::Transpose { perm } => one(shape::transpose(ctx, x(0)?, perm.as_deref())?),
            Op::Concat { axis } => {
                let vs: Vec<&Val> = ins.iter().copied().flatten().collect();
                one(shape::concat(ctx, &vs, *axis)?)
            }
            Op::Slice { attrs } => {
                let v = x(0)?;
                match attrs {
                    Some((s, e, a)) => one(shape::slice(ctx, v, s, e, a.as_deref(), None)?),
                    None => {
                        let s = x(1)?.to_i64_vec()?;
                        let e = x(2)?.to_i64_vec()?;
                        let a = ints_in(3)?;
                        let st = ints_in(4)?;
                        one(shape::slice(ctx, v, &s, &e, a.as_deref(), st.as_deref())?)
                    }
                }
            }
            Op::Gather { axis } => one(shape::gather(ctx, x(0)?, x(1)?, *axis)?),
            Op::Expand => one(shape::expand(ctx, x(0)?, &x(1)?.to_i64_vec()?)?),
            Op::ConstantOfShape { value } => one(shape::constant_of_shape(ctx, &x(0)?.to_i64_vec()?, value)?),
            Op::Split { axis, split } => {
                let sizes = match split {
                    Some(s) => Some(s.clone()),
                    None => ints_in(1)?,
                };
                shape::split(ctx, x(0)?, *axis, sizes.as_deref(), n_out)
            }
            Op::Pad { pads, value } => {
                let pads = match pads {
                    Some(p) => p.clone(),
                    None => x(1)?.to_i64_vec()?,
                };
                let value = match opt(2) {
                    Some(v) => v.to_f64_vec()?.first().copied().unwrap_or(0.0) as f32,
                    None => *value,
                };
                if opt(3).is_some() {
                    return Err(Error::Unsupported("Pad with axes".into()));
                }
                one(shape::pad_constant(ctx, x(0)?, &pads, value)?)
            }
            Op::Reduce { kind, axes, keepdims, noop_empty } => {
                let axes = match axes {
                    Some(a) => Some(a.clone()),
                    None => ints_in(1)?,
                };
                one(reduce::reduce(ctx, x(0)?, *kind, axes.as_deref(), *keepdims, *noop_empty)?)
            }
            Op::Softmax { axis, legacy, log } => one(reduce::softmax(ctx, x(0)?, *axis, *legacy, *log)?),
            Op::MaskedSoftmax { axis, legacy, div } => {
                let (s, m) = (x(0)?, x(1)?);
                if let Some(v) = reduce::masked_softmax(ctx, s, m, *div, *axis)? {
                    return one(v);
                }
                // Shapes the fused kernel does not cover: run the nodes.
                let scaled = match div {
                    Some(c) => BinOp::Div.run(ctx, s, &Val::scalar(*c))?,
                    None => s.clone(),
                };
                let biased = BinOp::Add.run(ctx, &scaled, m)?;
                one(reduce::softmax(ctx, &biased, *axis, *legacy, false)?)
            }
            Op::LayerNorm { axis, eps, gamma, beta } => {
                let v = x(0)?;
                let n: usize = {
                    let ax = crate::tensor::norm_axis(*axis, v.rank())?;
                    v.shape[ax..].iter().product()
                };
                let expand = |t: &Val| -> Result<Vec<f32>> {
                    let d = t.f32()?;
                    if d.len() == n {
                        Ok(d.to_vec())
                    } else if d.len() == 1 {
                        Ok(vec![d[0]; n])
                    } else {
                        Err(shape_err!("LayerNormalization: scale of {} for {n}", d.len()))
                    }
                };
                let g_rt;
                let g = match gamma {
                    Some(g) => Some(g.as_slice()),
                    None => match opt(1) {
                        Some(t) => {
                            g_rt = expand(t)?;
                            Some(g_rt.as_slice())
                        }
                        None => None,
                    },
                };
                let b_rt;
                let b = match beta {
                    Some(b) => Some(b.as_slice()),
                    None => match opt(2) {
                        Some(t) => {
                            b_rt = expand(t)?;
                            Some(b_rt.as_slice())
                        }
                        None => None,
                    },
                };
                let y = reduce::layer_norm(ctx, v, *axis, *eps, g, b)?;
                if n_out > 1 {
                    return Err(Error::Unsupported("LayerNormalization mean/inv_std_dev outputs".into()));
                }
                one(y)
            }
            Op::BatchNorm { eps, coef } => {
                let own;
                let (a, b) = match coef {
                    Some((a, b)) => (a, b),
                    None => {
                        own = batch_norm_coefficients(x(1)?, x(2)?, x(3)?, x(4)?, *eps)?;
                        (&own.0, &own.1)
                    }
                };
                one(reduce::channel_affine(ctx, x(0)?, a, b)?)
            }
            Op::MatMul(m) => one(m.run(ctx, x(0)?, opt(1))?),
            Op::Gemm(g) => one(g.run(ctx, x(0)?, if g.packed_b.is_some() { x(0)? } else { x(1)? }, opt(2))?),
            Op::Conv(c) => one(c.run(ctx, x(0)?, opt(1), opt(2))?),
            Op::ConvTranspose(c) => one(c.run(ctx, x(0)?, opt(1), opt(2))?),
            Op::Pool(p) => one(p.run(ctx, x(0)?)?),
            Op::GlobalPool { max } => one(pool::global_pool(ctx, x(0)?, *max)?),
            Op::Resize(r) => {
                // Opset 10: (X, scales); 11+: (X, roi, scales, sizes).
                let (scales, sizes) = if ins.len() == 2 { (opt(1), None) } else { (opt(2), opt(3)) };
                let sc = scales.map(|s| s.f32().map(<[f32]>::to_vec)).transpose()?;
                let sz = sizes.map(Val::to_i64_vec).transpose()?;
                one(r.run(ctx, x(0)?, sc.as_deref(), sz.as_deref())?)
            }
            Op::Upsample { op, scales } => {
                let sc = match scales {
                    Some(s) => s.clone(),
                    None => x(1)?.f32()?.to_vec(),
                };
                one(op.run(ctx, x(0)?, Some(&sc), None)?)
            }
            Op::DynamicQuantizeLinear => quant::dynamic_quantize_linear(ctx, x(0)?),
            Op::DequantizeLinear { axis } => one(quant::dequantize_linear(ctx, x(0)?, x(1)?, opt(2), *axis)?),
            Op::QuantizeLinear { axis } => one(quant::quantize_linear(ctx, x(0)?, x(1)?, opt(2), *axis)?),
            Op::MatMulInteger { packed } => {
                let b = if packed.is_some() { x(0)? } else { x(1)? };
                one(quant::matmul_integer(ctx, x(0)?, b, opt(2), opt(3), packed.as_ref())?)
            }
            Op::QLinear(q) => one(q.run(ctx, x(0)?, opt(1), x(2)?)?),
        }
    }
}

/// `a = scale / sqrt(var + eps)`, `b = bias - mean * a`.
pub(crate) fn batch_norm_coefficients(scale: &Val, bias: &Val, mean: &Val, var: &Val, eps: f32) -> Result<(Vec<f32>, Vec<f32>)> {
    let (s, b, m, v) = (scale.f32()?, bias.f32()?, mean.f32()?, var.f32()?);
    if s.len() != b.len() || s.len() != m.len() || s.len() != v.len() {
        return Err(shape_err!("BatchNormalization parameter sizes differ"));
    }
    let a: Vec<f32> = s.iter().zip(v).map(|(&s, &v)| s / (v + eps).sqrt()).collect();
    let bb = b.iter().zip(m).zip(&a).map(|((&b, &m), &a)| b - m * a).collect();
    Ok((a, bb))
}

/// Runs `f` with a single-threaded context (tests).
#[cfg(test)]
pub(crate) fn test_ctx(f: impl FnOnce(&mut Ctx<'_, '_>)) {
    let mut pool = Pool::default();
    let par = Par::serial();
    let mut ctx = Ctx { pool: &mut pool, par: &par };
    f(&mut ctx);
}
