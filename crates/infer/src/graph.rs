//! Graph planning: ONNX graph → linear execution plan.
//!
//! 1. Values get dense ids; initializers and `Constant` nodes become
//!    constants; nodes are sorted topologically (Kahn).
//! 2. Constant folding: every node whose inputs are all constant is run once
//!    at load (this removes most of the shape arithmetic around fixed
//!    weights and the `Constant → Cast/Unsqueeze/Concat` chains).
//! 3. Rewrites that keep ONNX semantics but run fewer, fused kernels:
//!    dynamic-quantised linear layers (`MatMulInteger → Cast → Mul [→ Add]`),
//!    exact GELU (`Div → Erf → Add → Mul → Mul`), decomposed LayerNorm,
//!    HardSwish/Swish/x·HardSigmoid chains, `Mul(x, 1)` removal,
//!    BatchNorm folded into the preceding Conv, bias `Add` into MatMul and
//!    activations into the producing GEMM/conv epilogue.
//! 4. Constant weights are packed for the GEMM kernels (the originals are
//!    dropped unless still referenced).
//! 5. Dead nodes are removed and, for every step, the values whose last use
//!    it is are recorded so the executor can recycle their buffers.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::kernels::math::{Act, EOp};
use crate::kernels::sgemm::{MatRef, PackedB};
use crate::ops::elementwise::{BinOp, UnOp};
use crate::ops::quant::{QLinear, pack_b};
use crate::ops::reduce::ReduceKind;
use crate::ops::{Ctx, Op, batch_norm_coefficients};
use crate::par::Par;
use crate::tensor::{DataType, Pool, Val};

/// A node during planning.
pub(crate) struct Node {
    pub op: Op,
    /// Human-readable `op_type 'name'` for errors and profiles.
    pub label: String,
    pub inputs: Vec<Option<usize>>,
    pub outputs: Vec<Option<usize>>,
}

/// One executable step of the plan.
pub(crate) struct Step {
    pub op: Op,
    pub label: String,
    pub inputs: Vec<Option<usize>>,
    pub outputs: Vec<Option<usize>>,
    /// Values whose last use is this step.
    pub free: Vec<usize>,
}

/// The executable plan.
pub(crate) struct Plan {
    pub n_values: usize,
    pub names: Vec<String>,
    pub consts: Vec<(usize, Val)>,
    pub inputs: Vec<(String, usize)>,
    pub outputs: Vec<(String, usize)>,
    pub steps: Vec<Step>,
}

/// Mutable graph used by the planning passes.
pub(crate) struct Graph {
    pub names: Vec<String>,
    ids: HashMap<String, usize>,
    pub consts: HashMap<usize, Val>,
    pub nodes: Vec<Option<Node>>,
    pub inputs: Vec<(String, usize)>,
    pub outputs: Vec<(String, usize)>,
    // Derived maps (rebuilt by `index`).
    consumers: HashMap<usize, Vec<usize>>,
    producers: HashMap<usize, usize>,
    output_set: HashSet<usize>,
}

impl Graph {
    pub fn new() -> Self {
        Self {
            names: Vec::new(),
            ids: HashMap::new(),
            consts: HashMap::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            consumers: HashMap::new(),
            producers: HashMap::new(),
            output_set: HashSet::new(),
        }
    }

    /// Id of a named value (created on first use). Empty names are absent
    /// optional inputs.
    pub fn id(&mut self, name: &str) -> Option<usize> {
        if name.is_empty() {
            return None;
        }
        if let Some(&i) = self.ids.get(name) {
            return Some(i);
        }
        let i = self.names.len();
        self.names.push(name.to_string());
        self.ids.insert(name.to_string(), i);
        Some(i)
    }

    /// Makes every graph output computed by `Softmax` over its last axis
    /// (per the declared output rank) the softmax's input instead and
    /// removes the softmax; returns the names of those outputs.
    pub fn skip_output_softmax(&mut self, declared: &[crate::model::ValueInfo]) -> Vec<String> {
        let mut skipped = Vec::new();
        for k in 0..self.outputs.len() {
            let (name, id) = self.outputs[k].clone();
            let rank = declared.iter().find(|v| v.name == name).and_then(|v| v.shape.as_ref()).map(Vec::len);
            let Some(i) = self.nodes.iter().position(|n| n.as_ref().is_some_and(|n| n.outputs.first() == Some(&Some(id)))) else { continue };
            let node = self.nodes[i].as_ref().expect("found above");
            let Op::Softmax { axis, log: false, .. } = node.op else { continue };
            let last = axis == -1 || rank.is_some_and(|r| r > 0 && axis == r as i64 - 1);
            let Some(Some(input)) = node.inputs.first().copied() else { continue };
            let used_elsewhere = self.outputs.iter().enumerate().any(|(j, o)| j != k && o.1 == id)
                || self.nodes.iter().flatten().any(|n| n.inputs.contains(&Some(id)));
            if !last || used_elsewhere {
                continue;
            }
            self.outputs[k].1 = input;
            self.nodes[i] = None;
            skipped.push(name);
        }
        skipped
    }

    /// Sorts nodes topologically and checks that every input is defined.
    pub fn toposort(&mut self) -> Result<()> {
        let nodes: Vec<Node> = self.nodes.drain(..).flatten().collect();
        let mut producer: HashMap<usize, usize> = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            for &o in n.outputs.iter().flatten() {
                if producer.insert(o, i).is_some() || self.consts.contains_key(&o) {
                    return Err(Error::Graph(format!("value {} is defined twice", self.names[o])));
                }
            }
        }
        let available: HashSet<usize> = self.consts.keys().copied().chain(self.inputs.iter().map(|&(_, i)| i)).collect();
        let mut indeg = vec![0usize; nodes.len()];
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            for &v in n.inputs.iter().flatten() {
                if let Some(&p) = producer.get(&v) {
                    indeg[i] += 1;
                    users[p].push(i);
                } else if !available.contains(&v) {
                    return Err(Error::Graph(format!("{} uses undefined value {}", n.label, self.names[v])));
                }
            }
        }
        // Kahn's algorithm, preferring the original order.
        let mut ready: VecDeque<usize> = (0..nodes.len()).filter(|&i| indeg[i] == 0).collect();
        let mut order = Vec::with_capacity(nodes.len());
        while let Some(i) = ready.pop_front() {
            order.push(i);
            for &u in &users[i] {
                indeg[u] -= 1;
                if indeg[u] == 0 {
                    ready.push_back(u);
                }
            }
        }
        if order.len() != nodes.len() {
            return Err(Error::Graph("the graph has a cycle".into()));
        }
        let mut slots: Vec<Option<Node>> = nodes.into_iter().map(Some).collect();
        self.nodes = order.into_iter().map(|i| slots[i].take()).collect();
        for &(ref name, o) in &self.outputs {
            if !producer.contains_key(&o) && !available.contains(&o) {
                return Err(Error::Graph(format!("graph output {name} is never produced")));
            }
        }
        Ok(())
    }

    fn index(&mut self) {
        self.consumers.clear();
        self.producers.clear();
        for (i, n) in self.nodes.iter().enumerate() {
            if let Some(n) = n {
                for &v in n.inputs.iter().flatten() {
                    self.consumers.entry(v).or_default().push(i);
                }
                for &o in n.outputs.iter().flatten() {
                    self.producers.insert(o, i);
                }
            }
        }
        self.output_set = self.outputs.iter().map(|&(_, v)| v).collect();
    }

    /// The node consuming `v` if it is the only consumer and `v` is not a
    /// graph output.
    fn sole_consumer(&self, v: usize) -> Option<usize> {
        if self.output_set.contains(&v) {
            return None;
        }
        match self.consumers.get(&v).map(Vec::as_slice) {
            Some([c]) => Some(*c),
            _ => None,
        }
    }

    fn uses(&self, v: usize) -> usize {
        self.consumers.get(&v).map_or(0, Vec::len) + usize::from(self.output_set.contains(&v))
    }

    fn node(&self, i: usize) -> &Node {
        self.nodes[i].as_ref().expect("live node")
    }

    fn out0(&self, i: usize) -> Option<usize> {
        self.node(i).outputs.first().copied().flatten()
    }

    fn const_scalar(&self, v: Option<usize>) -> Option<f32> {
        let c = self.consts.get(&v?)?;
        (c.dt == DataType::F32 && c.numel() == 1).then(|| c.as_slice::<f32>()[0])
    }

    /// For a binary node with inputs `(p, q)` where one side is `v`, the
    /// other side.
    fn other_input(&self, i: usize, v: usize) -> Option<usize> {
        match self.node(i).inputs[..] {
            [Some(a), Some(b)] if a == v => Some(b),
            [Some(a), Some(b)] if b == v => Some(a),
            _ => None,
        }
    }

    fn is_binary(&self, i: usize, op: BinOp) -> bool {
        matches!(self.node(i).op, Op::Binary(b) if b == op) && self.node(i).inputs.len() == 2
    }

    /// Replaces node `last` by `op(inputs) -> last's outputs` and removes
    /// the nodes in `drop`.
    fn replace(&mut self, last: usize, op: Op, inputs: Vec<Option<usize>>, drop: &[usize]) {
        for &d in drop {
            if d != last {
                self.nodes[d] = None;
            }
        }
        let n = self.nodes[last].as_mut().expect("live node");
        n.op = op;
        n.inputs = inputs;
    }

    /// Runs every node whose inputs are all constant.
    pub fn fold_constants(&mut self) -> Result<()> {
        let mut pool = Pool::default();
        let par = Par::serial();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            if n.inputs.iter().flatten().any(|v| !self.consts.contains_key(v)) {
                continue;
            }
            let ins: Vec<Option<&Val>> = n.inputs.iter().map(|o| o.map(|v| &self.consts[&v])).collect();
            let mut ctx = Ctx { pool: &mut pool, par: &par };
            let outs = n.op.run(&mut ctx, &ins, n.outputs.len()).map_err(|e| Error::Graph(format!("{}: {e}", n.label)))?;
            if outs.iter().map(|v| v.bytes().len()).sum::<usize>() > (64 << 20) {
                continue;
            }
            let n = self.nodes[i].take().expect("live node");
            for (o, v) in n.outputs.iter().zip(outs) {
                if let Some(o) = o {
                    self.consts.insert(*o, v);
                }
            }
        }
        Ok(())
    }

    /// Applies all fusions.
    pub fn fuse(&mut self, par: &Par<'_>) -> Result<()> {
        self.remove_identities();
        self.fuse_qlinear(par)?;
        self.fuse_gelu();
        self.fuse_layer_norm();
        self.fuse_masked_softmax();
        self.fuse_activation_chains();
        self.scalar_ops_to_pointwise();
        self.merge_pointwise();
        self.fold_batch_norm()?;
        self.fuse_conv_bias();
        self.fold_affine_into_conv();
        self.fuse_matmul_bias();
        self.fuse_pointwise_into_producer();
        Ok(())
    }

    /// Drops `Identity` nodes and `Mul(x, 1)` with a scalar 1, renaming
    /// their output to the input.
    fn remove_identities(&mut self) {
        self.index();
        let mut rename: HashMap<usize, usize> = HashMap::new();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            let (src, dst) = match (&n.op, &n.inputs[..], &n.outputs[..]) {
                (Op::Identity, [Some(x)], [Some(y)]) => (*x, *y),
                (Op::Binary(BinOp::Mul), [Some(a), Some(b)], [Some(y)]) => {
                    let one = |v: usize| {
                        self.consts.get(&v).is_some_and(|c| c.dt == DataType::F32 && c.numel() == 1 && c.rank() <= 1 && c.as_slice::<f32>()[0] == 1.0)
                    };
                    if one(*b) && !self.consts.contains_key(a) {
                        (*a, *y)
                    } else if one(*a) && !self.consts.contains_key(b) {
                        (*b, *y)
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            // `Mul(x, [1])` may raise a rank-0 x to rank 1; only drop it when
            // x is produced by a node (shapes of runtime values are at least
            // as large as the constant in the models we target) and the
            // output is not a graph output.
            if self.output_set.contains(&dst) {
                continue;
            }
            let src = *rename.get(&src).unwrap_or(&src);
            rename.insert(dst, src);
            self.nodes[i] = None;
        }
        if rename.is_empty() {
            return;
        }
        for n in self.nodes.iter_mut().flatten() {
            for v in n.inputs.iter_mut().flatten() {
                if let Some(&r) = rename.get(v) {
                    *v = r;
                }
            }
        }
    }

    /// `MatMulInteger(xq, W, xzp, wzp) → Cast(f32) → Mul(s) [→ Add(bias)]`.
    fn fuse_qlinear(&mut self, par: &Par<'_>) -> Result<()> {
        self.index();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            if !matches!(n.op, Op::MatMulInteger { packed: None }) {
                continue;
            }
            let get = |k: usize| n.inputs.get(k).copied().flatten();
            let (Some(xq), Some(w)) = (get(0), get(1)) else { continue };
            let (xzp, wzp) = (get(2), get(3));
            let Some(wv) = self.consts.get(&w) else { continue };
            if wv.rank() != 2 || wzp.is_some_and(|z| !self.consts.contains_key(&z)) {
                continue;
            }
            let Some(acc) = self.out0(i) else { continue };
            let Some(c) = self.sole_consumer(acc) else { continue };
            if !matches!(self.node(c).op, Op::Cast(DataType::F32)) {
                continue;
            }
            let Some(cast_out) = self.out0(c) else { continue };
            let Some(m) = self.sole_consumer(cast_out) else { continue };
            if !self.is_binary(m, BinOp::Mul) {
                continue;
            }
            let Some(scale) = self.other_input(m, cast_out) else { continue };
            let n_cols = wv.shape[1];
            let mut last = m;
            let mut bias = None;
            let mut chain = vec![i, c, m];
            if let Some(mo) = self.out0(m) {
                if let Some(a) = self.sole_consumer(mo) {
                    if self.is_binary(a, BinOp::Add) {
                        if let Some(b) = self.other_input(a, mo).and_then(|b| self.consts.get(&b)) {
                            if b.dt == DataType::F32 && b.numel() == n_cols && b.shape.iter().rev().skip(1).all(|&d| d == 1) {
                                bias = Some(b.as_slice::<f32>().to_vec());
                                last = a;
                                chain.push(a);
                            }
                        }
                    }
                }
            }
            let packed = pack_b(wv, wzp.map(|z| &self.consts[&z]), par)?;
            let op = Op::QLinear(QLinear { w: Arc::new(packed), bias, post: Vec::new() });
            self.replace(last, op, vec![Some(xq), xzp, Some(scale)], &chain);
            self.index();
        }
        Ok(())
    }

    /// `Div(x, √2) → Erf → Add(1) → Mul(x) → Mul(0.5)` → GELU.
    fn fuse_gelu(&mut self) {
        self.index();
        for i in 0..self.nodes.len() {
            if self.nodes[i].is_none() || !self.is_binary(i, BinOp::Div) {
                continue;
            }
            let n = self.node(i);
            let (Some(x), d) = (n.inputs[0], n.inputs[1]) else { continue };
            if self.const_scalar(d) != Some(std::f32::consts::SQRT_2) {
                continue;
            }
            let Some(e) = self.out0(i).and_then(|v| self.sole_consumer(v)) else { continue };
            if !matches!(self.node(e).op, Op::Unary(UnOp::Erf)) {
                continue;
            }
            let eo = self.out0(e).expect("erf output");
            let Some(a) = self.sole_consumer(eo) else { continue };
            if !self.is_binary(a, BinOp::Add) || self.const_scalar(self.other_input(a, eo)) != Some(1.0) {
                continue;
            }
            let ao = self.out0(a).expect("add output");
            let Some(m) = self.sole_consumer(ao) else { continue };
            if !self.is_binary(m, BinOp::Mul) || self.other_input(m, ao) != Some(x) {
                continue;
            }
            let mo = self.out0(m).expect("mul output");
            let Some(h) = self.sole_consumer(mo) else { continue };
            if !self.is_binary(h, BinOp::Mul) || self.const_scalar(self.other_input(h, mo)) != Some(0.5) {
                continue;
            }
            self.replace(h, Op::act(Act::Gelu), vec![Some(x)], &[i, e, a, m, h]);
            self.index();
        }
    }

    /// `ReduceMean → Sub → Pow(2) → ReduceMean → Add(eps) → Sqrt → Div
    /// [→ Mul(gamma)] [→ Add(beta)]` over the last axis → LayerNorm.
    fn fuse_layer_norm(&mut self) {
        self.index();
        let is_mean_last = |op: &Op| matches!(op, Op::Reduce { kind: ReduceKind::Mean, axes: Some(a), keepdims: true, .. } if a[..] == [-1]);
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            if !is_mean_last(&n.op) {
                continue;
            }
            let Some(x) = n.inputs[0] else { continue };
            let m1 = self.out0(i).expect("mean output");
            let Some(sub) = self.sole_consumer(m1) else { continue };
            if !self.is_binary(sub, BinOp::Sub) || self.node(sub).inputs[..] != [Some(x), Some(m1)] {
                continue;
            }
            let d = self.out0(sub).expect("sub output");
            if self.uses(d) != 2 || self.output_set.contains(&d) {
                continue;
            }
            let cons = self.consumers[&d].clone();
            let Some(&pow) = cons.iter().find(|&&c| self.is_binary(c, BinOp::Pow)) else { continue };
            if self.node(pow).inputs[0] != Some(d) || self.const_scalar(self.node(pow).inputs[1]) != Some(2.0) {
                continue;
            }
            let Some(m2) = self.out0(pow).and_then(|v| self.sole_consumer(v)) else { continue };
            if !is_mean_last(&self.node(m2).op) {
                continue;
            }
            let Some(add) = self.out0(m2).and_then(|v| self.sole_consumer(v)) else { continue };
            if !self.is_binary(add, BinOp::Add) {
                continue;
            }
            let m2o = self.out0(m2).expect("mean output");
            let Some(eps) = self.const_scalar(self.other_input(add, m2o)) else { continue };
            let Some(sq) = self.out0(add).and_then(|v| self.sole_consumer(v)) else { continue };
            if !matches!(self.node(sq).op, Op::Unary(UnOp::Sqrt)) {
                continue;
            }
            let sqo = self.out0(sq).expect("sqrt output");
            let Some(div) = self.sole_consumer(sqo) else { continue };
            if !self.is_binary(div, BinOp::Div) || self.node(div).inputs[..] != [Some(d), Some(sqo)] || !cons.contains(&div) {
                continue;
            }
            let mut chain = vec![i, sub, pow, m2, add, sq, div];
            let mut last = div;
            let vec_const = |g: &Graph, node: usize, v: usize| -> Option<Vec<f32>> {
                let c = g.consts.get(&g.other_input(node, v)?)?;
                (c.dt == DataType::F32 && c.rank() == 1).then(|| c.as_slice::<f32>().to_vec())
            };
            let mut gamma = None;
            let mut beta = None;
            let lo = self.out0(div).expect("div output");
            if let Some(mul) = self.sole_consumer(lo) {
                if self.is_binary(mul, BinOp::Mul) {
                    if let Some(g) = vec_const(self, mul, lo) {
                        gamma = Some(g);
                        last = mul;
                        chain.push(mul);
                        let go = self.out0(mul).expect("mul output");
                        if let Some(ad) = self.sole_consumer(go) {
                            if self.is_binary(ad, BinOp::Add) {
                                if let Some(b) = vec_const(self, ad, go) {
                                    beta = Some(b);
                                    last = ad;
                                    chain.push(ad);
                                }
                            }
                        }
                    }
                }
            }
            if beta.is_some() && gamma.as_ref().map(Vec::len) != beta.as_ref().map(Vec::len) {
                continue;
            }
            self.replace(last, Op::LayerNorm { axis: -1, eps, gamma, beta }, vec![Some(x)], &chain);
            self.index();
        }
    }

    /// `[Div(x, c) →] Add(·, mask) → Softmax` → one pass over the scores.
    fn fuse_masked_softmax(&mut self) {
        self.index();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            let Op::Softmax { axis, legacy, log: false } = n.op else { continue };
            let Some(a) = n.inputs[0] else { continue };
            let Some(&p) = self.producers.get(&a) else { continue };
            if self.sole_consumer(a) != Some(i) || !self.is_binary(p, BinOp::Add) {
                continue;
            }
            let (Some(u), Some(v)) = (self.node(p).inputs[0], self.node(p).inputs[1]) else { continue };
            if self.consts.contains_key(&u) && self.consts.contains_key(&v) {
                continue;
            }
            // A `Div(x, const)` feeding the add folds into the kernel.
            let div_of = |g: &Graph, w: usize| -> Option<(usize, usize, f32)> {
                let &d = g.producers.get(&w)?;
                if g.sole_consumer(w) != Some(p) || !g.is_binary(d, BinOp::Div) {
                    return None;
                }
                let x = g.node(d).inputs[0]?;
                let c = g.const_scalar(g.node(d).inputs[1])?;
                (!g.consts.contains_key(&x)).then_some((d, x, c))
            };
            let (inputs, drop, div) = if let Some((d, x, c)) = div_of(self, u) {
                ([x, v], vec![d, p, i], Some(c))
            } else if let Some((d, x, c)) = div_of(self, v) {
                ([x, u], vec![d, p, i], Some(c))
            } else {
                ([u, v], vec![p, i], None)
            };
            self.replace(i, Op::MaskedSoftmax { axis, legacy, div }, vec![Some(inputs[0]), Some(inputs[1])], &drop);
            self.index();
        }
    }

    /// Element-wise activation chains of conv nets:
    /// - `Add(x, 3) → Clip(0, 6) → Mul(x) → Div(6)` → HardSwish
    /// - `Sigmoid(x) → Mul(x)` → Swish
    /// - `HardSigmoid(x) → Mul(x)` → x·HardSigmoid
    fn fuse_activation_chains(&mut self) {
        self.index();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            match &n.op {
                Op::Pointwise { ops, min_rank: 0 } if matches!(ops[..], [EOp::Act(Act::Sigmoid | Act::HardSigmoid { .. })]) => {
                    let EOp::Act(act) = ops[0] else { unreachable!() };
                    let Some(x) = n.inputs[0] else { continue };
                    let so = self.out0(i).expect("act output");
                    let Some(m) = self.sole_consumer(so) else { continue };
                    if !self.is_binary(m, BinOp::Mul) || self.other_input(m, so) != Some(x) {
                        continue;
                    }
                    let fused = match act {
                        Act::Sigmoid => Act::Swish,
                        Act::HardSigmoid { alpha, beta } => Act::HardSigmoidMul { alpha, beta },
                        _ => unreachable!(),
                    };
                    self.replace(m, Op::act(fused), vec![Some(x)], &[i, m]);
                    self.index();
                }
                Op::Binary(BinOp::Add) if n.inputs.len() == 2 => {
                    let Some(ao) = self.out0(i) else { continue };
                    let (x, three) = match n.inputs[..] {
                        [Some(a), b] if self.const_scalar(b) == Some(3.0) => (a, true),
                        [b, Some(a)] if self.const_scalar(b) == Some(3.0) => (a, true),
                        _ => (0, false),
                    };
                    if !three || self.consts.contains_key(&x) {
                        continue;
                    }
                    let Some(c) = self.sole_consumer(ao) else { continue };
                    let bounds = match &self.node(c).op {
                        Op::Clip { lo, hi } => {
                            let ins = &self.node(c).inputs;
                            let lo = ins.get(1).copied().flatten().map_or(*lo, |v| self.const_scalar(Some(v)));
                            let hi = ins.get(2).copied().flatten().map_or(*hi, |v| self.const_scalar(Some(v)));
                            (lo, hi)
                        }
                        _ => continue,
                    };
                    if bounds != (Some(0.0), Some(6.0)) {
                        continue;
                    }
                    let co = self.out0(c).expect("clip output");
                    let Some(m) = self.sole_consumer(co) else { continue };
                    if !self.is_binary(m, BinOp::Mul) || self.other_input(m, co) != Some(x) {
                        continue;
                    }
                    let mo = self.out0(m).expect("mul output");
                    let Some(d) = self.sole_consumer(mo) else { continue };
                    if !self.is_binary(d, BinOp::Div) || self.node(d).inputs[0] != Some(mo) || self.const_scalar(self.node(d).inputs[1]) != Some(6.0) {
                        continue;
                    }
                    self.replace(d, Op::act(Act::HardSwish), vec![Some(x)], &[i, c, m, d]);
                    self.index();
                }
                _ => {}
            }
        }
    }

    /// `Conv(const W) → BatchNormalization(const)` → Conv with folded
    /// weights; remaining BatchNorms get precomputed coefficients.
    fn fold_batch_norm(&mut self) -> Result<()> {
        self.index();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            let Op::BatchNorm { eps, coef: None } = n.op else { continue };
            let params: Option<Vec<&Val>> = n.inputs[1..].iter().map(|v| v.and_then(|v| self.consts.get(&v))).collect();
            let Some(params) = params.filter(|p| p.len() == 4) else { continue };
            let (a, b) = batch_norm_coefficients(params[0], params[1], params[2], params[3], eps)?;
            let Some(x) = n.inputs[0] else { continue };
            let out = n.outputs[0];
            // Try folding into the producing convolution.
            let producer = self.nodes.iter().position(|p| p.as_ref().is_some_and(|p| p.outputs.first() == Some(&Some(x))));
            let mut folded = None;
            if let Some(p) = producer.filter(|_| self.sole_consumer(x) == Some(i)) {
                let pn = self.node(p);
                if let (Op::Conv(conv), Some(Some(w))) = (&pn.op, pn.inputs.get(1)) {
                    let wv = self.consts.get(w).filter(|w| w.dt == DataType::F32 && w.shape.first() == Some(&a.len()));
                    let old_b: Option<Vec<f32>> = match pn.inputs.get(2).copied().flatten() {
                        Some(bv) => self.consts.get(&bv).and_then(|c| c.f32().ok()).map(<[f32]>::to_vec),
                        None => Some(vec![0.0; a.len()]),
                    };
                    if let (Some(wv), Some(old_b), true) = (wv, old_b, conv.weights.is_none() && conv.post.is_empty()) {
                        let per = wv.numel() / a.len();
                        let mut nw = wv.as_slice::<f32>().to_vec();
                        for (co, chunk) in nw.chunks_mut(per).enumerate() {
                            chunk.iter_mut().for_each(|v| *v *= a[co]);
                        }
                        let nb: Vec<f32> = old_b.iter().zip(&a).zip(&b).map(|((&ob, &aa), &bb)| ob * aa + bb).collect();
                        folded = Some((p, wv.shape.clone(), nw, nb, self.names[*w].clone()));
                    }
                }
            }
            if let Some((p, wshape, nw, nb, wname)) = folded {
                let wid = self.fresh(&format!("{wname}::folded_w"));
                let bid = self.fresh(&format!("{wname}::folded_b"));
                self.consts.insert(wid, Val::from_slice(&wshape, &nw));
                self.consts.insert(bid, Val::from_slice(&[nb.len()], &nb));
                let pn = self.nodes[p].as_mut().expect("live node");
                pn.inputs = vec![pn.inputs[0], Some(wid), Some(bid)];
                pn.outputs[0] = out;
                self.nodes[i] = None;
                self.index();
                continue;
            }
            let n = self.nodes[i].as_mut().expect("live node");
            n.op = Op::BatchNorm { eps, coef: Some((a, b)) };
            n.inputs.truncate(1);
        }
        Ok(())
    }

    fn fresh(&mut self, name: &str) -> usize {
        let mut k = 0;
        loop {
            let cand = if k == 0 { name.to_string() } else { format!("{name}#{k}") };
            if !self.ids.contains_key(&cand) {
                return self.id(&cand).expect("non-empty name");
            }
            k += 1;
        }
    }

    /// `Conv(x, W[, b]) → Add(·, c)` with a constant `c` holding one value
    /// per output channel, broadcast over the rest (`[1, C, 1, 1]` or
    /// `[C, 1, 1]` for a 2-D convolution) → the convolution with bias
    /// `b + c`. Exporters write a convolution's bias this way (PP-OCR); the
    /// element-wise chain after it can then join the convolution's
    /// epilogue.
    fn fuse_conv_bias(&mut self) {
        self.index();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            let Op::Conv(conv) = &n.op else { continue };
            if conv.weights.is_some() || !conv.post.is_empty() {
                continue;
            }
            let Some(w) = n.inputs.get(1).copied().flatten().and_then(|w| self.consts.get(&w)) else { continue };
            let (cout, wrank) = (w.shape.first().copied().unwrap_or(0), w.rank());
            let old_b: Option<Vec<f32>> = match n.inputs.get(2).copied().flatten() {
                Some(bv) => match self.consts.get(&bv).and_then(|c| c.f32().ok()) {
                    Some(b) => Some(b.to_vec()),
                    None => continue, // a computed bias: leave it alone
                },
                None => None,
            };
            let Some(co) = self.out0(i) else { continue };
            let Some(a) = self.sole_consumer(co) else { continue };
            if !self.is_binary(a, BinOp::Add) {
                continue;
            }
            let Some(c) = self.other_input(a, co).and_then(|c| self.consts.get(&c)) else { continue };
            let per_channel = c.dt == DataType::F32
                && c.numel() == cout
                && cout > 0
                && ((c.rank() == wrank && c.shape.get(1) == Some(&cout) && c.shape[0] == 1) || (c.rank() + 1 == wrank && c.shape[0] == cout))
                && c.shape.iter().filter(|&&d| d != 1).count() <= 1;
            if !per_channel {
                continue;
            }
            let add = c.as_slice::<f32>();
            let bias: Vec<f32> = match &old_b {
                Some(b) => b.iter().zip(add).map(|(x, y)| x + y).collect(),
                None => add.to_vec(),
            };
            let label = self.node(i).label.clone();
            let bid = self.fresh(&format!("{label}::bias"));
            self.consts.insert(bid, Val::from_slice(&[bias.len()], &bias));
            let out = self.node(a).outputs[0];
            let nn = self.nodes[i].as_mut().expect("live node");
            nn.inputs.truncate(2);
            nn.inputs.push(Some(bid));
            nn.outputs[0] = out;
            self.nodes[a] = None;
            self.index();
        }
    }

    /// Scalar `Mul(a)` / `Add(c)` steps right after a convolution (the
    /// learnable affine of PP-LCNet blocks) fold into its weights and bias
    /// (`W·a`, `b·a + c`), as batch norms do: two fewer passes per element.
    fn fold_affine_into_conv(&mut self) {
        self.index();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            let Op::Conv(conv) = &n.op else { continue };
            if conv.weights.is_some() || !conv.post.is_empty() {
                continue;
            }
            let Some(wid) = n.inputs.get(1).copied().flatten() else { continue };
            let Some(w) = self.consts.get(&wid).filter(|w| w.dt == DataType::F32 && w.rank() >= 3) else { continue };
            let cout = w.shape[0];
            let bias: Vec<f32> = match n.inputs.get(2).copied().flatten() {
                Some(bv) => match self.consts.get(&bv).and_then(|c| c.f32().ok()).filter(|b| b.len() == cout) {
                    Some(b) => b.to_vec(),
                    None => continue,
                },
                None => vec![0.0; cout],
            };
            let Some(co) = self.out0(i) else { continue };
            let Some(p) = self.sole_consumer(co) else { continue };
            let Op::Pointwise { ops, min_rank } = &self.node(p).op else { continue };
            let k = ops.iter().take_while(|o| matches!(o, EOp::Mul(_) | EOp::Add(_))).count();
            if k == 0 || *min_rank > 1 {
                continue;
            }
            let (lead, rest) = (ops[..k].to_vec(), ops[k..].to_vec());
            let (mut nw, mut nb) = (w.as_slice::<f32>().to_vec(), bias);
            let wshape = w.shape.clone();
            for op in lead {
                match op {
                    EOp::Mul(a) => {
                        nw.iter_mut().for_each(|v| *v *= a);
                        nb.iter_mut().for_each(|v| *v *= a);
                    }
                    EOp::Add(c) => nb.iter_mut().for_each(|v| *v += c),
                    _ => unreachable!("only Mul/Add were taken"),
                }
            }
            let label = self.node(i).label.clone();
            let nwid = self.fresh(&format!("{label}::affine_w"));
            let nbid = self.fresh(&format!("{label}::affine_b"));
            self.consts.insert(nwid, Val::from_slice(&wshape, &nw));
            self.consts.insert(nbid, Val::from_slice(&[nb.len()], &nb));
            let pout = self.node(p).outputs[0];
            let conv_node = self.nodes[i].as_mut().expect("live node");
            conv_node.inputs.truncate(1);
            conv_node.inputs.push(Some(nwid));
            conv_node.inputs.push(Some(nbid));
            if rest.is_empty() {
                // Nothing left of the point-wise step: the conv writes its output.
                conv_node.outputs[0] = pout;
                self.nodes[p] = None;
            } else if let Some(Op::Pointwise { ops, .. }) = self.nodes[p].as_mut().map(|n| &mut n.op) {
                *ops = rest;
            }
            self.index();
        }
    }

    /// `MatMul(x, const W[K, N]) → Add(const bias[N])` → MatMul with bias.
    fn fuse_matmul_bias(&mut self) {
        self.index();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            let Op::MatMul(mm) = &n.op else { continue };
            if mm.bias.is_some() || !mm.post.is_empty() {
                continue;
            }
            let Some(w) = n.inputs[1].and_then(|w| self.consts.get(&w)) else { continue };
            if w.rank() != 2 {
                continue;
            }
            let n_cols = w.shape[1];
            let Some(mo) = self.out0(i) else { continue };
            let Some(a) = self.sole_consumer(mo) else { continue };
            if !self.is_binary(a, BinOp::Add) {
                continue;
            }
            let Some(b) = self.other_input(a, mo).and_then(|b| self.consts.get(&b)) else { continue };
            if b.dt != DataType::F32 || b.numel() != n_cols || b.rank() > 1 {
                continue;
            }
            let bias = b.as_slice::<f32>().to_vec();
            let out = self.node(a).outputs[0];
            let nn = self.nodes[i].as_mut().expect("live node");
            if let Op::MatMul(mm) = &mut nn.op {
                mm.bias = Some(bias);
            }
            nn.outputs[0] = out;
            self.nodes[a] = None;
            self.index();
        }
    }

    /// `Mul/Add/Sub/Div(x, c)` with a scalar f32 constant `c` (rank <= 1)
    /// become point-wise steps that later merge into chains and epilogues.
    fn scalar_ops_to_pointwise(&mut self) {
        for slot in &mut self.nodes {
            let Some(n) = slot else { continue };
            let Op::Binary(b) = n.op else { continue };
            let [Some(p), Some(q)] = n.inputs[..] else { continue };
            let scalar = |v: usize| {
                self.consts.get(&v).filter(|c| c.dt == DataType::F32 && c.numel() == 1 && c.rank() <= 1).map(|c| (c.as_slice::<f32>()[0], c.rank()))
            };
            let (op, rank, x) = match (b, scalar(p), scalar(q)) {
                (_, Some(_), Some(_)) => continue,
                (BinOp::Mul, Some((c, r)), None) => (EOp::Mul(c), r, q),
                (BinOp::Mul, None, Some((c, r))) => (EOp::Mul(c), r, p),
                (BinOp::Add, Some((c, r)), None) => (EOp::Add(c), r, q),
                (BinOp::Add, None, Some((c, r))) => (EOp::Add(c), r, p),
                (BinOp::Sub, None, Some((c, r))) => (EOp::Add(-c), r, p),
                (BinOp::Div, None, Some((c, r))) => (EOp::Div(c), r, p),
                _ => continue,
            };
            n.op = Op::Pointwise { ops: vec![op], min_rank: rank };
            n.inputs = vec![Some(x)];
        }
    }

    /// Chains of point-wise steps become one step (one pass over memory).
    fn merge_pointwise(&mut self) {
        self.index();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            let Op::Pointwise { .. } = n.op else { continue };
            let Some(x) = n.inputs[0] else { continue };
            let Some(&p) = self.producers.get(&x) else { continue };
            if self.sole_consumer(x) != Some(i) {
                continue;
            }
            let Op::Pointwise { ops: first, min_rank: r1 } = &self.node(p).op else { continue };
            let Op::Pointwise { ops: second, min_rank: r2 } = &n.op else { continue };
            let ops: Vec<EOp> = first.iter().chain(second).copied().collect();
            let min_rank = (*r1).max(*r2);
            let input = self.node(p).inputs[0];
            self.replace(i, Op::Pointwise { ops, min_rank }, vec![input], &[p, i]);
            self.index();
        }
    }

    /// Moves a point-wise step into the epilogue of the GEMM/conv that
    /// produces its input (outputs of those have rank >= 1).
    fn fuse_pointwise_into_producer(&mut self) {
        self.index();
        for i in 0..self.nodes.len() {
            let Some(n) = &self.nodes[i] else { continue };
            let Op::Pointwise { ops, min_rank } = &n.op else { continue };
            if *min_rank > 1 {
                continue;
            }
            let ops = ops.clone();
            let Some(x) = n.inputs[0] else { continue };
            if self.sole_consumer(x) != Some(i) {
                continue;
            }
            let Some(&p) = self.producers.get(&x) else { continue };
            let out = n.outputs[0];
            let pn = self.nodes[p].as_mut().expect("live node");
            let post = match &mut pn.op {
                Op::QLinear(q) => &mut q.post,
                Op::MatMul(m) => &mut m.post,
                Op::Conv(c) => &mut c.post,
                Op::ConvTranspose(c) => &mut c.post,
                _ => continue,
            };
            post.extend(ops);
            pn.outputs[0] = out;
            self.nodes[i] = None;
            self.index();
        }
    }

    /// Packs constant weights for the GEMM kernels.
    pub fn pack(&mut self, par: &Par<'_>) -> Result<()> {
        for slot in &mut self.nodes {
            let Some(n) = slot else { continue };
            let cst = |k: usize| n.inputs.get(k).copied().flatten().and_then(|v| self.consts.get(&v));
            match &mut n.op {
                Op::MatMul(m) if m.packed_b.is_none() => {
                    if let Some(w) = cst(1).filter(|w| w.rank() == 2 && w.dt == DataType::F32) {
                        let (k, nn) = (w.shape[0], w.shape[1]);
                        m.packed_b = Some(Arc::new(PackedB::new(MatRef::row_major(w.as_slice(), nn), k, nn, par)));
                        n.inputs[1] = None;
                    }
                }
                Op::Gemm(g) if g.packed_b.is_none() => {
                    if let Some(w) = cst(1).filter(|w| w.rank() == 2 && w.dt == DataType::F32) {
                        let (r, c) = (w.shape[0], w.shape[1]);
                        let (k, nn, m) = if g.trans_b {
                            (c, r, MatRef { data: w.as_slice(), rs: 1, cs: c })
                        } else {
                            (r, c, MatRef::row_major(w.as_slice(), c))
                        };
                        g.packed_b = Some(Arc::new(PackedB::new(m, k, nn, par)));
                        n.inputs[1] = None;
                    }
                }
                Op::Conv(c) if c.weights.is_none() => {
                    if let Some(w) = cst(1).filter(|w| w.dt == DataType::F32) {
                        c.pack(w, par)?;
                        if let Some(b) = cst(2) {
                            c.bias = Some(b.f32()?.to_vec());
                            n.inputs.truncate(2);
                        }
                        n.inputs[1] = None;
                    }
                }
                Op::ConvTranspose(c) if c.weights.is_none() => {
                    if let Some(w) = cst(1).filter(|w| w.dt == DataType::F32) {
                        c.pack(w, par)?;
                        if let Some(b) = cst(2) {
                            c.bias = Some(b.f32()?.to_vec());
                            n.inputs.truncate(2);
                        }
                        n.inputs[1] = None;
                    }
                }
                Op::MatMulInteger { packed: None } => {
                    let zp_const = n.inputs.get(3).copied().flatten().is_none_or(|z| self.consts.contains_key(&z));
                    if let Some(w) = cst(1).filter(|w| w.rank() == 2) {
                        if zp_const {
                            let p = pack_b(w, cst(3), par)?;
                            n.op = Op::MatMulInteger { packed: Some(Arc::new(p)) };
                            n.inputs[1] = None;
                            if n.inputs.len() > 3 {
                                n.inputs[3] = None;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Removes nodes that do not contribute to a graph output and builds
    /// the step list with liveness information.
    pub fn into_plan(mut self) -> Plan {
        let mut needed: HashSet<usize> = self.outputs.iter().map(|&(_, v)| v).collect();
        for slot in self.nodes.iter_mut().rev() {
            let Some(n) = slot else { continue };
            if n.outputs.iter().flatten().any(|o| needed.contains(o)) {
                needed.extend(n.inputs.iter().flatten());
            } else {
                *slot = None;
            }
        }
        let nodes: Vec<Node> = self.nodes.into_iter().flatten().collect();
        let outputs: HashSet<usize> = self.outputs.iter().map(|&(_, v)| v).collect();
        let mut last_use: HashMap<usize, usize> = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            for &v in n.inputs.iter().flatten() {
                last_use.insert(v, i);
            }
            for &o in n.outputs.iter().flatten() {
                last_use.entry(o).or_insert(i);
            }
        }
        let mut free: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        for (&v, &i) in &last_use {
            if !outputs.contains(&v) && !self.consts.contains_key(&v) {
                free[i].push(v);
            }
        }
        let referenced: HashSet<usize> = nodes.iter().flat_map(|n| n.inputs.iter().flatten().copied()).chain(outputs.iter().copied()).collect();
        let consts = self.consts.into_iter().filter(|(k, _)| referenced.contains(k)).collect();
        let steps = nodes
            .into_iter()
            .zip(free)
            .map(|(n, mut f)| {
                f.sort_unstable();
                Step { op: n.op, label: n.label, inputs: n.inputs, outputs: n.outputs, free: f }
            })
            .collect();
        Plan { n_values: self.names.len(), names: self.names, consts, inputs: self.inputs, outputs: self.outputs, steps }
    }
}
