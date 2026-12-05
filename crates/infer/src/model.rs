//! Model loading (memory map, external data) and execution.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::error::{Error, Result, shape_err};
use crate::graph::{Graph, Node, Plan};
use crate::ops::{Attr, Attrs, Ctx, Op};
use crate::par::{Par, with_pool};
use crate::proto::{AttributeProto, DimProto, ModelProto, TensorProto, ValueInfoProto};
use crate::tensor::{AlignedVec, Buf, DataType, Out, Pool, Source, Tensor, Val, cast_slice_mut};

/// Load and run options.
#[derive(Clone, Debug)]
pub struct Options {
    /// Threads used by one `run` call (including the caller). `1` runs
    /// everything on the calling thread.
    pub threads: usize,
    /// Upper bound for intermediate buffers kept between runs (bytes).
    /// Larger buffers are released after each run.
    pub keep_buffers: usize,
    /// Return a graph output computed by a final `Softmax` over its last
    /// axis as that softmax's input (the logits), skipping the
    /// normalisation; [`Model::returns_logits`] tells which outputs.
    /// Greedy decoders need only the arg-max of each row and the
    /// probability of the few rows they keep ([`argmax`](crate::argmax),
    /// [`softmax_peak`](crate::softmax_peak)).
    pub output_logits: bool,
}

impl Default for Options {
    /// Up to 4 threads and 64 MiB of retained buffers.
    fn default() -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
        Self { threads, keep_buffers: 64 << 20, output_logits: false }
    }
}

impl Options {
    /// Default options with `threads` threads.
    pub fn with_threads(threads: usize) -> Self {
        Self { threads: threads.max(1), ..Self::default() }
    }
}

/// One dimension of a declared input/output shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dim {
    Fixed(usize),
    /// A symbolic dimension such as `batch_size`.
    Named(String),
    Unknown,
}

/// Declared name, element type and shape of a graph input or output.
#[derive(Clone, Debug)]
pub struct ValueInfo {
    pub name: String,
    pub dtype: Option<DataType>,
    /// `None` if the model does not declare a shape.
    pub shape: Option<Vec<Dim>>,
}

impl ValueInfo {
    fn from_proto(p: &ValueInfoProto) -> Self {
        Self {
            name: p.name.clone(),
            dtype: p.elem_type.and_then(DataType::from_onnx),
            shape: p.shape.as_ref().map(|dims| {
                dims.iter()
                    .map(|d| match d {
                        DimProto::Value(v) if *v >= 0 => Dim::Fixed(*v as usize),
                        DimProto::Param(s) => Dim::Named(s.clone()),
                        _ => Dim::Unknown,
                    })
                    .collect()
            }),
        }
    }
}

/// A loaded, planned ONNX model. `Model` is `Send + Sync`; concurrent
/// [`Model::run`] calls are independent (each uses its own threads and
/// buffers).
pub struct Model {
    plan: Plan,
    inputs: Vec<ValueInfo>,
    outputs: Vec<ValueInfo>,
    opts: Options,
    pools: Mutex<Vec<Pool>>,
    profile: bool,
    op_types: Vec<String>,
    /// Outputs returned before their final softmax.
    logits: Vec<String>,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("steps", &self.plan.steps.len())
            .field("threads", &self.opts.threads)
            .finish()
    }
}

fn map_file(path: &Path) -> Result<Source> {
    let file = File::open(path)?;
    // SAFETY: the file is mapped read-only; like every mmap-based loader we
    // assume model files are not truncated or rewritten while loaded.
    match unsafe { memmap2::Mmap::map(&file) } {
        Ok(m) => Ok(Source::Map(m)),
        Err(_) => Ok(Source::Owned(std::fs::read(path)?)),
    }
}

/// Resolves tensors (inline, raw or external) to values.
struct TensorLoader<'a> {
    src: &'a Arc<Source>,
    dir: Option<&'a Path>,
    external: HashMap<PathBuf, Arc<Source>>,
}

impl TensorLoader<'_> {
    fn view(&self, src: &Arc<Source>, off: usize, dt: DataType, shape: Vec<usize>) -> Val {
        let len = shape.iter().product::<usize>() * dt.size();
        let ptr = src.bytes()[off..].as_ptr() as usize;
        if ptr % dt.size() == 0 {
            return Val { dt, shape, buf: Arc::new(Buf::Mapped { src: src.clone(), off, len }) };
        }
        // Misaligned for the element type: copy into an aligned buffer.
        let mut v = AlignedVec::zeroed(len);
        v.as_bytes_mut().copy_from_slice(&src.bytes()[off..off + len]);
        Val { dt, shape, buf: Arc::new(Buf::Heap(v)) }
    }

    fn load(&mut self, t: &TensorProto<'_>) -> Result<Val> {
        let dt = DataType::from_onnx(t.data_type)
            .ok_or_else(|| Error::Unsupported(format!("tensor {} has element type {}", t.name, t.data_type)))?;
        let shape: Vec<usize> = t
            .dims
            .iter()
            .map(|&d| usize::try_from(d).map_err(|_| Error::Parse(format!("tensor {} has dim {d}", t.name))))
            .collect::<Result<_>>()?;
        let n: usize = shape.iter().product();
        let nbytes = n * dt.size();
        if t.data_location == 1 || !t.external_data.is_empty() {
            let get = |k: &str| t.external_data.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.as_str());
            let loc = get("location").ok_or_else(|| Error::Parse(format!("tensor {}: external data without location", t.name)))?;
            let rel = Path::new(loc);
            if rel.components().any(|c| !matches!(c, Component::Normal(_) | Component::CurDir)) {
                return Err(Error::Parse(format!("tensor {}: unsafe external data path {loc}", t.name)));
            }
            let dir = self.dir.ok_or_else(|| Error::Parse("external data needs a model path".into()))?;
            let path = dir.join(rel);
            let off: usize = get("offset").map_or(Ok(0), str::parse).map_err(|_| Error::Parse("bad external offset".into()))?;
            let len: usize = get("length").map_or(Ok(nbytes), str::parse).map_err(|_| Error::Parse("bad external length".into()))?;
            if len != nbytes {
                return Err(Error::Parse(format!("tensor {}: external length {len}, expected {nbytes}", t.name)));
            }
            let src = match self.external.get(&path) {
                Some(s) => s.clone(),
                None => {
                    let s = Arc::new(map_file(&path)?);
                    self.external.insert(path.clone(), s.clone());
                    s
                }
            };
            if off.checked_add(len).is_none_or(|e| e > src.bytes().len()) {
                return Err(Error::Parse(format!("tensor {}: external data out of range", t.name)));
            }
            return Ok(self.view(&src, off, dt, shape));
        }
        if let Some(raw) = t.raw_data {
            if raw.len() != nbytes {
                return Err(Error::Parse(format!("tensor {}: {} raw bytes, expected {nbytes}", t.name, raw.len())));
            }
            let base = self.src.bytes().as_ptr() as usize;
            let off = raw.as_ptr() as usize - base;
            return Ok(self.view(self.src, off, dt, shape));
        }
        let mut out = Out::<u8>::new_unpooled(&[nbytes]);
        let bytes = out.data();
        let check = |len: usize| -> Result<()> {
            if len != n {
                return Err(Error::Parse(format!("tensor {}: {len} values for {n} elements", t.name)));
            }
            Ok(())
        };
        match dt {
            DataType::F32 => {
                check(t.float_data.len())?;
                cast_slice_mut::<f32>(bytes).copy_from_slice(&t.float_data);
            }
            DataType::F64 => {
                check(t.double_data.len())?;
                cast_slice_mut::<f64>(bytes).copy_from_slice(&t.double_data);
            }
            DataType::I64 => {
                check(t.int64_data.len())?;
                cast_slice_mut::<i64>(bytes).copy_from_slice(&t.int64_data);
            }
            DataType::U64 | DataType::U32 => {
                check(t.uint64_data.len())?;
                if dt == DataType::U64 {
                    for (d, &s) in cast_slice_mut::<u64>(bytes).iter_mut().zip(&t.uint64_data) {
                        *d = s as u64;
                    }
                } else {
                    for (d, &s) in cast_slice_mut::<u32>(bytes).iter_mut().zip(&t.uint64_data) {
                        *d = s as u32;
                    }
                }
            }
            DataType::I32 => {
                check(t.int32_data.len())?;
                for (d, &s) in cast_slice_mut::<i32>(bytes).iter_mut().zip(&t.int32_data) {
                    *d = s as i32;
                }
            }
            DataType::I16 | DataType::U16 | DataType::F16 => {
                check(t.int32_data.len())?;
                for (d, &s) in cast_slice_mut::<u16>(bytes).iter_mut().zip(&t.int32_data) {
                    *d = s as u16;
                }
            }
            DataType::U8 | DataType::I8 | DataType::Bool => {
                check(t.int32_data.len())?;
                for (d, &s) in bytes.iter_mut().zip(&t.int32_data) {
                    *d = s as u8;
                }
            }
        }
        let mut v = out.into_val();
        v.dt = dt;
        v.shape = shape;
        Ok(v)
    }

    fn attrs(&mut self, list: &[AttributeProto<'_>]) -> Result<Attrs> {
        let mut out = Vec::with_capacity(list.len());
        for a in list {
            let s = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
            let v = match a.ty {
                1 => Attr::Float(a.f),
                2 => Attr::Int(a.i),
                3 => Attr::Str(s(a.s)),
                4 => Attr::Tensor(self.load(a.t.as_ref().ok_or_else(|| Error::Parse(format!("attribute {} has no tensor", a.name)))?)?),
                6 => Attr::Floats(a.floats.clone()),
                7 => Attr::Ints(a.ints.clone()),
                // Untyped attributes from old exporters: infer from content.
                0 if a.t.is_some() => Attr::Tensor(self.load(a.t.as_ref().expect("checked"))?),
                0 if !a.ints.is_empty() => Attr::Ints(a.ints.clone()),
                0 if !a.floats.is_empty() => Attr::Floats(a.floats.clone()),
                0 if !a.s.is_empty() => Attr::Str(s(a.s)),
                _ => Attr::Other,
            };
            out.push((a.name.clone(), v));
        }
        Ok(Attrs(out))
    }
}

/// Value of a `Constant` node.
fn constant_value(a: &Attrs) -> Result<Val> {
    if let Some(t) = a.tensor("value") {
        return Ok(t.clone());
    }
    let Some((name, v)) = a.0.first() else {
        return Err(Error::Graph("Constant without value".into()));
    };
    Ok(match (name.as_str(), v) {
        ("value_float", Attr::Float(f)) => Val::scalar(*f),
        ("value_floats", Attr::Floats(f)) => Val::from_slice(&[f.len()], f),
        ("value_int", Attr::Int(i)) => Val::scalar(*i),
        ("value_ints", Attr::Ints(i)) => Val::from_slice(&[i.len()], i),
        _ => return Err(Error::Unsupported(format!("Constant with attribute {name}"))),
    })
}

impl Model {
    /// Loads a model with default [`Options`].
    pub fn load(path: impl AsRef<Path>) -> Result<Model> {
        Self::load_with(path, Options::default())
    }

    /// Loads a model. The file (and any external data files next to it) is
    /// memory-mapped; tensors that the plan uses as stored stay views of
    /// the mapping.
    pub fn load_with(path: impl AsRef<Path>, opts: Options) -> Result<Model> {
        let path = path.as_ref();
        let src = Arc::new(map_file(path)?);
        Self::build(src, path.parent(), opts)
    }

    /// Loads a model from bytes (external data is not supported).
    pub fn from_bytes(bytes: Vec<u8>, opts: Options) -> Result<Model> {
        Self::build(Arc::new(Source::Owned(bytes)), None, opts)
    }

    fn build(src: Arc<Source>, dir: Option<&Path>, opts: Options) -> Result<Model> {
        let proto = ModelProto::decode(src.bytes())?;
        let opset = proto
            .opset_import
            .iter()
            .find(|(d, _)| d.is_empty() || d == "ai.onnx")
            .map(|&(_, v)| v)
            .unwrap_or(if proto.ir_version < 3 { 1 } else { 0 });
        if opset == 0 {
            return Err(Error::Parse("model does not import the default operator set".into()));
        }
        let g = &proto.graph;
        if g.has_sparse_initializer {
            return Err(Error::Unsupported("sparse initializers".into()));
        }
        let mut loader = TensorLoader { src: &src, dir, external: HashMap::new() };
        let mut graph = Graph::new();
        for t in &g.initializer {
            let v = loader.load(t)?;
            let id = graph.id(&t.name).ok_or_else(|| Error::Parse("unnamed initializer".into()))?;
            graph.consts.insert(id, v);
        }
        let mut inputs = Vec::new();
        for vi in &g.input {
            let id = graph.id(&vi.name).ok_or_else(|| Error::Parse("unnamed graph input".into()))?;
            if graph.consts.contains_key(&id) {
                continue;
            }
            graph.inputs.push((vi.name.clone(), id));
            inputs.push(ValueInfo::from_proto(vi));
        }
        let mut outputs = Vec::new();
        for vi in &g.output {
            let id = graph.id(&vi.name).ok_or_else(|| Error::Parse("unnamed graph output".into()))?;
            graph.outputs.push((vi.name.clone(), id));
            outputs.push(ValueInfo::from_proto(vi));
        }
        let mut op_types: Vec<String> = Vec::new();
        for n in &g.node {
            if !(n.domain.is_empty() || n.domain == "ai.onnx") {
                return Err(Error::Unsupported(format!("operator {}::{}", n.domain, n.op_type)));
            }
            if !op_types.contains(&n.op_type) {
                op_types.push(n.op_type.clone());
            }
            if n.attribute.iter().any(|a| a.has_graph) {
                return Err(Error::Unsupported(format!("control-flow operator {}", n.op_type)));
            }
            let attrs = loader.attrs(&n.attribute)?;
            let label = if n.name.is_empty() { n.op_type.clone() } else { format!("{} '{}'", n.op_type, n.name) };
            if n.op_type == "Constant" {
                let v = constant_value(&attrs).map_err(|e| Error::Graph(format!("{label}: {e}")))?;
                let id = n.output.first().and_then(|o| graph.id(o)).ok_or_else(|| Error::Graph(format!("{label} has no output")))?;
                graph.consts.insert(id, v);
                continue;
            }
            let op = Op::build(&n.op_type, &attrs, opset).map_err(|e| match e {
                Error::Unsupported(m) => Error::Unsupported(format!("{label}: {m}")),
                e => Error::Graph(format!("{label}: {e}")),
            })?;
            let inputs = n.input.iter().map(|s| graph.id(s)).collect();
            let outputs = n.output.iter().map(|s| graph.id(s)).collect();
            graph.nodes.push(Some(Node { op, label, inputs, outputs }));
        }
        op_types.sort();
        drop(loader);
        let logits = if opts.output_logits { graph.skip_output_softmax(&outputs) } else { Vec::new() };
        graph.toposort()?;
        graph.fold_constants()?;
        let plan = with_pool(opts.threads, |par| -> Result<Plan> {
            graph.fuse(par)?;
            graph.pack(par)?;
            Ok(graph.into_plan())
        })?;
        let profile = std::env::var_os("GY_INFER_PROFILE").is_some_and(|v| v != "0");
        Ok(Model { plan, inputs, outputs, opts, pools: Mutex::new(Vec::new()), profile, op_types, logits })
    }

    /// Declared graph inputs (initializers excluded).
    pub fn inputs(&self) -> &[ValueInfo] {
        &self.inputs
    }

    /// Declared graph outputs.
    pub fn outputs(&self) -> &[ValueInfo] {
        &self.outputs
    }

    /// Whether output `name` is returned as logits, before its final
    /// softmax ([`Options::output_logits`]).
    pub fn returns_logits(&self, name: &str) -> bool {
        self.logits.iter().any(|n| n == name)
    }

    /// The options the model was loaded with.
    pub fn options(&self) -> &Options {
        &self.opts
    }

    /// Changes the number of threads used by subsequent runs.
    pub fn set_threads(&mut self, threads: usize) {
        self.opts.threads = threads.max(1);
    }

    /// Frees the intermediate buffers retained between runs (see
    /// [`Options::keep_buffers`]), e.g. when the host goes idle. Weights stay
    /// loaded; the next run allocates afresh.
    pub fn release_buffers(&self) {
        self.pools.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// Operator types used by the original graph (sorted).
    pub fn op_types(&self) -> &[String] {
        &self.op_types
    }

    /// Number of steps in the execution plan (after folding and fusion).
    pub fn plan_len(&self) -> usize {
        self.plan.steps.len()
    }

    /// Runs the model. `inputs` are `(name, tensor)` pairs for every graph
    /// input; returns every graph output in declaration order.
    pub fn run(&self, inputs: &[(&str, Tensor)]) -> Result<Vec<(String, Tensor)>> {
        let mut vals = Vec::with_capacity(inputs.len());
        for (name, t) in inputs {
            vals.push((*name, t.to_val()?));
        }
        let mut pool = self.pools.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default();
        let result = with_pool(self.opts.threads, |par| self.execute(vals, par, &mut pool));
        pool.trim(self.opts.keep_buffers);
        self.pools.lock().unwrap_or_else(|e| e.into_inner()).push(pool);
        result
    }

    /// Verification aid: runs the plan with *teacher forcing*. Before each
    /// step, every input for which `reference` returns a tensor (e.g. the
    /// intermediate values of another runtime) replaces the value computed
    /// so far; after the step, `check(step, value_name, ours, reference)` is
    /// called for every output the reference knows. This compares kernels
    /// one step at a time, without the divergence that end-to-end
    /// comparisons of dynamically quantised models accumulate.
    #[doc(hidden)]
    pub fn trace(
        &self,
        inputs: &[(&str, Tensor)],
        reference: &mut dyn FnMut(&str) -> Option<Tensor>,
        check: &mut dyn FnMut(&str, &str, &Tensor, &Tensor),
    ) -> Result<()> {
        let plan = &self.plan;
        let mut slots: Vec<Option<Val>> = vec![None; plan.n_values];
        for (id, v) in &plan.consts {
            slots[*id] = Some(v.clone());
        }
        for (name, t) in inputs {
            let (_, id) = plan.inputs.iter().find(|(n, _)| n == name).ok_or_else(|| shape_err!("no input {name}"))?;
            slots[*id] = Some(t.to_val()?);
        }
        let mut pool = Pool::default();
        with_pool(self.opts.threads, |par| -> Result<()> {
            let mut ctx = Ctx { pool: &mut pool, par };
            for step in &plan.steps {
                for &id in step.inputs.iter().flatten() {
                    if plan.consts.iter().any(|(c, _)| *c == id) {
                        continue;
                    }
                    if let Some(t) = reference(&plan.names[id]) {
                        slots[id] = Some(t.to_val()?);
                    }
                }
                let ins: Vec<Option<&Val>> = step.inputs.iter().map(|o| o.and_then(|id| slots[id].as_ref())).collect();
                let outs = step.op.run(&mut ctx, &ins, step.outputs.len())?;
                for (slot, v) in step.outputs.iter().zip(outs) {
                    let Some(id) = slot else { continue };
                    if let Some(r) = reference(&plan.names[*id]) {
                        check(&step.label, &plan.names[*id], &Tensor::from_val(&v)?, &r);
                    }
                    slots[*id] = Some(v);
                }
            }
            Ok(())
        })
    }

    fn execute(&self, inputs: Vec<(&str, Val)>, par: &Par<'_>, pool: &mut Pool) -> Result<Vec<(String, Tensor)>> {
        let plan = &self.plan;
        let mut slots: Vec<Option<Val>> = vec![None; plan.n_values];
        for (id, v) in &plan.consts {
            slots[*id] = Some(v.clone());
        }
        for (name, v) in inputs {
            let k = plan
                .inputs
                .iter()
                .position(|(n, _)| n == name)
                .ok_or_else(|| shape_err!("model has no input named {name}"))?;
            if let Some(dt) = self.inputs[k].dtype {
                if dt != v.dt {
                    return Err(shape_err!("input {name}: expected {dt:?}, got {:?}", v.dt));
                }
            }
            if let Some(dims) = &self.inputs[k].shape {
                let ok = dims.len() == v.rank()
                    && dims.iter().zip(&v.shape).all(|(d, &s)| !matches!(d, Dim::Fixed(f) if *f != s));
                if !ok {
                    return Err(shape_err!("input {name}: shape {:?} does not match {dims:?}", v.shape));
                }
            }
            slots[plan.inputs[k].1] = Some(v);
        }
        for (name, id) in &plan.inputs {
            if slots[*id].is_none() {
                return Err(shape_err!("missing input {name}"));
            }
        }
        let mut prof: HashMap<&'static str, (Duration, usize)> = HashMap::new();
        let mut slow: Vec<(Duration, &str, Vec<usize>)> = Vec::new();
        let mut ctx = Ctx { pool, par };
        for step in &plan.steps {
            let t0 = self.profile.then(Instant::now);
            let outs = {
                let ins: Vec<Option<&Val>> = step.inputs.iter().map(|o| o.and_then(|id| slots[id].as_ref())).collect();
                if ins.iter().zip(&step.inputs).any(|(v, id)| v.is_none() && id.is_some()) {
                    return Err(Error::Graph(format!("{}: input not available", step.label)));
                }
                step.op
                    .run(&mut ctx, &ins, step.outputs.len())
                    .map_err(|e| match e {
                        Error::Shape(m) => Error::Shape(format!("{}: {m}", step.label)),
                        Error::Unsupported(m) => Error::Unsupported(format!("{}: {m}", step.label)),
                        e => e,
                    })?
            };
            if outs.len() < step.outputs.iter().filter(|o| o.is_some()).count() {
                return Err(Error::Graph(format!("{}: produced {} outputs", step.label, outs.len())));
            }
            let out_shape = if self.profile { outs.first().map(|v| v.shape.clone()).unwrap_or_default() } else { Vec::new() };
            for (slot, v) in step.outputs.iter().zip(outs) {
                if let Some(id) = slot {
                    slots[*id] = Some(v);
                }
            }
            for &id in &step.free {
                if let Some(v) = slots[id].take() {
                    ctx.pool.recycle(v);
                }
            }
            if let Some(t0) = t0 {
                let d = t0.elapsed();
                let e = prof.entry(step.op.name()).or_default();
                e.0 += d;
                e.1 += 1;
                slow.push((d, &step.label, out_shape));
            }
        }
        if self.profile {
            let mut v: Vec<_> = prof.into_iter().collect();
            v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
            let total: Duration = v.iter().map(|x| x.1.0).sum();
            eprintln!("gy-infer profile: {:.3} ms total", total.as_secs_f64() * 1e3);
            for (name, (d, n)) in v {
                eprintln!("  {name:<24} {:>9.3} ms  {n:>5} calls", d.as_secs_f64() * 1e3);
            }
            if std::env::var_os("GY_INFER_PROFILE").is_some_and(|v| v == "steps") {
                eprintln!("  steps in order:");
                for (d, label, shape) in &slow {
                    eprintln!("    {:>8.3} ms  {label} -> {shape:?}", d.as_secs_f64() * 1e3);
                }
            }
            slow.sort_by(|a, b| b.0.cmp(&a.0));
            eprintln!("  slowest steps:");
            for (d, label, shape) in slow.iter().take(12) {
                eprintln!("    {:>8.3} ms  {label} -> {shape:?}", d.as_secs_f64() * 1e3);
            }
        }
        plan.outputs
            .iter()
            .map(|(name, id)| {
                let v = slots[*id].as_ref().ok_or_else(|| Error::Graph(format!("output {name} was not computed")))?;
                Ok((name.clone(), Tensor::from_val(v)?))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal protobuf writer for hand-built test models.
    #[derive(Default)]
    struct Pb(Vec<u8>);

    impl Pb {
        fn varint(&mut self, mut v: u64) -> &mut Self {
            while v >= 0x80 {
                self.0.push(v as u8 | 0x80);
                v >>= 7;
            }
            self.0.push(v as u8);
            self
        }
        fn int(&mut self, field: u64, v: u64) -> &mut Self {
            self.varint(field << 3).varint(v)
        }
        fn bytes(&mut self, field: u64, b: &[u8]) -> &mut Self {
            self.varint(field << 3 | 2).varint(b.len() as u64);
            self.0.extend_from_slice(b);
            self
        }
        fn msg(&mut self, field: u64, m: &Pb) -> &mut Self {
            self.bytes(field, &m.0)
        }
    }

    /// `ValueInfoProto` of a float tensor.
    fn float_info(name: &str, dims: &[u64]) -> Pb {
        let mut shape = Pb::default();
        for &d in dims {
            shape.msg(1, Pb::default().int(1, d));
        }
        let mut tensor = Pb::default();
        tensor.int(1, 1).msg(2, &shape);
        let mut ty = Pb::default();
        ty.msg(1, &tensor);
        let mut vi = Pb::default();
        vi.bytes(1, name.as_bytes()).msg(2, &ty);
        vi
    }

    /// `x [2, 3] → Softmax(axis) → y`, opset 13.
    fn softmax_model(axis: i64) -> Vec<u8> {
        let mut attr = Pb::default();
        attr.bytes(1, b"axis").int(3, axis as u64).int(20, 2);
        let mut node = Pb::default();
        node.bytes(1, b"x").bytes(2, b"y").bytes(4, b"Softmax").msg(5, &attr);
        let mut graph = Pb::default();
        graph.msg(1, &node).bytes(2, b"g").msg(11, &float_info("x", &[2, 3])).msg(12, &float_info("y", &[2, 3]));
        let mut opset = Pb::default();
        opset.bytes(1, b"").int(2, 13);
        let mut model = Pb::default();
        model.int(1, 7).msg(7, &graph).msg(8, &opset);
        model.0
    }

    fn run(axis: i64, output_logits: bool) -> (Model, Vec<f32>) {
        let opts = Options { threads: 1, output_logits, ..Options::default() };
        let m = Model::from_bytes(softmax_model(axis), opts).unwrap();
        let x = Tensor::F32 { shape: vec![2, 3], data: vec![1.0, 2.0, 3.0, 0.5, -1.0, 4.0] };
        let out = m.run(&[("x", x)]).unwrap();
        assert_eq!(out[0].0, "y");
        let y = out.into_iter().next().unwrap().1.into_f32().unwrap();
        (m, y)
    }

    #[test]
    fn output_logits_skips_a_final_softmax() {
        let (m, y) = run(-1, true);
        assert!(m.returns_logits("y"));
        assert_eq!(y, [1.0, 2.0, 3.0, 0.5, -1.0, 4.0]);
        let (m, y) = run(1, true);
        assert!(m.returns_logits("y"));
        assert_eq!(y[2], 3.0);
        // The peak probability of the logits equals the softmax's maximum.
        let (m, p) = run(-1, false);
        assert!(!m.returns_logits("y"));
        for row in 0..2 {
            let logits = &[1.0, 2.0, 3.0, 0.5, -1.0, 4.0][row * 3..row * 3 + 3];
            let (i, max) = crate::argmax(logits).unwrap();
            assert_eq!(i, 2);
            assert!((crate::softmax_peak(logits, max) - p[row * 3 + 2]).abs() < 1e-6);
        }
        // Not over the last axis: kept.
        let (m, y) = run(0, true);
        assert!(!m.returns_logits("y"));
        assert!((y[0] + y[3] - 1.0).abs() < 1e-6);
    }
}
