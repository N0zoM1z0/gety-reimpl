//! gy-infer: a small, pure-Rust ONNX inference engine for CPUs.
//!
//! It implements just enough of ONNX to run the models gety-reimpl needs —
//! dynamically quantised sentence-transformer encoders (BERT/XLM-R) and
//! PP-OCR detection/recognition networks — without ONNX Runtime.
//!
//! ```no_run
//! use gy_infer::{Model, Options, Tensor};
//! let model = Model::load_with("model.onnx", Options::with_threads(4))?;
//! let ids = Tensor::I64 { shape: vec![1, 4], data: vec![0, 35377, 8, 2] };
//! let mask = Tensor::I64 { shape: vec![1, 4], data: vec![1; 4] };
//! let out = model.run(&[("input_ids", ids), ("attention_mask", mask)])?;
//! # Ok::<(), gy_infer::Error>(())
//! ```
//!
//! # Design
//!
//! **Loading.** The model file is memory-mapped and decoded by a minimal
//! protobuf reader (`proto`) that borrows byte fields, so initializers are
//! never copied while parsing. Tensors (including `external_data` files) stay
//! views of the mapping when their alignment allows; quantised weights stay
//! quantised. The 96 MB token-embedding table of an int8 encoder is only
//! touched row by row: the graph gathers `u8` rows and dequantises just
//! those.
//!
//! **Planning** (`graph`). Once per load the graph is sorted topologically,
//! every node with constant inputs is evaluated (constant folding), and a
//! handful of rewrites replace multi-node patterns by fused kernels: the
//! dynamic-quantised linear layer (`MatMulInteger → Cast → Mul → Add`),
//! exact GELU, decomposed LayerNorm, `[Div →] Add(mask) → Softmax`,
//! HardSwish/Swish chains, chains of scalar `Mul/Add/Sub/Div`, Conv +
//! BatchNorm and MatMul + bias. Element-wise chains become small programs
//! that run in the epilogue of the GEMM or convolution producing their
//! input. Every fused step uses the f32 operation order of the nodes it
//! replaces, so fusion does not change results. Constant weights are packed
//! for the GEMM kernels. Finally dead nodes are dropped and every step
//! records which values die after it.
//!
//! **Execution** (`model`). A run walks the step list; buffers of dead
//! values go back to a pool and are reused by later steps (and later runs,
//! up to [`Options::keep_buffers`]; [`Model::release_buffers`] drops them),
//! so peak memory follows the live set and steady-state runs do not hit the
//! system allocator for large tensors. Reshape-like operators share buffers
//! instead of copying.
//!
//! **Kernels** (`kernels`). f32 GEMM is BLIS-style (packed micro-panels,
//! 6x16 AVX2+FMA microkernel, K blocking, fused bias/activation epilogue).
//! The integer GEMM for `MatMulInteger` multiplies u8 activations by i8
//! weights with exact i32 accumulation, using AVX-VNNI `vpdpbusd` when
//! available and otherwise AVX2 with i16 widening + `vpmaddwd` (never the
//! saturating `vpmaddubsw`); zero points are folded in afterwards from row
//! and column sums. Convolutions run as GEMMs without im2col: the padded
//! input is split into stride phases so each row of the virtual im2col
//! matrix is a contiguous window that a microkernel variant reads through
//! an offset table; depthwise convolutions use a direct kernel. Every SIMD
//! path is chosen at runtime and has a portable fallback, so the crate
//! builds and runs on any target (aarch64 uses the portable kernels).
//!
//! **Numerics.** Integer paths are exact. `DynamicQuantizeLinear` follows
//! the ONNX definition (one scale per tensor, round half to even, division
//! by the scale). Element-wise math uses polynomial/rational `exp`/`erf`
//! approximations with errors below 4e-7. f32 graphs match ONNX Runtime to
//! about 1e-6 (encoders) and 1e-4 (OCR maps). Dynamically quantised
//! encoders amplify 1-ulp float differences through per-tensor activation
//! quantisation (ONNX Runtime differs from itself across optimisation
//! levels by sentence cosines of ~0.998), so they are verified step by step:
//! fed ONNX Runtime's intermediate values, every quantised/integer output is
//! bit-identical and float outputs differ by < 4e-7 relative.
//!
//! **Threading.** Each [`Model::run`] spawns `threads - 1` scoped workers
//! (`std::thread::scope`) that live for the run and pick up parallel
//! regions (GEMM tiles, batched matmuls, convolution planes, large
//! element-wise ops) through a lightweight fork-join protocol. `Model` is
//! `Sync`: several threads may call `run` concurrently.
//!
//! Set `GY_INFER_PROFILE=1` to print per-operator timings of every run
//! (`GY_INFER_PROFILE=steps` also lists every step in order), and
//! `GY_INFER_ISA=scalar|avx2` to cap the kernel instruction set.

mod error;
mod graph;
mod kernels;
mod model;
mod ops;
mod par;
mod proto;
mod tensor;

pub use error::{Error, Result};
pub use kernels::math::{argmax, softmax_peak};
pub use model::{Dim, Model, Options, ValueInfo};
pub use tensor::{DataType, Tensor};
