# gy-infer — ONNX inference without ONNX Runtime

`crates/infer` (`gy-infer`) runs the models gety-reimpl needs on the CPU in
pure Rust: the dynamically quantised sentence encoders (the reference's
gety-embed-v0 and our default multilingual-e5-small, int8 and f32) and the
PP-OCR mobile detection/recognition networks (v4 and v5). It implements
exactly the ONNX operators those graphs use; anything else is rejected at
load time with `Error::Unsupported`.

## Design

- **Loading.** A minimal protobuf decoder borrows byte fields from the
  memory-mapped model (and `external_data` files), so initializers are
  never copied while parsing and quantised weights stay quantised. The
  96 MB `u8` token-embedding table of an encoder is only touched row by
  row (`Gather` of `u8` rows, then `DequantizeLinear` of those rows).
- **Planning** (once per load): topological sort, constant folding,
  rewrites into fused kernels — the dynamic-quantised linear layer
  (`MatMulInteger → Cast → Mul → Add` plus activation), exact GELU,
  decomposed LayerNorm, `[Div →] Add(mask) → Softmax`, HardSwish/Swish
  chains, scalar `Mul/Add/Sub/Div` chains, Conv+BatchNorm, MatMul+bias, and
  element-wise programs pushed into GEMM/conv epilogues — then weight
  packing and liveness (buffers of dead values are recycled).
- **Kernels.** BLIS-style f32 GEMM (AVX2+FMA 6x16 microkernel); u8 x i8
  GEMM with exact i32 accumulation on AVX-VNNI (`vpdpbusd`) or AVX2
  (i16 widening + `vpmaddwd`, never the saturating `vpmaddubsw`);
  convolutions as GEMMs without im2col (the padded input is split into
  stride phases and the microkernel reads shifted windows through an
  offset table) and a direct depthwise kernel (input rows copied once into
  zero-padded stride-phase rows, each output row accumulated over all taps
  in registers). Portable fallbacks for every path (aarch64 uses them).
- **Logits.** `Options::output_logits` returns an output computed by a
  final softmax over its last axis as the softmax's input; `argmax` and
  `softmax_peak` give a greedy decoder the arg-max and the probability of
  the rows it keeps (gy-ocr's CTC decoding uses them).
- **Threads.** One fork-join pool per `run` built on `std::thread::scope`;
  `Model` is `Sync`.

## Numerics and verification

f32 graphs match ONNX Runtime to about 1e-6 (e5-small f32) and 1e-4
(PP-OCR maps). Dynamically quantised encoders are different: every
`DynamicQuantizeLinear` picks one scale for the whole activation tensor,
so a 1-ulp float difference upstream can move values across a rounding
boundary and the change grows through the layers. ONNX Runtime disagrees
with itself by as much — `ORT_ENABLE_BASIC` vs `ORT_ENABLE_ALL` reach
sentence-embedding cosines of 0.994–0.999 and per-token cosines down to
0.96 on the gety-embed cases, and nudging every LayerNorm weight by one ulp
moves ORT's own output to 0.998 (sentence) / 0.97 (tokens). Short inputs
(8 tokens) match exactly.

Therefore the quantised path is verified step by step (`tests/trace.rs`):
every plan step receives ORT's intermediate inputs and its outputs are
compared with ORT's. All integer and quantised values
(`DynamicQuantizeLinear`, `MatMulInteger` accumulators, gathers, shape
arithmetic) are bit-identical, the f32 attention matmuls are bit-identical,
and LayerNorm/Softmax/GELU differ by at most 3.6e-7 relative.
`DynamicQuantizeLinear` keeps ONNX's per-tensor semantics across the whole
batch (pinned by a unit test), which the reference's stored vectors depend
on.

```bash
re-cache/venv/bin/pip install onnx onnxruntime numpy tokenizers pillow
re-cache/venv/bin/python tools/infer/make_cases.py --help   # writes re-cache/infer-cases/
cargo test -p gy-infer --release --test parity -- --nocapture --test-threads 1
cargo test -p gy-infer --release --test trace -- --nocapture
```

Model locations default to `re-cache/models/` and the installed reference
model (read in place); override with `GY_TEST_GETY_EMBED`, `GY_TEST_E5`,
`GY_TEST_E5_F32`, `GY_TEST_OCR_DET`, `GY_TEST_OCR_REC`,
`GY_TEST_OCR_DET_V5`, `GY_TEST_OCR_REC_V5`. Missing models or cases skip
the tests.

## Performance

`cargo run --release -p gy-infer --example bench -- MODEL ...` and
`tools/infer/ort_bench.py` measure the same inputs. See the crate's
`examples/bench.rs` for options; `GY_INFER_PROFILE=1` prints per-operator
and slowest-step timings.
