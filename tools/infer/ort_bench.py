#!/usr/bin/env python3
"""ONNX Runtime latency benchmark matching `cargo run --example bench`.

    re-cache/venv/bin/python tools/infer/ort_bench.py MODEL \
        [--threads 1 4] [--shapes 1x256 8x128] [--image 1x3x640x640] \
        [--iters 20] [--warmup 3]

Inputs are generated the same way as in the Rust example (token ids with
an all-ones mask, or a deterministic image pattern).
"""

import argparse
import time

import numpy as np
import onnxruntime as ort


def token_ids(b, l):
    seed = 0x9E3779B9
    out = np.zeros(b * l, dtype=np.int64)
    for j in range(b * l):
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        out[j] = 0 if j % l == 0 else (2 if j % l == l - 1 else 5 + seed % 30000)
    return out.reshape(b, l)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    p.add_argument("--shapes", nargs="+", default=["1x256", "8x128"])
    p.add_argument("--image")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    a = p.parse_args()
    for t in a.threads:
        so = ort.SessionOptions()
        so.intra_op_num_threads = t
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
        names = [i.name for i in sess.get_inputs()]
        feeds = []
        if "input_ids" in names:
            for s in a.shapes:
                b, l = map(int, s.split("x"))
                ids = token_ids(b, l)
                f = {"input_ids": ids}
                if "attention_mask" in names:
                    f["attention_mask"] = np.ones_like(ids)
                if "token_type_ids" in names:
                    f["token_type_ids"] = np.zeros_like(ids)
                feeds.append((s, f))
        else:
            shape = list(map(int, a.image.split("x")))
            n = int(np.prod(shape))
            x = ((np.arange(n) % 251).astype(np.float32) / 125.0 - 1.0).reshape(shape)
            feeds.append((a.image, {names[0]: x}))
        for label, f in feeds:
            for _ in range(a.warmup):
                sess.run(None, f)
            times = []
            for _ in range(a.iters):
                t0 = time.perf_counter()
                sess.run(None, f)
                times.append((time.perf_counter() - t0) * 1e3)
            times.sort()
            print(f"onnxruntime threads={t} shape={label}: median {times[len(times) // 2]:.2f} ms, min {times[0]:.2f} ms")


if __name__ == "__main__":
    main()
