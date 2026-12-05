#!/usr/bin/env python3
"""Generate gy-infer parity cases with ONNX Runtime as the reference.

Each case is a directory with one `.npy` file per model input
(`in.<name>.npy`) and one per output (`out.<name>.npy`) computed by
onnxruntime (CPU, all graph optimisations). The Rust test
`cargo test -p gy-infer --release --test parity` runs gy-infer on the same
inputs and compares.

Usage (from the repository root, with re-cache/venv):

    re-cache/venv/bin/python tools/infer/make_cases.py embed \
        --model PATH/model_uint8.onnx --tokenizer PATH/tokenizer.json \
        --out re-cache/infer-cases/gety-embed
    re-cache/venv/bin/python tools/infer/make_cases.py trace \
        --model PATH/model_uint8.onnx --tokenizer PATH/tokenizer.json \
        --out re-cache/infer-cases/gety-embed-trace
    re-cache/venv/bin/python tools/infer/make_cases.py ocr-det \
        --model PATH/det.onnx --out re-cache/infer-cases/ocr-det-v4
    re-cache/venv/bin/python tools/infer/make_cases.py ocr-rec \
        --model PATH/rec.onnx --out re-cache/infer-cases/ocr-rec-v4

Requires: onnxruntime, numpy, tokenizers (embed), pillow (ocr).
"""

import argparse
import os
import shutil
import sys

import numpy as np
import onnxruntime as ort

TEXTS = [
    "Gety finds documents by meaning, not only by keywords.",
    "本地文档搜索：按文件名、全文和语义查找。",
    "Die schnelle braune Füchsin springt über den faulen Hund, während es regnet.",
    "La recherche sémantique utilise des plongements de phrases multilingues.",
    "検索結果はタイトル、本文、意味の三つの経路を融合してランク付けされます。",
    "Поиск по смыслу работает и для коротких запросов, и для длинных абзацев.",
    "def tokenize(text): return [t for t in text.split() if t]  # code is text too",
    "Quarterly report 2024: revenue grew 12% year over year; margins were stable.",
]


def session(model, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])


def write_case(sess, case_dir, feeds):
    if os.path.isdir(case_dir):
        shutil.rmtree(case_dir)
    os.makedirs(case_dir)
    names = [o.name for o in sess.get_outputs()]
    outs = sess.run(names, feeds)
    for k, v in feeds.items():
        np.save(os.path.join(case_dir, f"in.{k}.npy"), v)
    for k, v in zip(names, outs):
        np.save(os.path.join(case_dir, f"out.{k}.npy"), v)
    shapes = {k: list(v.shape) for k, v in zip(names, outs)}
    print(f"{case_dir}: {shapes}")


def token_rows(tok, length, batch, seed):
    """`batch` rows of real token ids, each padded/truncated to `length`;
    later rows are shorter (padding + attention mask) when batch > 1."""
    rng = np.random.default_rng(seed)
    ids = np.full((batch, length), tok.token_to_id("<pad>") or 1, dtype=np.int64)
    mask = np.zeros((batch, length), dtype=np.int64)
    for b in range(batch):
        n = length if b == 0 else max(4, int(length * rng.uniform(0.3, 1.0)))
        text = ""
        while True:
            text += " " + TEXTS[int(rng.integers(len(TEXTS)))]
            enc = tok.encode(text)
            if len(enc.ids) >= n:
                break
        row = enc.ids[: n - 1] + [enc.ids[-1]]  # keep the closing </s>
        ids[b, :n] = row
        mask[b, :n] = 1
    return ids, mask


def cmd_embed(a):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.tokenizer)
    tok.no_padding()
    tok.no_truncation()
    sess = session(a.model)
    names = [i.name for i in sess.get_inputs()]
    for length in a.lengths:
        for batch in a.batches:
            ids, mask = token_rows(tok, length, batch, seed=length * 31 + batch)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            write_case(sess, os.path.join(a.out, f"b{batch}_s{length}"), feeds)


def cmd_trace(a):
    """Dump every intermediate value of the literal graph (ORT with graph
    optimisations disabled) for one token batch. Dynamically quantised
    encoders amplify 1-ulp float differences through per-tensor activation
    quantisation, so end-to-end outputs of two correct implementations
    differ; the Rust test feeds these intermediates to each plan step
    (teacher forcing) and compares step by step instead."""
    import onnx
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.tokenizer)
    tok.no_padding()
    tok.no_truncation()
    m = onnx.load(a.model)
    m = onnx.shape_inference.infer_shapes(m)
    known = {vi.name: vi for vi in list(m.graph.value_info) + list(m.graph.output)}
    existing = {o.name for o in m.graph.output}
    for n in m.graph.node:
        if n.op_type == "Constant":
            continue
        for o in n.output:
            if o and o not in existing and o in known:
                m.graph.output.append(known[o])
                existing.add(o)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    ids, mask = token_rows(tok, a.length, a.batch, seed=7)
    feeds = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in [i.name for i in sess.get_inputs()]:
        feeds["token_type_ids"] = np.zeros_like(ids)
    names = [o.name for o in sess.get_outputs()]
    outs = sess.run(names, feeds)
    case_dir = os.path.join(a.out, f"b{a.batch}_s{a.length}")
    if os.path.isdir(case_dir):
        shutil.rmtree(case_dir)
    os.makedirs(os.path.join(case_dir, "trace"))
    for k, v in feeds.items():
        np.save(os.path.join(case_dir, f"in.{k}.npy"), v)
    with open(os.path.join(case_dir, "trace", "index.tsv"), "w") as idx:
        for i, (k, v) in enumerate(zip(names, outs)):
            v = np.asarray(v)
            if v.dtype == np.int8:
                v = v.view(np.uint8)
            np.save(os.path.join(case_dir, "trace", f"{i}.npy"), v)
            idx.write(f"{k}\t{i}.npy\n")
    print(f"{case_dir}: {len(names)} values")


def render(text, height, font_size, pad=8):
    from PIL import Image, ImageDraw, ImageFont

    font = None
    for path in [
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/arial.ttf",
    ]:
        if os.path.exists(path):
            font = ImageFont.truetype(path, font_size)
            break
    if font is None:
        font = ImageFont.load_default()
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    l, t, r, b = probe.textbbox((0, 0), text, font=font)
    img = Image.new("RGB", (r - l + 2 * pad, max(height, b - t + 2 * pad)), "white")
    ImageDraw.Draw(img).text((pad - l, (img.height - (b - t)) // 2 - t), text, fill=(20, 20, 30), font=font)
    return img


def cmd_ocr_det(a):
    from PIL import Image

    sess = session(a.model)
    name = sess.get_inputs()[0].name
    lines = ["Invoice 2024-11 total: 1,234.56 EUR", "文档搜索 OCR 测试", "The quick brown fox"]
    for i, (w, h) in enumerate([(320, 160), (640, 480), (256, 96)]):
        canvas = Image.new("RGB", (w, h), (245, 245, 240))
        y = 8
        for j, line in enumerate(lines):
            img = render(line, 0, 18 + 6 * ((i + j) % 3))
            if y + img.height > h:
                break
            canvas.paste(img, (6 + 10 * j, y))
            y += img.height + 4
        x = np.asarray(canvas, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = ((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
        write_case(sess, os.path.join(a.out, f"img{i}_{w}x{h}"), {name: np.ascontiguousarray(x)})


def cmd_ocr_rec(a):
    from PIL import Image

    sess = session(a.model)
    name = sess.get_inputs()[0].name
    texts = ["Hello OCR 2024", "语义搜索引擎", "Total: 1,234.56", "gety-reimpl"]
    imgs = []
    for t in texts:
        img = render(t, 48, 30)
        w = max(16, int(round(img.width * 48 / img.height)))
        imgs.append(img.resize((w, 48), Image.BILINEAR))
    def norm(img, width):
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - 0.5) / 0.5
        out = np.zeros((48, width, 3), dtype=np.float32)
        out[:, : x.shape[1]] = x[:, :width]
        return out.transpose(2, 0, 1)
    for i, img in enumerate(imgs):
        write_case(sess, os.path.join(a.out, f"line{i}_w{img.width}"), {name: norm(img, img.width)[None].copy()})
    width = max(i.width for i in imgs)
    batch = np.stack([norm(i, width) for i in imgs]).astype(np.float32)
    write_case(sess, os.path.join(a.out, f"batch{len(imgs)}_w{width}"), {name: batch})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--model", required=True)
    e.add_argument("--tokenizer", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--lengths", type=int, nargs="+", default=[8, 32, 128, 256, 512])
    e.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    t = sub.add_parser("trace")
    t.add_argument("--model", required=True)
    t.add_argument("--tokenizer", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--length", type=int, default=64)
    t.add_argument("--batch", type=int, default=2)
    for name in ["ocr-det", "ocr-rec"]:
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--out", required=True)
    a = p.parse_args()
    {"embed": cmd_embed, "trace": cmd_trace, "ocr-det": cmd_ocr_det, "ocr-rec": cmd_ocr_rec}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
