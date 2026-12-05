#!/usr/bin/env python3
"""Reference OCR pipeline for gy-ocr, and accuracy/agreement reports.

`run` executes the standard PaddleOCR pipeline with onnxruntime, numpy,
OpenCV and pyclipper — DB post-processing with `cv2.findContours`,
`cv2.minAreaRect`, `cv2.fillPoly` box scores and a pyclipper unclip,
`cv2.warpPerspective` crops, `cv2.resize` recognition inputs and CTC
greedy decoding — with the same parameters as gy-ocr's defaults, and
writes one TSV per image. `--impl rapidocr` runs the RapidOCR package on
the same models instead (configured to PaddleOCR's parameters where it
allows) as an independent implementation.

`report` scores TSV runs against the expected texts written by
`tools/ocr/cases.py`, and with `--against SUFFIX` measures how well one
run agrees with another (box IoU, identical text).

Usage (from the repository root, with re-cache/venv; needs onnxruntime,
numpy, pillow, opencv-python-headless, pyclipper and, for --impl rapidocr,
rapidocr):

    re-cache/venv/bin/python tools/ocr/reference.py run --out re-cache/ocr-runs \\
        re-cache/ocr-cases/*.png re-cache/ocr-cases/*.jpg ...
    cargo run --release -p gy-ocr --example ocr -- --tsv re-cache/ocr-runs --quiet IMAGES...
    re-cache/venv/bin/python tools/ocr/reference.py report --cases re-cache/ocr-cases \\
        --runs re-cache/ocr-runs --suffix rs --against ref

TSV rows: `x0,y0;x1,y1;x2,y2;x3,y3<TAB>score<TAB>text`, in reading order.
"""

import argparse
import glob
import math
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
import yaml
from PIL import Image, ImageOps

MODELS = "re-cache/models"


# --------------------------------------------------------------------------
# Pipeline


TILE, OVERLAP = 1280, 128


def tile_starts(n, tile):
    if n <= tile:
        return [0]
    step = max(tile - OVERLAP, 32)
    starts = []
    s = 0
    while s + tile < n:
        starts.append(s)
        s += step
    return starts + [n - tile]


class Reference:
    def __init__(self, det, rec, rec_yml, threads=1, det_min_side=64, det_max_short_side=736, det_max_pixels=8 << 20,
                 rec_batch=1, rec_min_width=None, interp="linear", flip_below=0.8):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.det = ort.InferenceSession(det, so, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(rec, so, providers=["CPUExecutionProvider"])
        cfg = yaml.safe_load(open(rec_yml, encoding="utf-8"))
        self.dict = cfg["PostProcess"]["character_dict"]
        shape = next(op["RecResizeImg"]["image_shape"] for op in cfg["PreProcess"]["transform_ops"] if "RecResizeImg" in op)
        self.rec_h, self.rec_w = shape[1], shape[2]
        if rec_min_width is not None:
            self.rec_w = rec_min_width
        det_yml = os.path.join(os.path.dirname(det), "inference.yml")
        post = yaml.safe_load(open(det_yml, encoding="utf-8"))["PostProcess"] if os.path.exists(det_yml) else {}
        self.thresh = post.get("thresh", 0.3)
        self.box_thresh = post.get("box_thresh", 0.6)
        self.unclip_ratio = post.get("unclip_ratio", 1.5)
        self.max_candidates = post.get("max_candidates", 1000)
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        self.det_min_side, self.det_max_short_side, self.det_max_pixels = det_min_side, det_max_short_side, det_max_pixels
        self.rec_batch = rec_batch
        self.rec_max_width = 3200
        self.score_thresh = 0.5
        self.flip_below = flip_below
        self.interp = cv2.INTER_CUBIC if interp == "cubic" else cv2.INTER_LINEAR

    # -- detection --

    def det_size(self, w, h):
        """gy-ocr's detector input size: shorter side in [min_side,
        max_short], area <= max_pixels, sides rounded to multiples of 32,
        at least 64."""
        short = min(w, h)
        ratio = 1.0
        if short < self.det_min_side:
            ratio = self.det_min_side / short
        elif short > self.det_max_short_side:
            ratio = self.det_max_short_side / short
        rw, rh = int(w * ratio), int(h * ratio)
        if rw * rh > self.det_max_pixels:
            r = math.sqrt(self.det_max_pixels / (rw * rh))
            rw, rh = int(rw * r), int(rh * r)
        dw, dh = max(int(round(rw / 32) * 32), 64), max(int(round(rh / 32) * 32), 64)
        if dw * dh > max(self.det_max_pixels, 64 * 64):
            if dw > dh:
                dw = max(self.det_max_pixels // dh // 32 * 32, 64)
            else:
                dh = max(self.det_max_pixels // dw // 32 * 32, 64)
        return dw, dh

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        dw, dh = self.det_size(w, h)
        k = min(w // dw, h // dh)
        src = bgr
        if k >= 2:
            # Box pre-shrink by an integer factor, like gy-ocr.
            ph, pw = -(-h // k) * k, -(-w // k) * k
            pad = np.pad(src.astype(np.float64), ((0, ph - h), (0, pw - w), (0, 0)))
            cnt = np.pad(np.ones((h, w)), ((0, ph - h), (0, pw - w)))
            s = pad.reshape(ph // k, k, pw // k, k, 3).sum(axis=(1, 3))
            n = cnt.reshape(ph // k, k, pw // k, k).sum(axis=(1, 3))[..., None]
            src = np.floor((s + n // 2) / n).astype(np.uint8)
        img = cv2.resize(src, (dw, dh)) if src.shape[:2] != (dh, dw) else src
        x = (img.astype(np.float32) * np.float32(1 / 255.0) - self.mean) / self.std
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        # Inputs over 1280 x 1280 run in tiles overlapping by 128 px; the
        # larger probability wins where they overlap.
        tw, th = (dw, dh) if dw * dh <= TILE * TILE else (min(dw, TILE), min(dh, TILE))
        prob = np.zeros((dh, dw), np.float32)
        for ty in tile_starts(dh, th):
            for tx in tile_starts(dw, tw):
                t = np.ascontiguousarray(x[:, :, ty : ty + th, tx : tx + tw])
                p = self.det.run(None, {self.det.get_inputs()[0].name: t})[0][0, 0]
                prob[ty : ty + th, tx : tx + tw] = np.maximum(prob[ty : ty + th, tx : tx + tw], p)
        return self.db(prob, w, h)

    def db(self, prob, dest_w, dest_h):
        height, width = prob.shape
        bitmap = (prob > self.thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for contour in contours[: self.max_candidates]:
            points, sside = mini_box(contour)
            if sside < 3:
                continue
            score = box_score_fast(prob, points)
            if score < self.box_thresh:
                continue
            grown = unclip(points, self.unclip_ratio)
            if grown is None:
                continue
            box, sside = mini_box(grown.reshape(-1, 1, 2))
            if sside < 5:
                continue
            box[:, 0] = np.clip(np.round(box[:, 0] / width * dest_w), 0, dest_w)
            box[:, 1] = np.clip(np.round(box[:, 1] / height * dest_h), 0, dest_h)
            box = order_clockwise(box.astype(np.int32).astype(np.float32))
            box[:, 0] = np.clip(box[:, 0], 0, dest_w - 1).astype(np.int32)
            box[:, 1] = np.clip(box[:, 1], 0, dest_h - 1).astype(np.int32)
            if int(np.linalg.norm(box[0] - box[1])) <= 3 or int(np.linalg.norm(box[0] - box[3])) <= 3:
                continue
            out.append((box, score))
        return out

    # -- recognition --

    def crop(self, bgr, box):
        w = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
        h = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        m = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
        c = cv2.warpPerspective(bgr, m, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=self.interp)
        if h / w >= 1.5:
            c = np.rot90(c)
        return c

    def rec_input(self, crop, width):
        ratio = crop.shape[1] / crop.shape[0]
        rw = min(max(int(math.ceil(self.rec_h * ratio)), 1), width)
        r = cv2.resize(crop, (rw, self.rec_h)).astype(np.float32)
        r = r.transpose(2, 0, 1) / 255
        r -= 0.5
        r /= 0.5
        out = np.zeros((3, self.rec_h, width), np.float32)
        out[:, :, :rw] = r
        return out

    def recognize_crops(self, crops):
        ratios = [c.shape[1] / c.shape[0] for c in crops]
        order = sorted(range(len(crops)), key=lambda i: ratios[i])
        res = [("", 0.0)] * len(crops)
        for b in range(0, len(order), self.rec_batch):
            idx = order[b : b + self.rec_batch]
            max_ratio = max([self.rec_w / self.rec_h] + [ratios[i] for i in idx])
            width = min(max(int(self.rec_h * max_ratio), 1), self.rec_max_width)
            x = np.stack([self.rec_input(crops[i], width) for i in idx])
            probs = self.rec.run(None, {self.rec.get_inputs()[0].name: x})[0]
            for i, p in zip(idx, probs):
                res[i] = ctc_decode(p, self.dict)
        return res

    def __call__(self, rgb):
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        boxes = self.detect(bgr)
        crops = [self.crop(bgr, b) for b, _ in boxes]
        texts = self.recognize_crops(crops)
        # Low-confidence crops are read again upside down (gy-ocr's retry).
        retry = [i for i, (_, s) in enumerate(texts) if s < self.flip_below]
        if retry:
            again = self.recognize_crops([np.ascontiguousarray(np.rot90(crops[i], 2)) for i in retry])
            for i, (t, s) in zip(retry, again):
                if s >= 0.85 and s > texts[i][1] + 0.1:
                    texts[i] = (t, s)
        lines = [(b, s, t.strip()) for (b, _), (t, s) in zip(boxes, texts) if s >= self.score_thresh and t.strip()]
        return [lines[i] for row in reading_rows([l[0] for l in lines]) for i in row]


def mini_box(contour):
    rect = cv2.minAreaRect(contour)
    pts = sorted(list(cv2.boxPoints(rect)), key=lambda p: p[0])
    i1, i4 = (0, 1) if pts[1][1] > pts[0][1] else (1, 0)
    i2, i3 = (2, 3) if pts[3][1] > pts[2][1] else (3, 2)
    return np.array([pts[i1], pts[i2], pts[i3], pts[i4]]), min(rect[1])


def box_score_fast(prob, box):
    h, w = prob.shape
    b = box.copy()
    xmin = np.clip(np.floor(b[:, 0].min()).astype(np.int32), 0, w - 1)
    xmax = np.clip(np.ceil(b[:, 0].max()).astype(np.int32), 0, w - 1)
    ymin = np.clip(np.floor(b[:, 1].min()).astype(np.int32), 0, h - 1)
    ymax = np.clip(np.ceil(b[:, 1].max()).astype(np.int32), 0, h - 1)
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), np.uint8)
    b[:, 0] -= xmin
    b[:, 1] -= ymin
    cv2.fillPoly(mask, b.reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(prob[ymin : ymax + 1, xmin : xmax + 1], mask)[0]


def unclip(box, ratio):
    pts = box.astype(np.float32).reshape(-1, 1, 2)
    area, length = cv2.contourArea(pts), cv2.arcLength(pts, True)
    if length == 0:
        return None
    off = pyclipper.PyclipperOffset()
    off.AddPath([tuple(p) for p in box.tolist()], pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    out = off.Execute(area * ratio / length)
    if len(out) != 1:
        return None
    return np.array(out[0], np.float32)


def order_clockwise(pts):
    xs = pts[np.argsort(pts[:, 0], kind="stable")]
    left, right = xs[:2], xs[2:]
    tl, bl = left[np.argsort(left[:, 1], kind="stable")]
    tr, br = right[np.argsort(right[:, 1], kind="stable")]
    return np.array([tl, tr, br, bl], np.float32)


def ctc_decode(probs, chars):
    idx, conf = probs.argmax(axis=1), probs.max(axis=1)
    keep = idx != 0
    keep[1:] &= idx[1:] != idx[:-1]
    text = "".join(chars[i - 1] if i - 1 < len(chars) else " " for i in idx[keep])
    return text, float(conf[keep].mean()) if keep.any() else 0.0


def reading_rows(quads):
    """gy-ocr's reading order (see crates/ocr/src/order.rs)."""
    geo = []
    for i, q in enumerate(quads):
        q = np.asarray(q, np.float64)
        cy = q[:, 1].mean()
        h = max((np.linalg.norm(q[0] - q[3]) + np.linalg.norm(q[1] - q[2])) / 2, 1.0)
        geo.append((cy, q[:, 0].min(), h, i))
    geo.sort()
    rows = []
    for cy, left, h, i in geo:
        if rows:
            r = rows[-1]
            rcy = sum(g[0] for g in r) / len(r)
            rh = sum(g[2] for g in r) / len(r)
            if abs(cy - rcy) < 0.5 * (h + rh) / 2:
                r.append((cy, left, h, i))
                continue
        rows.append([(cy, left, h, i)])
    return [[g[3] for g in sorted(r, key=lambda g: g[1])] for r in rows]


def rapidocr_engine(det, rec, rec_yml, threads, workdir):
    from rapidocr import RapidOCR

    # RapidOCR reads the dictionary from a text file, one entry per line.
    keys = os.path.join(workdir, "rapidocr_dict.txt")
    chars = yaml.safe_load(open(rec_yml, encoding="utf-8"))["PostProcess"]["character_dict"]
    with open(keys, "w", encoding="utf-8") as f:
        f.write("\n".join(chars) + "\n")
    eng = RapidOCR(params={
        "Global.use_cls": False,
        "Global.use_preprocess_img": False,
        "Global.use_vertical_padding": False,
        "Global.log_level": "error",
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.model_path": det,
        "Det.limit_side_len": 64,
        "Det.limit_type": "min",
        "Det.mean": [0.485, 0.456, 0.406],
        "Det.std": [0.229, 0.224, 0.225],
        "Det.box_thresh": 0.6,
        "Det.unclip_ratio": 1.5,
        "Det.use_dilation": False,
        "Rec.model_path": rec,
        "Rec.rec_keys_path": keys,
    })

    def run(rgb):
        out = eng(np.ascontiguousarray(rgb[:, :, ::-1]))
        if out.boxes is None or out.txts is None:
            return []
        lines = [(np.asarray(b, np.float32), float(s), t.strip()) for b, t, s in zip(out.boxes, out.txts, out.scores) if t.strip()]
        return [lines[i] for row in reading_rows([l[0] for l in lines]) for i in row]

    return run


def load_rgb(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return np.asarray(img.convert("RGB"))


def cmd_run(a):
    models = a.models
    det = a.det or f"{models}/PP-OCRv5_mobile_det/inference.onnx"
    rec = a.rec or f"{models}/PP-OCRv5_mobile_rec/inference.onnx"
    yml = a.rec_yml or f"{models}/PP-OCRv5_mobile_rec/inference.yml"
    os.makedirs(a.out, exist_ok=True)
    if a.impl == "rapidocr":
        engine, suffix = rapidocr_engine(det, rec, yml, a.threads, a.out), "rapid"
    else:
        engine = Reference(det, rec, yml, a.threads, a.det_min_side, a.det_max_short_side, a.det_max_pixels, a.rec_batch,
                           a.rec_min_width, a.interp, a.flip_below)
        suffix = "ref"
    suffix = a.suffix or suffix
    for path in a.images:
        rgb = load_rgb(path)
        t = time.perf_counter()
        lines = engine(rgb)
        ms = (time.perf_counter() - t) * 1e3
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(os.path.join(a.out, f"{stem}.{suffix}.tsv"), "w", encoding="utf-8") as f:
            for q, s, t in lines:
                corners = ";".join(f"{float(x):g},{float(y):g}" for x, y in np.asarray(q).reshape(4, 2))
                f.write(f"{corners}\t{s:.5f}\t{t}\n")
        print(f"{path}: {rgb.shape[1]}x{rgb.shape[0]} {ms:.0f} ms, {len(lines)} lines", file=sys.stderr)


# --------------------------------------------------------------------------
# Reports


def read_tsv(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            corners, score, text = line.split("\t", 2)
            q = np.array([[float(v) for v in c.split(",")] for c in corners.split(";")], np.float32)
            out.append((q, float(score), text))
    return out


def is_cjk(c):
    return ord(c) > 0x2E7F


def normalize(s):
    """Collapses whitespace and drops spaces next to CJK characters (the
    recogniser rarely emits them, the expected texts have them)."""
    rows = []
    for row in s.split("\n"):
        words = row.split()
        out = ""
        for w in words:
            if out and not (is_cjk(out[-1]) or is_cjk(w[0])):
                out += " "
            out += w
        rows.append(out)
    return "\n".join(r for r in rows if r)


def text_of(lines):
    quads = [q for q, _, _ in lines]
    return "\n".join(" ".join(lines[i][2] for i in row) for row in reading_rows(quads))


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def iou(a, b):
    pa, pb = a.reshape(-1, 1, 2).astype(np.float32), b.reshape(-1, 1, 2).astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    union = cv2.contourArea(pa) + cv2.contourArea(pb) - inter
    return inter / union if union > 0 else 0.0


def cmd_report(a):
    cases = sorted(glob.glob(os.path.join(a.cases, "*.expected.txt")))
    tot = {"chars": 0, "edits": 0, "items": 0, "found": 0, "exact": 0, "exact_n": 0}
    agree = {"ref": 0, "matched": 0, "same": 0, "iou": 0.0, "corner": 0.0, "extra": 0}
    print(f"{'case':<16} {'kind':<6} {'CER':>7} {'items':>7} {'exact':>6}" + ("   agree: matched  same-text  mean-IoU  extra" if a.against else ""))
    for exp_path in cases:
        name = os.path.basename(exp_path)[: -len(".expected.txt")]
        run = os.path.join(a.runs, f"{name}.{a.suffix}.tsv")
        if not os.path.exists(run):
            continue
        kind = open(os.path.join(a.cases, f"{name}.kind")).read().strip()
        expected = normalize(open(exp_path, encoding="utf-8").read())
        items = [normalize(s) for s in open(os.path.join(a.cases, f"{name}.items.txt"), encoding="utf-8").read().split("\n") if s.strip()]
        lines = read_tsv(run)
        got = normalize(text_of(lines))
        edits = levenshtein(got, expected)
        found = sum(1 for s in items if s in got)
        exact = got == expected
        row = f"{name:<16} {kind:<6} {edits / max(len(expected), 1):7.2%} {found:>3}/{len(items):<3} {('yes' if exact else 'no'):>6}"
        if kind != "hard":
            tot["chars"] += len(expected)
            tot["edits"] += edits
            tot["items"] += len(items)
            tot["found"] += found
            if kind == "exact":
                tot["exact_n"] += 1
                tot["exact"] += exact
        if a.against:
            other = os.path.join(a.runs, f"{name}.{a.against}.tsv")
            if os.path.exists(other):
                ref = read_tsv(other)
                m = same = 0
                ious = []
                used = set()
                for q, _, t in ref:
                    best = max(range(len(lines)), key=lambda i: iou(q, lines[i][0]), default=None)
                    if best is None:
                        continue
                    v = iou(q, lines[best][0])
                    if v >= 0.5:
                        m += 1
                        used.add(best)
                        ious.append(v)
                        same += lines[best][2] == t
                extra = len(lines) - len(used)
                row += f"   {m:>3}/{len(ref):<3}  {same:>3}/{m:<3}    {np.mean(ious) if ious else 0:.3f}   {extra}"
                agree["ref"] += len(ref)
                agree["matched"] += m
                agree["same"] += same
                agree["iou"] += sum(ious)
                agree["extra"] += extra
        print(row)
        if a.verbose and not exact:
            print("    got:      " + got.replace("\n", " | "))
            print("    expected: " + expected.replace("\n", " | "))
    print(f"\ntotal (excluding hard): CER {tot['edits'] / max(tot['chars'], 1):.2%}, items {tot['found']}/{tot['items']}, exact cases {tot['exact']}/{tot['exact_n']}")
    if a.against and agree["ref"]:
        print(f"agreement with {a.against}: matched {agree['matched']}/{agree['ref']} lines, identical text {agree['same']}/{agree['matched']}, "
              f"mean IoU {agree['iou'] / max(agree['matched'], 1):.3f}, unmatched {a.suffix} lines {agree['extra']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a reference pipeline over images")
    r.add_argument("images", nargs="+")
    r.add_argument("--out", required=True)
    r.add_argument("--impl", choices=["ref", "rapidocr"], default="ref")
    r.add_argument("--suffix")
    r.add_argument("--models", default=MODELS)
    r.add_argument("--det")
    r.add_argument("--rec")
    r.add_argument("--rec-yml")
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--det-min-side", type=int, default=64)
    r.add_argument("--det-max-short-side", type=int, default=736)
    r.add_argument("--det-max-pixels", type=int, default=8 << 20)
    r.add_argument("--rec-batch", type=int, default=1)
    r.add_argument("--rec-min-width", type=int)
    r.add_argument("--interp", choices=["linear", "cubic"], default="linear")
    r.add_argument("--flip-below", type=float, default=0.8)
    r.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="score runs against expected texts")
    p.add_argument("--cases", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--suffix", default="rs")
    p.add_argument("--against")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_report)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
