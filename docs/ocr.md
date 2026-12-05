# gy-ocr — OCR for images

`crates/ocr` (`gy-ocr`) reads text from images in pure Rust on every
platform: the open PaddleOCR **PP-OCRv5 mobile** detection and recognition
models (Apache-2.0) run on our own ONNX engine (`gy-infer`, see
[inference.md](inference.md)), and images are decoded by the `image`
crate's pure-Rust codecs. No C libraries, no ONNX Runtime, no platform OCR
APIs. The reference's own OCR model is never used or inspected.

```rust
let ocr = gy_ocr::Ocr::load(det_onnx, rec_onnx, rec_yml, 2)?;   // Send + Sync
let img = gy_ocr::decode_image(&bytes)?;                        // png jpeg gif bmp tiff webp
let lines = ocr.recognize(&img)?;                                // Vec<Line { text, score, quad }>
let text = gy_ocr::text_of(&lines);                              // rows joined by '\n'
```

- `decode_image`: PNG, JPEG, GIF (first frame), BMP, TIFF, WebP. AVIF and
  HEIF fail with `Error::Unsupported`; more than 64 MP (`MAX_PIXELS`)
  fails with `Error::TooLarge` before pixel data is decoded. EXIF
  orientation is applied; 16-bit and float images are reduced to 8 bits;
  transparency is composited over white.
- `Image::from_rgb(width, height, rgb)` wraps pixels from elsewhere (e.g.
  `gy_extract` PDF page renderings).
- `Ocr::load_with(det, rec, rec_yml, Params)` exposes every parameter
  below; `Ocr::detect` returns boxes only; `Ocr::release_buffers` drops
  retained scratch memory.

In the host, `gy-runtime` (`crates/runtime/src/ocr.rs`) runs it in the
deep extraction pass: images, and the pages of PDFs without a text layer
(rendered through PDFium at 150 DPI), on one background-priority thread;
the pinned models are downloaded into `<data>/models/pp-ocrv5-mobile-*`
on first use and released after five idle minutes.

Models (not in the repository): `PP-OCRv5_mobile_det/inference.onnx` and
`PP-OCRv5_mobile_rec/inference.onnx` + `inference.yml` (the character
dictionary is `PostProcess.character_dict`, 18 383 entries; the model has
18 385 classes = blank + dictionary + space). `Ocr::load` also reads the
detector's `inference.yml` next to its model when present.

## Pipeline

The standard PaddleOCR / RapidOCR pipeline; numbers from the models'
`inference.yml` where they define them.

| Step | What | Parameters |
| --- | --- | --- |
| Detector input | scale so the shorter side is ≥ 64 and ≤ 736 px and the area ≤ 8 MP (box pre-shrink by an integer factor when reducing ≥ 2x, then bilinear with OpenCV's sampling); round both sides to multiples of 32 (≥ 64); BGR, `(v/255 − mean)/std` | mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225) (`NormalizeImage`) |
| Tiling | inputs over 1280² px (long screenshots) run in ≤ 1280 px tiles overlapping by 128 px; the larger probability wins in overlaps | `det_tile` |
| DB post-processing | threshold the map; 8-connected components (run-length union-find); convex hull → minimum-area rectangle; drop if shorter side < 3; score = mean probability inside the box (fast mode), drop < box_thresh; unclip by `area·ratio/perimeter`; drop if shorter side < 5; scale to the image, round, order clockwise, clip, drop sides ≤ 3 px | thresh 0.3, box_thresh 0.6, unclip_ratio 1.5, max_candidates 1000 (`PostProcess`) |
| Crop | perspective warp of each box to `max(top,bottom) × max(left,right)` px, bilinear, replicated border; rotate 90° CCW if height/width ≥ 1.5 | |
| Recognizer input | height 48, width `ceil(48·w/h)`, padded with 0 to at least 320 (and the batch's widest crop), at most 3200; `(v/255 − 0.5)/0.5`, BGR | `RecResizeImg.image_shape` [3, 48, 320] |
| Batching | one crop per run, crops spread over the threads widest first (`rec_batch` > 1 batches crops of similar aspect ratio) | `rec_batch` 1 |
| CTC decoding | arg-max per step, repeats collapsed, blank (0) dropped, class i → `dict[i−1]`, last class → space; score = mean max-probability of kept steps | `character_dict` |
| Upside-down retry | crops scoring < 0.8 are read again rotated 180°; that reading wins if it scores ≥ 0.85 and 0.1 more | `rec_flip_below` 0.8 |
| Filter | trim; drop empty lines and lines scoring < 0.5 | `rec_score_thresh` 0.5 |
| Reading order | boxes by vertical centre; a box joins the current row if its centre is within half a line height (mean of its height and the row's) of the row's mean centre; rows top to bottom, boxes left to right. `text_of` joins a row with spaces and rows with `\n` | |

Where we differ from the reference implementations, and why:

- **Detector size.** PaddleOCR 2.x limits the longer side to 960 (too
  small for 1080p UI text); PaddleX and RapidOCR keep the native size or
  upscale, which costs 1–1.25 s of detection for a 1080p screenshot on 2
  threads (gy-infer), 10–12 s for a 6000×4000 image capped at 4000 px
  (ONNX Runtime), and splits huge text (130 px headings) into pieces. Limiting the *shorter* side to 736 keeps a 1920×1080
  screenshot at 1312×736 (best small-text recall of 960/1280/1600/full in
  our tests), photos and scans at a size the detector handles well, and
  long screenshots at a legible scale (they are tiled instead of shrunk).
- **Unclip** is computed directly: the boxes are rectangles, and the
  minimum-area rectangle of pyclipper's round-joined offset of a rectangle
  is the rectangle grown by the offset distance. pyclipper's integer
  rounding is not reproduced (boxes differ by 0.6 px on average).
- **Batch size 1** instead of 6: measured 1.4–1.5x faster with gy-infer
  (no padding to the batch's widest crop, activations stay in cache), and
  parallel single-threaded runs were faster than splitting each run over
  the threads.
  Padding short crops to 320 px is kept: without it a few short words were
  misread ("Recent f les").
- **Upside-down retry** replaces PaddleOCR's optional text-line
  orientation classifier (a separate model). Upright lines scored 0.91–1.0
  on our cases (one 9 px line 0.74, retried and kept); upside-down lines
  score 0.4–0.6 as read and 0.97–0.99 rotated. Short words read plausibly when rotated ("Open"
  → "uado", 0.99), hence the thresholds.
- **Crops** use bilinear rather than bicubic sampling (they are not
  scaled by the warp; the resize to 48 px is bilinear in PaddleOCR too).

## Verification

```bash
re-cache/venv/bin/pip install onnxruntime numpy pillow opencv-python-headless pyclipper pyyaml rapidocr
re-cache/venv/bin/python tools/ocr/cases.py --out re-cache/ocr-cases          # synthetic images
re-cache/venv/bin/python tools/ocr/reference.py run --out re-cache/ocr-runs re-cache/ocr-cases/*.*
re-cache/venv/bin/python tools/ocr/reference.py run --impl rapidocr --out re-cache/ocr-runs re-cache/ocr-cases/*.*
cargo run --release -p gy-ocr --example ocr -- --threads 2 --quiet --tsv re-cache/ocr-runs re-cache/ocr-cases/*.*
re-cache/venv/bin/python tools/ocr/reference.py report --cases re-cache/ocr-cases --runs re-cache/ocr-runs --suffix rs --against ref
cargo test -p gy-ocr --release -- --nocapture --test-threads 1
```

- `tools/ocr/cases.py` renders 22 cases with Windows/Linux fonts: English,
  Chinese and mixed paragraphs, a tight single line, text rotated by 8°,
  −20°, ±90° and 180°, a 1920×1080 app screenshot, UI text at 9–20 px, a
  document page, code, a noisy low-quality JPEG, coloured backgrounds,
  11 px text, a 6000×4000 image, a 1080×6000 scrolling capture and the same
  paragraph as GIF/BMP/TIFF/WebP. Each case has the expected reading-order
  text, the list of drawn items and a strictness (`exact`, `fuzzy`,
  `hard`).
- `tools/ocr/reference.py run` is an independent implementation of the
  same pipeline with onnxruntime, OpenCV (`findContours`, `minAreaRect`,
  `fillPoly`, `warpPerspective`, `resize`) and pyclipper, with gy-ocr's
  parameters; `--impl rapidocr` runs RapidOCR 3.10 on the same models,
  configured like PaddleOCR (ImageNet normalisation, thresholds 0.3/0.6,
  unclip 1.5, no dilation, no classifier; it detects at native size).
- `crates/ocr/tests/models.rs` (skipped without models or in debug builds)
  requires exact text for `exact` cases, CER ≤ 15 % and ≥ 80 % of the items
  for `fuzzy` ones, a matching box (IoU ≥ 0.5) for every line of the Python
  reference, the same line count, ≥ 90 % identical text and mean IoU > 0.9,
  identical results from concurrent calls and from 1 vs 2 threads, and
  nothing on blank images. Unit tests cover the YAML reader, decoding of
  every format (encoded in-test, EXIF rotation, alpha, 16-bit, truncated
  and oversized files), resizing/warping, DB geometry, CTC decoding and
  reading order.

Results (2026-12-05, the 20 cases not marked `hard`, 286 drawn items):

| | CER | items found | exact cases |
| --- | --- | --- | --- |
| gy-ocr | 0.60 % | 269 / 286 | 11 / 11 |
| Python reference (same pipeline) | 0.59 % | 269 / 286 | 11 / 11 |
| RapidOCR 3.10, same models | 0.60 % | 267 / 286 | 10 / 11 |

gy-ocr vs the Python reference: 291 / 291 lines matched, 280 identical
texts (96 %), mean box IoU 0.940 (corners differ by 0.6 px on average);
the 11 differing lines are all borderline spacing decisions ("fl at" vs
"flat", "2.4MB" vs "2.4 MB") that flip with sub-pixel box changes, the
two pipelines being equally right. Against RapidOCR: 289 / 291 matched,
274 identical, IoU 0.91 (it detects at native resolution). The `hard`
cases (text rotated 90° counter-clockwise, upside down) are read
correctly thanks to the retry; RapidOCR without its classifier fails them.
The screenshot's 11 % CER is reading order (sidebar and content rows
interleave); its items are 21 / 23. Most misses are spurious spaces inside
words of small UI fonts ("in dex", "win dow": 12 of 180 lines of the
scrolling capture) — a property of the model, shared by both references.

## Performance

Wall time of `recognize` (median of 5, release build, i9-13900H under
WSL2 with other work running, load average 5–7; `--example ocr`;
2026-12-05, after the depthwise-convolution rewrite and with the
recogniser's softmax skipped):

| Image | det input | lines | 1 thread | 2 threads | detection alone (2 t) |
| --- | --- | --- | --- | --- | --- |
| single line 540×38 | 896×64 | 1 | 123 ms | 131 ms | 14 ms |
| paragraph 700×330 (Chinese) | 704×320 | 5 | 403 ms | 277 ms | 76 ms |
| paragraph 900×310 | 896×320 | 5 | 573 ms | 478 ms | 95 ms |
| document page 1240×1754 | 736×1056 | 9 | 1138 ms | 820 ms | 293 ms |
| screenshot 1920×1080 | 1312×736 | 23 | 1523 ms | 979 ms | 409 ms |
| photo-sized 6000×4000 | 1088×736 | 3 | 692 ms | 497 ms | 399 ms |
| scrolling capture 1080×6000 | 736×4096, 4 tiles | 180 | — | 13.5–19 s | 1.8–2.5 s |

Peak RSS of the example (2 threads, one image per process): 95 MB for a
single line (models loaded), 280–320 MB for the document page, screenshot
and 24 MP image, 390 MB for the 1080×6000 capture. The detector needs about 220 bytes per
input pixel (234 MB peak for 1312×736 alone, 108 MB for 640×640):
`det_tile` trades that for repeated work in tile overlaps.
`keep_buffers` (scratch kept between calls) is 32 MB: 128–512 MB showed no
measurable speed-up and raised the peak to 450–530 MB over repeated calls.

Recognition dominates: the PP-OCRv5 mobile recogniser costs ~2.5 GFLOP
per 320 px of line width (about 31–38 ms single-threaded for one
48×320 crop), so time grows with the amount of text: the 23-line
screenshot spends ~0.6 s of its ~1 s there. The 1920×1080 target of
about a second on two threads is met. Model-level comparison with ONNX
Runtime 1.32 (one thread, same machine and hour): detector 736×1312
gy-infer 360–420 ms vs ORT 670–720 ms; recogniser 48×320 gy-infer
31–38 ms vs ORT 35 ms.

What changed the recogniser (2026-12-05): its 5×5 depthwise
convolutions (240 and 480 channels on 12×80 and 6×80 maps) ran at ~16
GFLOP/s, a third of ONNX Runtime's speed, because every kernel tap
re-read and re-wrote the output row. They now copy each input row once
into zero-padded column-phase rows and accumulate a whole output row over
all taps in up to 12 AVX2 registers (0.71 → 0.25 ms per layer; the
detector's 3×3 depthwise layers gain 1.4–1.9×). The final softmax over
18 385 classes is skipped (`Options::output_logits`): greedy CTC takes
the arg-max of the logits and computes `1 / Σ exp(x − max)` only for the
steps it keeps, with identical text and scores. `GY_INFER_PROFILE=1` then
showed convolutions at ~61 % (mostly 1×1, at ONNX Runtime's speed),
element-wise steps at ~22 % and the 120 → 18 385 projection at ~10 %.

The element-wise steps (later on 2026-12-05): the exporter writes each
convolution's bias as a separate broadcast `Add`, which kept the
following chain (learnable affine, HardSwish, affine) out of the
convolution's epilogue. The planner now folds such an `Add` into the
bias and the scalar affine before the activation into the weights (as
batch norms are folded), so every block is one convolution with a
two-step epilogue: no stand-alone element-wise steps remain. A/B on one
thread, minimum of 30 runs, three interleaved rounds under load: 34.8–
37.7 → 29.5–34.9 ms per 48×320 crop (about 10–15 %); text and boxes
unchanged on every case, two scores differ in the fifth decimal.
`GY_INFER_PROFILE=steps` lists every step in order.

## Limitations

- No layout analysis: multi-column pages and side-by-side panes are read
  row by row across columns; vertical CJK text is not supported (columns
  are read as rotated lines).
- Single isolated characters (e.g. a lone `}`) are often not detected.
- Small UI fonts sometimes get spaces inside words; 9–10 px text is
  unreliable; a 4K screen at 100 % scaling is detected at 1/3 scale and
  loses most of its small text (raise `det_max_short_side`).
- Text rotated by 90° counter-clockwise or 180° relies on the score-based
  retry; page-level orientation is not detected, so reading order of an
  upside-down page is reversed.
- Lines wider than 3200 px at 48 px height (≈ 67:1) are squeezed.
- Long images cost time in proportion to their text; the 8 MP detection
  budget shrinks extremely long captures.
- gy-infer's depthwise convolution used to panic on maps narrower than
  their padding (32-px-wide detector inputs); that is fixed in gy-infer,
  but detector inputs are still kept at 64 px or more per side, and any
  panic inside the engine is caught and returned as `Error::Internal`.
- AVIF/HEIF images are rejected (no pure-Rust decoder in the dependency
  set).
