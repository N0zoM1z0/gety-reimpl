# Performance Baseline

## Reference (Gety 0.8.0, development machine)

| Metric | Value | Source |
| --- | ---: | --- |
| `Gety.exe` private bytes, window closed, 13,480 documents, models loaded | ~569 MB | `Get-Process` |
| WebView2 tree while the window is open | not measured yet (typical WebView2 apps on this machine: 150–300 MB) | — |
| Install size (binaries, runtime libraries, tokenizer) | ~284 MB | install folder |
| Models on disk: downloaded embedding + OCR + tokenizer (~186 MB) and the derived mappable copy of the embedding model (~118 MB) | ~304 MB | profile |
| Database for 13,480 documents (mostly images awaiting OCR) | 28 MB + 4 MB WAL | profile |
| Title table hydration at start | 13,480 rows in 65 ms | app log |
| Q4 embedding index build at start | 14,059 chunks in 626 ms | app log |
| Synthetic oracle corpus (101 text documents, 165 chunks) indexed incl. embeddings | about a minute, not timed precisely (boost on) | `scripts/oracle-run.sh` |

Query latency of the reference is to be measured through its REST API
(the CLI adds a process start per query) once API keys are scripted in the
oracle.

## gety-reimpl

Measured on the development machine under WSL2 (Linux build, 20 logical
cores shared with other work, load average 8–9 during the runs), with
`scripts/perf-run.sh` on 100 000 synthetic text/Markdown documents
(`tools/bench/gen_bulk.py`, ~2 KB each, Zipf vocabulary), semantic
indexing off; latency over the REST API with a kept-alive connection,
20 query shapes (single words, prefixes, two- and three-word queries,
rare words) × 5 rounds. Memory is Linux RSS / anonymous RSS (the
counterpart of Windows private bytes).

| Metric | Value |
| --- | ---: |
| Index 100 k documents (walk, extract, full text; 4 workers at low priority) | 7.1 s |
| Index on disk (catalog + full text incl. compressed text) | 109 MB for ~200 MB of text |
| Host idle after indexing | 25 MB RSS, 19 MB anonymous |
| Host idle after a restart | 28 MB RSS, 12 MB anonymous |
| Cold start to a serving host (100 k documents) | 82 ms |
| Search latency, title + full text, 100 k documents | p50 10.5 ms, p90 19 ms, p99 27 ms |
| — per stage (`GY_TRACE=1`): title path | 1–5 ms |
| — full text, one word / several words (proximity re-rank of the top 200) | 0.4–3 ms / 6–12 ms |
| — rendering 20 results with snippets | ~1 ms |
| Semantic query incl. query embedding (multilingual-e5-small, 101 documents) | 3–10 ms |
| Host with the embedding model loaded | 82 MB RSS, 53 MB anonymous |
| Embedding throughput vs ONNX Runtime, reference model (`docs/inference.md`) | 1.3–2× faster |
| Desktop app idle (Windows, private bytes; `gy-app` self-test) | 12–17 MB |
| OCR, 1920×1080 screenshot (23 lines), 1 / 2 threads (`docs/ocr.md`) | 1.52 s / 0.98 s |
| OCR, A4 page at 150 DPI, 1 / 2 threads | 1.14 s / 0.82 s |
| OCR peak memory (models ~95 MB + one page or screenshot) | 280–320 MB, released when idle |

The synthetic corpus is a hard case for the proximity re-rank: its
common words occur in nearly every document, so all 200 candidates of a
two-word query hold both words and are re-tokenised; real corpora skip
the candidates holding a single term.

## Targets

| Metric | Target |
| --- | ---: |
| Host private memory, idle, models unloaded (~100 k documents) | < 60 MB — met (12–19 MB) |
| Host private memory while embedding | < 150 MB — met (53 MB) |
| Title + content query, 100 k documents (p99) | < 20 ms — p90 met, p99 27 ms on a loaded machine |
| Semantic query including query embedding (p99, CPU) | < 40 ms — met (≤ 10 ms on 101 documents) |
| Index size on disk vs reference database (text-heavy corpus) | ≤ 50 % — not compared on the same corpus yet |
| Embedding throughput vs reference ONNX Runtime CPU | ≥ 1× — met (1.3–2×) |
| Cold start → host ready (100 k documents) | < 300 ms — met (82 ms) |
