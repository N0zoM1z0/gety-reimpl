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

Nothing to measure yet.

## Targets

| Metric | Target |
| --- | ---: |
| Host private memory, idle, models unloaded (~100 k documents) | < 60 MB |
| Host private memory while embedding | < 150 MB |
| Title + content query, 100 k documents (p99) | < 20 ms |
| Semantic query including query embedding (p99, CPU) | < 40 ms |
| Index size on disk vs reference database (text-heavy corpus) | ≤ 50 % |
| Embedding throughput vs reference ONNX Runtime CPU | ≥ 1× |
| Cold start → host ready (100 k documents) | < 300 ms |
