# gety-reimpl

An independent, high-performance **Rust** reimplementation of
[Gety](https://gety.ai/), the local AI search for documents: file names,
full text and meaning, over folders, whole drives and custom sources, with
a CLI, a REST API and an MCP server for AI clients.

This is a *reimplementation*, not a reconstruction: the goal is feature and
interface parity with Gety 0.8.0 while being much lighter and faster, not
byte-for-byte equivalence. The reference install is studied for behaviour,
data formats and interfaces; all code here is written from those
specifications. Every feature the reference limits on its free plan is an
ordinary, unlimited feature here; there is no account of any kind.

> Not affiliated with or endorsed by the makers of Gety. "Gety" names the
> reference application this project is compatible with.

## Why

The reference is a Tauri 2 app (WebView2 + React) over a Rust core that
keeps everything in SQLite (FTS5 for full text, int8 embeddings in BLOBs)
and runs its models through ONNX Runtime, with Deno, aria2 and a crash
reporter alongside. On the development machine it holds **~569 MB** of
private memory with the window closed for 13 k documents, ships ~284 MB of
binaries and keeps ~304 MB of models on disk.

gety-reimpl keeps the same pipeline — title, full-text and semantic
retrieval fused into one ranking — in one native host process with its own
compact index formats, memory-mapped int8 models and nothing loaded that a
feature in use does not need. It is cross-platform: the core, including
inference and OCR, is OS-independent Rust, and the platform pieces
(NTFS/USN, watchers, IPC, power, the desktop shell) sit behind traits or
`cfg` gates.

| | Reference 0.8.0 | gety-reimpl |
| --- | ---: | ---: |
| Host private memory, idle | ~569 MB (13 k documents, models loaded) | 12–19 MB (100 k documents); 53 MB with the embedding model loaded |
| Desktop app, idle | WebView2 app (not measured) | 12–19 MB |
| Binaries | ~284 MB installed | ~20 MB (app + CLI, stripped) + PDFium 8 MB on first use |
| Models on disk | ~304 MB | ~151 MB (embedding 130 MB, OCR 21 MB), on first use |
| Full-text index, 612 MB of real documents | 162–170 MB | 41 MB |
| Search over REST, 20 k real documents, Windows (p50 / p99) | 131 / 509 ms | 21 / 52 ms |
| Title + content query, 100 k synthetic / real documents (p99, Linux) | — | 11–14 ms / 31 ms |
| Semantic query incl. embedding | not measured | 3–10 ms |
| Embedding speed, same model | ONNX Runtime | 1.3–2× faster |
| OCR models, one thread (detector 736×1312 / recogniser 48×320) | ONNX Runtime 670–720 / 35 ms | 360–420 / 31–34 ms |

Details and conditions: [docs/performance-baseline.md](docs/performance-baseline.md).

## Status

P0–P6 are done; see
[ROADMAP.md](ROADMAP.md) for each phase's gate and the honest results.
Against the reference on the synthetic oracle corpus:

- title search: identical results and ranks (41/41 queries, ties as sets);
- lexical search (title + full text): the same documents and match
  strategies for 41/41 queries, the same order for 26/41;
- semantic search with the reference's own model read in place: chunk
  vectors at cosine 0.9976 (median) to the reference's, semantic top-10
  overlap 96 %;
- snippets: every word the reference highlights is highlighted for 40/41
  queries (title-only matches get the reference's lead, a whole query
  phrase one highlight);
- REST API: the reference's envelope, request fields and answer shapes,
  PDF page numbers and page ranges included;
- custom connectors: the reference's published connector packages run
  unchanged.

`gy serve` runs the host (CLI socket, REST, MCP, web UI) on Windows,
Linux and macOS; `gety-reimpl.exe` is the Windows desktop app. Models
(multilingual-e5-small, PP-OCRv5) and PDFium are pinned, hash-checked
downloads fetched on first use.

## Install (Windows)

Download `gety-reimpl-<version>-windows-x64.zip` from the
[releases](https://github.com/N0zoM1z0/gety-reimpl/releases), unpack it
anywhere (no installer, nothing written outside the folder and
`%APPDATA%\gety-reimpl`) and run `gety-reimpl.exe`:

| File | |
| --- | --- |
| `gety-reimpl.exe` | the desktop app (tray, `Alt+Space` search window, preview, settings); embeds the host |
| `gy.exe` | the command line (`gy search …`, `gy status`, `gy serve` for a host without a window) |
| `gy-service.exe` | optional: `gy-service install` (elevated, once) lets the host read NTFS volumes (MFT + USN journal) without running elevated |
| `pdfium.dll` | PDF text and page rendering |

The embedding and OCR models (~150 MB) download on first use, checked
against pinned hashes; `gy assets export/import` moves them to offline
machines. Linux and macOS: `gy serve` (host, REST, MCP, web UI) from the
Linux archive or a source build. [docs/usage.md](docs/usage.md) has the
rest.

## Workspace

```text
crates/
  core/      gy-core      shared types: document ids, doc types, match strategies, time
  matcher/   gy-matcher   title matching (keyword, prefix, pinyin)
  catalog/   gy-catalog   columnar document table, file types, filters, snapshots
  fs/        gy-fs        folder walker, per-directory sync, change watchers
  ntfs/      gy-ntfs      MFT reader and USN journal
  service/   gy-service   elevated volume-handle broker (Windows)
  text/      gy-text      folding, tokenizer, query parsing
  extract/   gy-extract   text extraction for every supported format
  fts/       gy-fts       full-text index (segments, zstd store, BM25, snippets)
  search/    gy-search    title path, scopes, score fusion
  infer/     gy-infer     pure-Rust ONNX inference (int8 encoders, OCR models)
  ocr/       gy-ocr       image decoding and PP-OCRv5 text detection + recognition
  embed/     gy-embed     XLM-R tokenizer, text splitter, pooling
  vector/    gy-vector    int8 vector store
  semantic/  gy-semantic  embedding queue and semantic search
  host/      gy-host      the host: sources, queues, governor, search, CLI socket, REST, MCP, web UI
  runtime/   gy-runtime   assembles a host from the engines; models, PDFium, power
  net/       gy-net       HTTPS and verified resumable downloads
  connect/   gy-connect   custom (Deno) connectors
  cli/       gy-cli       `gy`: gety-compatible CLI, `serve`, MCP stdio bridge
  app/       gy-app       gety-reimpl.exe: tray, hotkey, search window with preview, settings (Windows)
oracle/                   gy-oracle: runs the reference host invisibly and drives its CLI
tools/                    RE helpers, oracle comparisons, benchmarks (outputs stay in re-cache/ or build/)
scripts/                  oracle-run, ours-run, perf-run, app-check, re-dump
docs/                     architecture, usage, inference, feature inventory, RE specifications
```

## Documentation

- [AGENTS.md](AGENTS.md) — working on this repository: rules, workflow, open work
- [Roadmap](ROADMAP.md) — phases P0–P6 and their gates
- [Usage](docs/usage.md) — the desktop app, `gy serve` and the CLI, MCP keys
- [Inference](docs/inference.md) — the ONNX engine: operators, kernels, parity with ONNX Runtime
- [OCR](docs/ocr.md) — the OCR pipeline, parameters, accuracy and speed
- [Architecture](docs/architecture.md) — process model, crates, data layout, performance levers
- [Feature inventory](docs/feature-inventory.md) — parity matrix
- [Binary inventory](docs/binary-inventory.md) — pinned reference build
- [Performance baseline](docs/performance-baseline.md)
- [Reverse-engineering notes](docs/reverse-engineering/README.md) — architecture, storage, interfaces, measured search behaviour, paid-plan boundary

## Build

```bash
cargo test --release --workspace                         # all tests; model tests skip when models/fixtures are absent
cargo build --release --target x86_64-pc-windows-gnu     # Windows binaries from WSL2
./scripts/oracle-run.sh                                  # reference results on the synthetic corpus
./scripts/ours-run.sh [--semantic]                       # our results on the same corpus
python3 -I tools/oracle/compare.py build/oracle/ref.jsonl build/ours/ours.jsonl
./scripts/perf-run.sh                                    # indexing, memory, latency on 100 k documents
```

## Clean-room boundary

- No vendor binaries, models, extracted front-end code, decompiler output,
  analyzer databases or user data are committed. Raw analysis output stays
  in the gitignored `re-cache/`.
- `docs/reverse-engineering/` holds specifications written in our own words:
  interfaces, data formats, behaviour and test vectors.
- Account, subscription, quota, telemetry and update services of the
  reference are documented for completeness but never reimplemented,
  patched or bypassed. The reference's obfuscated OCR model is not touched.
- Reference applications are only ever run on a private, invisible desktop
  over an isolated profile.

## License

[MIT](LICENSE)
