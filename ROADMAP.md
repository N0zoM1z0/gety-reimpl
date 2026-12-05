# Roadmap

Strategy: measure the reference, build OS-independent cores first and
verify them differentially against the oracle, then wrap them in a host,
its interfaces and a native shell. Each phase ends with a gate checked by a
tool. Feature-level status lives in
[docs/feature-inventory.md](docs/feature-inventory.md).

## P0 — Harness and baseline ✔

- [x] Workspace, MIT license, clean-room `.gitignore` (no vendor files, models or user data).
- [x] Pin the reference binaries (`docs/binary-inventory.md`); PE inventory, crates and module layout (`tools/re/inventory.py`).
- [x] Extract the embedded Tauri front end for behaviour study (`tools/assets/extract_tauri_assets.py`, output in `re-cache/`).
- [x] `gy-oracle`: reference host on an invisible desktop, isolated profile, job-object cleanup, driven through its own CLI.
- [x] Synthetic corpus and query set; `scripts/oracle-run.sh` records reference results with and without semantic search.
- [x] Architecture, storage, interfaces, measured search behaviour (score fusion 72/72), paid-plan/account/telemetry boundary documented.
- [x] Baseline numbers (`docs/performance-baseline.md`).

**Gate:** `scripts/oracle-run.sh` runs end to end without anything appearing on the user's desktop — ✔

## P1 — Catalog and title search

- [ ] Port from listary-reimpl: `lr-ntfs` → `gy-ntfs`, `lr-service` → `gy-service`, `lr-matcher` → `gy-matcher`, `lr-index` → `gy-catalog`.
- [ ] Document table with parent tree, file references as ids, doc types, `hide_from_search`, update times; snapshot + journal.
- [ ] `gy-fs`: folder walk with the reference's built-in filters, globs and exclusions; watcher trait (Windows first).
- [ ] File-type policy table (which types are title-only, text, deep).
- [ ] Title path: folding, prefixes, all-terms rule, ranking; oracle comparison of title-only results (`--match-scope title`).

**Gate:** title results and ranks identical to the reference on the oracle corpus.

## P2 — Extraction and full text

- [ ] `gy-extract`: text + encodings, Markdown, HTML → Markdown, DOCX/PPTX/XLSX/ODF, PDF with pages and blocks.
- [ ] `gy-text`: normalisation, tokenizer (CJK, identifiers, prefixes), snippet generation with UTF-16 ranges.
- [ ] `gy-fts`: segment index, deletes, merges, compressed document store.
- [ ] Content ranking measured against the reference (`bm25_v2`, `min_interval_rank`, stop behaviour) and reproduced.
- [ ] `gy-search`: fusion (2.0 / 1.0 / 0.7 reciprocal rank), filters, sort, pagination.
- [ ] `oracle-diff`: our results vs `ref.jsonl` per query and strategy.

**Gate:** lexical results (title + content) agree with the reference on ≥ 95 % of queries (same documents, same order); snippets cover the same matches.

## P3 — Semantic search

- [ ] `gy-infer`: int8 BERT encoder with memory-mapped weights and SIMD kernels; optional ONNX Runtime backend.
- [ ] `gy-embed`: SentencePiece (XLM-R) tokenizer, token text splitter, pooling; default model multilingual-e5-small, `--model-dir` loads the user's installed reference model in place.
- [ ] `gy-vector`: flat int8 store, coarse first pass, exact rescoring, per-document grouping (30 chunk hits).

**Gate:** with the reference model, embeddings cosine ≥ 0.999 to the reference's stored vectors and semantic top-10 overlap ≥ 90 %; embedding throughput ≥ reference.

## P4 — Host and interfaces

- [ ] `gy-host`: connectors, scheduler, compute governor (pause, boost, battery, priority), status, settings.
- [ ] `gy-cli`: `gety`-compatible commands and JSON output; local socket endpoint and host record.
- [ ] REST `/api/v1` and MCP (Search, GetDoc, ListConnectors, ListWorkspaces) with keys; stdio MCP bridge; data-sharing confirmation.
- [ ] Workspaces, pinned folder filters, facets.

**Gate:** the reference CLI's JSON and ours agree on the oracle corpus; existing MCP client configurations work by changing only the URL/key.

## P5 — Desktop shell (Windows first)

- [ ] Native search window (Direct2D/DirectWrite), hotkey, tray, single instance, results with snippets.
- [ ] Previews: text/Markdown with highlights, system preview handlers, WebView2 PDF viewer on demand.
- [ ] Settings, scope wizard, MCP client integration writer, data directory move, offline packages.

**Gate:** offscreen render check; hotkey → visible window < 30 ms; idle memory target met.

## P6 — Extensibility and deep extraction

- [ ] Custom connectors compatible with the reference's Deno SDK and wire protocol (sandboxed runtime downloaded on demand).
- [ ] OCR on the shared inference layer (open PP-OCR models), platform OCR backends optional; scanned PDFs.
- [ ] HWP and remaining formats; macOS/Linux platform crates and a host-served web UI.
