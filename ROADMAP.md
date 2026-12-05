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

## P1 — Catalog and title search ✔

- [x] Ported from listary-reimpl: `lr-ntfs` → `gy-ntfs` (MFT entries now carry sequence numbers and `$DATA` sizes; journal records become `Change`s), `lr-service` → `gy-service`, `lr-matcher` → `gy-matcher`, `lr-index` → `gy-catalog`.
- [x] `gy-catalog`: columnar rows with file references, sizes, FILETIME times, document type and extraction state; built-in type registry with per-type policies; snapshots.
- [x] `gy-fs`: directory listing with file references (`FileIdBothDirectoryInfo` / inode), folder walk, per-directory sync with rename detection, watchers (`ReadDirectoryChangesW`, inotify, polling elsewhere).
- [x] Built-in filters measured with a probe corpus and reproduced (hidden/dot names, system, `~$`, word components `cache/cached/log/logs/temp/tmp`, `node_modules`, `venv`, OS folders below the source root only).
- [x] `gy-search` title path (Listary-lineage keyword scoring, parallel masked scan), scope filters, weighted reciprocal-rank fusion; `gy` developer CLI.

**Gate:** title results and ranks identical to the reference on the oracle corpus — ✔ 41/41 queries (`tools/oracle/compare_title.py`, ties as sets); indexed document set identical (101/101 corpus, 170/170 filter probe).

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

- [x] Native search window (Direct2D/DirectWrite), hotkey, tray, single instance, results with snippets (`gy-app`, binary `gety-reimpl`).
- [ ] Previews: text/Markdown with highlights ✔, system preview handlers, WebView2 PDF viewer on demand.
- [ ] Settings ✔ (sources, switches, hotkey, keys), scope wizard, MCP client integration writer ✔ (Claude Desktop, Cursor, VS Code), data directory move, offline packages.

**Gate:** offscreen render check ✔ (`--screenshot`, `scripts/app-check.sh`); hotkey → visible window < 30 ms — 18–35 ms to a painted window on the self-test's private desktop at 175 % (software Direct2D, warm), 65–110 ms for the first show; idle memory target met ✔ — 12–16 MB private bytes hidden and idle, < 50 MB right after use (`tests/hidden_selftest.rs`).

## P6 — Extensibility and deep extraction

- [x] Custom connectors compatible with the reference's Deno SDK and wire protocol (sandboxed runtime downloaded on demand): `gy-connect` + `gy-net`, spec in [07-connectors.md](docs/reverse-engineering/07-connectors.md).
- [ ] OCR on the shared inference layer (open PP-OCR models), platform OCR backends optional; scanned PDFs.
- [ ] HWP and remaining formats; macOS/Linux platform crates and a host-served web UI.
