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

## P2 — Extraction and full text ✔

- [x] `gy-extract`: text with encoding detection, Markdown, HTML → Markdown, DOCX/PPTX/XLSX, legacy DOC/PPT/XLS, ODF, EPUB, RTF, HWP 5/HWPX, PDF pages through PDFium (fetched on first use, pinned and hash-checked); no layout blocks yet.
- [x] `gy-text`: folding, the reference's tokenizer (CJK units, identifiers, symbols), query parsing (OR of words, AND within a word, last-token prefix, stopwords), snippets with UTF-16 ranges.
- [x] `gy-fts`: memory-mapped segments, tombstones, logarithmic merges, zstd document store, precomputed prefix unions; crash-safe manifest.
- [x] Content ranking measured on the reference and reproduced: FTS5 `bm25()` bit for bit plus a proximity bonus `0.38·(m−1)/gap` (`docs/reverse-engineering/04-search.md`).
- [x] Fusion (2.0 / 1.0 / 0.7 reciprocal rank), filters, sort by update time, pagination, facets.
- [x] `tools/oracle/compare.py`: our results vs the reference per query and strategy.

**Gate:** lexical results agree with the reference on ≥ 95 % of queries — **partly met**: the same documents for 41/41 queries and the same match strategies for 41/41, the same order for 26/41. The remaining order differences are ties the reference breaks arbitrarily per process (it ties more title scores than its own scoring rule implies) and multi-term content weights that the probe corpus does not pin down.

## P3 — Semantic search ✔

- [x] `gy-infer`: pure-Rust ONNX engine (int8 `MatMulInteger`, AVX2/VNNI kernels, memory-mapped quantised weights); 1.3–2× ONNX Runtime's speed on the reference's model.
- [x] `gy-embed`: XLM-R tokenizer with exact Hugging Face parity, the reference's token splitter (250/50), mean pooling; default model multilingual-e5-small (pinned, downloaded on first use); `general.semantic.model_dir` reads the user's installed reference model in place.
- [x] `gy-vector`: flat int8 store scanned exhaustively with integer dot products; `gy-semantic`: background queue with pacing, idle model unload and the reference's rules (best chunk per document, 30 documents, cosine ≥ 0.70 between int8 vectors).

**Gate:** with the reference model — embeddings cosine ≥ 0.999 to the reference's stored vectors: **not met, median 0.9976 (minimum 0.990)**; the dynamically quantised model amplifies float rounding, and ONNX Runtime differs from itself by as much across optimisation levels. Semantic top-10 overlap ≥ 90 %: **met, 96 %**. Embedding throughput ≥ reference: **met**.

## P4 — Host and interfaces ✔

- [x] `gy-host`: folder and volume sources, reconciliation, extraction workers, a deep-extraction pass (OCR) on a background-priority thread, compute governor (pause for a period or until resumed, boost on AC power, battery saver), status, settings, heap trimming after indexing bursts.
- [x] `gy-cli`: `gety`-compatible commands and JSON output; local socket endpoint (named pipe / Unix socket) and host record; `mcp-proxy` stdio bridge.
- [x] REST `/api/v1` and MCP (Search, GetDoc, ListConnectors, ListWorkspaces) with API/MCP keys, LAN access switch; a host-served web UI. REST answers in the reference's envelope and shapes (checked live, 2026-12-05), PDF page numbers and page ranges included.
- [x] Workspaces, folder filters, facets (connector, extension, update time).
- [x] Data-sharing confirmation (`general.data_sharing_control = ask_every_time`): the desktop app asks before API/MCP clients receive document data; a headless host refuses such requests with the reference's error codes.

**Gate:** the reference CLI's JSON and ours agree on the oracle corpus — met for the response shape and fields the comparison reads (`compare.py` parses both identically); MCP clients configured for the reference should work with our URL and key — the tools, their arguments and the error codes follow the reference's (`03-interfaces.md`), checked by our own MCP tests, not yet against a live reference client.

## P5 — Desktop shell (Windows first)

- [x] Native search window (Direct2D/DirectWrite), hotkey, tray, single instance, results with snippets (`gy-app`, binary `gety-reimpl`).
- [x] Previews: text/Markdown with highlights ✔, images (WIC) ✔, system preview handlers ✔ (`F3`, out of process), PDF pages ✔ (rendered with PDFium on demand, terms highlighted on the page, opened on the first page with a hit; no WebView2).
- [x] Settings ✔ (sources, switches, hotkey, language, data sharing, keys), scope wizard ✔ (first launch and tray), data directory move ✔ (`gy data move`), offline packages ✔ (`gy assets export/import`).
- [x] Drag out (shell data object), English and Simplified Chinese UI (`general.language`).

**Gate:** offscreen render check ✔ (`--screenshot`, `scripts/app-check.sh`); hotkey → visible window < 30 ms — 18–35 ms to a painted window on the self-test's private desktop at 175 % (software Direct2D, warm), 65–110 ms for the first show; idle memory target met ✔ — 14–15 MB private bytes hidden and idle before the first use, 16–18 MB a few seconds after hiding once the wizard, image previews, drag out, a system preview handler and two language switches were used, < 50 MB right after use (`tests/hidden_selftest.rs`).

## P6 — Extensibility and deep extraction

- [x] Custom connectors compatible with the reference's Deno SDK and wire protocol (sandboxed runtime downloaded on demand): `gy-connect` + `gy-net`, spec in [07-connectors.md](docs/reverse-engineering/07-connectors.md).
- [x] OCR on the shared inference layer (open PP-OCRv5 models, cross-platform, `gy-ocr`): images and scanned PDF pages in the deep pass; a 1080p screenshot takes ~1.5 s on one background thread (1.0 s on two).
- [x] HWP 5 and HWPX, legacy Office, ODF, EPUB, RTF.
- [x] Cross-platform host: inotify/polling watchers, Unix sockets, the web UI; the desktop shell is Windows-only for now.

## Out of scope

- **MCP client integrations** (the reference's *Connect AI apps*: writing
  our server into Claude Desktop, Cursor, VS Code and other apps'
  configuration files). Not implemented by decision; the earlier
  `gy-integrate` writer was removed. Users add the MCP address and key
  themselves (`gy mcp add`). The reference's behaviour stays documented
  in `03-interfaces.md`.

## Open work

Measured gaps and unfinished items, roughly by value. Numbers come from the
gates above and [docs/performance-baseline.md](docs/performance-baseline.md).

- **Search latency**: p99 11–14 ms on 100 k synthetic documents and
  31 ms on a corpus of real papers and books (target 20 ms;
  `docs/performance-baseline.md`). Long documents are now bounded: the
  proximity re-rank reads 32 KiB of each candidate and snippets 16 KiB
  (then 128 KiB, then 512 KiB when no match is near the start). The
  first snippet pass still tokenises 16 KiB per result (2.6–4 ms for a
  page of 20 book results). Positions in the postings (the reference's
  exact bonus for every match) remain the structural option; not needed
  at these numbers. The audit of 2026-12-05 (same document) removed the
  other hot spots found in the host.
- **Snippets** (40/41 queries highlight every word the reference
  highlights; title-only matches get the reference's 162-unit lead, the
  whole query phrase is one highlight): the long natural-language query
  differs in window choice, and the reference also highlights non-final
  words as prefixes ("we" in "were").
- **Lexical order** (26/41 identical): the rest are title ties the
  reference breaks arbitrarily per process (not reproducible) and
  three-term content weights the BM25 probe does not pin down
  (`tools/oracle/probe_bm25.py`, 11/13 lists). Needs more probes with
  fresh oracle profiles.
- **OCR speed** (1080p screenshot 1.5 s on one thread, 1.0 s on two
  before the element-wise fusion, which took another 10–15 % off a
  recognition run; both OCR models at or above ONNX Runtime's speed,
  `docs/ocr.md`). What is left is mostly the 1×1 convolution GEMMs and
  the 120 → 18 385 projection (~10 %).
- **NTFS hard links**: the index keeps one name per MFT record, so the
  other links of a hard-linked file are missing (on C: all 3 404 files
  under Program Files the MFT index lacked were extra links of WinSxS
  and WindowsApps files, which the built-in filter excludes anyway). A
  user's document with a second link elsewhere is found under one name.
  Live check of 2026-12-05 (`gy dev ntfs-check`, elevated): C: 1.37 M
  records read in 1.4–2.9 s (catalog 12 MB), D: 0.86 M in 1.3 s; the
  USN journal test passed (create, rename, move, modify, delete); after
  the extension-record size fix, sizes match for every indexed file.
- **MCP compatibility** has not been checked with the reference's own
  `mcp-proxy.exe` against our server.
- **Semantic parity** stops at float noise (document sets Jaccard 0.94);
  nothing further is expected without bit-matching ONNX Runtime.
- **Previews**: PDF layout blocks (page/text/image boxes) are not
  extracted. The desktop preview of a very large document reads its
  whole text to show a 60 k-character window (transient memory).
- **Other platforms**: no native desktop shell outside Windows (the host
  and its web UI run everywhere); `gy-infer` has no NEON kernels.
- **Index size**: 41 MB against the reference's 162–170 MB on the same
  real-document corpus (full text only; `docs/performance-baseline.md`).
  Not compared with embeddings (the reference adds 384 bytes per chunk).
