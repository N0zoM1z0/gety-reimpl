# Architecture

gety-reimpl is one native host process plus thin front ends. Everything
that indexes, extracts, ranks or answers queries is OS-independent Rust;
platform code sits behind small traits so the same host runs on Windows
first and macOS/Linux later.

## Process model

```text
 ┌──────────────────────────────── gyd (user, unelevated) ─────────────────────────────┐
 │ host: settings · connectors · scheduler/compute governor · CLI/REST/MCP endpoints   │
 │   search: title (matcher) + content (fts) + semantic (vector) → fusion → snippets  │
 │   catalog (columnar doc table, folder tree) ◄── sources: folder walk + watcher,    │
 │                                                 NTFS MFT + USN, custom connectors  │
 │   extraction pipeline: fast text → deep (PDF layout, OCR) → chunks → embeddings    │
 │   inference: one shared int8 runtime for the embedding and OCR models             │
 └──────▲──────────────▲────────────────────▲────────────────────────▲───────────────┘
        │ local socket │ HTTP 127.0.0.1    │ stdio (spawned)        │ named pipe
   gety CLI / UI    REST + MCP clients   custom connector runtime   gy-service (Windows, SYSTEM,
   (same protocol)  (+ stdio MCP bridge)                             read-only volume handles)
```

- The desktop UI is a client of the host like the CLI, so a headless host
  (server, other platforms) and a native shell share one code path. The
  Windows shell is native (Win32 + Direct2D/DirectWrite, reusing
  listary-reimpl's renderer); previews use the system's preview handlers or
  the WebView2 PDF viewer only while a preview is open. Other platforms get
  native shells or a host-served web UI later.
- No WebView, no Deno, no ONNX Runtime and no download helper are loaded
  unless the feature that needs them is in use.

## Crates (planned; `gy-` prefix)

```text
gy-core      shared types: document ids, doc types, match strategies, errors      ✔ P0
gy-matcher   title matching: keyword, prefix, pinyin (from lr-matcher)            ✔ P1
gy-catalog   columnar document table, types, filters, snapshot (from lr-index)    ✔ P1
gy-fs        portable folder walker and change watchers (ReadDirectoryChangesW,
             inotify, polling) and per-directory sync                             ✔ P1
gy-ntfs      MFT reader and USN journal (from lr-ntfs; Windows parts gated)        ✔ P1
gy-service   elevated read-only volume-handle broker (from lr-service, Windows)   ✔ P1
gy-text      normalisation (case, diacritics, scripts), tokenizer (CJK aware),
             snippets with UTF-16 highlight ranges                                P2
gy-extract   text extraction: plain text + encodings, Markdown, HTML→Markdown,
             DOCX/PPTX/XLSX/ODF (zip + XML), PDF (PDFium, loaded dynamically),
             HWP; Windows IFilter only as an optional fallback                    P2
gy-fts       full-text index: memory-mapped immutable segments, tombstones in an
             atomic manifest, merges, zstd document store, BM25, snippets          ✔ P2
gy-infer     int8 transformer inference (BERT encoder; OCR det/rec), memory-mapped
             weights, SIMD kernels; optional ONNX Runtime backend for parity      P3
gy-embed     XLM-R SentencePiece tokenizer, token text splitter, pooling          P3
gy-vector    flat int8 vectors, coarse 4-bit/binary prefilter + exact rescoring   P3
gy-ocr       PP-OCR-style detection + recognition on gy-infer; platform OCR
             (Windows.Media.Ocr, macOS Vision) as optional backends               P6
gy-search    query parsing, the three retrieval paths, weighted reciprocal-rank
             fusion, filters (connector, extension, folder, time, workspace), facets P2–P3
gy-host      the daemon: connectors, queues, compute governor, settings, endpoints P4
gy-net       blocking HTTPS (rustls): redirects, env proxies, verified resumable
             downloads (connector packages, the Deno runtime, models)             ✔ P6
gy-connect   custom connectors: manifests, Deno sandbox flags, own runner + SDK,
             GitHub/npm installers, version switching, poll scheduler             ✔ P6
gy-cli       `gety`-compatible command line + stdio MCP bridge                     P4
gy-app       Windows desktop shell: tray, hotkey, search window, preview, settings ✔ P5
gy-oracle    differential harness against the reference (Windows)                 ✔ P0
```

## Data layout (planned)

| Data | Reference | gety-reimpl |
| --- | --- | --- |
| Documents and titles | SQLite table per connector, hydrated into memory at start | Columnar table (≈25 bytes + name per row, as in listary-reimpl), snapshot + append-only journal, loaded with a few large reads |
| Full text | Plain `content` column + FTS5 (contentless) | `gy-fts`: immutable memory-mapped segment files (zstd-3 document store in ~64 KiB blocks, front-coded term dictionary, varint doc-gap + tf postings without positions, stored unions for heavy 1–3 character prefixes, per-document keys and token counts) listed with their tombstones in a `MANIFEST` replaced atomically per commit; an in-memory write buffer, logarithmic merges; snippets rebuilt from the stored text. ≈ 14 % of the text for postings + dictionaries |
| Embeddings | int8 BLOB per chunk in SQLite + Q4 copy in memory | One flat file of int8 vectors (memory-mapped) + a compact coarse code for the first pass |
| Queues | SQLite tables | Derived from per-document extraction state in the catalog; no separate queue store |
| Settings, connectors, workspaces | JSON + SQLite rows | JSON files written atomically |
| Models | ORT session with a mapped copy | Weights memory-mapped; the 96 MB token-embedding table is paged in by row, so only touched rows become resident |

## Performance levers

- Only the work a query needs: title and content paths prune by score
  upper bounds (block-max), semantic search scans compact codes and
  rescores a short list.
- Incremental work everywhere: USN/watchers feed changes; content hashes
  skip re-extraction and re-embedding of unchanged text.
- Models load on first use and unload when idle; inference runs at low
  priority, paced by the compute governor (battery, user activity, pause,
  boost).
