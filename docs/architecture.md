# Architecture

gety-reimpl is one native host process plus thin front ends. Everything
that indexes, extracts, ranks or answers queries is OS-independent Rust;
platform code (NTFS/USN, watchers, IPC, power, the desktop shell) sits
behind small traits or `cfg` gates, so the host runs on Windows, Linux and
macOS; the native desktop shell is Windows-only for now.

## Process model

```text
 ┌──────────────── host: `gy serve` or the desktop app (user, unelevated) ─────────────┐
 │ host: settings · connectors · scheduler/compute governor · CLI/REST/MCP endpoints   │
 │   search: title (matcher) + content (fts) + semantic (vector) → fusion → snippets  │
 │   catalog (columnar doc table, folder tree) ◄── sources: folder walk + watcher,    │
 │                                                 NTFS MFT + USN, custom connectors  │
 │   extraction: fast text → deep pass (OCR: images, scanned PDF pages) → embeddings  │
 │   inference: one shared int8 runtime for the embedding and OCR models             │
 └──────▲──────────────▲────────────────────▲────────────────────────▲───────────────┘
        │ local socket │ HTTP 127.0.0.1    │ stdio (spawned)        │ named pipe
   gy CLI / app     REST + MCP clients   custom connector runtime   gy-service (Windows, SYSTEM,
   (same protocol)  (+ stdio MCP bridge)                             read-only volume handles)
```

- The desktop app embeds the host in-process (`gy_runtime::start`) and
  talks to it directly; the CLI, REST/MCP clients and the web UI reach the
  same host through its endpoints, so a headless `gy serve` and the app
  share one code path. The Windows shell is native (Win32 +
  Direct2D/DirectWrite); its preview shows the extracted text with
  highlights and images, and on request (F3) the system's preview handler
  for the file type, run out of process. Other platforms use the
  host-served web UI.
- No WebView and no ONNX Runtime at all; Deno, PDFium and the models are
  downloaded and loaded only when a feature needs them.

## Crates (`gy-` prefix)

```text
gy-core      shared types: document ids, doc types, match strategies, time       ✔ P0
gy-matcher   title matching: keyword, prefix, pinyin (from lr-matcher)            ✔ P1
gy-catalog   columnar document table, types, filters, snapshot (from lr-index)    ✔ P1
gy-fs        portable folder walker and change watchers (ReadDirectoryChangesW,
             inotify, polling) and per-directory sync                             ✔ P1
gy-ntfs      MFT reader and USN journal (from lr-ntfs; Windows parts gated)        ✔ P1
gy-service   elevated read-only volume-handle broker (from lr-service, Windows)   ✔ P1
gy-text      folding, the reference's tokenizer, query parsing, proximity         ✔ P2
gy-extract   text extraction: plain text + encodings, Markdown, HTML→Markdown,
             DOCX/PPTX/XLSX, DOC/PPT/XLS, ODF, EPUB, RTF, HWP/HWPX, PDF (PDFium
             loaded dynamically, fetched on first use)                            ✔ P2
gy-fts       full-text index: memory-mapped immutable segments, tombstones in an
             atomic manifest, merges, zstd document store, BM25, snippets          ✔ P2
gy-search    title path, scopes, weighted reciprocal-rank fusion                  ✔ P2
gy-infer     pure-Rust ONNX inference (int8 BERT encoders, OCR det/rec),
             memory-mapped weights, AVX2/VNNI kernels                             ✔ P3
gy-embed     XLM-R tokenizer (HF parity), token text splitter, pooling            ✔ P3
gy-vector    flat int8 vectors, exhaustive integer-dot-product scan               ✔ P3
gy-semantic  embedding queue, pacing, model load/unload, semantic search          ✔ P3
gy-ocr       PP-OCRv5 detection + recognition on gy-infer, image decoding        ✔ P6
gy-host      the daemon: sources, queues, deep pass, governor, settings,
             search service, CLI socket, REST, MCP, web UI                        ✔ P4
gy-runtime   assembles a host from the engine crates (extractor, full text,
             semantic, models, PDFium, power governor)                            ✔ P4
gy-net       blocking HTTPS (rustls): redirects, env proxies, verified resumable
             downloads (connector packages, the Deno runtime, models)             ✔ P6
gy-connect   custom connectors: manifests, Deno sandbox flags, own runner + SDK,
             GitHub/npm installers, version switching, poll scheduler             ✔ P6
gy-cli       `gy`: `gety`-compatible command line, `serve`, stdio MCP bridge       ✔ P4
gy-app       Windows desktop shell: tray, hotkey, search window, preview, settings ✔ P5
gy-oracle    differential harness against the reference (Windows)                 ✔ P0
```

## Data layout

| Data | Reference | gety-reimpl |
| --- | --- | --- |
| Documents and titles | SQLite table per connector, hydrated into memory at start | Columnar table (≈25 bytes + name per row, as in listary-reimpl), snapshot written atomically, loaded with a few large reads; volume sources resume from their USN journal position |
| Full text | Plain `content` column + FTS5 (contentless) | `gy-fts`: immutable memory-mapped segment files (zstd-3 document store in ~8 KiB blocks, front-coded term dictionary, varint doc-gap + tf postings without positions, stored unions for heavy 1–3 character prefixes, per-document keys and token counts) listed with their tombstones in a `MANIFEST` replaced atomically per commit; an in-memory write buffer; logarithmic merges on a background-priority thread when indexing goes idle, a merged segment kept below a quarter of the index so large queries still score segments in parallel; page starts stored with paged documents (PDF page numbers); snippets rebuilt from the stored text. ≈ 14 % of the text for postings + dictionaries |
| Embeddings | int8 BLOB per chunk in SQLite + Q4 copy in memory | One append-only file of int8 vectors with a `1/‖q‖` scale per vector (memory-mapped, scanned exhaustively; tombstone records, compaction); `model.txt` names the model and format that built it |
| Queues | SQLite tables | Derived from per-document extraction state in the catalog (pending, awaiting deep pass); missing vectors are found by comparing the catalog with the vector store; no separate queue store. Queued embeddings hold titles only and read the text back from the full-text store when they run |
| Pause state | `general.indexing_pause` setting | `indexing_pause.json` (until resumed or until a time) |
| Settings, connectors, workspaces | JSON + SQLite rows | JSON files written atomically |
| Models | ORT session with a mapped copy | Weights memory-mapped; the 96 MB token-embedding table is paged in by row, so only touched rows become resident |

## Performance levers

- Only the work a query needs: the title path is a parallel masked scan,
  the content path reads compact postings and stored prefix unions, the
  proximity re-rank and the snippets of a result page decompress each
  document block once, in parallel; the semantic path is one integer
  dot-product scan.
- Incremental work everywhere: USN/watchers feed changes; only changed
  documents are re-extracted and re-embedded.
- Models load on first use and unload when idle; OCR runs on one
  background-priority thread and embeddings are paced, both held by the
  compute governor (pause, battery saver) and sped up by boost.
