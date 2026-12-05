# Reference Binary Inventory

All observations are pinned to **Gety 0.8.0** (installer version resource
`0.8.0`; the main executable's own version resource says `0.0.1`),
installed under `D:\Installed Software\Gety`. No vendor binary, model or
data file is stored in this repository. Regenerate the raw inventory with
`scripts/re-dump.sh` (output in the gitignored `re-cache/`).

## Components

| File | Kind | Bytes | SHA-256 | Role |
| --- | --- | ---: | --- | --- |
| `Gety.exe` | PE32+ x64, GUI subsystem, **Rust** (Tauri 2.9, WebView2) | 115,194,736 | `c121494ea86b77a8abf891f95dcbbcce13fe8e647d3da217ebdddf4fb6eb3c23` | Desktop app, background host and command-line client in one binary |
| `gety-service.exe` | PE32+ x64, console, Rust (`windows-service`, `remoc`) | 2,494,320 | `a74378d8672e530282b5a78cfe8995c9fcf443141bd70f137a98e435e11c1cbd` | Optional LocalSystem service serving NTFS volume access on `\\.\pipe\GETY_SERVICE` |
| `mcp-proxy.exe` | PE32+ x64, console, Rust (`rmcp` 1.6, aws-lc) | 6,089,584 | `27dc0c4fe9d2920d71b522de65aa9bab9fb5aa0dd469671057265ca49c72981c` | Bridges stdio MCP clients to the host's HTTP MCP endpoint |
| `gety-reporter.exe` | PE32+ x64, Rust (egui/eframe 0.35) | 11,605,360 | `30599399d64e73cfc686a3518e1f3b4d329cddb7a412a49eb237ee0ea75ca196` | Crash monitor and upload dialog |
| `deno.exe` | Deno 2.8.1 | 101,328,320 | `a8afddac131261dc9e085c6a1a79544f0567bd09e481034b5d1533588cba9b30` | Runtime for custom connectors (TypeScript) |
| `aria2c.exe` | aria2 (MinGW build) | 5,665,136 | `fc21c527e478d5179159f106d81e885b5b12e006ca521ffb19be0097838d6edf` | Model and asset downloads, driven over its WebSocket RPC |
| `lib/ort/onnxruntime.dll` | ONNX Runtime 1.28.1 | 16,972,656 | `249a1532eeabdf42fe4c7e950e60778d63c7b01743d829d020f6f685ed971d4e` | Inference, loaded dynamically |
| `lib/ort/onnxruntime_providers_shared.dll` | ONNX Runtime 1.28.1 | 26,480 | `436cbc8c1b445a99fcfebd57026b3e1b5fbba0fedd21384f0134b3d687457b40` | Execution-provider shim |
| `lib/pdfium.dll` | PDFium 151.0.7881.0 (bblanchon build) | 7,227,248 | `027321c03ee0d8517c0bf4f317b57c1c95bdd342136ff212a6d1087a0162fdfc` | PDF text and layout extraction |
| `lib/models/gety-embed-v0/*` | Tokenizer files only (`tokenizer.json` 17 MB, configs) | — | — | Bundled part of the embedding model; weights are downloaded |
| `resources/deno/*` | TypeScript SDK, JSON Schemas, README | — | — | Connector SDK and wire protocol (generated from the Rust contract) |
| `bin/gety`, `bin/gety.cmd` | Shell wrappers | — | — | Forward to `Gety.exe` so `gety` works on `PATH` |
| `uninstall.exe` | NSIS, x86 | 114,384 | `acb705763449ef8400fd84f3825c89c2fa7d1021c929acad150e1f815b200c66` | Uninstaller |

### Downloaded on first use (into the profile, not the install)

| Asset | Size | Notes |
| --- | ---: | --- |
| `gety-ai/gety-embed-v0` `onnx/model_uint8.onnx` | 118,130,759 | Sentence-transformers export, dynamically quantised (`DynamicQuantizeLinear` + `MatMulInteger`), inputs `input_ids`/`attention_mask`, output `sentence_embedding`. BERT, 12 layers, hidden 384, 12 heads, vocabulary 250,037 (XLM-R SentencePiece tokenizer) — the shape of multilingual-e5-small. The host derives a memory-mappable copy (`model_uint8.onnx.mapped/`, graph plus external data) on first load. |
| `gety-ai/gety-ocr-v0` `gety_ocr_cpu_v3.safetensors` | 50,342,620 | Proprietary OCR model in an **obfuscated container** (tensor names and shapes are decoys). Not inspected further and never used by this project. |

## `Gety.exe` internals

- **Exports (254):** Oniguruma (`onig_*`, from the `tokenizers` crate's
  regex backend) and SimSIMD (`simsimd_*`, vector distance kernels). No
  application API is exported.
- **Notable imports:** `query.dll!LoadIFilter` (Windows IFilter text
  extraction), `OpenFileById`, `DeviceIoControl`, `FindFirstVolumeW`
  (NTFS), `ReadDirectoryChangesW` (folder watching), `CreateNamedPipeW`
  (CLI endpoint), `dxgi`/`setupapi`/`pdh` (accelerator and load probing),
  `powrprof`/`GetSystemPowerStatus` (battery-aware indexing).
- **Embedded front end:** a Vite/React build stored as a Tauri `phf` map of
  brotli-compressed assets (333 files, 25 MB decompressed): the search UI,
  settings, onboarding, document previews (pdf.js, a DOCX renderer, a PPTX
  parser in WebAssembly, a spreadsheet grid, `pulldown-cmark` in
  WebAssembly), and the custom notification window. Extract with
  `tools/assets/extract_tauri_assets.py`.

First-party module layout recovered from panic locations:

```text
gety-client/src-tauri/   Tauri shell: window, tray, hotkey, notifications, updater,
                         tauri_commands/{search, indexing, settings, connector, auth, window, …},
                         mcp/integration/{claude_desktop, cursor, vscode, codex, windsurf, …}
gety-server/             host: api/{server, mcp, credentials, data_sharing, doc_access},
                         web/{rpc, events, files, auth}, cli_ipc, commands/*, startup, telemetry
gety-core/               app/{first_launch, reindex, compute_governor, battery_saver, …}
                         connector/fs/{folder, ntfs/{mft_reader, parser, service, volume}, filter, observer, processor}
                         connector/impls/{folder_connector, ntfs_connector, deno/*}
                         content/extractor/{dispatch, simple, html, word, pptx, excel, hwp, image_ocr, windows}
                         index/{doc, doc_info_store, block_repository, migrations, …}
                         indexing_strategy/{fast_text, full_text/{backfill}}
                         search/{query, searcher, search_flow, snippet_generator, pinyin,
                                 string_matcher/{bm_searcher, keyword_string_matcher, pinyin_searcher}}
                         search_service/{facet_processor, folder_scope, search_scope, session}
                         semantic/{chunks, embedding/{tokenizer, pooling}, q4, q4_embedding_index,
                                   text_splitters/token_text_splitter, semantic_service, …}
                         sqlite/{fts5/{bm25, bm25_v2, min_interval_rank, auxiliary}, tokenizer, embedding, migration}
                         model_inference/{environment/{ort, openvino}, session, pacer, safe_mode, cuda_*}
                         account/, quota/, usage_tracking/, event_tracking/, workspace/, settings/
gety-cli/                the `gety` command-line client
libs/                    gety-assets, gety-cli-protocol, gety-connector-meta, gety-deno-connectors,
                         gety-ipc, gety-paths, gety-panic, gety-utils, hwp-extract, pdfium-extract, ocr
gety-private-impl/       OCR detection/recognition (closed)
crates/                  vendored html-to-markdown and rmcp
```

The `search/string_matcher` and `connector/fs/ntfs` module names are the
same as in Listary's engine (`listary-core`), so title matching and the
MFT reader share that lineage.

Third-party crates (versions as linked, selection): tauri 2.9.5 with
plugins (autostart, clipboard-manager, deep-link, dialog, drag,
global-shortcut, opener, os, shell, single-instance, updater,
window-state), tokio 1.49, axum 0.8.8, rmcp (vendored), rayon 1.11,
r2d2_sqlite 0.35 (rusqlite/SQLite), notify 8.2, regex 1.13, daachorse 3,
aho-corasick 1.1, yada 0.7, globset 0.4, calamine 0.32, lopdf 0.42,
pdf-inspector 1.17, html5ever 0.39, lol_html 2.8, pulldown-cmark 0.13,
quick-xml, zip, cfb (OLE), chardetng + encoding_rs, image 0.25, ndarray
0.17, openvino 0.11, nvml-wrapper, sentry 0.47, reqwest 0.12/0.13,
remoc 0.18, interprocess 2.2, rust-i18n 3.1, sysinfo 0.36.

## Runtime footprint (reference machine, 13,480 documents)

| Process | Private bytes |
| --- | ---: |
| `Gety.exe` (window closed, embedding and OCR models loaded) | ~569 MB |
| `gety-reporter.exe` (monitor) | ~2 MB |
| WebView2 process tree while the window is open | not measured yet (Edge WebView2 runtime, shared install) |

Profile (`%APPDATA%\ai.gety\data`): SQLite database 28 MB + 4 MB WAL for
13,480 documents (most of them images still waiting for OCR), models
~304 MB on disk (~186 MB downloaded plus the derived mappable copy). Startup: "Hydrated index … 13480 rows in 65 ms",
"Q4 embedding index ready: 14059 chunks in 626 ms".
