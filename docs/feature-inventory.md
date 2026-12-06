# Feature Inventory (parity matrix)

Status of gety-reimpl against the features of Gety 0.8.0. "Verified" names
the tool or test that checks the behaviour. Features the reference limits
on its free plan are marked *(free; limited in the reference)* and are
unlimited here.

| Area | Feature | Phase | Status | Verified by |
| --- | --- | --- | --- | --- |
| **Sources** | Folder connectors: walk, change watching, update strategy (automatic / scheduled) | P1 | done: watched (automatic) or scheduled (manual / interval / daily, `gy connector configure <id> --schedule …`), start-up reconciliation | `gy-fs` tests, `gy-host` tests |
| | NTFS volume connectors: MFT enumeration, USN journal, elevated helper | P1 | ported (documents + folders only, change events); a drive root added as a source uses it, falling back to a folder walk without volume access; checked live on two volumes (C: 1.37 M MFT records in 1.4–2.9 s, USN journal follow-up, sizes match the file system); one name per hard-linked file | `gy-ntfs` tests, mkntfs image, `gy dev ntfs-check` on live volumes |
| | Filters: hidden/system/temp, file-name and path globs, excluded extensions and groups, excluded folders | P1 | done (built-ins measured) | probe corpus 170/170 |
| | File-type policies (built-in registry, enabled/ocr/semantic per type) | P1 | done; changing a policy reconciles the sources and the deep queue | `filetype` tests, `gy-host` tests |
| | Custom connectors (Deno runtime, wire protocol 0.2.0, permission sandbox, GitHub/npm install, updates) | P6 | done: pinned Deno 2.8.1 downloaded on demand, own runner/SDK, sandbox flags, local/GitHub/npm installs, outdated/update with resyncs, scheduler; published `@gety-connectors/*` packages run unchanged | `gy-connect` tests (sample connector, fake GitHub/npm) |
| | First-launch scope wizard | P5 | done: known folders (Documents, Desktop, Downloads, Pictures) and fixed drives, *Add folder…*, Index / Skip, remembered; also from the tray menu | app self-test (temporary candidate folders), `scope` unit tests, `--screenshot --wizard` |
| **Extraction** | Plain text with encoding detection, Markdown, HTML → Markdown | P2 | done | `gy-extract` tests |
| | DOCX, PPTX, XLSX (cell anchors), ODF; also legacy DOC/PPT/XLS, EPUB, RTF | P2 | done | `gy-extract` tests |
| | PDF text with pages and layout blocks | P2 | text and pages through PDFium (pinned build fetched on first use); page starts kept in the full-text store (`total_pages`, snippet `page_num`, page-range retrieval with the reference's clamping and errors); layout blocks not yet | `gy-extract` PDF tests (with PDFium), `gy-fts` paged-document test, `gy-host` page-range test |
| | HWP (HWP 5 binary, HWPX) | P6 | done (encrypted/distribution documents reported as such) | `gy-extract` tests |
| | OCR of images and scanned pages (cross-platform model; platform OCR optional) | P6 | done: `gy-ocr` (PP-OCRv5 mobile on `gy-infer`, pure Rust) in the deep pass for images and for PDF pages without a text layer, at background priority; models fetched on first use, released when idle; platform OCR backends not used | `gy-ocr` tests (CER 0.60 %, same as RapidOCR on the same models), end-to-end search of an image and a scanned PDF |
| | Re-extraction of a document or folder (`doc reindex`, `connector rebuild`) | P4 | done | `gy-host` tests |
| **Search** | Title matching: case/diacritic folding, prefixes, all-terms rule, pinyin | P1 | done | oracle 41/41 (`compare_title.py`) |
| | Full-text: OR semantics, prefix terms, CJK, identifier splitting, ranking (BM25 + proximity) | P2 | done | oracle: same documents 41/41, same order 26/41 (`compare.py`), BM25 probe 11/13 |
| | Snippets (≤ 2, `max_snippets` up to 10) with UTF-16 highlight ranges, page numbers for PDFs, leads for title-only matches, whole-phrase highlights | P2 | done | oracle: every highlighted reference word highlighted for 40/41 queries; title-only leads byte-identical (13/13) |
| | Semantic search: chunking, embeddings, vector index | P3 | done; default model multilingual-e5-small, or the reference's installed model read in place | with the reference model: chunk vectors cosine 0.9976 median vs the reference's, semantic sets Jaccard 0.94, semantic top-10 overlap 96 % |
| | Weighted reciprocal-rank fusion (2.0 / 1.0 / 0.7), `matched_strategies` | P2–P3 | done | 72/72 lists; strategies 41/41 lexical, 34/41 semantic |
| | Filters: connector, extension, match scope, update time, folder; sort by update time; pagination | P2 | done | `gy-host` tests (scopes, workspaces, time filters, sorting) |
| | Workspaces (saved filter sets), pinned folder filters | P4 | done | `gy-host` tests |
| | Facets (connector, extension, time) | P4 | done (`facets: true` on a search) | `gy-host` tests |
| **Interfaces** | `gety` CLI (search, doc, connector, status, index, config, workspace, api/mcp keys) | P4 | done (`gy`, same commands and JSON) | oracle comparison reads both outputs the same way |
| | REST API `/api/v1` with API keys, LAN access option | P4 | done | `gy-host` tests |
| | MCP server (Search, GetDoc, ListConnectors, ListWorkspaces) + stdio bridge | P4 | done (streamable HTTP, `gy mcp-proxy`) | `gy-host` tests |
| | Writing MCP client configurations (Claude Desktop, Cursor, VS Code, …) | — | **not implemented (out of scope)**: gety-reimpl never edits other applications' configuration files. Users add the MCP address and a key to their app themselves (`gy mcp add <name>` prints a ready `mcpServers` entry). An earlier writer (`gy-integrate`, `gy mcp connect`, the app's *Connect AI apps* page) was removed | — |
| | Data-sharing confirmation for API/MCP access | P4 | done: with `ask_every_time` the desktop app asks per request (client name, data asked for); a host without a prompt refuses with `DATA_SHARING_UNAVAILABLE` | `gy-host` tests (stub prompts) |
| | Unlimited GUI, CLI and MCP searches *(free; limited in the reference)* | P4 | by design | — |
| **Indexing control** | Pause (for a period / until resumed), resume, boost, battery saver, thread priority | P4 | done (pause persists across restarts; OCR runs at background priority) | `gy-host` tests |
| | Status: files, pending extraction, deep extraction, semantic progress, errors | P4 | done | `gy-host` tests |
| | Rebuild a connector, offline asset packages, moving the data directory | P5 | done: `connector rebuild`, `gy assets export/import` (hash-checked packages of models and runtimes), `gy data move` (host stopped; copy, check, switch, remove) | `gy-host`, `gy-runtime` and `gy-connect` tests |
| **Desktop** | Global hotkey, tray, single instance, search window, result list | P5 | done (filters, snippets, strategy badges, paging) | `--screenshot`, app self-test on a private desktop |
| | Document preview with highlights (text, Markdown, PDF, Office, spreadsheets, images) | P5 | extracted text with highlights for every type with text; images decoded with WIC (EXIF orientation, fit to the pane, ≤ 2×) above their recognised text; PDFs as their pages rendered with PDFium (on demand, highlights on the page, opened on the first page with a hit, zoom 50–200 %, page keys) | app self-test (decoded and drawn pixels, PDF layout, rendering and highlights), `--screenshot`, `gy-extract` PDF viewer tests |
| | Open, reveal, copy file, drag out, system preview | P5 | done: open, reveal, copy path, copy file, Explorer context menu, drag out (shell data object, `CF_HDROP`, copy/link), system preview handlers (`F3`, out of process, unloaded on selection change / hide) | app self-test (recorded effects, data object read back, no-handler path, `.txt` handler when present) |
| | Light / dark themes, localisation (en, zh-CN) | P5 | done: themes follow Windows; English and Simplified Chinese string table (`general.language`: auto / en / zh-CN), switched from Settings | `i18n` unit tests (every id in both languages), app self-test, `--screenshot --lang zh-CN` |
| **Not implemented on purpose** | Account, login, subscription, monthly quotas | — | — | — |
| | Telemetry (PostHog, event upload), Sentry crash reports, reporter | — | — | — |
| | Auto-updater | — | — | — |
