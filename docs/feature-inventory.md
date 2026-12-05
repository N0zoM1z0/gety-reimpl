# Feature Inventory (parity matrix)

Status of gety-reimpl against the features of Gety 0.8.0. "Verified" names
the tool or test that checks the behaviour. Features the reference limits
on its free plan are marked *(free; limited in the reference)* and are
unlimited here.

| Area | Feature | Phase | Status | Verified by |
| --- | --- | --- | --- | --- |
| **Sources** | Folder connectors: walk, change watching, update strategy (automatic / scheduled) | P1 | walk, sync and watchers done; scheduling in P4 | `gy-fs` tests |
| | NTFS volume connectors: MFT enumeration, USN journal, elevated helper | P1 | ported (documents + folders only, change events) | `gy-ntfs` tests, mkntfs image |
| | Filters: hidden/system/temp, file-name and path globs, excluded extensions and groups, excluded folders | P1 | done (built-ins measured) | probe corpus 170/170 |
| | File-type policies (built-in registry, enabled/ocr/semantic per type) | P1 | registry + policies done; reconcile in P4 | `filetype` tests |
| | Custom connectors (Deno runtime, wire protocol 0.2.0, permission sandbox, GitHub/npm install, updates) | P6 | done: pinned Deno 2.8.1 downloaded on demand, own runner/SDK, sandbox flags, local/GitHub/npm installs, outdated/update with resyncs, scheduler; published `@gety-connectors/*` packages run unchanged | `gy-connect` tests (sample connector, fake GitHub/npm) |
| | First-launch scope wizard | P5 | not started | — |
| **Extraction** | Plain text with encoding detection, Markdown, HTML → Markdown | P2 | not started | — |
| | DOCX, PPTX, XLSX (cell anchors), ODF | P2 | not started | — |
| | PDF text with pages and layout blocks | P2 | not started | — |
| | HWP | P6 | not started | — |
| | OCR of images and scanned pages (cross-platform model; platform OCR optional) | P6 | not started | — |
| | Re-extraction of a document or folder (`doc reindex`) | P4 | not started | — |
| **Search** | Title matching: case/diacritic folding, prefixes, all-terms rule, pinyin | P1 | done | oracle 41/41 (`compare_title.py`) |
| | Full-text: OR semantics, prefix terms, CJK, identifier splitting, ranking | P2 | not started | oracle (content strategy) |
| | Snippets (≤ 2) with UTF-16 highlight ranges | P2 | not started | oracle |
| | Semantic search: chunking, embeddings, vector index | P3 | not started | oracle (semantic strategy), embedding cosine vs reference model |
| | Weighted reciprocal-rank fusion (2.0 / 1.0 / 0.7), `matched_strategies` | P2–P3 | specified | `docs/reverse-engineering/04-search.md` (72/72 lists) |
| | Filters: connector, extension, match scope, update time, folder; sort by update time; pagination | P2 | not started | oracle |
| | Workspaces (saved filter sets), pinned folder filters | P4 | not started | — |
| | Facets (connector, extension, time) | P4 | not started | — |
| **Interfaces** | `gety` CLI (search, doc, connector, status, index, config, workspace, api/mcp keys) | P4 | not started | CLI JSON diff |
| | REST API `/api/v1` with API keys, LAN access option | P4 | not started | — |
| | MCP server (Search, GetDoc, ListConnectors, ListWorkspaces) + stdio bridge | P4 | not started | — |
| | Writing MCP client configurations (Claude Desktop, Cursor, VS Code, …) | P5 | done for Claude Desktop, Cursor, VS Code (in-place, atomic, user entries kept) | `gy-app` integrations tests, app self-test |
| | Data-sharing confirmation for API/MCP access | P4 | not started | — |
| | Unlimited GUI, CLI and MCP searches *(free; limited in the reference)* | P4 | by design | — |
| **Indexing control** | Pause (for a period / until resumed), resume, boost, battery saver, thread priority | P4 | not started | — |
| | Status: files, pending extraction, deep extraction, semantic progress, errors | P4 | not started | — |
| | Rebuild a connector, offline asset packages, moving the data directory | P5 | not started | — |
| **Desktop** | Global hotkey, tray, single instance, search window, result list | P5 | done (filters, snippets, strategy badges, paging) | `--screenshot`, app self-test on a private desktop |
| | Document preview with highlights (text, Markdown, PDF, Office, spreadsheets, images) | P5 | extracted text with highlights for every type with text; images and system preview handlers not yet | app self-test |
| | Open, reveal, copy file, drag out, system preview | P5 | open, reveal, copy path, copy file, Explorer context menu; drag out and system preview not yet | app self-test (recorded effects) |
| | Light / dark themes, localisation (en, zh-CN) | P5 | themes follow Windows; English only | `--screenshot --dark` |
| **Not implemented on purpose** | Account, login, subscription, monthly quotas | — | — | — |
| | Telemetry (PostHog, event upload), Sentry crash reports, reporter | — | — | — |
| | Auto-updater | — | — | — |
