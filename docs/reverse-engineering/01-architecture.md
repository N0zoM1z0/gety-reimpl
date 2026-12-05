# 01 — Reference Architecture

How Gety 0.8.0 is put together, from the module layout, its logs, its
profile and its command-line client. Components are named by role; see
[../binary-inventory.md](../binary-inventory.md) for the files.

## Processes

```text
 ┌──────────────────────────── Gety.exe (user) ──────────────────────────────────┐
 │ Tauri shell: main window (WebView2, React), tray, global hotkey, notifications │
 │       ▲ Tauri IPC / web RPC                                                   │
 │ host ("gety-server"): settings, connectors, indexing, search, accounts         │
 │   ├─ CLI endpoint      npipe://gety-cli-<hash>  (record: run\host.json)        │
 │   ├─ REST + MCP API    http://127.0.0.1:31226   (LAN access optional)          │
 │   └─ Web UI (optional, `getyd` builds)                                         │
 │ core ("gety-core"): connectors, extraction, SQLite/FTS5, embeddings, ORT       │
 └──────┬───────────────┬────────────────────┬───────────────────┬───────────────┘
        │ named pipe    │ stdio frames        │ WebSocket RPC     │ ipc file
 ┌──────┴─────────┐ ┌───┴──────────────┐ ┌────┴────────┐ ┌────────┴─────────────┐
 │ gety-service   │ │ deno (one per    │ │ aria2c      │ │ gety-reporter        │
 │ SYSTEM, NTFS   │ │ connector sync)  │ │ downloads   │ │ crash monitor/upload │
 └────────────────┘ └──────────────────┘ └─────────────┘ └──────────────────────┘
 mcp-proxy (spawned by MCP clients): stdio MCP ⇄ host HTTP MCP
```

- One executable plays three parts: with a known subcommand it is the
  `gety` CLI client (it attaches to the parent console); without one it is
  the desktop app, which embeds the host. A headless host named `getyd`
  (with an optional password-protected Web UI, `GETY_WEB_LISTEN`) exists in
  the code base but is not reachable in the Windows desktop build.
- The host enforces one instance per base directory (`run\host.lock`, a
  record in `run\host.json`) and the desktop app is a Tauri single instance;
  a second launch hands its arguments to the running one.
- Without `gety-service` installed the NTFS connector fails ("Permission
  denied, please run as administrator … Service not found") and only folder
  connectors work.

## Startup (from the log)

1. Resolve the base directory (`%APPDATA%\ai.gety`) and the data directory
   (`data\`, overridable with `GETY_APP_DATA_DIR`, or moved by the user via
   a pointer — "data migration"). Apply a staged offline asset package if
   one is pending.
2. Load settings, probe execution providers (CPU always; CUDA and OpenVINO
   NPU when enabled), load `onnxruntime.dll` dynamically.
3. Hydrate each connector's document table into memory ("Hydrated
   index_idx_folder_4: 13480 rows in 65 ms") — the title index.
4. Spawn connectors, load the embedding model, build the **Q4 embedding
   index** ("14059 chunks in 626 ms"), start the API server and the CLI
   endpoint, then build and show the window once the front end signals
   ready (`--autostart` + `silent_startup` start hidden in the tray).
5. First launch only: the wizard scans candidate scopes (default: every
   fixed drive), the user picks, connectors are created; the CLI wrapper is
   added to `PATH`.

## Indexing pipeline

```text
connector (folder walk / NTFS MFT + USN / deno poll)
  → document row: id, parent_id, title, doc_type, doc_updated_at, size, metadata
  → file-type policy decides: title only, fast text, deep extraction
  → fast extraction (txt, md, html→markdown, office XML, …)   status fast_complete
        └─ full-text index (FTS5, tokenizer "simple")
  → deep extraction queue (PDF pages with layout blocks, OCR of images)
        status awaiting_deep → full_complete; blocks table keeps page/bbox
  → chunking (token text splitter) → chunks table (byte ranges per field)
  → embedding (ONNX, int8 output stored per chunk) → Q4 in-memory index
```

- Work is queued in SQLite tables (`task_queue_content`,
  `task_queue_deep_extraction`) with priorities and deferral, so it
  survives restarts.
- A compute governor throttles AI work: thread priority setting, battery
  saver ("prefer battery saver"), pause for a period or until resumed,
  `boost` (full speed until done, AC power only). Pausing stops OCR and
  semantic indexing; scanning and fast text continue.
- Content is capped at 10 MB of UTF-8 per document (documented for custom
  connectors).
- Folder connectors watch for changes (`notify`, `ReadDirectoryChangesW`)
  with a debounce; NTFS connectors follow the USN journal.

## Connectors

| Type | Source | Notes |
| --- | --- | --- |
| `folder` | Any folder (`folder_<n>`) | Walk + watcher; update strategy "automatically" or scheduled |
| `ntfs` | Whole NTFS volume (`ntfs_<n>`) | MFT enumeration + USN journal through `gety-service` |
| custom (Deno) | Installed from a local folder, a GitHub Release or npm | TypeScript connector run by the bundled Deno with a permission sandbox; streams `upsert`/`delete` batches over stdout frames; host persists `last_state` after a successful poll. Protocol version string `0.2.0`; manifest fields `id`, `name`, `version`, `min_gety_app_version`, `entry`, `capabilities`, `permissions`, `config`, `schema`, `schedule`, `doc_link`, `sync_version`, `icon` |

Per-connector filters: built-in exclusions (hidden, system, temporary
files), file-name and path glob patterns, excluded extensions and extension
groups, excluded folders, and per-file-type policies.

## Search

Three retrieval paths run per query and are fused into one ranked list
(details and measurements in [04-search.md](04-search.md)):

1. **Title** — in-memory matcher over document titles (keyword and pinyin
   matching from the Listary lineage).
2. **Content** — FTS5 over extracted text with custom ranking functions
   (`bm25`, `bm25_v2`, `min_interval_rank`), plus snippet generation with
   highlights.
3. **Semantic** — the query is embedded and scored against the Q4 index
   (SimSIMD kernels), then fused.

Results carry facets (connector, extension, time) and can be scoped by
connector, extension, folder, update time, match scope or a saved
**workspace** (a named set of places and filters).

## Data directories

| Path | Content |
| --- | --- |
| `%APPDATA%\ai.gety\run\` | `host.json` (running host record), `host.lock` |
| `%APPDATA%\ai.gety\data\config\gety_settings.json` | Settings (versioned JSON) |
| `%APPDATA%\ai.gety\data\database\gety_data_v1.db` | Everything indexed, queues, connectors, workspaces, usage |
| `%APPDATA%\ai.gety\data\models\<repo>\<revision>\` | Downloaded models |
| `%APPDATA%\ai.gety\data\runtime\deno\` | Deno host scripts and SDK copied from the install |
| `%APPDATA%\ai.gety\data\{connectors,crashes,diagnostics,downloads,offline-import,third_party_libs}` | Custom connector code, crash dumps, MFT diagnostics, download staging, offline packages, CUDA/OpenVINO runtimes |
| `%LOCALAPPDATA%\ai.gety\logs\ai.gety.<date>.app.log` | JSON-lines log (`tracing`) |
| `%LOCALAPPDATA%\ai.gety\EBWebView\` | WebView2 user data |
