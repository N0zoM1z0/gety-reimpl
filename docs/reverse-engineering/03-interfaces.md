# 03 — Interfaces: CLI, Host Endpoint, REST, MCP, Front-End RPC

Every interface below is a compatibility target: existing scripts, MCP
client configurations and the oracle talk to the host through them.

## Host record and CLI endpoint

The running host writes `run\host.json` in the base directory:

```json
{"version":1,"kind":"desktop","pid":83664,"app_version":"0.8.0",
 "started_at":"2026-12-05T04:24:02Z","endpoint":"npipe://gety-cli-758da94fefea101f"}
```

- `kind` is `desktop` (Tauri app) or `getyd` (headless host).
- `endpoint` is `npipe://<name>` on Windows, `unix:///path/to.sock`
  elsewhere. The name is stable per base directory (the same value across
  restarts and in the oracle profile, which shares the base directory).
- `run\host.lock` guards the base directory; a second host reports
  "Another Gety app (PID n) is running" or "The Gety background service
  (getyd, PID n) is running".
- The CLI finds the host through this record; `--host <URL>` or
  `GETY_HOST` overrides it. The CLI protocol is request/response over the
  local socket (crate `gety-cli-protocol`); `GETY_CLI` marks CLI children.

## Command-line client

`gety [--json] [--host URL] <command>` — every command takes `--json`.

| Command | Purpose |
| --- | --- |
| `search <query>` | `-n/--limit` (10), `--offset`, `--no-semantic-search`, `-c/--connector <name>` (repeatable or comma-separated), `-e/--ext`, `--match-scope title,content,semantic`, `--sort-by default\|update_time`, `--sort-order ascending\|descending`, `--update-time-from/--update-time-to <ISO 8601>` (a date covers its whole day), `--folder <path>` (repeatable), `-w/--workspace <name>` (case-insensitive; other filters join it, its saved time replaces the time filter), `--ui` (open the search UI instead) |
| `doc <connector_id> <doc_id>` | Full document; `--page-start/--page-end` (1-based). `doc reindex <connector_id> <doc_id>` re-extracts a file, or every file under a folder |
| `connector list\|show\|install\|add\|remove\|configure\|restart\|enable\|disable\|poll\|rebuild\|outdated\|update` | `list --kind fs\|custom\|all`; `add <path> [--name]` (folder or volume root); `install` from a local directory (linked), a GitHub Release or npm; `poll` syncs now; `rebuild` deletes and rebuilds; `outdated`/`update` for npm-installed connectors |
| `auth login\|logout\|status\|token` | Account session (see 05) |
| `status` | Host info, indexing progress, errors |
| `index pause\|resume\|boost` | Pause AI indexing (OCR + semantic), resume, full speed until done (AC power) |
| `api list\|add\|remove`, `mcp list\|add\|remove` | API keys for REST clients and MCP clients; `add` prints the key once |
| `config list\|get\|set <KEY> <VALUE>` | Flat dotted settings; lists are JSON arrays and replace the whole list |
| `workspace list` | Saved workspaces in their settings order with what each searches |

### `gety status --json`

```json
{"host":{"kind":"desktop","version":"0.8.0","pid":83664,"base_dir":"…\\ai.gety",
         "data_dir":"…\\ai.gety\\data","log_dir":"…\\ai.gety\\logs",
         "web_ui":{"listening":false,"url":null,"password_required":false}},
 "indexing":{"complete":false,"files":12779,"pending_extract":0,"awaiting_deep":12176,
             "semantic_done":9995,"semantic_pending":7745,"paused":false,
             "paused_until":null,"boosting":false},
 "errors":[{"key":"connector","status":"error","kind":"service_unavailable","message":"service unavailable"}]}
```

`files` counts documents with extracted text, not every scanned entry.

### `gety search --json`

```json
{"summary_id":"<uuid>","total_count":57,"offset":0,"length":3,
 "results":[{
   "connector_id":"folder_4","connector_type_key":"folder",
   "doc_id":"1900000007f4a8","doc_type":"file:md","content_format":"markdown",
   "title":{"text":"README.md","highlights":[{"utf16_range":{"start":0,"end":6}}]},
   "update_time":"2026-10-31T18:11:41+01:00",
   "snippets":[{"highlighted_text":{"text":"…","highlights":[{"utf16_range":{"start":5,"end":11}}]},
                "utf16_chars_offset":335,"utf16_chars_len":142}],
   "matched_strategies":7,"match_score":2.286842107772827,
   "meta_info":{"doc_link":{"type":"file","data":"D:\\…\\README.md"},"tags":null}}]}
```

- All positions are **UTF-16 code units**: highlight ranges are relative
  to the snippet text, `utf16_chars_offset/len` locate the snippet in the
  document's content.
- `matched_strategies` is a bit set: 1 title, 2 content, 4 semantic.
- `summary_id` identifies the search session (used for result-interaction
  events).

### `gety connector add --json`

```json
{"id":"folder_1","name":"oracle-corpus","path":"C:\\…\\gy-oracle-corpus","type":"folder"}
```

## REST API

Served by the host on `127.0.0.1:31226` (all interfaces when
`general.api_lan_access_enabled`), under `/api/v1`, authenticated with a
bearer key from `gety api add`. Confirmed live on 2026-12-05
(`gy-oracle bench` / `rest-probe` on a throw-away profile):

| Route | Answer |
| --- | --- |
| `POST /api/v1/search` | `SearchQuery` JSON body (below); `GET` gets 405 with an empty body |
| `GET /api/v1/connectors` | list of `{id, name, connectorTypeKey (folder, root_volume, …), description ("folder-description"), enabled, lastUpdateTime, searchableDocCount, totalDocCount (documents + folders), status: {state, detail}, connectorSettings: {ocr: {enabled}}}`; states seen in the binary: pending, running, updating, retrying, stopped |
| `GET /api/v1/connectors/{connector_id}/docs/{doc_id}` | `{connector_id, doc_id, doc: {id, title, content, content_format, doc_type, doc_updated_at, extraction_status, hide_from_search, link: {type, data}, metadata, original_file_size, parent_id}}`; with `page_start`/`page_end` the content is that page range and `doc.page_context` is `{requestedStart, requestedEnd, actualStart, actualEnd, clamped, totalPages}` |
| `GET /api/v1/connectors/{connector_id}/docs/{doc_id}/file` | The original file (for previews), refused for paths inside connector folders or missing files |
| `GET /api/v1/workspaces` | Saved workspaces |

Every answer is an envelope `{"ok": bool, "data": …, "error": null |
"CODE", "message": null | "text", "ts": <ms since 1970>}`; errors have
`data: null` and the HTTP status 401 (`UNAUTHORIZED`, message
"Unauthorized"), 400 (`REQUEST_VALIDATION_FAILED`, e.g. "Failed to
deserialize the JSON body into the target type: limit: invalid type…"),
404 (`RESOURCE_NOT_FOUND`, "please check your connector id or doc id").

`SearchQuery` (from the binary: `gety_server::api::server::search`):
`query`, `limit`, `semantic_search`, `connector_names_filter`, `folders`,
`file_extensions`, `match_scopes`, `update_time_filter`, `sort_by`,
`sort_order`, `max_snippets`, `max_snippet_len_in_chars`, `workspace` (no
offset). The answer's `data` is `{length, results, semantic_status,
total}`; results are the CLI's, plus `total_pages` for paged documents
and `page_num` on snippets (`{highlighted_text, utf16_chars_offset,
utf16_chars_len, page_num}`). The shape of `update_time_filter` is not
confirmed.

Other error codes (shared with MCP): `INTERNAL_ERROR`,
`PAGE_OUT_OF_RANGE`, `UNSUPPORTED_PAGE_RETRIEVAL`,
`DATA_SHARING_DECLINED`, `DATA_SHARING_CANCELLED`,
`DATA_SHARING_UNAVAILABLE`, `OUT_OF_SCOPE`, `QUOTA_EXCEEDED`,
`WORKSPACE_NOT_FOUND`.

`gety api add <name> --json` answers `{api_key, credential: {client_type,
created_at, folders, key_hint, name, scope}, endpoint: {listen, mcp_url,
rest_url, state}, mcp_servers_config}`.

gety-reimpl answers the same envelope and shapes. It also keeps `GET
/api/v1/search?query=…` (query-string parameters `limit`, `offset`,
`semantic`, `connector`, `ext`, `match_scope`, `folder`, `workspace`,
`sort_by`, `sort_order`, `update_time_from`, `update_time_to`, `facets`)
and `GET /api/v1/status`, and reads `update_time_filter` as `{from, to}`
(or `{start, end}`). `max_snippet_len_in_chars` is accepted and ignored
(windows are 160 UTF-16 units). Paged documents (PDF pages, slides) keep
their page starts in the full-text store: results carry `total_pages`,
snippets `page_num` (the page of the first highlight), and `page_start` /
`page_end` select pages.

Page ranges (`GetDoc`, `gety doc --page-start/--page-end`, REST), from
the reference's messages: pages are 1-based; an end past the last page
is clamped to it (`clamped: true`); a start past it is
`PAGE_OUT_OF_RANGE` ("requested pages S-E are out of range for this
document (total pages: N)"); a start or end below 1, or an end before the
start, is `REQUEST_VALIDATION_FAILED`; a document without pages is
`UNSUPPORTED_PAGE_RETRIEVAL` ("document does not support page-based
content retrieval"). A missing end reads as the last page here (not
confirmed on the reference).

**Data sharing control.** `general.data_sharing_control` decides whether
API/MCP access needs confirmation: `always_allow`, or ask every time (a
dialog in the app; a host that cannot ask returns
`DATA_SHARING_UNAVAILABLE` with a hint to run
`gety config set general.data_sharing_control always_allow`). Credentials
carry a scope ("what a credential may search").

## MCP

Streamable HTTP MCP endpoint on the same server (path under `/mcp`, to be
confirmed live), protocol `2025-03-26`, bearer key from `gety mcp add`.
Tools:

| Tool | Purpose (paraphrased from its description) |
| --- | --- |
| `Search` | Search the user's indexed documents. Filters: connector names (find them with `ListConnectors`), `folders` (absolute paths under a filesystem connector's `rootPath`; unindexed paths are ignored, none resolving → no matches), `workspace` (name from `ListWorkspaces`; other arguments join it, its time replaces `update_time_filter`), file extensions, update time. Use `GetDoc` when snippets are not enough |
| `GetDoc` | Full content of `(connector_id, doc_id)`; `page_start`/`page_end` 1-based; `offset` is a character offset within the returned scope |
| `ListConnectors` | Available connectors and their roots |
| `ListWorkspaces` | Saved workspaces |

`mcp-proxy.exe` lets stdio-only MCP clients use it: it forwards stdio JSON-RPC
to the HTTP endpoint with the key in an `Authorization: Bearer` header.
The app can write the Gety server entry into the configuration files of
many MCP clients (Claude Desktop, Cursor, VS Code, Windsurf, Codex,
Gemini CLI, Copilot CLI, LM Studio, Cherry Studio, opencode, Kimi Code,
Antigravity, Hermes, WorkBuddy, Grok Build, DeepSeek Harness, OpenClaw),
editing JSON, TOML and YAML in place and refusing to touch entries it did
not create or that were hand-edited.

## Front-end RPC

The React front end calls the host by method name (Tauri commands in the
desktop app, an HTTP RPC + server-sent events in the Web UI). Methods seen
in the bundle, grouped:

| Area | Methods |
| --- | --- |
| Search & documents | `search` (sessions: created/ended, result interacted), `get_doc`, `get_document`, `get_doc_with_highlights`, `get_doc_blocks`, `get_renderable_image`, `get_spreadsheet_preview`, `resolve_spreadsheet_source_anchors`, `resolve_spreadsheet_text_range_by_cell_range`, `get_file_metadata`, `get_system_file_icon`, `open_doc`, `open_file`, `open_dir`, `open_parent`, `open_system_file_preview`, `copy_file_to_clipboard`, `reindex_doc` |
| Connectors & scope | `get_connector_types`, `get_existing_connectors`, `get_fs_connectors`, `get_connector_fs_config`, `update_connector_fs_config`, `update_connector_config`, `add_connector`, `remove_connector`, `start_connector`, `poll_connector`, `rebuild_index`, `restart_fs_connectors`, `get_ntfs_volumes`, `get_default_scan_targets`, `set_index_scope`, `list_connector_index_tree_nodes`, `list_directory_tree_nodes`, `get_tree_nodes`, `get_directory_extract_progress`, `list_pinned_folder_filters`, `list_custom_connectors`, `install_local_deno`, `install_remote_deno` |
| Indexing | `get_index_status`, `get_indexing_control_state`, `pause_indexing`, `resume_indexing`, `start_indexing_boost`, `stop_indexing_boost`, `get_policy_reconcile_progress`, `get_file_type_policies`, `get_file_type_capabilities`, `set_file_type_policy`, `get_safe_mode_status`, `resume_from_safe_mode` |
| Workspaces | `list_workspaces`, `create_workspace`, `update_workspace`, `delete_workspace` |
| Settings & system | `get_global`/`set_global`, `get_local`/`set_local`, `set_config`, `save_settings_section`, `set_gety_shortcut_key`, `set_acceleration_provider_enabled`, `get_acceleration_device_capabilities`, `get_current_ocr_engine_meta`, `toggle_ocr`, `get_system_info`, `get_device_info`, `get_build_info`, `get_user_home_dir`, `get_localized_path`, `get_localized_folder_name`, `get_log_directory`, `open_log_directory`, `open_log_file`, `get_actual_data_dir_with_tag`, `open_actual_data_directory`, `validate_target_dir`, `export_offline_package`, `import_offline_package`, `get_pending_offline_import`, `test_proxy_connectivity`, `install_cli_command`, `remove_cli_command`, `get_cli_install_status` |
| Integrations & keys | `list_api_keys`, `create_api_key`, `remove_api_key`, `list_credentials`, `add_credential`, `remove_credential`, `list_ai_integration_statuses`, `enable_ai_integration`, `disable_ai_integration`, `get_server_endpoint`, `get_doc_endpoint`, `get_web_host_info`, `save_web_setting`, `get_lan_ip_candidates` |
| Wizard | `get_wizard_status`, `start_wizard_scan`, `get_wizard_scan_progress` |
| Window & notifications | `create_or_show_window_with_route`, `toggle_window_show`, `get_all_custom_notifications`, `mark_custom_notification_ready`, `dismiss_custom_notification`, `request_notification_permission`, `get_notification_permission_state`, `open_permission_dialog` |
| Account, quota, usage (not reimplemented) | `get_account_status`, `get_account_profile`, `get_account_avatar`, `get_quota_status`, `get_current_month_usage`, `get_last_30_days_usage`, `get_available_feature_type`, `get_machine_id`, `check_client_update`, `list_activity_events` |

## MCP client integrations

*Documented for reference only: gety-reimpl does not implement this
feature (out of scope; see the roadmap).*

The settings page lists 17 AI applications (front-end ids, in display
order): `claude`, `codex`, `grok_build`, `cursor`, `vscode`,
`cherry_studio`, `work_buddy`, `kimi_code`, `deepseek_harness`,
`lm_studio`, `opencode`, `windsurf`, `antigravity`, `gemini_cli`,
`copilot_cli`, `openclaw`, `hermes` (the host's key-client enum also
names `claude_code`). Each integration writes one entry named after the
server, pointing at the local streamable-HTTP endpoint with an
`Authorization: Bearer <key>` header, and rewrites only `url` and the
header later (when the port or key changes); entries it did not create,
or that were edited in ways it cannot update safely, are refused with an
explanation. Writes are atomic and fail if the file changed meanwhile.

What the binary shows per client (config folder override variable →
default folder → file; format and entry type):

| Client | Location | Format / mechanism |
| --- | --- | --- |
| Claude Desktop | `<AppData>/Claude/claude_desktop_config.json` | JSON `mcpServers`, stdio entry running `mcp-proxy` |
| Codex | `CODEX_HOME` → `~/.codex` → `config.toml` | TOML table `mcp_servers.<name>` with `url` and `http_headers` |
| Grok Build | `GROK_HOME` → `~/.grok` → `config.toml` | TOML `mcp_servers` |
| Cursor | `~/.cursor/mcp.json` | JSON `mcpServers` |
| VS Code | `code`/`code-insiders`/`code-oss` CLI | `code --add-mcp <json>` (no file editing) |
| Cherry Studio | deep link `cherrystudio://mcp/install?servers=…` | `streamableHttp` server |
| WorkBuddy | `WORKBUDDY_CONFIG_DIR` / `CODEBUDDY_CONFIG_DIR` → `~/.workbuddy` | JSON |
| Kimi Code | `KIMI_CODE_HOME` → `~/.kimi-code` | JSON, HTTP entry |
| DeepSeek Harness | `DSH_HOME` → `~/.dsh` → `cordis.patch.yml` | YAML patch: an `insert` item `{id, name, config: {serverName, transport: streamable-http, url, headers: {Authorization}}}` for the `@deepseek-ai/dsh-mcp-client` plugin, with a "Managed by Gety" comment |
| LM Studio | deep link `lmstudio://add_mcp?name=…&config=<base64>` | — |
| OpenCode | `XDG_CONFIG_HOME` → `~/.config` → `opencode/opencode.json` | JSON `mcp.<name>` of type `remote` (`url`, `headers`, `oauth`) |
| Windsurf | `~/.codeium/windsurf/mcp_config.json` | JSON `mcpServers` |
| Antigravity | under `~/.gemini/…/mcp_config.json` | JSON `mcpServers` |
| Gemini CLI | `GEMINI_CLI_HOME` → `~/.gemini` → `settings.json` | JSON `mcpServers`, entry `{type: http, url, headers}` |
| GitHub Copilot CLI | `COPILOT_HOME` → `~/.copilot` → `mcp-config.json` | JSON `mcpServers`, HTTP entry |
| OpenClaw | `OPENCLAW_CONFIG_PATH` / `OPENCLAW_STATE_DIR` / `OPENCLAW_HOME` → `~/.openclaw/openclaw.json` (legacy `~/.clawdbot/clawdbot.json`) | JSON, HTTP entry with `transport` |
| Hermes Agent | `HERMES_HOME` → `%LOCALAPPDATA%/hermes` → `config.yaml` (with `profiles` / `active_profile`) | YAML block mapping, `url` + `Authorization`, "Managed by Gety" comment |
