# 02 — Storage: Profile, Database, Ids, Settings

Observed on the reference profile and on the oracle profile
(`tools/re/profile_schema.py` regenerates schema and counts into
`re-cache/profile/`).

## Database `gety_data_v1.db`

SQLite in WAL mode, pooled connections (`r2d2_sqlite`). A `migrations`
table records, per table name, the latest applied migration (`version`,
`name`, `applied_at`); tables are migrated independently, and per-connector
tables are created on demand when a connector is added.

### Global tables

| Table | Purpose | Columns (meaning) |
| --- | --- | --- |
| `connectors` | One row per connector | `iid` (integer, used in table names), `id` (`folder_4`, `ntfs_1`, custom id), `version`, `type` (`folder`, `ntfs`, custom), `name` (unique display name), `config` (JSON: `folder`, `update_strategy`), `auth`, `index_meta`, `runtime_config` (JSON: `update_schedule`), `last_state` (JSON, e.g. `{"initial_build_completed":true}`, or a custom connector's checkpoint), `last_update_time`, `description`, `fs_connector_config`, `connector_settings`, `pending_full_rescan`, `pending_switch` (custom connector version switch in progress) |
| `chunks` | Semantic chunks of all connectors | `chunk_id`, `index_iid` (connector), `doc_iid`, `field_iid` (0 = content), `start_offset_bytes`/`end_offset_bytes` (UTF-8 range in the field), `chunk_char_len`, `chunk_idx` (order within the document), `embedding` (BLOB, 384 bytes = one signed byte per dimension), `embedding_version`, `embedding_status` (0 pending, 1 embedded, 4 not embeddable — observed on empty/failed chunks) |
| `task_queue_content`, `task_queue_deep_extraction` | Persistent work queues | `task_key` (full path), `payload` (JSON: `index_iid`, `doc_id`, `full_path`), `priority`, `polled`, `deferred` |
| `workspaces` | Saved searches | `id`, `name`, `name_key` (case-folded, unique), `position`, `conditions` (JSON filter set), timestamps |
| `pinned_folder_filters` | Folders pinned as quick filters | `connector_id`, `path`, `label`, `position` |
| `full_text_index_backfills` | Resumable FTS re-tokenisation after tokenizer upgrades | `fts_table`, `target_version`, `cursor_iid`, `end_iid`, `source_version` |
| `daily_usage` | Per-day feature counters (quota) | `feature_type` (`gui_search`, …), `usage_date`, `usage_count` |
| `events` | Local activity log (also feeds telemetry when enabled) | `source` (`gui`, `cli`, `mcp`, …), `action` (`search`, …), `actor`, `payload` (JSON, e.g. the query), `duration_ms`, `success`, `error_info`, `created_at` |

### Per-connector tables (`<id>` = connector id, `<n>` = its `iid`)

| Table | Purpose |
| --- | --- |
| `index_idx_<id>` | Documents: `iid`, `id` (document id, unique), `parent_id`, `title`, `metadata` (JSON), `doc_updated_at` (RFC 3339 with offset), `hide_from_search`, `doc_type`, `original_file_size`, `extraction_status` (`pending`, `fast_complete`, `awaiting_deep`, `full_complete`, failure states), `content_format` (`plaintext` or `markdown`), `content` (full extracted text, kept last in the row) |
| `FullTextIndexingStrategy_<n>` | FTS5 virtual table, one column `content`, **contentless with delete support** (`content=''`, `contentless_delete=1`), tokenizer `simple` registered by the application; rowid = document `iid`. Shadow tables `_data`, `_idx`, `_docsize`, `_config` (`version` 4) |
| `blocks_idx_<id>` | Layout blocks from deep extraction: `doc_iid`, `parent_block_id`, `page_num`, `block_type` (`page`, `text`, `image`, …), `bytes_offset`/`bytes_length` into the content, `bbox` (JSON polygon in page points), `original_id`, `text`, `source` (`ocr`, …), `content_hash` |
| `spreadsheet_cell_anchors_idx_<id>` | Maps UTF-16 ranges of a spreadsheet's extracted text back to sheet/row/column for previews |

Only documents whose type has a text policy get a row in the FTS table
(oracle profile: 128 document rows, 101 FTS rows — the folders and
title-only types have none).

## Document ids

- File-system connectors use the 64-bit **file reference** of the file or
  folder in lower-case hexadecimal without padding: `1700000003d4ab` =
  sequence `0x17` (high 16 bits) and MFT record `0x3d4ab` (low 48 bits).
  `parent_id` is the reference of the containing folder, so the folder tree
  is rebuilt from ids alone. Even folder (non-NTFS-connector) indexes use
  file references, obtained by opening the file (`OpenFileById` is
  imported for the way back).
- Custom connectors choose their own string ids.
- Search results and the CLI address a document as
  `(connector_id, doc_id)`.

## `doc_type`

`file:<extension>` (lower case), `fs:folder` for folders, `other` as the
default, and `<namespace>:<type>` for custom connectors (`notion:page`). The
UI's facet logic only interprets the `file:` prefix.

## Settings `config/gety_settings.json`

Versioned JSON (`"version": 12` in 0.8.0) with migration on load:

```text
general        hotkey, language, is_first_launch, wizard_step, show_privacy_onboarding,
               silent_startup, hide_dock_icon_on_close, thread_priority (Normal, …),
               prefer_battery_saver_enabled, data_sharing_control (always_allow | ask_every_time | …),
               search_result_title_click_action (show_preview | …), api_lan_access_enabled,
               telemetry_enabled, acceleration.providers.{cuda,npu}.enabled,
               ocr.{enabled, engines}, indexing_pause
network        proxy.mode (auto | …)
auth           token (account session)
fs_index_settings  builtin_filter.{hidden_files, system_files, temp_files},
               filename_glob_patterns, path_glob_patterns, exclude_exts,
               exclude_exts_groups, exclude_folders
file_type_policies  per-type overrides of what is extracted
credentials    API and MCP keys (names, scopes, hashed secrets)
release_channel
```

`gety config list` exposes a flat dotted view of the user-editable subset
(for example `general.ocr.enabled = true`, `fs_index_settings.path_glob_patterns = []`).

## Models

`models/<org>/<name>/<revision>/…` mirrors a Hugging Face–style layout
(revision = commit hash). Downloads are verified by size and SHA-256 and
then moved into place; the embedding model gets a derived memory-mappable
copy next to it (`*.onnx.mapped/`, with a `source.json` recording the
source file's length and modification time).
