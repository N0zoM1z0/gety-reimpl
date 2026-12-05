# Reverse-Engineering Workflow & Clean-Room Rules

The goal is behavioural compatibility, so most knowledge comes from
observing the reference application and measuring it, not from reading its
code. Everything runs headlessly from WSL2 against the Windows host, and
nothing may appear on the user's screen.

## Tools

| Tool | Use |
| --- | --- |
| [`scripts/re-dump.sh`](../../scripts/re-dump.sh) | Collects the raw material into `re-cache/`: PE inventory, the embedded front end, CLI help for every command, the connector SDK, the oracle profile's schema |
| [`tools/re/inventory.py`](../../tools/re/inventory.py) | PE metadata, imports, exports, linked crates and first-party module paths of every binary in the install |
| [`tools/assets/extract_tauri_assets.py`](../../tools/assets/extract_tauri_assets.py) | Finds Tauri's `phf` asset table in `Gety.exe` and writes the brotli-decompressed front end |
| [`tools/re/profile_schema.py`](../../tools/re/profile_schema.py) | Copies a profile database (with its WAL) and dumps schema and row counts |
| [`oracle/`](../../oracle) (`gy-oracle`) | Runs the reference host on a private, invisible desktop over an isolated profile and drives it through its own CLI |
| [`scripts/oracle-run.sh`](../../scripts/oracle-run.sh) + [`tools/oracle/`](../../tools/oracle) | Generates the synthetic corpus, indexes it with the reference and records every query of `queries.txt` with and without semantic search (`build/oracle/ref.jsonl`) |
| [`tools/oracle/decompose.py`](../../tools/oracle/decompose.py) | Recovers the title, content and semantic rankings from recorded fused scores |
| [`tools/oracle/compare_title.py`](../../tools/oracle/compare_title.py) | Tie-aware comparison of our title ranking (`gy dev batch-title`) with the reference's |
| [`tools/oracle/probe_filter.py`](../../tools/oracle/probe_filter.py) + [`indexed_titles.py`](../../tools/oracle/indexed_titles.py) | Probe corpus for the built-in file filters; lists what a profile indexed (no searches spent) |
| [`tools/oracle/probe_bm25.py`](../../tools/oracle/probe_bm25.py) | Controlled corpus and queries for content ranking (BM25 and the proximity bonus) |
| [`tools/oracle/probe_semantic.py`](../../tools/oracle/probe_semantic.py) | Infers the semantic scoring rule and cut-off from an oracle profile's stored vectors |
| [`tools/oracle/compare.py`](../../tools/oracle/compare.py) + [`scripts/ours-run.sh`](../../scripts/ours-run.sh) | Records our host's answers to the same queries and compares sets, order, scores, strategies and snippets with the reference's |

### Running the reference invisibly

`gy-oracle` creates a new desktop (`CreateDesktopW`) and starts
`Gety.exe --autostart` on it (`STARTUPINFOW.lpDesktop`) inside a job object
with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. Windows, tray icon and WebView of
the reference live on that desktop and never reach the user's screen; when
the oracle exits for any reason the whole tree (host, WebView2, reporter)
is terminated. The private profile is `%TEMP%\gy-oracle\data`, seeded with
settings that skip the first-launch wizard and onboarding, disable
telemetry and OCR, and with a copy of the user's already-downloaded
embedding model so nothing is downloaded.

Pitfalls observed:

- `GETY_APP_DATA_DIR` must name an **existing** directory; otherwise the
  reference logs "could not be canonicalized" and silently uses the user's
  real profile.
- The host record (`run\host.json`) and the CLI pipe name
  (`gety-cli-<hash>`) live in the base directory `%APPDATA%\ai.gety`,
  which `GETY_APP_DATA_DIR` does not move. The reference also enforces a
  single desktop instance. The oracle therefore refuses to start while the
  user's Gety is running.
- Logs still go to `%LOCALAPPDATA%\ai.gety\logs`.
- Unknown command-line arguments are handed to the GUI (and to an already
  running instance): only `--help` of known subcommands is ever invoked.
- The free plan allows 100 CLI searches per month per profile; comparison
  runs use a fresh profile each (`--fresh`, see 05).

## Clean-room policy

- Raw strings, extracted front-end assets, decompiler output, database
  copies and analyzer databases stay in the gitignored `re-cache/`.
- Committed notes describe interfaces, formats, measured behaviour and test
  vectors in our own words. Code is written from these notes.
- The reference's data files and models are never copied into the
  repository. Where exact parity needs one (the embedding model), our tools
  read the user's installed copy in place, behind an explicit option.
- The obfuscated OCR model is not inspected, unpacked or used.
- Licensing, account, quota and telemetry are documented so we know what
  not to build; they are never reimplemented, patched or bypassed. Every
  feature the reference gates behind its paid plan is implemented as an
  ordinary feature ([05-pro-account-telemetry.md](05-pro-account-telemetry.md)).
- The oracle indexes only the generated corpus in its own profile, so the
  user's real profile and index are untouched.

## Notes

1. [01-architecture.md](01-architecture.md) — processes, pipeline, host lifecycle, data directories
2. [02-storage.md](02-storage.md) — profile layout, database schema, document ids, settings file
3. [03-interfaces.md](03-interfaces.md) — CLI, host record and pipe, REST API, MCP, front-end RPC
4. [04-search.md](04-search.md) — what gets indexed, query semantics, score fusion, snippets (measured)
5. [05-pro-account-telemetry.md](05-pro-account-telemetry.md) — paid-plan gating, account, quota, telemetry (not reimplemented)
6. [06-chunking.md](06-chunking.md) — which fields are chunked, the token window splitter and its break rules, stored int8 vectors (measured)
7. [07-connectors.md](07-connectors.md) — custom Deno connectors: manifest, permission sandbox, wire protocol 0.2.0, SDK surface, GitHub/npm installs, version switching
