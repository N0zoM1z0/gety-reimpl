# gety-reimpl

An independent, high-performance **Rust** reimplementation of
[Gety](https://gety.ai/), the local AI search for documents: file names,
full text and meaning, over folders, whole drives and custom sources, with
a CLI, a REST API and an MCP server for AI clients.

This is a *reimplementation*, not a reconstruction: the goal is feature and
interface parity with Gety 0.8.0 while being much lighter and faster, not
byte-for-byte equivalence. The reference install is studied for behaviour,
data formats and interfaces; all code here is written from those
specifications. Every feature the reference limits on its free plan is an
ordinary, unlimited feature here; there is no account of any kind.

> Not affiliated with or endorsed by the makers of Gety. "Gety" names the
> reference application this project is compatible with.

## Why

The reference is a Tauri 2 app (WebView2 + React) over a Rust core that
keeps everything in SQLite (FTS5 for full text, int8 embeddings in BLOBs)
and runs its models through ONNX Runtime, with Deno, aria2 and a crash
reporter alongside. On the development machine it holds **~569 MB** of
private memory with the window closed for 13 k documents, ships ~284 MB of
binaries and keeps ~304 MB of models on disk.

gety-reimpl keeps the same pipeline — title, full-text and semantic
retrieval fused into one ranking — in one native host process with its own
compact index formats, memory-mapped int8 models and nothing loaded that a
feature in use does not need. It is designed to be cross-platform: the core
is OS-independent and platform pieces (NTFS/USN, watchers, IPC, OCR
backends, the desktop shell) sit behind traits.

| | Reference 0.8.0 | Target |
| --- | ---: | ---: |
| Host private memory, idle | ~569 MB | < 60 MB |
| Title + content query (p99, 100 k docs) | TBD | < 20 ms |
| Index on disk (text-heavy corpus) | SQLite + FTS5 | ≤ 50 % |

## Status

Phase P0 (harness and baseline) is done: the oracle runs the reference on
an invisible desktop over a private profile and records its results; the
reference's architecture, storage, interfaces and search behaviour are
documented, including its exact score fusion. See [ROADMAP.md](ROADMAP.md).

## Workspace

```text
crates/
  core/      gy-core     shared types: document ids, doc types, match strategies, errors
  app/       gy-app      gety-reimpl.exe: tray, hotkey, search window with preview, settings (Windows)
oracle/                  gy-oracle: runs the reference host invisibly and drives its CLI
tools/
  re/  assets/  oracle/  reverse-engineering helpers and the synthetic corpus (outputs stay in re-cache/)
scripts/                 WSL2 wrappers (re-dump, oracle-run)
docs/                    architecture, binary inventory, feature inventory, RE specifications
```

The full crate plan is in [docs/architecture.md](docs/architecture.md).

## Documentation

- [Roadmap](ROADMAP.md) — phases P0–P6 and their gates
- [Usage](docs/usage.md) — the desktop app: keys, settings, connecting AI apps
- [Architecture](docs/architecture.md) — process model, crates, data layout, performance levers
- [Feature inventory](docs/feature-inventory.md) — parity matrix
- [Binary inventory](docs/binary-inventory.md) — pinned reference build
- [Performance baseline](docs/performance-baseline.md)
- [Reverse-engineering notes](docs/reverse-engineering/README.md) — architecture, storage, interfaces, measured search behaviour, paid-plan boundary

## Build

```bash
cargo test --workspace                                   # OS-independent crates, any host
cargo build --release --target x86_64-pc-windows-gnu     # Windows binaries from WSL2
./scripts/oracle-run.sh                                  # reference results on the synthetic corpus
```

## Clean-room boundary

- No vendor binaries, models, extracted front-end code, decompiler output,
  analyzer databases or user data are committed. Raw analysis output stays
  in the gitignored `re-cache/`.
- `docs/reverse-engineering/` holds specifications written in our own words:
  interfaces, data formats, behaviour and test vectors.
- Account, subscription, quota, telemetry and update services of the
  reference are documented for completeness but never reimplemented,
  patched or bypassed. The reference's obfuscated OCR model is not touched.
- Reference applications are only ever run on a private, invisible desktop
  over an isolated profile.

## License

[MIT](LICENSE)
