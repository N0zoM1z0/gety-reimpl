# Working on gety-reimpl

Notes for anyone (person or coding agent) picking this repository up. Read
[README.md](README.md) for what the project is, [ROADMAP.md](ROADMAP.md)
for the status of every phase and the **Open work** list, and
[docs/architecture.md](docs/architecture.md) before changing the host.

## Ground rules

- **Language.** Code, comments, docs, commit messages and PR text are in
  English. The maintainer chats in Chinese: reply to them in Chinese.
- **Commits.** No trailers of any kind (no `Co-Authored-By`, no
  `Signed-off-by`) and no mention of AI tools or assistants in commits or
  PRs. Commit in focused steps with descriptive messages and push to
  `origin main` (https://github.com/N0zoM1z0/gety-reimpl, public).
- **Privacy.** Never commit personal data: user names, home-directory or
  profile paths, tokens, contents of a real Gety profile. Run
  `git grep` for such strings before pushing; tests discover machine paths
  at run time instead of hard-coding them.
- **Clean room.** Nothing byte-derived from the reference is committed: no
  binaries, models, extracted front-end code, decompiler output, analyzer
  databases or profile copies (see `.gitignore`; raw material stays in the
  ignored `re-cache/`). `docs/reverse-engineering/` describes interfaces,
  formats and measured behaviour in our own words; code is written from
  those notes.
- **The reference's paid-plan logic** (account, subscription, quotas,
  telemetry, updater) is documented but never reimplemented, patched or
  bypassed. Every feature it limits is an ordinary feature here. Using a
  fresh throw-away oracle profile for a comparison run (`oracle-run.sh
  --fresh`) is fine; keep each run under 100 searches (the free plan's
  monthly CLI allowance per profile). Never touch the reference's
  obfuscated OCR model (`gety_ocr_cpu_v3.safetensors`).
- **Nothing may appear on the maintainer's desktop.** The Windows host is
  in daily use.
  - Run the reference only through `gy-oracle` (a private, invisible
    desktop with a kill-on-close job object). `GETY_APP_DATA_DIR` must
    name an existing folder, or Gety silently uses the real profile.
    Never pass unknown arguments to `Gety.exe`, which hands them to the GUI.
  - Run our desktop app only through `--screenshot` (no window) or the
    hidden self-test (`crates/app/tests/hidden_selftest.rs`). Never
    register a global hotkey or tray icon in tests.
  - Use a temporary `GY_HOME` for anything that starts a host.
- **Keep the machine responsive and the disk small.** Builds use 2 jobs
  (`.cargo/config.toml`; `-j 1` and `nice -n 19` while the machine is
  busy), benchmarks and model tests use one or two threads, and no more
  than one background job runs at a time. Build, lint and test with
  `--release` only: a debug `target/` grows to several gigabytes.

## Environment

- Development happens in WSL2 on a Windows host. Linux builds and tests
  run natively; Windows binaries are cross-compiled with
  `--target x86_64-pc-windows-gnu` (MinGW linker, see `.cargo/config.toml`)
  and started from WSL through interop. If WSL fails to start a Windows
  program (`UtilAcceptVsock … failed`), retry once.
- Pass variables to Windows processes with `WSLENV` (`GY_HOME/p` for
  paths).
- Toolchain: Rust edition 2024, `rust-version = 1.85` (some dependencies
  are pinned to stay within it: `image 0.25.9`, `encoding_rs 0.8.35`).
- The reference install defaults to `D:\Installed Software\Gety`
  (`GETY_EXE` / `GETY_DIR` override it in the scripts).
- `re-cache/pdfium` and `re-cache/pdfium-win` hold the pinned PDFium
  builds (Linux for the `gy-extract` tests, Windows for the app
  self-test), unpacked from the release in `crates/runtime/src/pdfium.rs`.
- `re-cache/` (ignored) holds downloaded models, the Python venv for the
  tools (`re-cache/venv`: onnx, onnxruntime, tokenizers, numpy, pillow,
  opencv-python-headless, rapidocr) and RE material. It can be rebuilt:
  models from the pinned URLs in `crates/runtime/src/models.rs` (and the
  f32 e5 model from the same Hugging Face revision for `gy-infer`'s f32
  parity test), inference cases with `tools/infer/make_cases.py`, OCR
  cases with `tools/ocr/cases.py --out re-cache/ocr-cases`, and the
  tokenizer fixtures of `crates/embed/tests/parity.rs` with
  `re-cache/venv/bin/python -I tools/embed/hf_dump.py <tokenizer.json>
  re-cache/embed/tok_corpus.jsonl re-cache/embed/hf_<model>.jsonl` (for
  `intfloat/multilingual-e5-small` and the installed `gety-embed-v0`).
  Tests that need a missing file skip with a note.
- `build/oracle/` (ignored) holds the reference's recorded answers
  (`ref.jsonl` and probes). They cost oracle searches to regenerate, so
  keep them; everything else under `build/` is disposable.

## Everyday commands

```bash
# Release profile only: debug builds are not used (they cost gigabytes).
cargo clippy --release --workspace --all-targets               # must stay warning-free
cargo test --release --workspace                               # includes parity / OCR tests (need re-cache models)
cargo clippy --release --target x86_64-pc-windows-gnu -p gy-app -p gy-cli
GY_PDFIUM=$PWD/re-cache/pdfium-win/bin/pdfium.dll WSLENV=GY_PDFIUM/p \
  cargo test --release --target x86_64-pc-windows-gnu -p gy-app --test hidden_selftest -- --nocapture

./scripts/ours-run.sh [--semantic] [--model-dir DIR]           # our answers on the oracle corpus
python3 -I tools/oracle/compare.py build/oracle/ref.jsonl build/ours/ours.jsonl [--semantic] [--show]
./scripts/oracle-run.sh --fresh                                # the reference's answers (spends searches)
./scripts/perf-run.sh [-n 100000]                              # indexing, memory, latency
./scripts/app-check.sh                                         # app screenshots + self-test
```

Current baselines to keep: lexical comparison 41/41 sets, 26/41 order,
41/41 strategies, 40/41 snippet words; title comparison 41/41; app self-test all checks
passing (84 with `GY_PDFIUM`) with idle private bytes around 12–19 MB.

## Where things are

- `crates/host` — the host: `engine.rs` (sources, catalog, extraction and
  deep pass, governor hooks, scheduler), `search.rs` (search service,
  rendering, facets), `rpc.rs` (one dispatcher behind the CLI socket, REST
  and MCP), `http.rs`, `mcp.rs`, `ipc.rs`, `plug.rs` (engine traits).
- `crates/runtime` — assembles a host from the engines (`parts`, `start`):
  the `gy-extract` extractor with OCR, the `gy-fts` adapter with the
  proximity re-rank, `gy-semantic` with the model choice, PDFium and model
  downloads, the power governor, offline asset packages.
- Engines: `gy-extract`, `gy-fts`, `gy-text`, `gy-search`, `gy-embed`,
  `gy-infer`, `gy-vector`, `gy-semantic`, `gy-ocr`; sources: `gy-catalog`,
  `gy-fs`, `gy-ntfs`, `gy-service`, `gy-connect`; `gy-cli` is `gy`;
  `gy-app` is the Windows shell; `oracle/` drives the reference.
- `docs/reverse-engineering/` — what the reference does (01 architecture,
  02 storage, 03 interfaces and MCP integrations, 04 search and ranking,
  05 paid-plan boundary, 06 chunking, 07 connectors).

## Pitfalls already met

- Never re-take the catalog `RwLock` while holding it (writer-preferring:
  deadlocks behind a waiting writer). Pass the guard down instead.
- A source can be walked twice if two paths race to create its root;
  `walk_source` re-checks under the write lock.
- HTTP responses must go out in one write with `TCP_NODELAY`, or clients
  stall 40 ms on delayed ACKs.
- The reference orders tied title scores arbitrarily per process; compare
  ties as sets.
- Scripts that start our host must turn semantic indexing off unless they
  want it, or a fresh profile starts downloading the embedding model
  (`ours-run.sh` writes the setting and links cached models).
