#!/usr/bin/env bash
set -euo pipefail

# Run the reference Gety as an oracle: generate the synthetic corpus in the
# Windows temp folder, start the reference host on an invisible desktop over
# a private profile, index the corpus, and record every query of
# tools/oracle/queries.txt with and without semantic search.
#
# Usage: ./scripts/oracle-run.sh [--regen] [-n N]
# Output: build/oracle/ref.jsonl (one line per query and mode), ref.err (log)
# Environment: GETY_EXE (default "D:\Installed Software\Gety\Gety.exe")
#
# The reference must not be running (the oracle refuses to touch it). The
# private profile lives in %TEMP%\gy-oracle and is reused between runs;
# delete it to start from scratch.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
REGEN=0
LIMIT=50
while [[ $# -gt 0 ]]; do
  case "$1" in
    --regen) REGEN=1 ;;
    -n) LIMIT="$2"; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

WINTEMP="$(cmd.exe /c 'echo %TEMP%' 2>/dev/null </dev/null | tr -d '\r')"
CORPUS_WIN="${WINTEMP}\\gy-oracle-corpus"
CORPUS_WSL="$(wslpath -u "${WINTEMP}")/gy-oracle-corpus"
if [[ ${REGEN} == 1 || ! -d "${CORPUS_WSL}" ]]; then
  python3 -I tools/oracle/gen_corpus.py "${CORPUS_WSL}"
fi

cargo build --release --target x86_64-pc-windows-gnu -p gy-oracle
OUT=build/oracle
mkdir -p "${OUT}"
target/x86_64-pc-windows-gnu/release/gy-oracle.exe run \
  --corpus "${CORPUS_WIN}" --queries "$(wslpath -w tools/oracle/queries.txt)" -n "${LIMIT}" \
  >"${OUT}/ref.jsonl" 2> >(tee "${OUT}/ref.err" >&2) </dev/null
echo "wrote ${OUT}/ref.jsonl ($(wc -l <"${OUT}/ref.jsonl") lines)"
