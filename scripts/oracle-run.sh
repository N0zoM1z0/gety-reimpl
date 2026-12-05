#!/usr/bin/env bash
set -euo pipefail

# Run the reference Gety as an oracle: generate the synthetic corpus in the
# Windows temp folder, start the reference host on an invisible desktop over
# a private profile, index the corpus, and record every query of
# tools/oracle/queries.txt with and without semantic search.
#
# Usage: ./scripts/oracle-run.sh [--regen] [--fresh] [-n N] [--match-scope S] [--semantic on|off|both]
#                                [--queries FILE] [--corpus DIR] [--out NAME]
# Output: build/oracle/NAME.jsonl (default ref; one line per query and mode), NAME.err (log)
# Environment: GETY_EXE (default "D:\Installed Software\Gety\Gety.exe")
#
# The reference must not be running (the oracle refuses to touch it). The
# private profile lives in %TEMP%\gy-oracle and is reused between runs;
# --fresh uses a new profile for this run (deleted afterwards), which also
# comes with a fresh monthly search allowance (100 searches).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
REGEN=0
LIMIT=50
NAME=ref
EXTRA=()
FRESH=0
QUERIES=tools/oracle/queries.txt
CORPUS_NAME=gy-oracle-corpus
while [[ $# -gt 0 ]]; do
  case "$1" in
    --regen) REGEN=1 ;;
    -n) LIMIT="$2"; shift ;;
    --match-scope) EXTRA+=(--match-scope "$2"); shift ;;
    --out) NAME="$2"; shift ;;
    --fresh) FRESH=1 ;;
    --semantic) EXTRA+=(--semantic "$2"); shift ;;
    --queries) QUERIES="$2"; shift ;;
    --corpus) CORPUS_NAME="$2"; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

WINTEMP="$(cmd.exe /c 'echo %TEMP%' 2>/dev/null </dev/null | tr -d '\r')"
CORPUS_WIN="${WINTEMP}\\${CORPUS_NAME}"
CORPUS_WSL="$(wslpath -u "${WINTEMP}")/${CORPUS_NAME}"
if [[ ${CORPUS_NAME} == gy-oracle-corpus && ( ${REGEN} == 1 || ! -d "${CORPUS_WSL}" ) ]]; then
  python3 -I tools/oracle/gen_corpus.py "${CORPUS_WSL}"
fi

cargo build --release --target x86_64-pc-windows-gnu -p gy-oracle
OUT=build/oracle
mkdir -p "${OUT}"
WORK=()
if [[ ${FRESH} == 1 ]]; then
  STAMP="$(date +%s)"
  WORK=(--work "${WINTEMP}\\gy-oracle-fresh-${STAMP}")
  trap 'rm -rf "$(wslpath -u "${WINTEMP}")/gy-oracle-fresh-${STAMP}"' EXIT
fi
target/x86_64-pc-windows-gnu/release/gy-oracle.exe run \
  --corpus "${CORPUS_WIN}" --queries "$(wslpath -w "${QUERIES}")" -n "${LIMIT}" "${EXTRA[@]}" "${WORK[@]}" \
  >"${OUT}/${NAME}.jsonl" 2> >(tee "${OUT}/${NAME}.err" >&2) </dev/null
echo "wrote ${OUT}/${NAME}.jsonl ($(wc -l <"${OUT}/${NAME}.jsonl") lines)"
