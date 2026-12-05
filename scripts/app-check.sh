#!/usr/bin/env bash
set -euo pipefail

# Check the desktop app from WSL2 without touching the user's session:
# offscreen screenshots (no window is created) and the self-test on a
# private, invisible desktop (crates/app/tests/hidden_selftest.rs).
#
# Usage: ./scripts/app-check.sh [--shots-only | --selftest-only]
# Output: build/app/*.png, build/app/selftest.txt
#
# The screenshots use their own profile in %TEMP%\gy-app-shot (GY_HOME)
# over the synthetic oracle corpus (generated there on first use); the
# user's gety-reimpl profile is never opened.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
TARGET=x86_64-pc-windows-gnu
MODE="${1:-all}"
OUT=build/app
mkdir -p "${OUT}"

cargo build --release --target "${TARGET}" -p gy-app
EXE="target/${TARGET}/release/gety-reimpl.exe"

WINTEMP="$(cmd.exe /c 'echo %TEMP%' 2>/dev/null </dev/null | tr -d '\r')"
SHOT_WIN="${WINTEMP}\\gy-app-shot"
SHOT_WSL="$(wslpath -u "${WINTEMP}")/gy-app-shot"

if [[ "${MODE}" != "--selftest-only" ]]; then
  if [[ ! -d "${SHOT_WSL}/corpus" ]]; then
    python3 -I tools/oracle/gen_corpus.py "${SHOT_WSL}/corpus"
  fi
  mkdir -p "${SHOT_WSL}/home/data"
  python3 -I tools/app/shot_profile.py "${SHOT_WSL}" "${SHOT_WIN}" "${OUT}/fixture-search.json"
  shot() {
    local name="$1"; shift
    # English unless a shot asks otherwise (the app follows the Windows
    # display language by default).
    local lang=(--lang en)
    [[ " $* " == *" --lang "* ]] && lang=()
    WSLENV=GY_HOME GY_HOME="${SHOT_WIN}\\home" "${EXE}" --screenshot "$(wslpath -w "${OUT}")\\${name}.png" "${lang[@]}" "$@" </dev/null
  }
  FIXTURE="$(wslpath -w "${OUT}/fixture-search.json")"
  shot search-light --query "budget report"
  shot search-dark --query "budget report" --dark
  shot search-light-125 --query "galaxy" --scale 1.25 --select 1
  shot search-empty --no-preview
  shot search-filter-md --query "recipe" --type Markdown --dark
  shot search-fixture --query "quarterly budget" --results "${FIXTURE}" --select 0
  shot search-fixture-dark --query "quarterly budget" --results "${FIXTURE}" --select 2 --dark
  shot search-zh --query "budget report" --lang zh-CN
  shot wizard --wizard
  shot wizard-zh --wizard --lang zh-CN
fi

if [[ "${MODE}" != "--shots-only" ]]; then
  # The PDF preview checks need a Windows PDFium build (skipped without one).
  PDFIUM_WIN="${ROOT_DIR}/re-cache/pdfium-win/bin/pdfium.dll"
  if [[ -z "${GY_PDFIUM:-}" && -f "${PDFIUM_WIN}" ]]; then
    export GY_PDFIUM="${PDFIUM_WIN}" WSLENV="${WSLENV:+${WSLENV}:}GY_PDFIUM/p"
  fi
  cargo test --release --target "${TARGET}" -p gy-app --test hidden_selftest -- --nocapture 2>&1 | tee "${OUT}/selftest.txt"
fi
