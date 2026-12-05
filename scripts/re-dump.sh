#!/usr/bin/env bash
set -euo pipefail

# Collect everything the reverse-engineering notes are written from into
# the gitignored re-cache/:
#   re-cache/inventory/inventory.json   PE metadata, imports, crates, module paths
#   re-cache/assets/                     the embedded web front end (vendor code)
#   re-cache/cli/help.txt                the reference CLI's help for every command
#   re-cache/deno/                       the connector SDK and schemas shipped in resources/
#   re-cache/profile/                    schema and row counts of the oracle profile
#
# Usage: ./scripts/re-dump.sh
# Environment: GETY_DIR (default "/mnt/d/Installed Software/Gety")
#
# Only `--help` of known subcommands is run: the reference hands unknown
# arguments to its GUI.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
GETY_DIR="${GETY_DIR:-/mnt/d/Installed Software/Gety}"
PY="re-cache/venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  python3 -m venv re-cache/venv
  "${PY}" -m pip install -q pefile brotli
fi

nice -n 10 "${PY}" -I tools/re/inventory.py "${GETY_DIR}" re-cache/inventory
nice -n 10 "${PY}" -I tools/assets/extract_tauri_assets.py "${GETY_DIR}/Gety.exe" re-cache/assets

mkdir -p re-cache/cli
{
  for c in "" search doc "doc reindex" connector "connector list" "connector show" "connector install" \
           "connector add" "connector remove" "connector configure" "connector restart" "connector enable" \
           "connector disable" "connector poll" "connector rebuild" "connector outdated" "connector update" \
           auth "auth login" "auth logout" "auth status" "auth token" status index "index pause" "index resume" \
           "index boost" api "api list" "api add" "api remove" mcp "mcp list" "mcp add" "mcp remove" \
           config "config list" "config get" "config set" workspace "workspace list"; do
    echo "===== gety ${c}"
    # shellcheck disable=SC2086
    timeout 20 "${GETY_DIR}/Gety.exe" ${c} --help </dev/null 2>&1 || true
  done
} >re-cache/cli/help.txt

rm -rf re-cache/deno
cp -r "${GETY_DIR}/resources/deno" re-cache/deno

WINTEMP="$(cmd.exe /c 'echo %TEMP%' 2>/dev/null </dev/null | tr -d '\r')"
ORACLE_DATA="$(wslpath -u "${WINTEMP}")/gy-oracle/data"
if [[ -d "${ORACLE_DATA}/database" ]]; then
  python3 -I tools/re/profile_schema.py "${ORACLE_DATA}" re-cache/profile
else
  echo "no oracle profile yet (run scripts/oracle-run.sh first); skipping the schema dump" >&2
fi
