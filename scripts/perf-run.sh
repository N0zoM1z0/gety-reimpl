#!/usr/bin/env bash
# Performance run of our host on a bulk synthetic corpus (Linux/WSL2).
#
# Usage: ./scripts/perf-run.sh [-n DOCS] [--corpus DIR] [--queries FILE] [--name NAME]
#
# Generates DOCS text/Markdown files (default 100 000) once, indexes them
# with semantic indexing and OCR off, then reports indexing time, index
# size on disk, memory (RSS and anonymous RSS) idle after indexing and
# after queries, cold start time of a restarted host and REST query
# latency (tools/bench/query_bench.py; --queries FILE for other queries).
# Runs at low CPU priority; the profile lives in build/perf/NAME (default
# home). PDFs use $GY_PDFIUM, else re-cache/pdfium when it is unpacked.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT_DIR}"
N=100000
CORPUS=""
QUERY_ARGS=()
NAME=home
while [[ $# -gt 0 ]]; do
  case "$1" in
    -n) N="$2"; shift ;;
    --corpus) CORPUS="$2"; shift ;;
    --queries) QUERY_ARGS=(--queries "$2"); shift ;;
    --name) NAME="$2"; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
CORPUS="${CORPUS:-${ROOT_DIR}/build/perf/corpus-${N}}"
if [[ ! -d "${CORPUS}" ]]; then
  echo "generating ${N} documents in ${CORPUS}"
  nice -n 10 python3 -I tools/bench/gen_bulk.py "${CORPUS}" "${N}"
fi
CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" nice -n 10 cargo build --release -q -p gy-cli
GY="${ROOT_DIR}/target/release/gy"
export GY_HOME="${ROOT_DIR}/build/perf/${NAME}"
rm -rf "${GY_HOME}"
mkdir -p "${GY_HOME}/data"
echo '{"general": {"semantic": {"enabled": false}, "ocr": {"enabled": false}}}' >"${GY_HOME}/data/settings.json"
if [[ -z "${GY_PDFIUM:-}" && -f "${ROOT_DIR}/re-cache/pdfium/lib/libpdfium.so" ]]; then
  export GY_PDFIUM="${ROOT_DIR}/re-cache/pdfium/lib/libpdfium.so"
fi

mem() { # pid -> "rss MB / anon MB"
  awk '/^VmRSS/ {r=$2} /^RssAnon/ {a=$2} END {printf "RSS %.1f MB, anonymous %.1f MB", r/1024, a/1024}' "/proc/$1/status"
}
start_host() {
  nice -n 10 "${GY}" serve --api-port 0 2>>build/perf/serve.log &
  HOST_PID=$!
  for _ in $(seq 500); do "${GY}" status >/dev/null 2>&1 && return; sleep 0.01; done
  echo "host did not start" >&2; exit 1
}
wait_idle() {
  for _ in $(seq 3600); do
    st="$("${GY}" --json status)"
    if python3 -I -c 'import json,sys; i=json.loads(sys.argv[1])["indexing"]; sys.exit(0 if i["complete"] else 1)' "${st}"; then return; fi
    sleep 0.5
  done
}
trap '"${GY}" stop >/dev/null 2>&1 || true' EXIT
: >build/perf/serve.log

start_host
t0=$(date +%s.%N)
"${GY}" connector add "${CORPUS}" --name bulk >/dev/null
sleep 1
wait_idle
t1=$(date +%s.%N)
files="$("${GY}" --json status | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["indexing"]["files"])')"
printf 'indexed %s documents in %.1f s\n' "${files}" "$(echo "${t1} - ${t0}" | bc)"
sleep 3
echo "idle after indexing: $(mem ${HOST_PID})"
echo "index on disk: $(du -sh "${GY_HOME}/data" | cut -f1) (full text $(du -sh "${GY_HOME}/data/fts" | cut -f1), catalog $(du -sh "${GY_HOME}/data/catalog.gycat" | cut -f1); corpus $(du -sh "${CORPUS}" | cut -f1))"
KEY="$("${GY}" --json api add bench | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["api_key"])')"
API="$("${GY}" --json status | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["host"]["api"])')"
python3 -I tools/bench/query_bench.py "${API}" "${KEY}" 5 "${QUERY_ARGS[@]}"
echo "after queries: $(mem ${HOST_PID})"

"${GY}" stop >/dev/null; wait "${HOST_PID}" 2>/dev/null || true
t0=$(date +%s.%N)
start_host
t1=$(date +%s.%N)
printf 'cold start to a serving host: %.0f ms\n' "$(echo "(${t1} - ${t0}) * 1000" | bc)"
wait_idle
API="$("${GY}" --json status | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["host"]["api"])')"
python3 -I tools/bench/query_bench.py "${API}" "${KEY}" 1 "${QUERY_ARGS[@]}" | head -1
sleep 3
echo "idle after restart: $(mem ${HOST_PID})"
