#!/usr/bin/env bash
set -euo pipefail

# Run gety-reimpl over the oracle corpus and record every query of
# tools/oracle/queries.txt in the reference's format (build/ours/ours.jsonl),
# for tools/oracle/compare.py.
#
# Usage: ./scripts/ours-run.sh [--semantic] [-n N] [--corpus NAME] [--queries FILE] [--match-scope S] [--out NAME]
#                              [--model-dir DIR]   (embedding model folder, e.g. the reference's gety-embed-v0)
# A private profile in build/ours/home is used and removed afterwards.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
SEM=0
LIMIT=50
CORPUS_NAME=gy-oracle-corpus
QUERIES=tools/oracle/queries.txt
SCOPE=()
NAME=ours
MODEL_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --semantic) SEM=1 ;;
    -n) LIMIT="$2"; shift ;;
    --corpus) CORPUS_NAME="$2"; shift ;;
    --queries) QUERIES="$2"; shift ;;
    --match-scope) SCOPE=(--match-scope "$2"); shift ;;
    --out) NAME="$2"; shift ;;
    --model-dir) MODEL_DIR="$2"; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

WINTEMP="$(cmd.exe /c 'echo %TEMP%' 2>/dev/null </dev/null | tr -d '\r')"
CORPUS="$(wslpath -u "${WINTEMP}")/${CORPUS_NAME}"
[[ -d "${CORPUS}" ]] || python3 -I tools/oracle/gen_corpus.py "${CORPUS}"

CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" nice -n 10 cargo build --release -p gy-cli
GY="${ROOT_DIR}/target/release/gy"
export GY_HOME="${ROOT_DIR}/build/ours/home"
rm -rf "${GY_HOME}"
mkdir -p build/ours "${GY_HOME}/data"
# Semantic indexing only when asked for (a fresh profile would otherwise
# start downloading the default embedding model).
python3 -I -c 'import json,sys; s={"enabled": sys.argv[1] == "1"}; s.update({"model_dir": sys.argv[2]} if sys.argv[2] else {}); json.dump({"general": {"semantic": s}}, open(sys.argv[3], "w"))' \
  "${SEM}" "${MODEL_DIR}" "${GY_HOME}/data/settings.json"
if [[ -z "${MODEL_DIR}" && ${SEM} == 1 && -d re-cache/models/multilingual-e5-small ]]; then
  # Reuse the cached default model instead of downloading it again.
  mkdir -p "${GY_HOME}/data/models/multilingual-e5-small/onnx"
  ln -sf "${ROOT_DIR}/re-cache/models/multilingual-e5-small/tokenizer.json" "${GY_HOME}/data/models/multilingual-e5-small/tokenizer.json"
  ln -sf "${ROOT_DIR}/re-cache/models/multilingual-e5-small/onnx/model_quantized.onnx" "${GY_HOME}/data/models/multilingual-e5-small/onnx/model_quantized.onnx"
fi
# Reuse cached OCR models too (images and scanned PDFs are recognised).
for m in det rec; do
  src="${ROOT_DIR}/re-cache/models/PP-OCRv5_mobile_${m}"
  if [[ -d "${src}" ]]; then
    mkdir -p "${GY_HOME}/data/models/pp-ocrv5-mobile-${m}"
    for f in "${src}"/inference.onnx "${src}"/inference.yml; do
      [[ -f "${f}" ]] && ln -sf "${f}" "${GY_HOME}/data/models/pp-ocrv5-mobile-${m}/"
    done
  fi
done
"${GY}" serve --api-port 0 2>build/ours/serve.log &
trap '"${GY}" stop >/dev/null 2>&1 || true' EXIT
for _ in $(seq 50); do "${GY}" status >/dev/null 2>&1 && break; sleep 0.2; done
"${GY}" connector add "${CORPUS}" --name oracle-corpus >/dev/null
for _ in $(seq 600); do
  pending="$("${GY}" --json status | python3 -I -c 'import json,sys; i=json.load(sys.stdin)["indexing"]; print(i["pending_extract"] + i["semantic_pending"])')"
  [[ "${pending}" == 0 ]] && break
  sleep 0.5
done
sleep 1
flag=(--no-semantic-search)
[[ ${SEM} == 1 ]] && flag=()
: >"build/ours/${NAME}.jsonl"
while IFS= read -r q; do
  [[ -z "${q// }" || "${q}" == \#* ]] && continue
  "${GY}" --json search "${q}" -n "${LIMIT}" "${flag[@]}" "${SCOPE[@]}" |
    python3 -I -c 'import json,sys; q=sys.argv[1]; s=sys.argv[2]=="1"; print(json.dumps({"query": q, "semantic": s, "response": json.load(sys.stdin)}, ensure_ascii=False))' "${q}" "${SEM}" \
    >>"build/ours/${NAME}.jsonl"
done <"${QUERIES}"
echo "wrote build/ours/${NAME}.jsonl ($(wc -l <"build/ours/${NAME}.jsonl") lines)"
