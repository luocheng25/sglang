#!/usr/bin/env bash
set -uo pipefail

# Single benchmark run against the running server on $PORT.
# Set OUTFILE only when the raw JSONL result should be retained.
# Usage: INPUT=4096 OUTPUT=1 BS=1 bash client.sh

MODEL=${MODEL:-/models/DeepSeek-V4.1-Flash}
PORT=${PORT:-8040}
INPUT=${INPUT:-4096}
OUTPUT=${OUTPUT:-2048}
BS=${BS:-1}
NUM_PROMPTS=${NUM_PROMPTS:-$(( BS > 1 ? BS * 4 : 10 ))}
WARMUP=${WARMUP:-2}
SGLANG_PY=${SGLANG_PY:-/opt/sglang/python}

echo "[client] in=${INPUT} out=${OUTPUT} bs=${BS} np=${NUM_PROMPTS} warmup=${WARMUP} port=${PORT}"

BENCH_LOG="$(mktemp /tmp/sglang-client-output.XXXXXX.log)"
trap 'rm -f "${BENCH_LOG}"' EXIT

COMMAND=(
  python3 -m sglang.benchmark.serving
  --model "${MODEL}"
  --dataset-name random
  --random-input-len "${INPUT}"
  --random-output-len "${OUTPUT}"
  --num-prompts "${NUM_PROMPTS}"
  --max-concurrency "${BS}"
  --warmup-requests "${WARMUP}"
  --port "${PORT}"
  --request-rate inf
  --random-range-ratio 1.0
)
if [[ -n "${OUTFILE:-}" ]]; then
  COMMAND+=(--output-file "${OUTFILE}")
fi

PYTHONPATH="${SGLANG_PY}" "${COMMAND[@]}" 2>&1 | tee "${BENCH_LOG}"
BENCH_RC=${PIPESTATUS[0]}

if [[ "${BENCH_RC}" -ne 0 ]]; then
  echo "[client] benchmark failed rc=${BENCH_RC}; throughput not extracted" >&2
  exit "${BENCH_RC}"
fi

[[ "${OUTPUT}" == 1 ]] && METRIC=Input || METRIC=Output
if ! grep -Eq "^\s*${METRIC} token throughput \(tok/s\):\s*[0-9]+(\.[0-9]+)?\s*$" "${BENCH_LOG}"; then
  echo "missing '${METRIC} token throughput (tok/s):' in benchmark output" >&2
  exit 1
fi
