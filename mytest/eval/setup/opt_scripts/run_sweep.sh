#!/usr/bin/env bash
# Run selected Prefill and Decode points against an already-running server.
# This script never starts or stops the server.
set -Eeuo pipefail

# =============================================================================
# EDIT TEST POINTS HERE
# =============================================================================

# Prefill always uses BS=1 and OUTPUT=1.
PREFILL_INPUTS=(4096 6144 14336 30720 63488)

# Decode is the Cartesian product of DECODE_INPUTS and DECODE_BS.
# output_len is fixed at 2048. The same 45 points run for TP4 and TP8.
DECODE_INPUTS=(4096 6144 14336 30720 63488)
DECODE_BS=(1 2 4 8 16 32 64 128 136)

# Examples:
#   Only Decode 4096 with BS 1,2,4:
#     DECODE_INPUTS=(4096)
#     DECODE_BS=(1 2 4)
#
#   Only Prefill 4096 and 63488:
#     PREFILL_INPUTS=(4096 63488)
#
# Select phase: all | prefill | decode
PHASE="${PHASE:-all}"
PREFILL_REPS="${PREFILL_REPS:-3}"

# =============================================================================
# NORMAL SETTINGS
# =============================================================================

MODEL="${MODEL:-/models/DeepSeek-V4.1-Flash}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8040}"
SGLANG_PY="${SGLANG_PY:-/opt/sglang/python}"
TP_SIZE="${TP_SIZE:-4}"
# Per-GPU throughput divides by GPU_COUNT. These launchers use one GPU
# per TP rank, so an unset GPU_COUNT follows TP_SIZE (4 or 8).
GPU_COUNT="${GPU_COUNT:-${TP_SIZE}}"
DP_SIZE="${DP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-1}"
PP_SIZE="${PP_SIZE:-1}"
WARMUP="${WARMUP:-2}"
SEED="${SEED:-42}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-7200}"
ORDER="${ORDER:-decode_first}"  # decode_first | prefill_first
OUT_ROOT="${OUT_ROOT:-/tmp/dsv41-sweep/$(date '+%Y%m%d_%H%M%S')}"
SWEEP_DRY_RUN="${SWEEP_DRY_RUN:-0}"

# Optional command-line-style overrides. Editing the arrays above is simpler,
# but these are useful for one-off runs:
#   PHASE=decode INPUTS="4096" BS="1 2 4" bash run_sweep.sh
INPUTS_OVERRIDE="${INPUTS:-}"
BS_OVERRIDE="${BS:-}"
PREFILL_INPUTS_OVERRIDE="${PREFILL_INPUTS_OVERRIDE:-}"
if [[ -n "${INPUTS_OVERRIDE}" ]]; then
  read -r -a DECODE_INPUTS <<<"${INPUTS_OVERRIDE}"
fi
if [[ -n "${BS_OVERRIDE}" ]]; then
  read -r -a DECODE_BS <<<"${BS_OVERRIDE}"
fi
if [[ -n "${PREFILL_INPUTS_OVERRIDE}" ]]; then
  read -r -a PREFILL_INPUTS <<<"${PREFILL_INPUTS_OVERRIDE}"
elif [[ -n "${INPUTS_OVERRIDE}" && "${PHASE}" != "decode" ]]; then
  read -r -a PREFILL_INPUTS <<<"${INPUTS_OVERRIDE}"
fi

case "${PHASE}" in
  all|prefill|decode) ;;
  *) echo "FATAL: PHASE must be all, prefill, or decode" >&2; exit 2 ;;
esac
case "${ORDER}" in
  decode_first|prefill_first) ;;
  *) echo "FATAL: ORDER must be decode_first or prefill_first" >&2; exit 2 ;;
esac
case "${SWEEP_DRY_RUN}" in
  0|1) ;;
  *) echo "FATAL: SWEEP_DRY_RUN must be 0 or 1" >&2; exit 2 ;;
esac

validate_positive_ints() {
  local name=$1
  shift
  local value
  for value in "$@"; do
    [[ "${value}" =~ ^[1-9][0-9]*$ ]] || {
      echo "FATAL: ${name} contains invalid value: ${value}" >&2
      exit 2
    }
  done
}
validate_positive_ints PREFILL_INPUTS "${PREFILL_INPUTS[@]}"
validate_positive_ints DECODE_INPUTS "${DECODE_INPUTS[@]}"
validate_positive_ints DECODE_BS "${DECODE_BS[@]}"

mkdir -p "${OUT_ROOT}/raw" "${OUT_ROOT}/results"
export PYTHONPATH="${SGLANG_PY}${PYTHONPATH:+:${PYTHONPATH}}"

print_matrix() {
  local input_len bs rep
  if [[ "${PHASE}" == "all" || "${PHASE}" == "decode" ]]; then
    for input_len in "${DECODE_INPUTS[@]}"; do
      for bs in "${DECODE_BS[@]}"; do
        printf 'decode input=%s output=2048 bs=%s\n' "${input_len}" "${bs}"
      done
    done
  fi
  if [[ "${PHASE}" == "all" || "${PHASE}" == "prefill" ]]; then
    for input_len in "${PREFILL_INPUTS[@]}"; do
      for ((rep=1; rep<=PREFILL_REPS; rep++)); do
        printf 'prefill input=%s output=1 bs=1 rep=%s\n' "${input_len}" "${rep}"
      done
    done
  fi
}

echo "[run_sweep] phase=${PHASE} out_root=${OUT_ROOT}"
echo "[run_sweep] selected points:"
print_matrix
if [[ "${SWEEP_DRY_RUN}" == "1" ]]; then
  exit 0
fi

python3 - "${HOST}" "${PORT}" <<'PY'
import json
import sys
import urllib.request

host, port = sys.argv[1], int(sys.argv[2])
with urllib.request.urlopen(
    f"http://{host}:{port}/v1/models", timeout=20
) as response:
    if response.status != 200:
        raise RuntimeError(f"server returned HTTP {response.status}")
    payload = json.loads(response.read().decode())
print(f"[run_sweep] server ready: {payload.get('object', 'models')}")
PY

run_point() {
  local kind=$1
  local input_len=$2
  local output_len=$3
  local bs=$4
  local prompts=$5
  local rep=$6
  local key raw_file log_file result_file

  if [[ "${kind}" == "decode" ]]; then
    key="${input_len}_c${bs}"
  else
    key="${input_len}_r${rep}"
  fi
  raw_file="${OUT_ROOT}/raw/${kind}_${key}.jsonl"
  log_file="${OUT_ROOT}/raw/${kind}_${key}.log"
  result_file="${OUT_ROOT}/results/${kind}_${key}.json"

  if [[ -s "${result_file}" ]] && python3 - "${result_file}" <<'PY'
import json
import sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get("status") == "OK" else 1)
PY
  then
    echo "[run_sweep] resume-skip ${kind} ${key}"
    return
  fi

  rm -f "${raw_file}"
  echo "[run_sweep] ${kind} input=${input_len} output=${output_len} bs=${bs}"
  local -a command=(
    python3 -m sglang.bench_serving
    --backend sglang
    --dataset-name random
    --random-input-len "${input_len}"
    --random-output-len "${output_len}"
    --num-prompts "${prompts}"
    --max-concurrency "${bs}"
    --random-range-ratio 1
    --warmup-requests "${WARMUP}"
    --seed "${SEED}"
    --host "${HOST}"
    --port "${PORT}"
    --output-file "${raw_file}"
    --output-details
  )

  set +e
  timeout --signal=TERM --kill-after=60 "${BENCH_TIMEOUT}" \
    "${command[@]}" 2>&1 | tee "${log_file}"
  local bench_rc=${PIPESTATUS[0]}
  set -e
  if [[ "${bench_rc}" -ne 0 ]]; then
    echo "FATAL: ${kind} ${key} failed rc=${bench_rc}" >&2
    return "${bench_rc}"
  fi

  python3 - \
    "${raw_file}" "${result_file}" "${kind}" "${input_len}" "${output_len}" \
    "${bs}" "${prompts}" "${rep}" "${GPU_COUNT}" "${log_file}" <<'PY'
import json
import math
import sys
from pathlib import Path

(
    raw_path,
    result_path,
    kind,
    input_len,
    output_len,
    batch_size,
    prompts,
    rep,
    gpu_count,
    log_path,
) = sys.argv[1:]
lines = [line for line in Path(raw_path).read_text(errors="replace").splitlines()
         if line.strip()]
if not lines:
    raise SystemExit(f"no JSON result in {raw_path}")
raw = json.loads(lines[-1])
completed = int(raw.get("completed", 0))
errors = [
    error
    for error in (raw.get("errors") or [])
    if error not in (None, "", False)
]
status = "OK" if completed == int(prompts) and not errors else "FAIL"
payload = {
    "kind": kind,
    "input_len": int(input_len),
    "output_len": int(output_len),
    "batch_size": int(batch_size),
    "rep": int(rep) if rep else None,
    "num_prompts": int(prompts),
    "successful_requests": completed,
    "failed_requests": len(errors),
    "input_token_throughput_tok_s": round(float(raw["input_throughput"]), 2),
    "output_token_throughput_tok_s": round(float(raw["output_throughput"]), 2),
    "total_token_throughput_tok_s": round(float(raw["total_throughput"]), 2),
    "mean_ttft_ms": round(float(raw["mean_ttft_ms"]), 2),
    "median_ttft_ms": round(float(raw["median_ttft_ms"]), 2),
    "p99_ttft_ms": round(float(raw["p99_ttft_ms"]), 2),
    "mean_tpot_ms": round(float(raw["mean_tpot_ms"]), 2),
    "median_tpot_ms": round(float(raw["median_tpot_ms"]), 2),
    "p99_tpot_ms": round(float(raw["p99_tpot_ms"]), 2),
    "mean_itl_ms": round(float(raw["mean_itl_ms"]), 2),
    "median_itl_ms": round(float(raw["median_itl_ms"]), 2),
    "p99_itl_ms": round(float(raw["p99_itl_ms"]), 2),
    "per_gpu_input_token_throughput_tok_s": round(
        float(raw["input_throughput"]) / int(gpu_count), 2
    ),
    "per_gpu_output_token_throughput_tok_s": round(
        float(raw["output_throughput"]) / int(gpu_count), 2
    ),
    "raw_jsonl": raw_path,
    "raw_log": log_path,
    "status": status,
}
temporary = Path(result_path + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
temporary.replace(result_path)
if status != "OK":
    raise SystemExit(f"point failed: {payload}")
selected = (
    payload["input_token_throughput_tok_s"]
    if kind == "prefill"
    else payload["output_token_throughput_tok_s"]
)
print(f"[run_sweep] {kind} selected_tps={selected}")
PY
}

run_decode() {
  local input_len bs
  for input_len in "${DECODE_INPUTS[@]}"; do
    for bs in "${DECODE_BS[@]}"; do
      run_point decode "${input_len}" 2048 "${bs}" "${bs}" ""
    done
  done
}

run_prefill() {
  local input_len rep
  for input_len in "${PREFILL_INPUTS[@]}"; do
    for ((rep=1; rep<=PREFILL_REPS; rep++)); do
      run_point prefill "${input_len}" 1 1 1 "${rep}"
    done
  done
}

case "${PHASE}" in
  decode) run_decode ;;
  prefill) run_prefill ;;
  all)
    if [[ "${ORDER}" == "decode_first" ]]; then
      run_decode
      run_prefill
    else
      run_prefill
      run_decode
    fi
    ;;
esac

python3 - \
  "${OUT_ROOT}" "${GPU_COUNT}" "${TP_SIZE}" "${DP_SIZE}" "${EP_SIZE}" \
  "${PP_SIZE}" "${PREFILL_REPS}" <<'PY'
import csv
import json
import math
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
gpu_count, tp, dp, ep, pp, expected_reps = map(int, sys.argv[2:])
results = []
for path in sorted((root / "results").glob("*.json")):
    try:
        results.append(json.loads(path.read_text()))
    except (OSError, json.JSONDecodeError):
        pass
decode = [row for row in results if row.get("kind") == "decode"]
prefill = [row for row in results if row.get("kind") == "prefill"]
decode.sort(key=lambda row: (row["input_len"], row["batch_size"]))
prefill.sort(key=lambda row: (row["input_len"], row["rep"]))

native_fields = [
    "input_len", "output_len", "batch_size", "rep", "num_prompts",
    "successful_requests", "failed_requests",
    "input_token_throughput_tok_s", "output_token_throughput_tok_s",
    "total_token_throughput_tok_s",
    "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms",
    "mean_itl_ms", "median_itl_ms", "p99_itl_ms", "status",
]

def write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

write_csv(root / "decode27.csv", decode, native_fields)
write_csv(root / "prefill_runs.csv", prefill, native_fields)

decode_pergpu = []
if tp <= 0:
    raise ValueError(f"TP_SIZE must be positive, got {tp}")
if gpu_count <= 0:
    raise ValueError(f"GPU_COUNT must be positive, got {gpu_count}")
for row in decode:
    median_itl_ms = float(row["median_itl_ms"])
    if not math.isfinite(median_itl_ms) or median_itl_ms <= 0:
        raise ValueError(
            f"invalid median_itl_ms for decode "
            f"{row['input_len']}/BS{row['batch_size']}: {median_itl_ms}"
        )
    decode_total_exact = int(row["batch_size"]) * 1000.0 / median_itl_ms
    decode_pergpu.append({
        "tp_size": tp, "dp_size": dp, "ep_size": ep, "pp_size": pp,
        "input_len": row["input_len"], "output_len": row["output_len"],
        "batch_size": row["batch_size"],
        "total_throughput_tok_s": round(decode_total_exact, 3),
        "per_gpu_throughput_tok_s": round(
            decode_total_exact / gpu_count, 3
        ),
        "mean_tpot_ms": row["mean_tpot_ms"],
        "median_tpot_ms": row["median_tpot_ms"],
        "p99_tpot_ms": row["p99_tpot_ms"],
        "mean_itl_ms": row["mean_itl_ms"],
        "median_itl_ms": row["median_itl_ms"],
        "p99_itl_ms": row["p99_itl_ms"],
    })
decode_pergpu_fields = [
    "tp_size", "dp_size", "ep_size", "pp_size", "input_len", "output_len",
    "batch_size", "total_throughput_tok_s", "per_gpu_throughput_tok_s",
    "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms",
    "mean_itl_ms", "median_itl_ms", "p99_itl_ms",
]
write_csv(root / "decode27_pergpu.csv", decode_pergpu, decode_pergpu_fields)

prefill_summary = []
for input_len in sorted({row["input_len"] for row in prefill}):
    group = [row for row in prefill
             if row["input_len"] == input_len and row["status"] == "OK"]
    if not group:
        continue
    values = [row["input_token_throughput_tok_s"] for row in group]
    ttft = [row["mean_ttft_ms"] for row in group]
    prefill_summary.append({
        "input_len": input_len,
        "completed_reps": len(group),
        "expected_reps": expected_reps,
        "median_input_tps": round(statistics.median(values), 2),
        "median_mean_ttft_ms": round(statistics.median(ttft), 2),
        "status": "OK" if len(group) == expected_reps else "INCOMPLETE",
    })
write_csv(
    root / "prefill5_summary.csv",
    prefill_summary,
    ["input_len", "completed_reps", "expected_reps", "median_input_tps",
     "median_mean_ttft_ms", "status"],
)
prefill_pergpu = []
for row in prefill_summary:
    prefill_total_throughput = float(row["median_input_tps"])
    prefill_pergpu.append({
        "tp_size": tp, "dp_size": dp, "ep_size": ep, "pp_size": pp,
        "input_len": row["input_len"],
        "total_throughput_tok_s": prefill_total_throughput,
        "per_gpu_throughput_tok_s": round(
            prefill_total_throughput / gpu_count, 3
        ),
    })
write_csv(
    root / "prefill5_pergpu.csv",
    prefill_pergpu,
    ["tp_size", "dp_size", "ep_size", "pp_size", "input_len",
     "total_throughput_tok_s", "per_gpu_throughput_tok_s"],
)

summary = {
    "decode_points": len(decode),
    "prefill_runs": len(prefill),
    "decode_csv": str(root / "decode27.csv"),
    "decode_pergpu_csv": str(root / "decode27_pergpu.csv"),
    "prefill_runs_csv": str(root / "prefill_runs.csv"),
    "prefill_summary_csv": str(root / "prefill5_summary.csv"),
    "prefill_pergpu_csv": str(root / "prefill5_pergpu.csv"),
    "pass": all(row["status"] == "OK" for row in results),
}
(root / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
