#!/usr/bin/env bash
# Kernel traces of steady 32K decode for comparing decode layouts (rocprofv3, one window per process, $WINDOW_AT s
# after it starts, $WINDOW_LEN s long; launched under rocprofv3 since attaching does not work on this stack):
#   LAYOUT=c   (default): two scheme-C instances side by side, GPUs 0-3: MOE_A (tp) at BS_A (16) running requests,
#              GPUs 4-7: MOE_B (base) at BS_B (16); EXTRA_A / EXTRA_B: environment for each (e.g. "MEGA_TP_DECODE_AR=0")
#   LAYOUT=tp8: the guide's TP8 (eval/launch_server_flash.sh) on all 8 GPUs at BS_TP8 (32) running requests
# Router concurrency c is c / 2 requests per scheme-C instance and c on TP8.
# Output: $OUT/<name>/<pid>_kernel_trace.csv, then the per-step categories of analyze_kernel_trace.py.
# Usage: [LAYOUT=c|tp8] [MOE_A=tp] [MOE_B=base] [BS_A=16] [BS_B=16] [BS_TP8=32] [OUT=/tmp/rp_cmp] mytest/profile_decode_cmp.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"
LAYOUT="${LAYOUT:-c}"; OUT="${OUT:-/tmp/rp_cmp}"
MOE_A="${MOE_A:-tp}"; MOE_B="${MOE_B:-base}"; BS_A="${BS_A:-16}"; BS_B="${BS_B:-16}"; BS_TP8="${BS_TP8:-32}"
EXTRA_A="${EXTRA_A:-}"; EXTRA_B="${EXTRA_B:-}"
WINDOW_AT="${WINDOW_AT:-270}"; WINDOW_LEN="${WINDOW_LEN:-1.5}"
rm -rf "$OUT"; mkdir -p "$OUT" "$HERE/logs"
ROOTS=(); PORTS=(); BSS=(); NAMES=()
traced() {  # $1=name $2=port $3=batch, then the launch command (with its environment, via env)
  local name=$1 port=$2 bs=$3; shift 3
  mkdir -p "$OUT/$name"
  rocprofv3 --kernel-trace -T -f csv -P "$WINDOW_AT:$WINDOW_LEN:1" --collection-period-unit sec -d "$OUT/$name" \
    -o %pid% -- "$@" > "$HERE/logs/profile_$name.log" 2>&1 &
  ROOTS+=($!); PORTS+=("$port"); BSS+=("$bs"); NAMES+=("$name")
}
T0=$(date +%s)
if [[ "$LAYOUT" == c ]]; then
  # shellcheck disable=SC2086
  traced "c_${MOE_A}_bs${BS_A}" 30001 "$BS_A" env MOE="$MOE_A" DEVS=0,1,2,3 PORT=30001 NUMA=0 $EXTRA_A "$HERE/launch_server_c.sh"
  # shellcheck disable=SC2086
  traced "c_${MOE_B}_bs${BS_B}" 30002 "$BS_B" env MOE="$MOE_B" DEVS=4,5,6,7 PORT=30002 NUMA=1 $EXTRA_B "$HERE/launch_server_c.sh"
else
  traced "tp8_bs${BS_TP8}" 30000 "$BS_TP8" env PORT=30000 bash -c "cd '$HERE/eval' && exec ./launch_server_flash.sh"
fi
for _ in $(seq 1 80); do
  ok=1
  for p in "${PORTS[@]}"; do curl -sf -m 5 "http://127.0.0.1:$p/health" >/dev/null || ok=0; done
  [[ $ok == 1 ]] && break
  sleep 5
done
echo "healthy after $(( $(date +%s) - T0 )) s (window at $WINDOW_AT s)"
BENCH_PIDS=()
for i in "${!PORTS[@]}"; do
  python3 -m sglang.bench_serving --backend sglang --base-url "http://127.0.0.1:${PORTS[$i]}" --model "$MODEL" \
    --dataset-name custom --dataset-path "$HERE/eval/data/in32k_c0.jsonl" --sharegpt-output-len 10000 \
    --num-prompts "${BSS[$i]}" --max-concurrency "${BSS[$i]}" --request-rate inf --warmup-requests 0 --disable-tqdm \
    --output-file /dev/null > "$HERE/logs/profile_bench_${NAMES[$i]}.log" 2>&1 &
  BENCH_PIDS+=($!)
done
descendants() { local c; for c in $(ps -o pid= --ppid "$1"); do echo "$c"; descendants "$c"; done; }
# Let the window pass, then SIGINT the schedulers: rocprofv3 writes its output in their exit path.
while (( $(date +%s) - T0 < WINDOW_AT + 30 )); do sleep 5; done
for root in "${ROOTS[@]}"; do
  for p in $(descendants "$root"); do
    [[ "$(ps -o comm= -p "$p" 2>/dev/null)" == sglang::sched* ]] && kill -INT "$p"
  done
done
sleep 45
ALL=()
for root in "${ROOTS[@]}"; do ALL+=($(descendants "$root")); done
kill "${BENCH_PIDS[@]}" 2>/dev/null
kill -9 "${ALL[@]}" "${ROOTS[@]}" 2>/dev/null
for n in "${NAMES[@]}"; do echo "$n: $(find "$OUT/$n" -name '*kernel_trace.csv' -size +1k | wc -l) traces"; done
python3 "$HERE/analyze_kernel_trace.py" "${NAMES[@]/#/$OUT/}"
