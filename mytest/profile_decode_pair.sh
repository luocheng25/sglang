#!/usr/bin/env bash
# Kernel traces of steady 32K decode for the two decode layouts of one scheme-C instance, side by side:
#   GPUs 0-3: DECODE_ATTN_TP=0 (every rank: all rows x 64 heads, full attention weights) at batch $BS_REP
#   GPUs 4-7: DECODE_ATTN_TP=1 (rows replicated, 16 heads per rank)                       at batch $BS_HS
# Strict token-split decode at batch 4b does per rank what DECODE_ATTN_TP=0 does at batch b (plus MoE on b own
# rows), so these traces attribute the gap between the two layouts. rocprofv3 records one window
# ($WINDOW_AT s after each process starts, $WINDOW_LEN s long); output: $OUT/{rep,hs}/<pid>_kernel_trace.csv.
# Usage: [BS_REP=4] [BS_HS=16] [OUT=/tmp/rp_pair] mytest/profile_decode_pair.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"
BS_REP="${BS_REP:-4}"; BS_HS="${BS_HS:-16}"; OUT="${OUT:-/tmp/rp_pair}"
WINDOW_AT="${WINDOW_AT:-240}"; WINDOW_LEN="${WINDOW_LEN:-1.5}"
rm -rf "$OUT"; mkdir -p "$OUT/rep" "$OUT/hs" "$HERE/logs"
launch() {  # $1=name $2=devs $3=port $4=numa $5=decode_attn_tp
  MOE=tp DEVS=$2 PORT=$3 NUMA=$4 DECODE_ATTN_TP=$5 rocprofv3 --kernel-trace -T -f csv \
    -P "$WINDOW_AT:$WINDOW_LEN:1" --collection-period-unit sec -d "$OUT/$1" -o %pid% -- \
    "$HERE/launch_server_c.sh" > "$HERE/logs/profile_$1.log" 2>&1 &
  echo $!
}
T0=$(date +%s)
P_REP=$(launch rep 0,1,2,3 30001 0 0)
P_HS=$(launch hs 4,5,6,7 30002 1 1)
for _ in $(seq 1 60); do
  curl -sf -m 5 http://127.0.0.1:30001/health >/dev/null && curl -sf -m 5 http://127.0.0.1:30002/health >/dev/null && break
  sleep 5
done
echo "healthy after $(( $(date +%s) - T0 )) s"
BENCH_PIDS=()
bench() {  # $1=port $2=conc
  python3 -m sglang.bench_serving --backend sglang --base-url "http://127.0.0.1:$1" --model "$MODEL" \
    --dataset-name custom --dataset-path "$HERE/eval/data/in32k_c0.jsonl" --sharegpt-output-len 10000 \
    --num-prompts "$2" --max-concurrency "$2" --request-rate inf --warmup-requests 0 --disable-tqdm \
    --output-file /dev/null > "$HERE/logs/profile_bench_$1.log" 2>&1 &
  BENCH_PIDS+=($!)
}
descendants() { local c; for c in $(ps -o pid= --ppid "$1"); do echo "$c"; descendants "$c"; done; }
bench 30001 "$BS_REP"; bench 30002 "$BS_HS"
# Let the window pass, then SIGINT this run's schedulers: rocprofv3 writes its output in their exit path.
while (( $(date +%s) - T0 < WINDOW_AT + 30 )); do sleep 5; done
for root in "$P_REP" "$P_HS"; do
  for p in $(descendants "$root"); do
    [[ "$(ps -o comm= -p "$p" 2>/dev/null)" == sglang::schedul* ]] && kill -INT "$p"
  done
done
sleep 45
ALL=()
for root in "$P_REP" "$P_HS"; do ALL+=($(descendants "$root")); done
kill "${BENCH_PIDS[@]}" 2>/dev/null
kill -9 "${ALL[@]}" "$P_REP" "$P_HS" 2>/dev/null
find "$OUT" -name "*kernel_trace.csv" -size +1k | sort
