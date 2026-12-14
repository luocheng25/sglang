#!/usr/bin/env bash
# TP8 + GEMM tuning (the guide's launcher, eval/launch_server_flash.sh) with decoder SWA bounded replay on (sglang's
# default without CP) or off: pure prefill 32K cache 0 at conc 4 / 16 after one warm-up case. Needs all 8 GPUs idle.
# Usage: mytest/probe_tp8_replay.sh tp8_tuned_swaon_probe
#        mytest/probe_tp8_replay.sh tp8_tuned_swaoff_probe --no-enable-decoder-swa-bounded-replay
# Results: eval/pd_split/results/<NAME>_{warm,prefill_scen1}.jsonl   Logs: logs/<NAME>_{launch,prefill}.log
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env_dsv41.sh"
E=$HERE/eval
LOGS=$HERE/logs
URL=http://127.0.0.1:30000
NAME=${1:?usage: $0 NAME [extra sglang args]}
shift
mkdir -p "$LOGS"
log() { echo "[$(date +%T)] $*"; }
# /generate can answer before /health does at startup, and run_pure_prefill.sh gives up on a failed /health.
ready() {
  curl -sf -m 120 "$URL/generate" -H 'Content-Type: application/json' \
    -d '{"text": "Hello", "sampling_params": {"max_new_tokens": 1, "temperature": 0}}' > /dev/null &&
    curl -sf -m 10 "$URL/health" > /dev/null
}
gpus_idle() { [ "$(rocm-smi --showmemuse 2>/dev/null | grep -c 'VRAM%): 0$')" -ge 8 ]; }

setsid bash -c "cd '$E' && MODEL='$MODEL' exec ./launch_server_flash.sh $*" \
  > "$LOGS/${NAME}_launch.log" 2>&1 < /dev/null &
pg=$! ok=0
for _ in $(seq 1 150); do
  sleep 10
  kill -0 "$pg" 2>/dev/null || break
  ready && { ok=1; break; }
done
log "$NAME: serving=$ok; $(grep -m1 -o 'bounded replay resolved to [A-Za-z]*' "$LOGS/${NAME}_launch.log")"
if [ "$ok" = 1 ]; then
  (cd "$E/pd_split" && PORT=30000 WORKER_PORTS="" MODEL="$MODEL" ISLS=32768 CACHES=0 CONCS=4 \
    ./run_pure_prefill.sh "results/${NAME}_warm.jsonl") > "$LOGS/${NAME}_prefill.log" 2>&1
  (cd "$E/pd_split" && PORT=30000 WORKER_PORTS="" MODEL="$MODEL" ISLS=32768 CACHES=0 CONCS="4 16" \
    ./run_pure_prefill.sh "results/${NAME}_prefill_scen1.jsonl") >> "$LOGS/${NAME}_prefill.log" 2>&1
  log "$NAME: prefill done"
fi
kill -TERM -- "-$pg" 2>/dev/null
for _ in $(seq 1 60); do kill -0 -- "-$pg" 2>/dev/null || break; sleep 2; done
kill -KILL -- "-$pg" 2>/dev/null
for _ in $(seq 1 60); do gpus_idle && break; sleep 5; done
log "$NAME: stopped"
[ "$ok" = 1 ]
