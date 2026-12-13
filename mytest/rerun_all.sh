#!/bin/bash
# Re-measures the configurations of REPORT_scheme_c_mi325x.md back to back on one 8-GPU MI325X node (each takes all
# eight GPUs). Per configuration: start the deployment in its own process group, wait until it answers, correctness
# (and needle) on port 30000, run_subset.sh, then stop the whole group and wait for idle GPUs.
#   tp    C + MegaMoE TP (launch_server_c.sh defaults: decode ar, stream-tier H-split off)        TAG c2x4_tp_m14
#   tp8   TP8 + GEMM tuning (eval/launch_server_flash.sh, the tuned configs are in the branch)      TAG tp8_tuned_r2
#   tpsh  C + MegaMoE TP with the stream-tier H-split (MEGA_TP_STREAM_HSPLIT=1): matrix conc prefill TAG c2x4_tp_m14sh
#   ep    C + MegaMoE EP                                                                           TAG c2x4_ep_r2
#   base  C + base MoE                                                                             TAG c2x4_base_r2
# tp8 / ep / base then measure rerun_firstwave.sh's cases into <TAG>_rerun_* without merging (MERGE=0): their FlyDSL
# MoE kernels have no load-time warm-up, so a first-wave compile stall there can be told apart.
# Usage: [ONLY="tp tp8 tpsh ep base"] mytest/rerun_all.sh        Logs: mytest/logs/rerun_<TAG>_*.log
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"
LOGS="$HERE/logs"
E="$HERE/eval"
URL=http://127.0.0.1:30000
mkdir -p "$LOGS"

log() { echo "[$(date +%T)] $*"; }
ready() {
  curl -sf -m 120 "$URL/generate" -H 'Content-Type: application/json' \
    -d '{"text": "Hello", "sampling_params": {"max_new_tokens": 1, "temperature": 0}}' > /dev/null
}
gpus_idle() { [ "$(rocm-smi --showmemuse 2>/dev/null | grep -c 'VRAM%): 0$')" -ge 8 ]; }

start() {  # <command...>, in a new session (its process group id is $PG)
  setsid "$@" > "$LOGS/rerun_${TAG}_launch.log" 2>&1 < /dev/null &
  PG=$!
  for _ in $(seq 1 150); do
    sleep 10
    kill -0 "$PG" 2>/dev/null || { log "$TAG: the deployment exited, see rerun_${TAG}_launch.log"; return 1; }
    ready && { log "$TAG: serving"; return 0; }
  done
  log "$TAG: not serving after 25 min"
  return 1
}

stop() {
  kill -TERM -- "-$PG" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 -- "-$PG" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$PG" 2>/dev/null
  for _ in $(seq 1 60); do gpus_idle && break; sleep 5; done
  gpus_idle || log "WARNING: GPUs still hold memory"
  sleep 10
}

run() {  # <key>
  local moe="" needle=0 rerun=0 parts="matrix conc prefill decode" wp="30001 30002"
  case $1 in
    tp) TAG=c2x4_tp_m14 moe=tp needle=1 ;;
    tpsh) TAG=c2x4_tp_m14sh moe=tp needle=1 parts="matrix conc prefill" ;;
    tp8) TAG=tp8_tuned_r2 rerun=1 wp="" ;;
    ep) TAG=c2x4_ep_r2 moe=ep needle=1 rerun=1 ;;
    base) TAG=c2x4_base_r2 moe=base rerun=1 ;;
    *) log "unknown configuration $1"; return 1 ;;
  esac
  log "==== $1 -> $TAG"
  case $1 in
    tp8) start bash -c "cd '$E' && MODEL='$MODEL' exec ./launch_server_flash.sh" ;;
    tpsh) start env MOE=tp MEGA_TP_STREAM_HSPLIT=1 "$HERE/launch_2x4_c.sh" ;;
    *) start env MOE="$moe" "$HERE/launch_2x4_c.sh" ;;
  esac || { stop; return 1; }
  (cd "$E" && URL=$URL TOKENIZER_MODEL=$MODEL python3 -I correctness_check.py "$TAG") \
    > "$LOGS/rerun_${TAG}_correct.log" 2>&1
  log "$TAG correctness: $(tail -n 1 "$LOGS/rerun_${TAG}_correct.log")"
  if [ "$needle" = 1 ]; then
    (cd "$E" && URL=$URL python3 -I needle_check.py "${TAG}_needle" "$MODEL" .corpus_ids.json) \
      > "$LOGS/rerun_${TAG}_needle.log" 2>&1
    log "$TAG needle: $(tail -n 1 "$LOGS/rerun_${TAG}_needle.log")"
  fi
  TAG=$TAG PORT=30000 WORKER_PORTS="$wp" PARTS="$parts" "$HERE/run_subset.sh" > "$LOGS/rerun_${TAG}_subset.log" 2>&1
  log "$TAG: run_subset.sh done"
  if [ "$rerun" = 1 ]; then
    TAG=$TAG PORT=30000 WORKER_PORTS="$wp" MERGE=0 "$HERE/rerun_firstwave.sh" > "$LOGS/rerun_${TAG}_firstwave.log" 2>&1
    log "$TAG: first-wave cases re-measured (${TAG}_rerun_*)"
  fi
  stop
  if [ -n "$moe" ]; then
    for s in g0 g1 router; do cp "$LOGS/2x4_${moe}_$s.log" "$LOGS/rerun_${TAG}_$s.log" 2>/dev/null; done
  fi
  log "$TAG stopped"
}

for k in ${ONLY:-tp tp8 tpsh ep base}; do run "$k"; done
log "all done"
