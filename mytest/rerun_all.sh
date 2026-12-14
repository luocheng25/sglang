#!/bin/bash
# Re-measures the configurations of REPORT_scheme_c_mi325x.md back to back on one 8-GPU MI325X node (each takes all
# eight GPUs). Per configuration: if another process holds GPU memory (the node is shared), wait until the GPUs have
# been idle for 15 minutes; start the deployment in its own process group, wait until it answers, correctness (and
# needle) on port 30000, run_subset.sh, then stop the whole group and wait for idle GPUs.
#   tpswa  C + MegaMoE TP M25, the launcher defaults: w2h_only, decoder SWA bounded replay        TAG c2x4_tp_m25swa
#   tp     C + MegaMoE TP M25, default construction, no SWA replay (decode ar, stream H-split on)  TAG c2x4_tp_m25
#   tpw2h  C + MegaMoE TP M25, both instances w2h_only, no SWA replay                            TAG c2x4_tp_m25w2h
#   tp8    TP8 + GEMM tuning (eval/launch_server_flash.sh, the tuned configs are in the branch;  TAG tp8_tuned_r2
#          sglang turns the SWA replay on by itself there)
#   ep     C + MegaMoE EP, no SWA replay                                                          TAG c2x4_ep_r2
#   base   C + base MoE, no SWA replay                                                            TAG c2x4_base_r2
# (c2x4_tp_m14 / c2x4_tp_m14sh: this script at commit 6450e3a959, MegaMoE TP M14c.)
# tp8 / ep / base then measure rerun_firstwave.sh's cases into <TAG>_rerun_* without merging (MERGE=0): their FlyDSL
# MoE kernels have no load-time warm-up, so a first-wave compile stall there can be told apart.
# Usage: [ONLY="tpswa tp tpw2h tp8 ep base"] mytest/rerun_all.sh        Logs: mytest/logs/rerun_<TAG>_*.log
# Resuming a configuration cut short: ONLY_PARTS (run_subset.sh's parts to run, appended to the subset log) and CHECKS=0
# (no correctness / needle), e.g. ONLY=tpw2h ONLY_PARTS="prefill decode" CHECKS=0 mytest/rerun_all.sh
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

corpus() {  # gen_dataset.py's tokenized-corpus cache for $MODEL (the needle check's text), built if missing
  local name f
  name="$(basename "$MODEL")"
  f=".corpus_ids_${name}.json"
  [ "$name" = DeepSeek-V4.1-Flash ] && f=.corpus_ids.json
  if [ ! -s "$E/$f" ]; then
    (cd "$E" && python3 gen_dataset.py --model "$MODEL" --input-len 1024 --cache-ratio 0 --num-prompts 1 \
      --out "$LOGS/corpus_bootstrap.jsonl") > "$LOGS/corpus_bootstrap.log" 2>&1
  fi
  echo "$f"
}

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
    tpswa) TAG=c2x4_tp_m25swa moe=tp needle=1 ;;
    tp) TAG=c2x4_tp_m25 moe=tp needle=1 ;;
    tpw2h) TAG=c2x4_tp_m25w2h moe=tp needle=1 ;;
    tp8) TAG=tp8_tuned_r2 rerun=1 wp="" ;;
    ep) TAG=c2x4_ep_r2 moe=ep needle=1 rerun=1 ;;
    base) TAG=c2x4_base_r2 moe=base rerun=1 ;;
    *) log "unknown configuration $1"; return 1 ;;
  esac
  if ! gpus_idle; then
    log "$TAG: waiting for idle GPUs"
    until gpus_idle && sleep 300 && gpus_idle && sleep 300 && gpus_idle && sleep 300 && gpus_idle; do sleep 120; done
  fi
  log "==== $1 -> $TAG"
  case $1 in
    tp8) start bash -c "cd '$E' && MODEL='$MODEL' exec ./launch_server_flash.sh" ;;
    tpswa) start env MOE=tp MEGA_TP_W2H_ONLY=1 SWA_REPLAY=1 "$HERE/launch_2x4_c.sh" ;;
    tp) start env MOE=tp MEGA_TP_W2H_ONLY=0 SWA_REPLAY=0 "$HERE/launch_2x4_c.sh" ;;
    tpw2h) start env MOE=tp MEGA_TP_W2H_ONLY=1 SWA_REPLAY=0 "$HERE/launch_2x4_c.sh" ;;
    *) start env MOE="$moe" SWA_REPLAY=0 "$HERE/launch_2x4_c.sh" ;;
  esac || { stop; return 1; }
  if [ "${CHECKS:-1}" = 1 ]; then
    (cd "$E" && URL=$URL TOKENIZER_MODEL=$MODEL python3 -I correctness_check.py "$TAG") \
      > "$LOGS/rerun_${TAG}_correct.log" 2>&1
    log "$TAG correctness: $(tail -n 1 "$LOGS/rerun_${TAG}_correct.log")"
  fi
  if [ "${CHECKS:-1}" = 1 ] && [ "$needle" = 1 ]; then
    local ids
    ids="$(corpus)"
    (cd "$E" && URL=$URL python3 -I needle_check.py "${TAG}_needle" "$MODEL" "$ids") \
      > "$LOGS/rerun_${TAG}_needle.log" 2>&1
    log "$TAG needle: $(tail -n 1 "$LOGS/rerun_${TAG}_needle.log")"
  fi
  local sublog="$LOGS/rerun_${TAG}_subset.log"
  [ -z "${ONLY_PARTS:-}" ] && : > "$sublog"
  TAG=$TAG PORT=30000 WORKER_PORTS="$wp" PARTS="${ONLY_PARTS:-$parts}" "$HERE/run_subset.sh" >> "$sublog" 2>&1
  log "$TAG: run_subset.sh done (${ONLY_PARTS:-$parts})"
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

for k in ${ONLY:-tpswa tp tpw2h tp8 ep base}; do run "$k"; done
log "all done"
