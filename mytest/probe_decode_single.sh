#!/bin/bash
# Pure-decode probes (METHOD=warm, real cached KV) on one scheme C instance, for A/B of two instances launched side
# by side, e.g. decode MoE on MegaMoE TP "ar" vs "ag_rs":
#   MOE=tp DEVS=0,1,2,3 PORT=30001 NUMA=0 MEGA_TP_DECODE_AR=1 ./launch_server_c.sh
#   MOE=tp DEVS=4,5,6,7 PORT=30002 NUMA=1 MEGA_TP_DECODE_AR=0 ./launch_server_c.sh
#   PORT=30001 NAME=probe_ar_r1 ./probe_decode_single.sh & PORT=30002 NAME=probe_agrs_r1 ./probe_decode_single.sh
# Single-instance concurrency c corresponds to 2x4 (router) concurrency 2c.
# Results: eval/pd_split/results/<NAME>.jsonl, logs in eval/pd_split/logs/<NAME>_*.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"
: "${PORT:?PORT required}" "${NAME:?NAME required}"
export PORT MODEL WORKER_PORTS=""
cd "$HERE/eval/pd_split" && METHOD=warm ISLS="${ISLS:-32768}" OSLS="${OSLS:-512}" CONCS="${CONCS:-4 8 16 32 64}" \
  ./run_pure_decode.sh "results/${NAME}.jsonl"
