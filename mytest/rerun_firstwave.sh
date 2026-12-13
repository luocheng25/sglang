#!/bin/bash
# Re-run, on the still-running (warmed) deployment, the cases of run_subset.sh that the first-wave TTFT stall tends to
# hit, and merge them into the tag's results (originals kept as *.orig.jsonl, see merge_rerun.py). The same set for
# every MegaMoE TP version so that the versions compare like for like:
#   matrix 32K/1K cache 0.6 and 0.9, pure prefill scenario 3 conc 4, pure decode scenario 1 conc 8 and 32.
# Usage: TAG=c2x4_tp_m7ar PORT=30000 WORKER_PORTS="30001 30002" [MERGE=0] mytest/rerun_firstwave.sh
#   MERGE=0 only measures (<TAG>_rerun_*), the tag's results are left as they are.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"
: "${TAG:?TAG required}"
export PORT="${PORT:-30000}" WORKER_PORTS="${WORKER_PORTS:-}" MODEL
E="$HERE/eval"
R="${TAG}_rerun"
rm -f "$E/results/${R}_matrix.jsonl" "$E/pd_split/results/${R}_prefill_scen3.jsonl" \
  "$E/pd_split/results/${R}_decode_scen1.jsonl"
(cd "$E" && ISLS=32768 OSLS=1024 CACHES="0.6 0.9" ./run_matrix.sh 64 "results/${R}_matrix.jsonl")
(cd "$E/pd_split" && ISLS=20480 CACHES=0.9 CONCS=4 SLO="ttft_p95=7000" \
  ./run_pure_prefill.sh "results/${R}_prefill_scen3.jsonl")
(cd "$E/pd_split" && METHOD=warm ISLS=32768 OSLS=1024 CONCS="8 32" \
  ./run_pure_decode.sh "results/${R}_decode_scen1.jsonl")
[ "${MERGE:-1}" = 1 ] || exit 0
python3 "$HERE/merge_rerun.py" "$E/results/${TAG}_matrix.jsonl" "$E/results/${R}_matrix.jsonl"
python3 "$HERE/merge_rerun.py" "$E/pd_split/results/${TAG}_prefill_scen3.jsonl" "$E/pd_split/results/${R}_prefill_scen3.jsonl"
python3 "$HERE/merge_rerun.py" "$E/pd_split/results/${TAG}_decode_scen1.jsonl" "$E/pd_split/results/${R}_decode_scen1.jsonl"
