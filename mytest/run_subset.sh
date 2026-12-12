#!/bin/bash
# Benchmark subset of the evaluation guide (dsv4.1-flash-mi325x-performance-1209.md) for comparing deployments
# (TP8 vs scheme C 2x4). Uses the guide's own scripts in mytest/eval; results go to mytest/eval/results/<TAG>_*.jsonl.
#   matrix : mixed serving, concurrency 8, 64 requests: ISL 32K/64K/128K x OSL 1K x cache 0/60/90%, plus 32K/512 cache 0
#   conc   : mixed serving, cache 0, OSL 1K: 32K x conc 16/32/64, 64K x conc 16/64, 128K x conc 16
#   prefill: pure prefill: scenario 1 (32K/64K/128K x cache 0/90% x conc 4/16), scenario 2 (65K, 85%), scenario 3 (20K, 90%)
#   decode : pure decode (METHOD=warm, real cached KV): scenario 1 32K/1K conc 8/32, scenario 2 (65K/800) conc 4/16,
#            scenario 3 (20K/350) conc 4/8/16/32
# Usage: TAG=c2x4_tp PORT=30000 WORKER_PORTS="30001 30002" [PARTS="matrix conc prefill decode"] mytest/run_subset.sh
#        TAG=tp8 PORT=30000 mytest/run_subset.sh            (single server)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"
: "${TAG:?TAG required}"
export PORT="${PORT:-30000}" WORKER_PORTS="${WORKER_PORTS:-}" MODEL
PARTS="${PARTS:-matrix conc prefill decode}"
E="$HERE/eval"
for p in $PARTS; do
  echo "######## [$(date +%T)] $TAG: $p"
  case $p in
    matrix)
      (cd "$E" && ISLS="32768" OSLS="512" CACHES="0" ./run_matrix.sh 64 "results/${TAG}_matrix.jsonl")
      (cd "$E" && ISLS="32768 65536 131072" OSLS="1024" CACHES="0 0.6 0.9" ./run_matrix.sh 64 "results/${TAG}_matrix.jsonl") ;;
    conc)
      (cd "$E" && ISLS="32768" OSLS="1024" CONCS="16 32 64" ./run_conc_sweep.sh "results/${TAG}_conc.jsonl")
      (cd "$E" && ISLS="65536" OSLS="1024" CONCS="16 64" ./run_conc_sweep.sh "results/${TAG}_conc.jsonl")
      (cd "$E" && ISLS="131072" OSLS="1024" CONCS="16" ./run_conc_sweep.sh "results/${TAG}_conc.jsonl") ;;
    prefill)
      (cd "$E/pd_split" && ISLS="32768 65536 131072" CACHES="0 0.9" CONCS="4 16" \
        ./run_pure_prefill.sh "results/${TAG}_prefill_scen1.jsonl")
      (cd "$E/pd_split" && ISLS=65536 CACHES=0.85 CONCS="4 8 16 32" \
        SLO="ttft_mean=2000,ttft_p50=1500,ttft_p90=3500,ttft_p95=4000,ttft_p99=4500" \
        ./run_pure_prefill.sh "results/${TAG}_prefill_scen2.jsonl")
      (cd "$E/pd_split" && ISLS=20480 CACHES=0.9 CONCS="4 8 16 32" SLO="ttft_p95=7000" \
        ./run_pure_prefill.sh "results/${TAG}_prefill_scen3.jsonl") ;;
    decode)
      (cd "$E/pd_split" && METHOD=warm ISLS=32768 OSLS=1024 CONCS="8 32" \
        ./run_pure_decode.sh "results/${TAG}_decode_scen1.jsonl")
      (cd "$E/pd_split" && METHOD=warm ISLS=65536 OSLS=800 CONCS="4 16" SLO="tpot_mean=8.33" \
        ./run_pure_decode.sh "results/${TAG}_decode_scen2.jsonl")
      (cd "$E/pd_split" && METHOD=warm ISLS=20480 OSLS=350 CONCS="4 8 16 32" SLO="tpot_p95=30" \
        ./run_pure_decode.sh "results/${TAG}_decode_scen3.jsonl") ;;
    *) echo "unknown part $p"; exit 1 ;;
  esac
done
echo "######## [$(date +%T)] $TAG done"
