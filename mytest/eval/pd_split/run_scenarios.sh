#!/bin/bash
# 场景 2、3 的纯P / 纯D 用例（并发 4/8/16/32）。场景 1 = run_pure_prefill.sh / run_pure_decode.sh 的默认矩阵。
# 结果文件名 scen1_* = 场景 2，scen2_* = 场景 3（沿用最初的编号）。
#   场景2: 输入 65K，命中 85%，输出 800。SLO: TTFT avg 2s / P50 1.5s / P90 3.5s / P95 4s / P99 4.5s；TPOT < 8.33ms（按 mean 判）
#   场景3: 输入 20K，命中 90%，输出 350。SLO: TTFT P95 < 7s；TPOT P95 < 30ms
# 用法: ./run_scenarios.sh P   （普通服务，RADIX=on）
#       ./run_scenarios.sh D   （decode fake 服务；或 METHOD=warm 用普通服务）
# SUFFIX：结果文件名后缀，例如 SUFFIX=_dspark -> results/scen1_prefill_dspark.jsonl
cd "$(dirname "$0")"
CONCS=${CONCS:-"4 8 16 32"}
export CONCS
case $1 in
  P)
    ISLS=65536 CACHES=0.85 SLO="ttft_mean=2000,ttft_p50=1500,ttft_p90=3500,ttft_p95=4000,ttft_p99=4500" \
      ./run_pure_prefill.sh results/scen1_prefill${SUFFIX}.jsonl
    ISLS=20480 CACHES=0.9 SLO="ttft_p95=7000" \
      ./run_pure_prefill.sh results/scen2_prefill${SUFFIX}.jsonl ;;
  D)
    M=${METHOD:-fake}
    ISLS=65536 OSLS=800 SLO="tpot_mean=8.33" ./run_pure_decode.sh results/scen1_decode_$M${SUFFIX}.jsonl
    ISLS=20480 OSLS=350 SLO="tpot_p95=30" ./run_pure_decode.sh results/scen2_decode_$M${SUFFIX}.jsonl ;;
  *) echo "usage: $0 P|D"; exit 1 ;;
esac
