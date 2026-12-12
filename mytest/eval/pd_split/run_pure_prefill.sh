#!/bin/bash
# 纯 Prefill 压测：输出长度 = 1，缓存命中率靠"共享前缀 + 预热"控制。
# 前提：普通（非 PD）服务已启动且开了 radix cache，例如 ../launch_server_flash.sh（RADIX=on）。
# 用法: [ISLS=..] [CACHES=..] [CONCS=..] ./run_pure_prefill.sh [results_file]
#   默认 = 通用矩阵：ISL {32K,64K,128K} x cache {0,0.3,0.6,0.9} x 并发 {4,8,16,32}，结果 results/pure_prefill.jsonl
#   场景用例见 run_scenarios.sh。中断后重跑会跳过结果文件里已有的 tag。
# 每组流程：flush_cache -> 跑 1 条同前缀的 warmup 请求（把共享前缀写进 radix cache）-> 正式压测。
# 每组请求数 N = 并发 x MULT（默认 4），最少 MIN_N（默认 32）。
# 看的指标：TTFT mean/P50/P90/P95/P99（输出只有 1 个，TTFT ≈ E2E）、input tok/s、实际命中率。
cd "$(dirname "$0")"
source ./common.sh
RES=${1:-results/pure_prefill.jsonl}
ISLS=${ISLS:-"32768 65536 131072"}
CACHES=${CACHES:-"0 0.3 0.6 0.9"}
CONCS=${CONCS:-"4 8 16 32"}
MULT=${MULT:-4}; MIN_N=${MIN_N:-32}
NAME=$(basename ${RES%.jsonl})

alive || { echo "!! server $URL not healthy, start it first"; exit 1; }
[ "$(server_field disable_radix_cache)" = "True" ] && { echo "!! radix cache is disabled on server (RADIX=on needed)"; exit 1; }

for ISL in $ISLS; do
  K=$(klabel $ISL)
  # 每种 ISL 先跑一轮，避免首组吃到 JIT / 图编译等一次性开销
  W=$(dataset $ISL 0 $MIN_N) || exit 1
  echo "== [$(date +%T)] kernel warmup ISL=$K"
  flush; bench $W 1 8 8 /dev/null > logs/${NAME}_warmup_${K}.log 2>&1
  for CACHE in $CACHES; do
  for CONC in $CONCS; do
    N=$((CONC * MULT)); [ $N -lt $MIN_N ] && N=$MIN_N
    TAG="mode=P;isl=$ISL;osl=1;cache=$CACHE;conc=$CONC"
    if done_tag "$RES" "$TAG"; then echo "-- skip $TAG (done)"; continue; fi
    D=$(dataset $ISL $CACHE $N) || exit 1
    alive || { echo "!! server not healthy, stop at $TAG"; exit 1; }
    echo "== [$(date +%T)] $TAG n=$N"
    flush
    each_worker bench ${D%.jsonl}_warmup.jsonl 1 1 1 /dev/null > /dev/null 2>&1
    LOG=logs/${NAME}_${K}_c${CACHE}_conc${CONC}.log
    bench $D 1 $N $CONC $RES "$TAG" > $LOG 2>&1
    line_summary $LOG
  done
  done
done
python3 summarize_pd.py $RES ${SLO:+--slo "$SLO"}
