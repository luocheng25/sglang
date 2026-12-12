#!/bin/bash
# 纯 Decode 压测（缓存命中 100%，不算 prefill）。两种方法，METHOD 选择：
#   fake（默认）：服务以 PD decode 模式 + fake 传输后端启动（./launch_decode_fake.sh），请求直接发到 decode 节点，
#                 bench_serving 加 --fake-prefill（请求带 bootstrap_host=2.2.2.2）。
#                 prefill 完全跳过、KV 不传输（内容是无效数据），但 KV 显存占用 / 访存量与真实一致，TPOT = 纯 decode。
#                 注意：开 MTP/DSpark 等投机解码时，无效 KV 会让接受率失真，TPOT 不可信 -> 用 METHOD=warm。
#   warm：普通服务 + radix cache。flush 后先用同一批 prompt 跑一遍 输出=WARM_OSL（默认 16，全部写进 cache），不 flush，
#         紧接着正式压测；此时每条只重算最后 1 个 token，KV 真实，接受率真实。cache 必须装得下这批 prompt。
# 用法: [METHOD=fake|warm] [ISLS=..] [OSLS=..] [CONCS=..] ./run_pure_decode.sh [results_file]
#   默认 = 通用矩阵：ISL {32K,64K,128K} x OSL {512,1K,2K} x 并发 {4,8,16,32}，结果 results/pure_decode_<METHOD>.jsonl
# 每组请求数 N = 并发 x MULT（默认 2），最少 MIN_N（默认 16）；数据用 cache-ratio 0（每条 prompt 各占一份 KV）。
# 看的指标：TPOT mean/P50/P90/P95/P99、output tok/s、单用户 tok/s。
cd "$(dirname "$0")"
source ./common.sh
METHOD=${METHOD:-fake}
RES=${1:-results/pure_decode_${METHOD}.jsonl}
ISLS=${ISLS:-"32768 65536 131072"}
OSLS=${OSLS:-"512 1024 2048"}
CONCS=${CONCS:-"4 8 16 32"}
MULT=${MULT:-2}; MIN_N=${MIN_N:-16}
# warm 预填的输出长度。不能用 1：只 prefill 不 decode 的请求结束时，最后一个 chunk（≤16K token）的 SWA
# 不会裁到一个窗口，SWA 池（按每条缓存 prompt 一个窗口定大小）只够留住约 20 条长 prompt，其余被淘汰。
# 输出 16 个 token 后超窗 SWA 会被释放，64 条 32K prompt 命中 99.2%（见 evict_probe.sh）。
WARM_OSL=${WARM_OSL:-16}
NAME=$(basename ${RES%.jsonl})

alive || { echo "!! server $URL not healthy, start it first"; exit 1; }
MODE=$(server_field disaggregation_mode); BACKEND=$(server_field disaggregation_transfer_backend)
case $METHOD in
  fake) [ "$MODE" = decode ] && [ "$BACKEND" = fake ] || {
          echo "!! METHOD=fake needs a decode server with fake backend (got mode=$MODE backend=$BACKEND); see launch_decode_fake.sh"; exit 1; } ;;
  warm) [ "$MODE" = null ] || [ "$MODE" = None ] || {
          echo "!! METHOD=warm needs a normal (non-PD) server (got mode=$MODE)"; exit 1; }
        [ "$(server_field disable_radix_cache)" = "True" ] && { echo "!! radix cache disabled (RADIX=on needed)"; exit 1; } ;;
  *) echo "!! METHOD must be fake or warm"; exit 1 ;;
esac
[ $METHOD = fake ] && BENCH_EXTRA="--fake-prefill"
CAP=$(server_field max_total_num_tokens)
echo "server mode=$MODE backend=$BACKEND max_total_num_tokens=$CAP method=$METHOD"

for ISL in $ISLS; do
  K=$(klabel $ISL)
  W=$(dataset $ISL 0 $MIN_N) || exit 1
  echo "== [$(date +%T)] kernel warmup ISL=$K"
  bench $W 16 8 8 /dev/null > logs/${NAME}_warmup_${K}.log 2>&1
  for OSL in $OSLS; do
  for CONC in $CONCS; do
    N=$((CONC * MULT)); [ $N -lt $MIN_N ] && N=$MIN_N
    TAG="mode=D;method=$METHOD;isl=$ISL;osl=$OSL;cache=1;conc=$CONC"
    if done_tag "$RES" "$TAG"; then echo "-- skip $TAG (done)"; continue; fi
    NEED=$((CONC * (ISL + OSL)))
    # warm 方法要求 N 条 prompt 都留在 cache 里；fake 方法只要求同时在跑的 CONC 条装得下
    [ $METHOD = warm ] && NEED=$((N * ISL + CONC * OSL))
    if [ "$CAP" != None ] && [ $NEED -gt $CAP ]; then
      echo "!! $TAG needs $NEED KV tokens > capacity $CAP: real batch would be smaller, skipped"; continue
    fi
    D=$(dataset $ISL 0 $N) || exit 1
    alive || { echo "!! server not healthy, stop at $TAG"; exit 1; }
    echo "== [$(date +%T)] $TAG n=$N"
    if [ $METHOD = warm ]; then
      flush
      # 多实例时每个实例都预填全部 N 条（router 轮询，正式压测时同一条 prompt 可能落到任一实例）
      each_worker bench $D $WARM_OSL $N $CONC /dev/null > logs/${NAME}_prefill_${K}_out${OSL}_conc${CONC}.log 2>&1
    fi
    LOG=logs/${NAME}_${K}_out${OSL}_conc${CONC}.log
    bench $D $OSL $N $CONC $RES "$TAG" > $LOG 2>&1
    line_summary $LOG
  done
  done
done
python3 summarize_pd.py $RES ${SLO:+--slo "$SLO"}
