#!/bin/bash
# 高并发补测：cache 0%，ISL {32K,64K,128K} x OSL {512,1K,2K} x 并发 {16,32,64}，看 Output tok/s 和 Total tok/s 能提高多少
# 前提：服务已经启动（./launch_server_flash.sh，max running requests 136 > 64，不会限住并发）
# 用法: ./run_conc_sweep.sh [results_file]
#   默认 results/flash_conc_sweep.jsonl；中断后可以接着跑，已有的场景会跳过
#   只跑部分场景：CONCS="16 32" ISLS="32768" OSLS="512" ./run_conc_sweep.sh
# 每组请求数 = 4 x 并发（最少 64），保证每个并发槽位平均跑 4 条，减少首尾不满载的影响。
# 数据：data/in{K}_c0_n{N}.jsonl，不存在时用 gen_dataset.py 自动生成（seed 0）。
# 流程和 run_matrix.sh 一样：每种 ISL 先预热一轮，每组开始前 flush_cache；结果 tag 带 conc=N，summarize_matrix.py 会按并发分组。
cd "$(dirname "$0")"
MODEL=${MODEL:-/models/DeepSeek-V4.1-Flash}
SERVED=${SERVED:-$MODEL}
DATA=${DATA:-data}
URL=http://127.0.0.1:${PORT:-30000}
RES=${1:-results/flash_conc_sweep.jsonl}
ISLS=${ISLS:-"32768 65536 131072"}
OSLS=${OSLS:-"512 1024 2048"}
CONCS=${CONCS:-"16 32 64"}
mkdir -p results logs

bench() {  # $1=dataset $2=out_len $3=num_prompts $4=concurrency $5=output_file [$6=tag]
  python3 -m sglang.bench_serving --backend sglang --base-url $URL \
    --model $MODEL --served-model-name $SERVED \
    --dataset-name custom --dataset-path $1 --sharegpt-output-len $2 \
    --num-prompts $3 --max-concurrency $4 --request-rate inf \
    --warmup-requests 0 --cache-report --disable-tqdm \
    --output-file $5 ${6:+--tag "$6"}
}
# 多实例（方案 C 2x4，router 在 $PORT）：WORKER_PORTS="30001 30002"，flush 发到每个实例
WORKERS=$URL; [ -n "$WORKER_PORTS" ] && WORKERS=$(for p in $WORKER_PORTS; do printf 'http://127.0.0.1:%s ' $p; done)
flush() { for u in $WORKERS; do curl -s -m 60 -X POST $u/flush_cache >/dev/null; done; sleep 2; }
BAK=${BAK:-backup/conc_sweep_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$BAK"
backup() { cp -a results logs "$BAK"/ 2>/dev/null; }
alive() { curl -sf -m 10 $URL/health >/dev/null; }

alive || { echo "!! server $URL not healthy, start it first"; exit 1; }
for ISL in $ISLS; do
  K=$((ISL/1024))k
  for CONC in $CONCS; do
    N=$((CONC * 4)); [ $N -lt 64 ] && N=64
    D=$DATA/in${K}_c0_n${N}.jsonl
    [ -f $D ] || HF_DATASETS_OFFLINE=1 python3 gen_dataset.py --model $MODEL \
      --input-len $ISL --cache-ratio 0 --num-prompts $N --out $D || exit 1
  done
  echo "== [$(date +%T)] warmup ISL=$K"
  flush; bench $DATA/in${K}_c0.jsonl 16 8 8 /dev/null > logs/conc_warmup_${K}.log 2>&1

  for OSL in $OSLS; do
  for CONC in $CONCS; do
    N=$((CONC * 4)); [ $N -lt 64 ] && N=64
    TAG="isl=$ISL;osl=$OSL;cache=0;conc=$CONC"
    if [ -f "$RES" ] && grep -q "\"tag\": \"$TAG\"" "$RES"; then echo "-- skip $TAG (done)"; continue; fi
    alive || { echo "!! server not healthy, stop at $TAG"; exit 1; }
    echo "== [$(date +%T)] $TAG n=$N"
    flush
    LOG=logs/$(basename ${RES%.jsonl})_${K}_out${OSL}_conc${CONC}.log
    bench $DATA/in${K}_c0_n${N}.jsonl $OSL $N $CONC $RES "$TAG" > $LOG 2>&1
    grep -E "Successful requests|Output token throughput|Total token throughput|Mean TPOT" $LOG | tr -s ' ' | paste -sd'|' -
    backup
  done
  done
done

MODEL_TITLE=${MODEL_TITLE:-$(basename $MODEL)} python3 summarize_matrix.py $RES ${RES%.jsonl}_summary > /dev/null
echo "summary: ${RES%.jsonl}_summary.md / .csv"
backup
