#!/bin/bash
# 全量矩阵：ISL {32K,64K,128K} x OSL {512,1K,2K} x cache {0,30,60,90}% = 36 组，并发 8，每组 N 条（默认 64）
# 前提：服务已经启动，监听 127.0.0.1:$PORT
#   Flash：./launch_server_flash.sh
#   Pro + DSpark：./launch_server_pro_dspark.sh
# 用法: ./run_matrix.sh [num_prompts] [results_file]
#   Flash（默认）：./run_matrix.sh 64 results/flash_matrix.jsonl
#   Pro + DSpark：MODEL=/models/DeepSeek-V4-Pro-0813 SERVED=deepseek-v4-pro DATA=data_pro \
#                 MODEL_TITLE="DeepSeek-V4-Pro-0813 + DSpark" ./run_matrix.sh 64 results/pro_dspark_matrix.jsonl
#   - 中断后可以接着跑：结果文件里已有的场景会跳过（所以完整重测时要换一个新的结果文件名）
#   - 只跑部分场景：ISLS="32768" OSLS="512 1024" CACHES="0 0.9" ./run_matrix.sh
#   - DATA 目录里的数据必须是用同一个模型的 tokenizer 生成的（Flash 和 Pro 的 tokenizer 不一样）
#   - 多实例（方案 C 2x4，router 在 $PORT）：WORKER_PORTS="30001 30002"，flush 和前缀预热发到每个实例
cd "$(dirname "$0")"
MODEL=${MODEL:-/models/DeepSeek-V4.1-Flash}
SERVED=${SERVED:-$MODEL}          # 要和服务端的 served-model-name 一致；镜像 Flash 脚本没有设置它，所以就是模型路径
DATA=${DATA:-data}
CONC=${CONC:-8}
URL=http://127.0.0.1:${PORT:-30000}
N=${1:-64}
RES=${2:-results/matrix.jsonl}
ISLS=${ISLS:-"32768 65536 131072"}
OSLS=${OSLS:-"512 1024 2048"}
CACHES=${CACHES:-"0 0.3 0.6 0.9"}
mkdir -p results logs

bench() {  # $1=dataset $2=out_len $3=num_prompts $4=output_file [$5=tag]；BURL 可指定发往的实例
  python3 -m sglang.bench_serving --backend sglang --base-url ${BURL:-$URL} \
    --model $MODEL --served-model-name $SERVED \
    --dataset-name custom --dataset-path $1 --sharegpt-output-len $2 \
    --num-prompts $3 --max-concurrency $CONC --request-rate inf \
    --warmup-requests 0 --cache-report --disable-tqdm \
    --output-file $4 ${5:+--tag "$5"}
}
WORKERS=$URL; [ -n "$WORKER_PORTS" ] && WORKERS=$(for p in $WORKER_PORTS; do printf 'http://127.0.0.1:%s ' $p; done)
flush() { for u in $WORKERS; do curl -s -m 60 -X POST $u/flush_cache >/dev/null; done; sleep 2; }
prefix_warmup() { for u in $WORKERS; do BURL=$u bench "$@" & done; wait; }  # 每个实例各发一条，把共享前缀写进各自的 radix cache
# 每个场景跑完后备份结果和日志，防止服务或容器被停掉时数据丢失
BAK=${BAK:-backup/matrix_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$BAK"
backup() {
  cp -a results logs "$BAK"/ 2>/dev/null
  [ -f "$RES" ] && cp -a "$RES" "$BAK/$(basename "$RES" .jsonl).$(date +%H%M%S).jsonl"
}
alive() { curl -sf -m 10 $URL/health >/dev/null; }

alive || { echo "!! server $URL not healthy, start it first"; exit 1; }
for ISL in $ISLS; do
  K=$((ISL/1024))k
  # 每种输入长度先做一轮全局预热（触发这个长度下的 kernel JIT 编译），结果丢弃
  echo "== [$(date +%T)] warmup ISL=$K"
  flush; bench $DATA/in${K}_c0.jsonl 16 8 /dev/null > logs/matrix_warmup_${K}.log 2>&1

  for OSL in $OSLS; do
  for C in $CACHES; do
    TAG="isl=$ISL;osl=$OSL;cache=$C"
    if [ -f "$RES" ] && grep -q "\"tag\": \"$TAG\"" "$RES"; then echo "-- skip $TAG (done)"; continue; fi
    alive || { echo "!! server not healthy, stop at $TAG"; exit 1; }
    echo "== [$(date +%T)] $TAG"
    flush
    # cache>0 的组：先发一条“同前缀 + 不同后缀”的请求，把共享前缀写进 radix cache
    [ "$C" != "0" ] && prefix_warmup $DATA/in${K}_c${C}_warmup.jsonl 8 1 /dev/null > /dev/null 2>&1
    LOG=logs/$(basename ${RES%.jsonl})_${K}_out${OSL}_c${C}.log
    bench $DATA/in${K}_c${C}.jsonl $OSL $N $RES "$TAG" > $LOG 2>&1
    grep -E "P90 TTFT|Mean TPOT|P90 TPOT|Cache hit rate" $LOG | tr -s ' ' | paste -sd'|' -
    backup
  done
  done
done

MODEL_TITLE=${MODEL_TITLE:-$(basename $MODEL)} python3 summarize_matrix.py $RES ${RES%.jsonl}_summary > /dev/null
echo "summary: ${RES%.jsonl}_summary.md / .csv"
backup
