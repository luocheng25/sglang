# 纯P / 纯D 压测共用函数，由 run_pure_prefill.sh / run_pure_decode.sh source。
# 环境变量：MODEL SERVED PORT DATA
MODEL=${MODEL:-/models/DeepSeek-V4.1-Flash}
SERVED=${SERVED:-$MODEL}
DATA=${DATA:-../data}
GEN=${GEN:-../gen_dataset.py}
URL=http://127.0.0.1:${PORT:-30000}
# 多实例（方案 C 2x4，router 在 $PORT）：WORKER_PORTS="30001 30002"，flush / 前缀预热 / warm 预填发到每个实例
WORKERS=$URL; [ -n "$WORKER_PORTS" ] && WORKERS=$(for p in $WORKER_PORTS; do printf 'http://127.0.0.1:%s ' $p; done)
mkdir -p results logs

# BENCH_EXTRA：额外参数，纯D fake 方法用 --fake-prefill（请求带 bootstrap_host=2.2.2.2，decode 节点走 fake 传输）
bench() {  # $1=dataset $2=out_len $3=num_prompts $4=concurrency $5=output_file [$6=tag]
  local osl=$2 extra=()
  # custom 数据集要求 output_len >= 4：输出 1 时先按 4 通过检查，再用请求体把 sampling_params 整体覆盖成 1
  if [ $osl -lt 4 ]; then
    extra=(--extra-request-body "{\"sampling_params\": {\"temperature\": 0, \"max_new_tokens\": $osl, \"ignore_eos\": true}}")
    osl=4
  fi
  python3 -m sglang.bench_serving --backend sglang --base-url ${BURL:-$URL} \
    --model $MODEL --served-model-name $SERVED \
    --dataset-name custom --dataset-path $1 --sharegpt-output-len $osl \
    --num-prompts $3 --max-concurrency $4 --request-rate inf \
    --warmup-requests 0 --cache-report --disable-tqdm \
    --output-file $5 ${6:+--tag "$6"} "${extra[@]}" $BENCH_EXTRA
}
flush() { for u in $WORKERS; do curl -s -m 60 -X POST $u/flush_cache >/dev/null; done; sleep 2; }
each_worker() { for u in $WORKERS; do BURL=$u "$@" & done; wait; }  # 各实例并行，例如 each_worker bench <warmup 数据> 1 1 1 /dev/null
alive() { curl -sf -m 10 $URL/health >/dev/null; }
klabel() { echo $(($1 / 1024))k; }          # 65536 -> 64k, 20480 -> 20k
done_tag() { [ -f "$1" ] && grep -q "\"tag\": \"$2\"" "$1"; }

# 数据文件：每条 = 共享前缀(isl*cache) + 独立后缀，总长精确为 isl；同时生成 *_warmup.jsonl（同前缀）。
# 文件里正好 N 条，bench_serving 会全部用到（只是顺序被 shuffle）。
dataset() {  # $1=isl $2=cache_ratio $3=N  -> 输出文件路径
  local f=$DATA/in$(klabel $1)_c$2_n$3.jsonl
  if [ ! -f $f ]; then
    HF_DATASETS_OFFLINE=1 python3 $GEN --model $MODEL --input-len $1 --cache-ratio $2 \
      --num-prompts $3 --out $f >&2 || return 1
  fi
  echo $f
}

# 服务端信息里的一个字段，例如 server_field disaggregation_mode
server_field() {
  curl -s -m 10 ${WORKERS%% *}/server_info | python3 -c "import json,sys;d=json.load(sys.stdin);print(d.get('$1', d.get('internal_states',[{}])[0].get('$1')))"
}

line_summary() {  # $1=log
  grep -E "Successful requests|Mean TTFT|P99 TTFT|Mean TPOT|Output token throughput|Cache hit" $1 | tr -s ' ' | paste -sd'|' -
}
