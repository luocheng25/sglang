#!/bin/bash
# 第 3 轮：Flash + DSpark（DSPARK=1，RADIX=on）。纯D 用 METHOD=warm（fake 方法下 KV 是无效数据，接受率失真）。
# 顺序：正确性检查 -> 场景 D -> 场景 P -> 通用纯D 矩阵 -> 通用纯P 矩阵；跑完停服务。
# 结果文件都带 _dspark 后缀，不覆盖 DSpark 关闭时的结果。每个阶段结束后把 results/logs/status 备份到 BACKUP。
# 用 setsid nohup 启动，与 VS Code 进程树脱离。中断后再次运行会跳过已完成的组（服务若还活着会直接复用）。
# 草稿配置：镜像启动脚本要求 $MODEL/dspark_config.json；Flash 的 config.json 的 text_config 里本来就有
#   dspark_* 字段，所以这个文件就是 config.json 的原样拷贝（备份在 dspark_config.flash.json）。
cd "$(dirname "$0")"
mkdir -p logs results
BACKUP=${BACKUP:-backup/pd_split_dspark_live}
st() { echo "[$(date '+%F %T')] $*" >> status.txt; }
spid() { ps -eo pid,comm,args | awk '$2~/python/ && /launch_server/{print $1}'; }
alive() { curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; }
spec() { curl -s -m 10 http://127.0.0.1:30000/server_info | python3 -c "import json,sys;print(json.load(sys.stdin).get('speculative_algorithm'))" 2>/dev/null; }
bk() { mkdir -p $BACKUP && tar --exclude=__pycache__ -cf - results logs status.txt *.sh *.py *.json 2>/dev/null | tar -xf - -C $BACKUP; }
M=/models/DeepSeek-V4.1-Flash
[ -f $M/dspark_config.json ] || cp $M/config.json $M/dspark_config.json

if ! (alive && [ "$(spec)" = DSPARK ]); then
  [ -n "$(spid)" ] && { st "!! another sglang server running, abort round3"; exit 1; }
  st "round3: launching Flash+DSpark server"
  DSPARK=1 ../launch_server_flash.sh > logs/server_dspark.log 2>&1 &
  for i in $(seq 120); do alive && break; [ -n "$(spid)" ] || { sleep 5; [ -n "$(spid)" ] || { st "SERVER_DIED (see logs/server_dspark.log)"; bk; exit 1; }; }; sleep 10; done
  alive || { st "SERVER_TIMEOUT"; bk; exit 1; }
fi
st "round3: server up (spec=$(spec))"

if [ ! -f results/correctness_flash_dspark.json ]; then
  TOKENIZER_MODEL=$M python3 -I ../correctness_check.py flash_dspark > logs/correctness_flash_dspark.log 2>&1
  st "round3: correctness rc=$? $(python3 -c "import json;s=json.load(open('results/correctness_flash_dspark.json'))['summary'];print('severe=%s mismatch/1k=%.2f tokens=%s'%(s['severe'],s['mismatch_per_1k'],s['tokens']))" 2>&1)"
  bk
fi
SEV=$(python3 -c "import json;print(json.load(open('results/correctness_flash_dspark.json'))['summary']['severe'])" 2>/dev/null)
[ "$SEV" = 0 ] || st "!! WARNING correctness severe=$SEV, continuing perf tests (check before trusting numbers)"

METHOD=warm SUFFIX=_dspark ./run_scenarios.sh D; st "round3: scenarios D done rc=$?"; bk
SUFFIX=_dspark ./run_scenarios.sh P; st "round3: scenarios P done rc=$?"; bk
METHOD=warm ./run_pure_decode.sh results/pure_decode_warm_dspark.jsonl; st "round3: generic decode matrix done rc=$?"; bk
./run_pure_prefill.sh results/pure_prefill_dspark.jsonl; st "round3: generic prefill matrix done rc=$?"
kill $(spid) 2>/dev/null
st "ROUND3_DONE, server stopped"; bk
