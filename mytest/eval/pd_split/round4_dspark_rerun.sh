#!/bin/bash
# 第 4 轮：重测 Flash+DSpark 纯D 中命中率不足的组（并发 16/32）。
# 第 3 轮 warm 预填用的是输出 1，cache 只留住约 20 条长 prompt，那些组已挪到 results/*_invalid_lowhit.jsonl。
# run_pure_decode.sh 现在预填输出 WARM_OSL=16，结果文件里已有的（有效）组会自动跳过。
# 用 setsid nohup 启动，与 VS Code 进程树脱离。每个阶段结束后备份到 BACKUP。
cd "$(dirname "$0")"
mkdir -p logs results
BACKUP=${BACKUP:-backup/pd_split_dspark_live}
st() { echo "[$(date '+%F %T')] $*" >> status.txt; }
spid() { ps -eo pid,comm,args | awk '$2~/python/ && /launch_server/{print $1}'; }
alive() { curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; }
spec() { curl -s -m 10 http://127.0.0.1:30000/server_info | python3 -c "import json,sys;print(json.load(sys.stdin).get('speculative_algorithm'))" 2>/dev/null; }
bk() { mkdir -p $BACKUP && tar --exclude=__pycache__ -cf - results logs status.txt *.sh *.py *.json 2>/dev/null | tar -xf - -C $BACKUP; }

if ! (alive && [ "$(spec)" = DSPARK ]); then
  [ -n "$(spid)" ] && { st "!! another sglang server running, abort round4"; exit 1; }
  st "round4: launching Flash+DSpark server"
  DSPARK=1 ../launch_server_flash.sh > logs/server_dspark_r4.log 2>&1 &
  for i in $(seq 120); do alive && break; [ -n "$(spid)" ] || { sleep 5; [ -n "$(spid)" ] || { st "SERVER_DIED (see logs/server_dspark_r4.log)"; bk; exit 1; }; }; sleep 10; done
  alive || { st "SERVER_TIMEOUT"; bk; exit 1; }
fi
st "round4: server up (spec=$(spec)), WARM_OSL=16"
METHOD=warm SUFFIX=_dspark ./run_scenarios.sh D; st "round4: scenarios D rerun done rc=$?"; bk
METHOD=warm ./run_pure_decode.sh results/pure_decode_warm_dspark.jsonl; st "round4: generic decode rerun done rc=$?"
kill $(spid) 2>/dev/null
st "ROUND4_DONE, server stopped"; bk
