#!/bin/bash
# 第 2 轮：fake prefill 的 decode 节点上跑纯D —— 先两个场景，再通用矩阵；跑完停服务。
# 等第 1 轮写出 ROUND1_DONE 且旧服务进程退出后才启动。用 setsid nohup 启动，与 VS Code 进程树脱离。
# 中断后再次运行会跳过已完成的组（fake decode 服务若还活着会直接复用）。
cd "$(dirname "$0")"
mkdir -p logs results
st() { echo "[$(date '+%F %T')] $*" >> status.txt; }
spid() { ps -eo pid,comm,args | awk '$2~/python/ && /launch_server/{print $1}'; }
alive() { curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; }
mode() { curl -s -m 10 http://127.0.0.1:30000/server_info | python3 -c "import json,sys;print(json.load(sys.stdin).get('disaggregation_transfer_backend'))" 2>/dev/null; }

st "round2: waiting for ROUND1_DONE"
until grep -q ROUND1_DONE status.txt && [ -z "$(spid)" ]; do sleep 20; done
sleep 20   # 等显存释放

if ! (alive && [ "$(mode)" = fake ]); then
  [ -n "$(spid)" ] && { st "!! another sglang server running, abort round2"; exit 1; }
  st "round2: launching fake-prefill decode server"
  ./launch_decode_fake.sh > logs/server_decode_fake.log 2>&1 &
  for i in $(seq 120); do alive && break; [ -n "$(spid)" ] || { sleep 5; [ -n "$(spid)" ] || { st "SERVER_DIED"; exit 1; }; }; sleep 10; done
  alive || { st "SERVER_TIMEOUT"; exit 1; }
fi
st "round2: server up, scenarios D start"
METHOD=fake ./run_scenarios.sh D; st "round2: scenarios D done rc=$?"
METHOD=fake ./run_pure_decode.sh; st "round2: generic decode matrix done rc=$?"
kill $(spid) 2>/dev/null
st "ROUND2_DONE, server stopped"
