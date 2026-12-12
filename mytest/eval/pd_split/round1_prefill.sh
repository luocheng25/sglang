#!/bin/bash
# 第 1 轮：普通服务（RADIX=on）上跑纯P —— 先两个场景，再通用矩阵；跑完停服务。
# 用 setsid nohup 启动，与 VS Code 进程树脱离，重启 VS Code 不影响。进度看 status.txt / logs/round1.log。
# 中断后再次运行会跳过已完成的组（服务若还活着会直接复用）。
cd "$(dirname "$0")"
mkdir -p logs results
st() { echo "[$(date '+%F %T')] $*" >> status.txt; }
spid() { ps -eo pid,comm,args | awk '$2~/python/ && /launch_server/{print $1}'; }
alive() { curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; }

if ! alive; then
  [ -n "$(spid)" ] && { st "!! another sglang server running but not healthy, abort"; exit 1; }
  st "round1: launching normal Flash server"
  ../launch_server_flash.sh > logs/server_normal.log 2>&1 &
  for i in $(seq 120); do alive && break; [ -n "$(spid)" ] || { sleep 5; [ -n "$(spid)" ] || { st "SERVER_DIED"; exit 1; }; }; sleep 10; done
  alive || { st "SERVER_TIMEOUT"; exit 1; }
fi
st "round1: server up, scenarios P start"
./run_scenarios.sh P; st "round1: scenarios P done rc=$?"
./run_pure_prefill.sh; st "round1: generic prefill matrix done rc=$?"
kill $(spid) 2>/dev/null
st "ROUND1_DONE, server stopped"
