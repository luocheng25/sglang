#!/usr/bin/env bash
# DeepSeek-V4.1-Flash scheme C on one 8-GPU MI325X node: two 4-GPU instances (mytest/launch_server_c.sh) behind an
# sglang-router.
#   instance 0: GPUs 0-3, port $PORT0 (30001), NUMA node 0
#   instance 1: GPUs 4-7, port $PORT1 (30002), NUMA node 1
#   router    : port $ROUTER_PORT (30000), round_robin
# round_robin (not cache_aware): the benchmarks' prompts share one prefix per case, cache_aware would send a whole case
# to one instance. The benchmark scripts (mytest/eval, WORKER_PORTS) flush and warm the prefix on every instance.
# Health checks, circuit breaker and retries are off: /health of an instance busy with long prefills can time out,
# and the router would then send every request to the other instance (or resend one).
#
# Usage: [MOE=tp|ep] [ROUTER_ONLY=1] mytest/launch_2x4_c.sh [extra sglang args for both instances]
#   Logs: mytest/logs/2x4_${MOE}_g0.log, _g1.log, _router.log. The script runs the router in the foreground; stopping
#   it (Ctrl-C / kill) stops both instances.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MOE="${MOE:-tp}"
PORT0="${PORT0:-30001}"
PORT1="${PORT1:-30002}"
ROUTER_PORT="${ROUTER_PORT:-30000}"
LOGS="$HERE/logs"
mkdir -p "$LOGS"
# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"

healthy() { curl -sf -m 5 "http://127.0.0.1:$1/health" >/dev/null; }

PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
if [[ "${ROUTER_ONLY:-0}" != 1 ]]; then
  trap cleanup EXIT
  MOE="$MOE" DEVS=0,1,2,3 PORT="$PORT0" NUMA=0 "$HERE/launch_server_c.sh" "$@" > "$LOGS/2x4_${MOE}_g0.log" 2>&1 &
  PIDS+=($!)
  MOE="$MOE" DEVS=4,5,6,7 PORT="$PORT1" NUMA=1 "$HERE/launch_server_c.sh" "$@" > "$LOGS/2x4_${MOE}_g1.log" 2>&1 &
  PIDS+=($!)
  for _ in $(seq 1 180); do
    healthy "$PORT0" && healthy "$PORT1" && break
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null || { echo "FATAL: an instance exited, see $LOGS" >&2; exit 1; }; done
    sleep 10
  done
fi
healthy "$PORT0" && healthy "$PORT1" || { echo "FATAL: instances on $PORT0 / $PORT1 not healthy" >&2; exit 1; }
echo "[2x4-c] moe=$MOE workers=127.0.0.1:$PORT0,127.0.0.1:$PORT1 router=:$ROUTER_PORT (round_robin)"
"$VENV/bin/python" -m sglang_router.launch_router --host 127.0.0.1 --port "$ROUTER_PORT" \
  --worker-urls "http://127.0.0.1:$PORT0" "http://127.0.0.1:$PORT1" \
  --policy round_robin --request-timeout-secs 7200 --log-level warn \
  --disable-health-check --disable-circuit-breaker --disable-retries 2>&1 | tee "$LOGS/2x4_${MOE}_router.log"
