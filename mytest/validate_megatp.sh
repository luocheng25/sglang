#!/bin/bash
# Validates the MegaMoE TP integration (python/sglang/srt/layers/moe/mega_moe_gfx942.py) with the kernel tree of
# $SGLANG_MEGA_TP_AITER_SRC on GPUs 0-3 (idle); each step logs to mytest/logs/validate_<step>.log:
#   routes    test_mega_routes.py: the one-launch routing against the torch ops it replaced
#   tp        check_mega_moe_gfx942.py --mode tp tp-ar: the default layers against the FP32 reference, every tier
#   w2h       the same, both instances w2h_only
#   ep        check_mega_moe_gfx942.py --mode ep: MegaMoE EP (and its load-time warm-up)
#   sweep     megatp_compile_sweep.py --bucket --graph: nothing traces after the load-time warm-up (served batch
#             sizes, the ar instance's decode CUDA graph captures)
#   sweepw2h  the same, w2h_only
# Usage: [STEPS="routes tp w2h ep sweep sweepw2h"] mytest/validate_megatp.sh     Exit status 1 when a step fails.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"
cd "$HERE/.."
LOGS="$HERE/logs"
mkdir -p "$LOGS"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3}"
NONE='sizes that traced: ag_rs M_r \[\]; ar M \[\]; ep rows per rank \[\]; graph capture M \[\]'
failed=0

step() {  # <name> <pass: "exit" (status 0 and ALL OK) | "notrace"> <command...>
  local name=$1 how=$2 log="$LOGS/validate_$1.log" ok=0
  shift 2
  echo "[$(date +%T)] $name: $*"
  "$@" > "$log" 2>&1
  local rc=$?
  case $how in
    exit) [ "$rc" = 0 ] && grep -q '^ALL OK' "$log" && ok=1 ;;
    notrace) [ "$rc" = 0 ] && grep -q "$NONE" "$log" && ok=1 ;;
  esac
  if [ "$ok" = 1 ]; then
    echo "[$(date +%T)] $name: PASS"
  else
    echo "[$(date +%T)] $name: FAIL (exit $rc, see $log)"
    failed=1
  fi
}

for s in ${STEPS:-routes tp w2h ep sweep sweepw2h}; do
  case $s in
    routes) step routes exit env HIP_VISIBLE_DEVICES=0 python mytest/test_mega_routes.py ;;
    tp) step tp exit python mytest/check_mega_moe_gfx942.py --mode tp tp-ar ;;
    w2h) step w2h exit python mytest/check_mega_moe_gfx942.py --mode tp tp-ar --w2h-only ;;
    ep) step ep exit env PYTHONPATH="/sgl-workspace/mori/python:${PYTHONPATH:-}" \
      python mytest/check_mega_moe_gfx942.py --mode ep ;;
    sweep) step sweep notrace python mytest/megatp_compile_sweep.py --bucket --graph ;;
    sweepw2h) step sweepw2h notrace python mytest/megatp_compile_sweep.py --w2h-only --bucket --graph ;;
    *) echo "unknown step $s"; failed=1 ;;
  esac
done
exit $failed
