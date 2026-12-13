#!/bin/bash
# Kernel-level A/B of two MegaMoE TP trees (aiter luocheng/mega-tp-v41-tp4) with the tree's own frozen bench
# (op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py: per timed call 512 MiB flush, idle gap, 128 B all-reduce
# aligning the ranks; per call the slowest rank; median of 30 calls over 4 input groups) on ds_dp4
# (DeepSeek-V4.1-Flash over 4 GPUs: H 5120, 384 experts, top-6, I 576 per rank, shared expert inside; CASES may add
# ds_layer_tp4_m*, the comm_mode ar layer of decode), ABBA order.
# Stack: /opt/venv with FlyDSL 0.5.3 from /root/hybcmp (the same as the 12-12 kernel comparison).
# Usage: A=<tree> B=<tree> [LA=M6] [LB=M7] [GPUS=4,5,6,7] [OUT=dir] [CASES="ds_dp4_m1 ..."] mytest/bench_megatp_versions.sh
set -u
A=${A:?tree A}; B=${B:?tree B}; LA=${LA:-A}; LB=${LB:-B}
GPUS=${GPUS:-4,5,6,7}
W=/root/hybcmp
OUT=${OUT:-/tmp/megatp_ab}
CASES=${CASES:-$(for m in 1 2 4 8 12 16 32 64 128 256 512 1024 2048 4096 8192; do printf 'ds_dp4_m%s ' $m; done)}
mkdir -p "$OUT"
run() {  # $1=index $2=label $3=tree [$4=cases]
  local jit="$OUT/jit_$2" log="$OUT/$1_$2.log" cases="${4:-$CASES}"
  [ -d "$jit" ] || cp -r "$W/jit" "$jit"
  echo "== [$(date +%T)] run $1: $2 ($(git -C "$3" log --oneline -1 | cut -c1-60))"
  HIP_VISIBLE_DEVICES=$GPUS PYTHONPATH="$3:$W/pylib:/sgl-workspace/mori" AITER_JIT_DIR="$jit" \
    FLYDSL_RUNTIME_CACHE_DIR="$OUT/flydsl_$2" TMPDIR="$W/tmp" MEGA_TP_REF_SRC="$W/wt/ptpc" \
    /opt/venv/bin/python "$3/op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py" --cases $cases > "$log" 2>&1
  echo "   rc=$? $(grep -c '^MF_METRIC' "$log") cases, $(grep -c '^FAIL' "$log") failures"
}
# an untimed warm-up run per tree compiles its kernels (the runtime cache is per tree); then A B B A
WARM="ds_dp4_m1 ds_dp4_m16 ds_dp4_m256 ds_dp4_m1024 ds_dp4_m2048 ds_dp4_m8192"
run 0 "$LA" "$A" "$WARM"; run 0 "$LB" "$B" "$WARM"
run 1 "$LA" "$A"; run 2 "$LB" "$B"; run 3 "$LB" "$B"; run 4 "$LA" "$A"
python3 - "$OUT" "$LA" "$LB" <<'EOF'
import re, statistics, sys, glob, os
out, la, lb = sys.argv[1:]
vals = {la: {}, lb: {}}
for f in sorted(glob.glob(os.path.join(out, "[1-4]_*.log"))):
    label = os.path.basename(f).split("_", 1)[1][:-4]
    for line in open(f):
        m = re.match(r"MF_METRIC case=(\S+) value=([\d.]+)", line)
        if m:
            vals[label].setdefault(m[1], []).append(float(m[2]))
cases = sorted(vals[la], key=lambda c: (c.rsplit("_m", 1)[0], int(c.rsplit("_m", 1)[1])))
print(f"| case (ds_dp4: M_r, ds_layer_tp4: M) | {la} us | {lb} us | {lb}/{la} | runs |")
print("|---|---|---|---|---|")
for c in cases:
    a, b = vals[la][c], vals[lb].get(c, [])
    if not b:
        continue
    ma, mb = statistics.median(a), statistics.median(b)
    print(f"| {c} | {ma:.1f} | {mb:.1f} | {mb / ma:.3f} | {len(a)}/{len(b)} |")
EOF
