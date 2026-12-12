#!/bin/bash
# One mixed-serving case of the guide's run_matrix.sh (same data, global warm-up, flush and per-instance prefix
# warm-up) with per-request details (TTFT, ITLs, cached tokens) for looking at the TTFT distribution (ttft_waves.py).
# Usage: PORT=30000 [WORKER_PORTS="30001 30002"] [ISL=32768] [OSL=1024] [CACHE=0.9] [N=64] [CONC=8] [PREWAVE=1] OUT=x.json \
#        mytest/ttft_details.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"
: "${OUT:?OUT required}"
ISL=${ISL:-32768}; OSL=${OSL:-1024}; CACHE=${CACHE:-0.9}; N=${N:-64}; CONC=${CONC:-8}
URL=http://127.0.0.1:${PORT:-30000}
WORKERS=$URL; [ -n "${WORKER_PORTS:-}" ] && WORKERS=$(for p in $WORKER_PORTS; do printf 'http://127.0.0.1:%s ' "$p"; done)
D="$HERE/eval/data"; K=$((ISL / 1024))k
bench() {  # $1=base url $2=dataset $3=out len $4=prompts $5=output file [more args]
  local u=$1 ds=$2 ol=$3 n=$4 of=$5; shift 5
  python3 -m sglang.bench_serving --backend sglang --base-url "$u" --model "$MODEL" --served-model-name "$MODEL" \
    --dataset-name custom --dataset-path "$ds" --sharegpt-output-len "$ol" --num-prompts "$n" \
    --max-concurrency "$CONC" --request-rate inf --warmup-requests 0 --cache-report --disable-tqdm \
    --output-file "$of" "$@"
}
flush() { for u in $WORKERS; do curl -s -m 60 -X POST "$u/flush_cache" >/dev/null; done; sleep 2; }
flush
bench "$URL" "$D/in${K}_c0.jsonl" 16 8 /dev/null > /dev/null 2>&1
flush
if [ "$CACHE" != 0 ]; then
  for u in $WORKERS; do bench "$u" "$D/in${K}_c${CACHE}_warmup.jsonl" 8 1 /dev/null > /dev/null 2>&1 & done
  wait
fi
if [ "${PREWAVE:-0}" = 1 ]; then
  # A first wave of CONC requests of the same shape that the measured run does not reuse: the measured prompts with
  # a marker right after their shared prefix (the longest common prefix of the case's prompts).
  PRE=$(mktemp --suffix=.jsonl)
  python3 - "$D/in${K}_c${CACHE}.jsonl" "$PRE" "$CONC" <<'EOF'
import json, os, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
recs = [json.loads(x) for x in open(src)]
texts = [r["conversations"][0]["content"] for r in recs]
lcp = os.path.commonprefix(texts)
with open(dst, "w") as f:
    for r, t in list(zip(recs, texts))[:n]:
        r = json.loads(json.dumps(r))
        r["conversations"][0]["content"] = lcp + " Note ." + t[len(lcp):]
        f.write(json.dumps(r) + "\n")
EOF
  bench "$URL" "$PRE" "$OSL" "$CONC" /dev/null > /dev/null 2>&1
  rm -f "$PRE"
fi
rm -f "$OUT"
bench "$URL" "$D/in${K}_c${CACHE}.jsonl" "$OSL" "$N" "$OUT" --output-details --tag "isl=$ISL;osl=$OSL;cache=$CACHE"
