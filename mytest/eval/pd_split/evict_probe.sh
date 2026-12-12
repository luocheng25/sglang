#!/bin/bash
# 排查 warm 方法下 radix cache 只保留少量长 prompt 的原因。
# 对当前在跑的服务做两组实验（ISL/N/CONC/OSL 可用环境变量改），结果追加到 results/evict_probe.jsonl：
#   A: flush -> 预填 N 条（输出 1，并发 CONC）-> 同一批 prompt 并发 1、输出 1 重放 -> 看命中率（只看预填后 cache 留住了多少）
#   B: flush -> 预填 N 条 -> 并发 CONC、输出 OSL 正式跑（= run_pure_decode.sh 的 warm 测法）-> 看命中率
# 用法: TAG=dspark ./evict_probe.sh
cd "$(dirname "$0")"
source ./common.sh
ISL=${ISL:-32768}; N=${N:-64}; CONC=${CONC:-32}; OSL=${OSL:-512}; TAG=${TAG:-x}
WARM_OSL=${WARM_OSL:-1}; CASES=${CASES:-"A B"}   # WARM_OSL：预填时的输出长度
OUT=results/evict_probe.jsonl
D=$(dataset $ISL 0 $N) || exit 1
hit() { python3 -c "
import json;r=[json.loads(l) for l in open('$OUT')][-1];c=r.get('cache_report') or {}
print('%s hit=%.1f%% tpot=%.2f n=%d'%(r['tag'],c.get('cache_hit_rate_pct',-1),r['mean_tpot_ms'],r['completed']))"; }
if [[ $CASES == *A* ]]; then
echo "== A [$(date +%T)]"
flush; bench $D $WARM_OSL $N $CONC /dev/null > logs/probe_${TAG}_A_warm.log 2>&1
bench $D 1 $N 1 $OUT "probe=$TAG;case=A;isl=$ISL;n=$N;conc=1;osl=1;warm_osl=$WARM_OSL" > logs/probe_${TAG}_A.log 2>&1; hit
fi
if [[ $CASES == *B* ]]; then
echo "== B [$(date +%T)]"
flush; bench $D $WARM_OSL $N $CONC /dev/null > logs/probe_${TAG}_B_warm.log 2>&1
bench $D $OSL $N $CONC $OUT "probe=$TAG;case=B;isl=$ISL;n=$N;conc=$CONC;osl=$OSL;warm_osl=$WARM_OSL" > logs/probe_${TAG}_B.log 2>&1; hit
fi
