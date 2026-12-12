#!/bin/bash
# DeepSeek-V4-Pro-0813 + DSpark 投机解码，8× MI325X (gfx942)，TP8 / EP1。
#
# 前提：需要打过补丁的 sglang worktree /opt/sglang-dev。evaluation/setup/setup_env.sh 会创建
# （WITH_SGLANG_DEV=1，默认）。手动准备：
#   git -C /opt/sglang worktree add -b moe-blockscale-gfx942 /opt/sglang-dev 3a2925feeb
#   git -C /opt/sglang-dev apply <仓库目录>/setup/patches/sglang-dev-0001-pro-fp8-dequant-triton-and-a16wmix.patch
# 补丁放宽了 fp8.py 里的一条 assert，让 SGLANG_DSV4_FP4_DEQUANT=1 也能配 --moe-runner-backend triton；
# 另加了 Pro A16WMIX 的加载门控（只在 AITER_GFX942_DSV4_PRO_A16WMIX=1 时生效，本脚本不开）。
#
# 和 Flash 的配置不同，原因如下：
#  - Pro 在 gfx942 上没有原生 FP4 MoE 路径（exact a16w4 只支持 Flash 的形状），
#    所以 FP4 专家在加载时反量化成 FP8（SGLANG_DSV4_FP4_DEQUANT=1）。
#  - FP8 MoE 必须走 Triton：aiter 的 FP8 block-scale MoE（asm 1-stage / CK 2-stage）会丢掉 swiglu_limit=10，
#    结果是偶发乱码 token。Triton runner 会正确做截断。
#  - 草稿层（checkpoint 里的 mtp.0.*，自动从 --model-path 加载）的 MoE 也走 Triton。
#    不要开 SGLANG_DSV41_DSPARK_DRAFT_INT4，它在 Pro 上算错。
#  - gamma（每步草稿 token 数）：默认读 checkpoint 的 dspark_block_size=5（验证时一次 6 个 token）；
#    想改的话设 DSPARK_GAMMA=N。
#  - 这个 sglang 版本里 DSPARK 支持 mixed chunk，所以 --enable-mixed-chunk 会生效。
# 额外参数直接追加在命令后面；显存比例可以用 MEM_FRAC 覆盖。
MODEL=${MODEL:-/models/DeepSeek-V4-Pro-0813}
PORT=${PORT:-30000}

export PYTHONPATH=/opt/aiter:/opt/sglang-dev/python
export PYTHONUNBUFFERED=1
export SGLANG_USE_AITER=1
export SGLANG_DSV4_FP4_DEQUANT=1            # FP4 专家加载时转 FP8（Pro 每卡专家权重约 195 GB）
export SGLANG_OPT_USE_FUSED_QK_NORM_ROPE=0
export SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE=1
export SGLANG_HACK_FLASHMLA_BACKEND=triton
export SGLANG_DSV41_TRITON_FP4_INDEXER=1    # gfx942 没有 FlyDSL FP4 indexer 需要的 gfx950 指令，改走 Triton
export SGLANG_HIP_FP4_INDEXER_ROWGROUP=0

# 压测最长是 128K 输入 + 2K 输出 = 133120，所以 context 取 135168
python3 -m sglang.launch_server \
  --model-path $MODEL --served-model-name deepseek-v4-pro \
  --host 127.0.0.1 --port $PORT \
  --tp 8 \
  --context-length 135168 \
  --chunked-prefill-size 8192 --enable-mixed-chunk \
  --max-running-requests 32 \
  --mem-fraction-static ${MEM_FRAC:-0.90} \
  --kv-cache-dtype fp8_e4m3 \
  --cuda-graph-max-bs-decode 32 --cuda-graph-backend-prefill disabled \
  --enable-cache-report \
  --moe-runner-backend triton \
  --speculative-algorithm DSPARK --speculative-moe-runner-backend triton \
  ${DSPARK_GAMMA:+--speculative-dspark-block-size $DSPARK_GAMMA} \
  --watchdog-timeout 3600 \
  "$@"
