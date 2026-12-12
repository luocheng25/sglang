#!/usr/bin/env bash
# Canonical DeepSeek-V4-Flash TP2 launcher using only in-image code and tuning.
set -euo pipefail
die(){ printf 'FATAL: %s\n' "$*" >&2; exit 2; }
DSPARK="${DSPARK:-1}"; [[ "$DSPARK" == 0 || "$DSPARK" == 1 ]] || die "DSPARK must be 0 or 1"
DEVS="${DEVS:-6,7}"; PORT="${PORT:-8040}"; NUMA_ARGS="${NUMA_ARGS:-1 1}"
BLOCK_SIZE="${BLOCK_SIZE:-5}"; MAXRUN="${MAXRUN:-128}"; CGBS="${CGBS:-128}"
MODEL="${MODEL:-/models/DeepSeek-V4-Flash-0731-FP8-PTPC}"
DRAFT_CFG="${DRAFT_CFG:-${MODEL}/draft_blockscale_config.json}"
EXTRA_ARGS="${EXTRA_ARGS:-}"; SGLANG_LAUNCHER_DRY_RUN="${SGLANG_LAUNCHER_DRY_RUN:-0}"
[[ "$MODEL" == /* ]] || die "MODEL must be an absolute path to a local model directory (got $MODEL)"
[[ "$DRAFT_CFG" == "$MODEL"/* ]] || die "DRAFT_CFG must be inside MODEL"
SGLANG_ROOT=/opt/sglang; AITER_ROOT=/opt/aiter; PYTHON_BIN=/usr/bin/python3
FLASH_GEMM_CONFIG="$AITER_ROOT/a8w8_bpreshuffle_tuned_gemm_prefill_only.csv"
FLASH_HIPBLASLT_CONFIG="$AITER_ROOT/hipblaslt_bf16_prefill_override.csv"
for path in "$SGLANG_ROOT/python/sglang/srt/configs/deepseek_v4.py" "$AITER_ROOT/aiter" "$FLASH_GEMM_CONFIG" "$FLASH_HIPBLASLT_CONFIG"; do [[ -e "$path" ]] || die "missing required in-image path: $path"; done
if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 0 ]]; then [[ -d "$MODEL" ]] || die "missing model: $MODEL"; [[ -f "$MODEL/config.json" ]] || die "missing config.json in model directory: $MODEL"; [[ "$DSPARK" == 0 || -f "$DRAFT_CFG" ]] || die "missing draft config: $DRAFT_CFG"; fi
export PYTHONPATH="$AITER_ROOT:$SGLANG_ROOT/python"
unset PYTHONNOUSERSITE
export PYTHONDONTWRITEBYTECODE=1 GPU_ARCHS=gfx942
export AITER_JIT_DIR="$AITER_ROOT/aiter/jit" AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE="$FLASH_GEMM_CONFIG" HIPBLASLT_TUNING_OVERRIDE_FILE="$FLASH_HIPBLASLT_CONFIG" AITER_REBUILD=0 AITER_ONLINE_TUNE=0
export HIP_VISIBLE_DEVICES="$DEVS" CUDA_VISIBLE_DEVICES="$DEVS" PYTORCH_ALLOC_CONF=expandable_segments:False PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0 SGLANG_OPT_DEEPGEMM_HC_PRENORM=false SGLANG_OPT_SWIGLU_CLAMP_FUSION=false SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0 SGLANG_AITER_MHC_GFX942=1 SGLANG_OPT_USE_TOPK_V2=1 SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton
export SGLANG_DSV4_VERIFY_AS_DECODE=0 SGLANG_OPT_FP8_WO_A_GEMM=false SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_GFX942_MXFP4_INT4=true AITER_KSPLIT=0 SGLANG_LAZY_NG20=1 SGLANG_LAZY_TAIL_LOOP=1
read -r -a NUMA_ARR <<< "$NUMA_ARGS"; EXTRA_ARGV=(); [[ -z "$EXTRA_ARGS" ]] || read -r -a EXTRA_ARGV <<< "$EXTRA_ARGS"
CMD=("$PYTHON_BIN" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code --tp 2 --disable-radix-cache --disable-overlap-schedule --attention-backend dsv4 --max-running-request "$MAXRUN" --page-size 128 --chunked-prefill-size 16384 --max-prefill-tokens 32768 --mem-fraction-static 0.90 --enable-custom-logit-processor --disable-shared-experts-fusion --tool-call-parser deepseekv4 --reasoning-parser deepseek-v4 --cuda-graph-max-bs-decode "$CGBS" --port "$PORT" --numa-node "${NUMA_ARR[@]}")
if [[ "$DSPARK" == 1 ]]; then CMD+=(--speculative-algorithm DSPARK --speculative-dspark-block-size "$BLOCK_SIZE" --speculative-draft-model-path "$MODEL" --decrypted-draft-config-file "$DRAFT_CFG" --speculative-moe-runner-backend triton); fi
CMD+=("${EXTRA_ARGV[@]}")
if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 1 ]]; then printf '%q ' "${CMD[@]}"; printf '\n'; exit 0; fi
exec "${CMD[@]}"
