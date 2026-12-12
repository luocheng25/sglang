#!/usr/bin/env bash
# Canonical DeepSeek-V4-Pro TP8 launcher using only in-image code and tuning.
set -euo pipefail
die(){ printf 'FATAL: %s\n' "$*" >&2; exit 2; }
DSPARK="${DSPARK:-1}"; [[ "$DSPARK" == 0 || "$DSPARK" == 1 ]] || die "DSPARK must be 0 or 1"
DEVS="${DEVS:-0,1,2,3,4,5,6,7}"; PORT="${PORT:-8040}"; NUMA_ARGS="${NUMA_ARGS:-0 0 0 0 1 1 1 1}"
BLOCK_SIZE="${BLOCK_SIZE:-5}"; CGBS="${CGBS:-128}"; MAXRUN="${MAXRUN:-128}"; MEMFRAC="${MEMFRAC:-0.90}"; SWAEVICT="${SWAEVICT:-1}"; SWARATIO="${SWARATIO:-}"
MODEL="${MODEL:-/models/DeepSeek-V4-Pro-0813-PTPC}"; DRAFT_CFG="${DRAFT_CFG:-${MODEL}/draft_config.json}"
EXTRA_ARGS="${EXTRA_ARGS:-}"; SGLANG_LAUNCHER_DRY_RUN="${SGLANG_LAUNCHER_DRY_RUN:-0}"
[[ "$MODEL" == /* ]] || die "MODEL must be an absolute path to a local model directory (got $MODEL)"
[[ "$DRAFT_CFG" == "$MODEL"/* ]] || die "DRAFT_CFG must be inside MODEL"
SGLANG_ROOT=/opt/sglang; AITER_ROOT=/opt/aiter; PYTHON_BIN=/usr/bin/python3
PRO_GEMM_CONFIG="$AITER_ROOT/pro_a8w8_bpreshuffle_tuned_gemm.csv"; PRO_HIPBLASLT_CONFIG="$AITER_ROOT/pro_hipblaslt_override.csv"; PRO_BLOCKSCALE_CONFIG="$AITER_ROOT/blockscale_pro_tuned_configs.json"
for path in "$SGLANG_ROOT/python/sglang/srt/configs/deepseek_v4.py" "$AITER_ROOT/aiter" "$PRO_GEMM_CONFIG" "$PRO_HIPBLASLT_CONFIG" "$PRO_BLOCKSCALE_CONFIG"; do [[ -e "$path" ]] || die "missing required in-image path: $path"; done
if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 0 ]]; then [[ -d "$MODEL" ]] || die "missing model: $MODEL"; [[ -f "$MODEL/config.json" ]] || die "missing config.json in model directory: $MODEL"; [[ "$DSPARK" == 0 || -f "$DRAFT_CFG" ]] || die "missing draft config: $DRAFT_CFG"; fi
export PYTHONPATH="$AITER_ROOT:$SGLANG_ROOT/python"
unset PYTHONNOUSERSITE
export PYTHONDONTWRITEBYTECODE=1 GPU_ARCHS=gfx942
export AITER_JIT_DIR="$AITER_ROOT/aiter/jit" AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE="$PRO_GEMM_CONFIG" HIPBLASLT_TUNING_OVERRIDE_FILE="$PRO_HIPBLASLT_CONFIG" AITER_TUNED_CONFIGS_JSON="$PRO_BLOCKSCALE_CONFIG" AITER_REBUILD=0 AITER_ONLINE_TUNE=0
export HIP_VISIBLE_DEVICES="$DEVS" CUDA_VISIBLE_DEVICES="$DEVS" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False PYTORCH_ALLOC_CONF=expandable_segments:False
export SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0 SGLANG_OPT_DEEPGEMM_HC_PRENORM=false SGLANG_OPT_SWIGLU_CLAMP_FUSION=false SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=1 SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0 SGLANG_AITER_MHC_GFX942=1 SGLANG_OPT_USE_TOPK_V2=1 SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton
export SGLANG_OPT_FP8_WO_A_GEMM=false SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_GFX942_MXFP4_INT4=true AITER_KSPLIT=0 SGLANG_LAZY_NG20=1 SGLANG_LAZY_TAIL_LOOP=1
if [[ "$DSPARK" == 1 ]]; then export SGLANG_DSV4_VERIFY_AS_DECODE=0; else unset SGLANG_DSV4_VERIFY_AS_DECODE; fi
[[ -z "$SWAEVICT" || "$SWAEVICT" == 0 ]] || export SGLANG_SWA_EVICTION_INTERVAL="$SWAEVICT"
SWARATIO_ARGS=(); [[ -z "$SWARATIO" ]] || SWARATIO_ARGS=(--swa-full-tokens-ratio "$SWARATIO")
read -r -a NUMA_ARR <<< "$NUMA_ARGS"; EXTRA_ARGV=(); [[ -z "$EXTRA_ARGS" ]] || read -r -a EXTRA_ARGV <<< "$EXTRA_ARGS"
CMD=("$PYTHON_BIN" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code --tp 8 --enable-custom-logit-processor --disable-radix-cache --disable-overlap-schedule --attention-backend dsv4 --max-running-request "$MAXRUN" --page-size 128 --chunked-prefill-size 16384 --max-prefill-tokens 32768 --mem-fraction-static "$MEMFRAC" --disable-shared-experts-fusion --tool-call-parser deepseekv4 --reasoning-parser deepseek-v4 --cuda-graph-max-bs-decode "$CGBS" --port "$PORT" --numa-node "${NUMA_ARR[@]}" "${SWARATIO_ARGS[@]}")
if [[ "$DSPARK" == 1 ]]; then CMD+=(--speculative-algorithm DSPARK --speculative-dspark-block-size "$BLOCK_SIZE" --speculative-draft-model-path "$MODEL" --decrypted-draft-config-file "$DRAFT_CFG" --speculative-moe-runner-backend triton); fi
CMD+=("${EXTRA_ARGV[@]}")
if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 1 ]]; then printf '%q ' "${CMD[@]}"; printf '\n'; exit 0; fi
exec "${CMD[@]}"
