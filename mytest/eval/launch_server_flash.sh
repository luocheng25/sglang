#!/usr/bin/env bash
# DeepSeek-V4.1-Flash 服务：8 × MI325X（gfx942），TP8 / EP1，FP4 专家走 FlyDSL exact a16w4。
#
# 用法：[VAR=value ...] ./launch_server_flash.sh [额外的 sglang 参数]
# 查看最终生效的命令和环境变量（不占用 GPU）：SGLANG_LAUNCHER_DRY_RUN=1 ./launch_server_flash.sh
#
# 可覆盖的变量（括号内为默认值）：
#   MODEL (/models/DeepSeek-V4.1-Flash)   HOST (127.0.0.1)   PORT (30000)
#   DEVS (0,1,2,3,4,5,6,7)   NUMA_ARGS ("0 0 0 0 1 1 1 1")，每个 rank 绑定的 NUMA 节点
#   MEMFRAC (0.80)   CONTEXT (auto)   MAXRUN (136)
#   CHUNKED_PREFILL_SIZE (16384)   MAX_PREFILL_TOKENS (16384)
#   RADIX (on) | off            测 cache 命中场景必须 on
#   GRAPH (decode_only) | full | off   full 会同时捕获 prefill graph，当前版本会 abort
#   OVERLAP (1) | 0             0 = 关闭 overlap 调度
#   DSPARK (0) | 1              DSpark 投机解码；BLOCK_SIZE (5)、DRAFT_CFG (${MODEL}/dspark_config.json)
#   PREFILL_CP (0) | 1          prefill context parallel；CP_SIZE (8)、CP_STRATEGY (interleave)
#   EP_SIZE (1)                 EP_SIZE=8 在 gfx942 上不可用（aiter quant_kernels.cu 没有 fp4x2 输出路径）
#   EXTRA_ARGS                  追加给 sglang 的参数
#   PYTHON_BIN                  默认 /opt/venv/bin/python（存在时），否则 python3
# 下面所有 kernel 开关都可以在命令行上用环境变量覆盖，用于 A/B 测试。
#
# 不要改成 SGLANG_DSV4_FP4_DEQUANT=1 + aiter FP8 block-scale MoE：
# 那条路径会丢掉 swiglu_limit，大约每 1000 个 token 出现 1 个乱码 token。
_DSV41_USER_JIT_DIR="${AITER_JIT_DIR:-}"
set -euo pipefail

die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }
require_bool() { [[ "$2" == 0 || "$2" == 1 ]] || die "$1 must be 0 or 1 (got $2)"; }

MODEL="${MODEL:-/models/DeepSeek-V4.1-Flash}"
DRAFT_CFG="${DRAFT_CFG:-${MODEL}/dspark_config.json}"
DEVS="${DEVS:-0,1,2,3,4,5,6,7}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
NUMA_ARGS="${NUMA_ARGS:-0 0 0 0 1 1 1 1}"
MEMFRAC="${MEMFRAC:-0.80}"
CONTEXT="${CONTEXT:-auto}"
MAXRUN="${MAXRUN:-136}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-16384}"
DSPARK="${DSPARK:-0}"
PREFILL_CP="${PREFILL_CP:-0}"
CP_SIZE="${CP_SIZE:-8}"
CP_STRATEGY="${CP_STRATEGY:-interleave}"
EP_SIZE="${EP_SIZE:-1}"
BLOCK_SIZE="${BLOCK_SIZE:-5}"
# DSPARK=1 时草稿模型的 MoE 用 Triton BF16：aiter 路径能跑，但接受长度只有约 2.9（Triton 约 4.45）。
# SPEC_MOE_BACKEND 和 SGLANG_DSV41_DSPARK_TRITON_BF16_MOE 要一起改，只改其中一个服务起不来。
if [[ "$DSPARK" == 1 ]]; then
  SPEC_MOE_BACKEND="${SPEC_MOE_BACKEND:-triton}"
else
  SPEC_MOE_BACKEND="${SPEC_MOE_BACKEND:-aiter}"
fi
GRAPH="${GRAPH:-decode_only}"
RADIX="${RADIX:-on}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SGLANG_LAUNCHER_DRY_RUN="${SGLANG_LAUNCHER_DRY_RUN:-0}"
MXFP4_INT4="${SGLANG_GFX942_MXFP4_INT4:-false}"
require_bool DSPARK "$DSPARK"
require_bool PREFILL_CP "$PREFILL_CP"
require_bool SGLANG_LAUNCHER_DRY_RUN "$SGLANG_LAUNCHER_DRY_RUN"
[[ "$MXFP4_INT4" == true || "$MXFP4_INT4" == false ]] || die "SGLANG_GFX942_MXFP4_INT4 must be true or false (got $MXFP4_INT4)"
[[ "$MODEL" == /* ]] || die "MODEL must be an absolute path to a local model directory (got $MODEL)"
[[ "$DRAFT_CFG" == "$MODEL"/* ]] || die "DRAFT_CFG must be inside MODEL"

# DSV4.1 的 gfx942 融合路径大多在代码里默认打开（sglang/srt/environ.py、
# aiter/ops/flydsl/_dsv41_defaults.py），这里不再导出；需要关闭时在命令行上显式设置，例如
#   SGLANG_GFX942_FUSED_DSV41_RMS=0 ./launch_server_flash.sh
# 下面两个开关描述的是 TP8 布局而不是芯片，所以放在启动脚本里（TP4 不能打开）。
export AITER_GFX942_DSV41_A16WMIX_TP8EP1="${AITER_GFX942_DSV41_A16WMIX_TP8EP1:-1}"
export AITER_GFX942_DSV41_TP8_KSPLIT_COMPILED="${AITER_GFX942_DSV41_TP8_KSPLIT_COMPILED:-1}"

# mytest: roots and interpreter come from mytest/env_dsv41.sh (isolated venv), defaults as in the guide.
SGLANG_ROOT="${SGLANG_ROOT:-/opt/sglang}"
AITER_ROOT="${AITER_ROOT:-/opt/aiter}"
if [[ -z "${PYTHON_BIN:-}" && -n "${VENV:-}" && -x "${VENV}/bin/python" ]]; then
  PYTHON_BIN="${VENV}/bin/python"
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x /opt/venv/bin/python && -f /opt/venv/pyvenv.cfg ]]; then
    PYTHON_BIN=/opt/venv/bin/python
  else
    PYTHON_BIN="$(command -v python3 || true)"
  fi
fi
[[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] || die "missing Python: ${PYTHON_BIN:-<none found>}"
[[ -f "$SGLANG_ROOT/python/sglang/srt/configs/deepseek_v41.py" ]] || die "missing SGLang source in $SGLANG_ROOT"
[[ -d "$AITER_ROOT/aiter" ]] || die "missing AITER source in $AITER_ROOT"
[[ -f "$AITER_ROOT/aiter/configs/model_configs/dsv41_fp4ptpc_a8w8_bpreshuffle_tuned_gemm.csv" ]] || die "missing built-in DSV4.1 A8W8 config"
if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 0 ]]; then
  [[ -d "$MODEL" ]] || die "missing model directory: $MODEL"
  [[ -f "$MODEL/config.json" ]] || die "missing config.json in model directory: $MODEL"
  if [[ "$DSPARK" == 1 ]]; then
    [[ -f "$DRAFT_CFG" ]] || die "missing draft config: $DRAFT_CFG"
  fi
fi

# 清掉可能从其他启动脚本继承来的 aiter 配置；调用方显式指定的 AITER_JIT_DIR 保留
# （/opt 不可写时可以把 JIT 缓存放到别处）。
for name in ${!AITER_CONFIG_@}; do unset "$name"; done
unset SGLANG_SRC AITER_SRC AITER_COMPAT_OVERLAY BEST_CONFIG LOAD_BEST_CONFIG
unset AITER_JIT_DIR AITER_META_DIR AITER_ASM_DIR AITER_TUNED_CONFIGS_JSON
if [[ -n "${_DSV41_USER_JIT_DIR:-}" ]]; then
  export AITER_JIT_DIR="$_DSV41_USER_JIT_DIR"
fi
unset HIPBLASLT_TUNING_OVERRIDE_FILE CK_DIR HIP_KITTENS_DIR

export PYTHONPATH="${EXTRA_PYTHONPATH:+$EXTRA_PYTHONPATH:}$AITER_ROOT:$SGLANG_ROOT/python"
unset PYTHONNOUSERSITE
export PYTHONDONTWRITEBYTECODE=1 GPU_ARCHS=gfx942
export AITER_CONFIG_STAMP=2 AITER_REBUILD=0
export HIP_VISIBLE_DEVICES="$DEVS" CUDA_VISIBLE_DEVICES="$DEVS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export PYTORCH_ALLOC_CONF=expandable_segments:False

# ---- gfx942 kernel 开关 ----------------------------------------------------
export SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=1 SGLANG_MOE_PADDING=1
export AITER_FLYDSL_FORCE_REDUCE=1 AITER_FORCE_A8W4=0
export AITER_GFX942_FP4_LUT_DEQUANT=1
export SGLANG_GFX942_FUSED_DSV41=1
export SGLANG_GFX942_LOWRATIO_INDEX_CACHE=1 SGLANG_GFX942_WOB_STRIDED_QUANT=1
export SGLANG_GFX942_SHARED_ACT_QUANT=1 SGLANG_GFX942_RMSNORM_ROW_STRIDED=1
export SGLANG_GFX942_RMSNORM_PTQ=1
if [[ "$MXFP4_INT4" == true ]]; then
  export AITER_MOE_A16WI4_OPT="${AITER_MOE_A16WI4_OPT:-5}"
fi
# MoE：FlyDSL exact MXFP4 a16w4（会正确处理 swiglu_limit）
export GPTOSS_SWIGLU_MXFP4_BF16_BOUND=0 AITER_FLYDSL_FORCE=1 AITER_KSPLIT=0
export AITER_GFX942_DSV41_DIRECT_MXFP4_REPACK=1
export AITER_GFX942_DSV41_EXACT_MXFP4_A16W4=1
export AITER_GFX942_DSV41_EXACT_MXFP4_A16W4_EP1=0
export AITER_GFX942_DSV41_EP1_LARGEM_SPLITK_BF16=1
export AITER_GFX942_DSV41_EP1_TUNED_FLYDSL=1
# 持久化 gemm2 grid：aiter 默认每 CU 最多 8 个 CTA；改成 32 后 decode 形状的所有 tile
# 一次性发射，成对测试 TP4 +0.9~1.2%、TP8 +0.5~1.7%。
export AITER_GEMM2_CTA_PER_CU="${AITER_GEMM2_CTA_PER_CU:-32}"
# 以下开关只对 gfx942 上的 TP8 / EP1 形状生效
export SGLANG_USE_AITER_MOE_GU_ITLV=0
export AITER_GFX942_REUSE_MOE_TMP=1 AITER_GFX942_MOE_TMP_TOKENS=512
export SGLANG_DSV41_HIP_TORCH_HC_COMBINE=0
export SGLANG_DSV41_HIP_TORCH_MHC="${SGLANG_DSV41_HIP_TORCH_MHC:-0}"
export SGLANG_GFX942_ROUTED_SHARED_ADD=1 SGLANG_DSV41_DISABLE_FUSED_AR_MHC=1
export SGLANG_GFX942_TRITON_BF16_TO_FP32=1 SGLANG_GFX942_TRITON_MHC_POST=0
export SGLANG_GFX942_FUSED_MHC_STATS=1 SGLANG_GFX942_WORKSPACE_TOKENS=512
export SGLANG_GFX942_ENGRAM_GATHER=1 SGLANG_GFX942_ENGRAM_KERNELS=1
export SGLANG_DSV41_TEXT_ONLY=1 SGLANG_GFX942_CPU_ATTN_SINK=1
export SGLANG_GFX942_TRITON_CONTIGUOUS=1 SGLANG_GFX942_TRITON_FLAT_COPY=1
export ROCM_QUICK_REDUCE_QUANTIZATION=NONE SGLANG_GFX942_MXFP4_INT4="$MXFP4_INT4"
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false SGLANG_HACK_FLASHMLA_BACKEND=triton
export SGLANG_DSV41_TORCH_DECODE_INDEXER=0 SGLANG_DSV41_TORCH_PREFILL_INDEXER=0
export SGLANG_DSV41_TRITON_FP4_INDEXER=1 HSA_NO_SCRATCH_RECLAIM=1
# HC mix stats 融合 Triton 路径（上游只对 gfx95 / CUDA 打开）
export SGLANG_GFX942_HC_MIX_STATS="${SGLANG_GFX942_HC_MIX_STATS:-full}"
# MoE tile 表：aiter/configs/a16w4_flydsl_tuned_tiles.csv，自动加载；用 FLYDSL_A16WMIX_TUNED_CSV 换表。

export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_DMABUF_ENABLE=0
export SGLANG_DISABLE_SYMMETRIC_ALLOCATIONS=1
export SGLANG_DSV41_AITER_PREFILL_SCHEDULE_COMPAT=1
export SGLANG_DSV41_DSPARK_SPEC_MOE_CONTEXT="$DSPARK" SGLANG_DSV41_DSPARK_DRAFT_INT4="$DSPARK"
export SGLANG_DSV41_DSPARK_TRITON_BF16_MOE="${SGLANG_DSV41_DSPARK_TRITON_BF16_MOE:-$DSPARK}"
if [[ "$PREFILL_CP" == 1 ]]; then
  export SGLANG_DSV41_HIP_PREFILL_CP=1
else
  unset SGLANG_DSV41_HIP_PREFILL_CP
fi

# ---- sglang 参数 -----------------------------------------------------------
GRAPH_ARGS=()
case "$GRAPH" in
  full) GRAPH_ARGS=(--cuda-graph-backend-decode full --cuda-graph-backend-prefill breakable) ;;
  decode_only) GRAPH_ARGS=(--cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled) ;;
  off) GRAPH_ARGS=(--disable-cuda-graph) ;;
  *) die "GRAPH must be full, decode_only, or off" ;;
esac
RADIX_ARGS=()
case "$RADIX" in off) RADIX_ARGS=(--disable-radix-cache) ;; on) ;; *) die "RADIX must be on or off" ;; esac
CONTEXT_ARGS=()
[[ "$CONTEXT" == auto || -z "$CONTEXT" ]] || CONTEXT_ARGS=(--context-length "$CONTEXT")
SPEC_ARGS=()
if [[ "$DSPARK" == 1 ]]; then
  SPEC_ARGS=(--speculative-algorithm DSPARK --speculative-dspark-block-size "$BLOCK_SIZE" --speculative-draft-model-path "$MODEL" --decrypted-draft-config-file "$DRAFT_CFG" --speculative-moe-runner-backend "$SPEC_MOE_BACKEND")
fi
CP_ARGS=()
if [[ "$PREFILL_CP" == 1 ]]; then
  CP_ARGS=(--enable-prefill-cp --attn-cp-size "$CP_SIZE" --cp-strategy "$CP_STRATEGY")
fi
read -r -a NUMA_ARR <<< "$NUMA_ARGS"
# prefill CP 只由 PREFILL_CP 控制，EXTRA_ARGS 里的相关参数会被丢掉
RAW_EXTRA_ARGV=()
[[ -z "$EXTRA_ARGS" ]] || read -r -a RAW_EXTRA_ARGV <<< "$EXTRA_ARGS"
EXTRA_ARGV=()
for ((i=0; i<${#RAW_EXTRA_ARGV[@]}; i++)); do
  arg=${RAW_EXTRA_ARGV[$i]}
  case "$arg" in
    --enable-prefill-cp|--disable-prefill-cp) ;;
    --attn-cp-size|--cp-strategy) ((i + 1 < ${#RAW_EXTRA_ARGV[@]})) || die "$arg is missing its value"; i=$((i + 1)) ;;
    --attn-cp-size=*|--cp-strategy=*) ;;
    *) EXTRA_ARGV+=("$arg") ;;
  esac
done
OVERLAP_ARGS=(--disable-overlap-schedule)
[[ "${OVERLAP:-1}" != "1" ]] || OVERLAP_ARGS=()

CMD=("$PYTHON_BIN" -m sglang.launch_server
  --model-path "$MODEL" --trust-remote-code --tp 8 --ep-size "$EP_SIZE"
  "${CONTEXT_ARGS[@]}" "${GRAPH_ARGS[@]}" "${RADIX_ARGS[@]}" "${OVERLAP_ARGS[@]}"
  --max-running-requests "$MAXRUN" --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" --max-prefill-tokens "$MAX_PREFILL_TOKENS"
  --mem-fraction-static "$MEMFRAC" --disable-shared-experts-fusion
  --moe-runner-backend auto --reasoning-parser auto --tool-call-parser auto
  "${SPEC_ARGS[@]}" "${CP_ARGS[@]}" --host "$HOST" --port "$PORT" --numa-node "${NUMA_ARR[@]}"
  "${EXTRA_ARGV[@]}" "$@")

if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 1 ]]; then
  DSV41_DSPARK="$DSPARK" DSV41_PREFILL_CP="$PREFILL_CP" DSV41_GRAPH="$GRAPH" \
  "$PYTHON_BIN" - "${CMD[@]}" <<'PY'
import json, os, sys
keys = sorted(k for k in os.environ if k.startswith(("SGLANG_", "AITER_", "FLYDSL_", "NCCL_")) or k in {"HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "PYTHONPATH", "TMPDIR", "HOME", "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLASHINFER_CACHEDIR"})
print(json.dumps({"launcher":"launch_server_flash.sh","topology":"tp8","dspark":int(os.environ["DSV41_DSPARK"]),"prefill_cp":int(os.environ["DSV41_PREFILL_CP"]),"graph":os.environ["DSV41_GRAPH"],"environment":{k:os.environ[k] for k in keys},"argv":sys.argv[1:]}, indent=2, sort_keys=True))
PY
  exit 0
fi
printf '[dsv41-flash-tp8] model=%s devices=%s host=%s port=%s ep=%s dspark=%s prefill_cp=%s graph=%s radix=%s mxfp4_int4=%s\n' \
  "$MODEL" "$DEVS" "$HOST" "$PORT" "$EP_SIZE" "$DSPARK" "$PREFILL_CP" "$GRAPH" "$RADIX" "$MXFP4_INT4"
exec "${CMD[@]}"
