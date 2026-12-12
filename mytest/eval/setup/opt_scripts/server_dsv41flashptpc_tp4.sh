#!/usr/bin/env bash
_DSV41_USER_JIT_DIR="${AITER_JIT_DIR:-}"
# DeepSeek-V4.1-Flash FP4PTPC on gfx942: SGLang TP4 / EP1 launcher (4 GPUs).
# Defaults are the validated serving configuration; every setting is an
# overridable environment variable. See --help.
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  cat <<'HELP'
Usage: [VAR=value ...] bash /opt/scripts/server_dsv41flashptpc_tp4.sh [extra sglang args]

Defaults: DSPARK=0 PREFILL_CP=0 GRAPH=decode_only RADIX=off OVERLAP=1
  PORT=8040 DEVS=0,1,2,3 NUMA_ARGS="1 1 1 1" MEMFRAC=0.89
  CONTEXT=auto MAXRUN=136 CHUNKED_PREFILL_SIZE=16384 MAX_PREFILL_TOKENS=16384
  MODEL=/models/DeepSeek-V4.1-Flash

GRAPH: decode_only (default, validated) | full | off.
  GRAPH=full also captures prefill graphs; that path aborts on this build.
RADIX: off | on.   OVERLAP: 1 (default) | 0 to disable the overlap scheduler.
SWA_PREFIX_TAILS: --swa-prefix-tails added when DSPARK=1 and RADIX=on (default 136; 'auto' keeps sglang's own 4 x MAXRUN).
EXTRA_ARGS: extra sglang arguments, appended verbatim.

Tuned MoE tile table: shipped in
aiter/configs/a16w4_flydsl_tuned_tiles.csv and used automatically. Required --
the compiler's own tile choice is a known slow one on these shapes.
  FLYDSL_A16WMIX_TUNED_CSV  use a different table instead

Kernel switches: roughly thirty gfx942 switches are enabled by default, each as
${VAR:-value} so any one can be overridden for an A/B.

Measured and unsupported on this build:
  (none)

Optional modes, off by default (not part of the default configuration):
  DSPARK=1     speculative decoding
  PREFILL_CP=1 prefill context parallel

SGLANG_LAUNCHER_DRY_RUN=1 prints the resolved command and environment as JSON
without touching a GPU.
HELP
  exit 0
fi

die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }
require_bool() { [[ "$2" == 0 || "$2" == 1 ]] || die "$1 must be 0 or 1 (got $2)"; }

DSPARK="${DSPARK:-0}"
require_bool DSPARK "$DSPARK"
MODEL="${MODEL:-/models/DeepSeek-V4.1-Flash}"
DRAFT_CFG="${DRAFT_CFG:-${MODEL}/dspark_config.json}"
DEVS="${DEVS:-0,1,2,3}"
PORT="${PORT:-8040}"
NUMA_ARGS="${NUMA_ARGS:-1 1 1 1}"
if [[ ${MEMFRAC+x} == x ]]; then
  MEMFRAC_SOURCE=explicit
else
  if [[ "$DSPARK" == 1 ]]; then
    MEMFRAC=0.90
  else
    MEMFRAC=0.89
  fi
  MEMFRAC_SOURCE="default_for_dspark_${DSPARK}"
fi
CONTEXT="${CONTEXT:-auto}"
MAXRUN="${MAXRUN:-136}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-16384}"
PREFILL_CP="${PREFILL_CP:-0}"
CP_SIZE="${CP_SIZE:-4}"
CP_STRATEGY="${CP_STRATEGY:-interleave}"
BLOCK_SIZE="${BLOCK_SIZE:-5}"
# The validated DSPARK=1 configuration is the Triton draft MoE in BF16: the
# packed-int4 draft runs, but its accept_length is ~2.9 against ~4.45 here, so
# an aiter default turns "DSPARK=1" into a silently worse server. Both switches
# have to move together -- triton alone fails to start. Still overridable.
if [[ "$DSPARK" == 1 ]]; then
  SPEC_MOE_BACKEND="${SPEC_MOE_BACKEND:-triton}"
else
  SPEC_MOE_BACKEND="${SPEC_MOE_BACKEND:-aiter}"
fi
GRAPH="${GRAPH:-decode_only}"
RADIX="${RADIX:-off}"
SWA_PREFIX_TAILS="${SWA_PREFIX_TAILS:-136}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SGLANG_LAUNCHER_DRY_RUN="${SGLANG_LAUNCHER_DRY_RUN:-0}"
MXFP4_INT4="${SGLANG_GFX942_MXFP4_INT4:-false}"
require_bool PREFILL_CP "$PREFILL_CP"
require_bool SGLANG_LAUNCHER_DRY_RUN "$SGLANG_LAUNCHER_DRY_RUN"
[[ "$MXFP4_INT4" == true || "$MXFP4_INT4" == false ]] || die "SGLANG_GFX942_MXFP4_INT4 must be true or false (got $MXFP4_INT4)"
[[ "$SWA_PREFIX_TAILS" == auto || "$SWA_PREFIX_TAILS" =~ ^[1-9][0-9]*$ ]] || die "SWA_PREFIX_TAILS must be a positive integer or auto (got $SWA_PREFIX_TAILS)"
[[ "$MODEL" == /* ]] || die "MODEL must be an absolute path to a local model directory (got $MODEL)"
[[ "$DRAFT_CFG" == "$MODEL"/* ]] || die "DRAFT_CFG must be inside MODEL"

# The DeepSeek-V4.1 gfx942 fused paths and their tuned values default on in the
# code itself -- sglang/srt/environ.py declares them with a gfx942 predicate, and
# aiter/ops/flydsl/_dsv41_defaults.py does the same for the AITER_* ones -- so
# this script no longer exports them. An explicit setting still wins, which is
# how one is turned off for an A/B:
#   SGLANG_GFX942_FUSED_DSV41_RMS=0 bash $0

SGLANG_ROOT=/opt/sglang
AITER_ROOT=/opt/aiter
# Python: /opt/venv/bin/python if that venv exists, otherwise python3 on PATH.
# Set PYTHON_BIN to override.
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x /opt/venv/bin/python && -f /opt/venv/pyvenv.cfg ]]; then
    PYTHON_BIN=/opt/venv/bin/python
  else
    PYTHON_BIN="$(command -v python3 || true)"
  fi
fi
[[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] || die "missing Python: ${PYTHON_BIN:-<none found>}"
[[ -f "$SGLANG_ROOT/python/sglang/srt/configs/deepseek_v41.py" ]] || die "missing canonical SGLang source"
[[ -d "$AITER_ROOT/aiter" ]] || die "missing canonical AITER source"
[[ -f "$AITER_ROOT/aiter/configs/model_configs/dsv41_fp4ptpc_a8w8_bpreshuffle_tuned_gemm.csv" ]] || die "missing built-in DSV4.1 A8W8 config"
if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 0 ]]; then
  [[ -d "$MODEL" ]] || die "missing model directory: $MODEL"
  [[ -f "$MODEL/config.json" ]] || die "missing config.json in model directory: $MODEL"
  if [[ "$DSPARK" == 1 ]]; then
    [[ -f "$DRAFT_CFG" ]] || die "missing draft config: $DRAFT_CFG"
  fi
fi

for name in ${!AITER_CONFIG_@}; do unset "$name"; done
unset SGLANG_SRC AITER_SRC AITER_COMPAT_OVERLAY BEST_CONFIG LOAD_BEST_CONFIG
unset AITER_JIT_DIR AITER_META_DIR AITER_ASM_DIR AITER_TUNED_CONFIGS_JSON
# The scrub above drops aiter config inherited from the dsv4flash/dsv4pro
# launchers. A JIT dir the caller asked for is a deliberate choice, not
# inherited noise: keep it, so a deployment without write access to /opt can
# place the cache somewhere writable.
if [[ -n "${_DSV41_USER_JIT_DIR:-}" ]]; then
  export AITER_JIT_DIR="$_DSV41_USER_JIT_DIR"
fi
unset HIPBLASLT_TUNING_OVERRIDE_FILE CK_DIR HIP_KITTENS_DIR

export PYTHONPATH="$AITER_ROOT:$SGLANG_ROOT/python"
unset PYTHONNOUSERSITE
export PYTHONDONTWRITEBYTECODE=1 GPU_ARCHS=gfx942
export AITER_CONFIG_STAMP=2 AITER_REBUILD=0
export HIP_VISIBLE_DEVICES="$DEVS" CUDA_VISIBLE_DEVICES="$DEVS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export PYTORCH_ALLOC_CONF=expandable_segments:False
export SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=1 SGLANG_MOE_PADDING=1
export AITER_FLYDSL_FORCE_REDUCE=1 AITER_FORCE_A8W4=0
export AITER_GFX942_FP4_LUT_DEQUANT=1
export SGLANG_GFX942_FUSED_DSV41=1
export SGLANG_GFX942_LOWRATIO_INDEX_CACHE=1 SGLANG_GFX942_WOB_STRIDED_QUANT=1
export SGLANG_GFX942_SHARED_ACT_QUANT=1 SGLANG_GFX942_RMSNORM_ROW_STRIDED=1
export SGLANG_GFX942_RMSNORM_PTQ=1
# Fused RMSNorm of the gfx942 fused-DSv4.1 family.
if [[ "$MXFP4_INT4" == true ]]; then
  export AITER_MOE_A16WI4_OPT="${AITER_MOE_A16WI4_OPT:-5}"
fi
export GPTOSS_SWIGLU_MXFP4_BF16_BOUND=0 AITER_FLYDSL_FORCE=1 AITER_KSPLIT=0
export AITER_GFX942_DSV41_DIRECT_MXFP4_REPACK=1
export AITER_GFX942_DSV41_EXACT_MXFP4_A16W4=1
export AITER_GFX942_DSV41_EXACT_MXFP4_A16W4_EP1=0
export AITER_GFX942_DSV41_EP1_LARGEM_SPLITK_BF16=1
export AITER_GFX942_DSV41_EP1_TUNED_FLYDSL=1
# Stage-2 MoE tile_n. aiter's fp8 override hard-codes 128, swept at
# 3584/384/896 topk16; at this model's 5120/640/384 topk6, 256 is ~1% faster
# at bs 64/128/136. N-partitioning only, so the result is bitwise identical.
export AITER_FP8_OVR_S2_TILE_N="${AITER_FP8_OVR_S2_TILE_N:-256}"
# ...but only from 32 tokens up. At 1 token the MoE touches ~6 experts, so the
# wider tile halves an already-thin grid (120 CTAs vs 240, against 80 CUs):
# paired A/B puts tile_n=128 ahead by 17.7%% at bs=1 and 2.3-2.9%% at bs 2-16,
# level at 32, behind by ~1%% from 64 up.
export AITER_FP8_OVR_S2_TILE_N_MIN_TOKENS="${AITER_FP8_OVR_S2_TILE_N_MIN_TOKENS:-32}"
# Persistent gemm2 grid. aiter caps it at 8 CTAs/CU, which leaves the kernel at
# 2560 waves and 1.63 TB/s while gemm1 runs 17280 waves at 2.16. At 32 the cap
# stops binding for decode shapes and all work-tiles launch at once: +0.9-1.2%
# on TP4 and +0.5-1.7% on TP8, measured paired.
export AITER_GEMM2_CTA_PER_CU="${AITER_GEMM2_CTA_PER_CU:-32}"
export SGLANG_USE_AITER_MOE_GU_ITLV=0
export AITER_GFX942_REUSE_MOE_TMP=1 AITER_GFX942_MOE_TMP_TOKENS=512
export SGLANG_DSV41_HIP_TORCH_HC_COMBINE=0
export SGLANG_DSV41_HIP_TORCH_MHC="${SGLANG_DSV41_HIP_TORCH_MHC:-0}"
# the in-code default is also 128, but the export is required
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
# Tuned MoE tile table ships in aiter/configs/a16w4_flydsl_tuned_tiles.csv
# and is picked up automatically; set FLYDSL_A16WMIX_TUNED_CSV to override.
# gfx942 opt-ins for two fused Triton paths that upstream gates to gfx95/CUDA.
export SGLANG_GFX942_HC_MIX_STATS="${SGLANG_GFX942_HC_MIX_STATS:-full}"
# split-K diagnosis independently and measured it on gfx942. Its decode
# Reuse the layernorm per-token quant in the fp8 MoE stage 1.

# ---------------------------------------------------------------------------
# prefill attention                                             (TTFT -75 ms)
# hidden-channel boundary                                 (-0.64 / -0.08 ms)
# rope / index                                     (-0.21 / -0.12 / -0.07 ms)
# low-ratio compress, indexer head weights, router          (-0.35 / -0.32 ms)
# mHC sinkhorn hosted in the norm kernel, rows <= 64             (-0.30 ms)
# decode GEMV for the shared down projection, K=576              (-0.25 ms)
# wo_a absorb matmul via Triton.
# small MoE sort; slower than aiter from about 16 rows            (-0.21 ms)
# aiter a16wmix sort / buffer zeroing                             (-0.11 ms)

# Loop guards: mask the token that would extend a degenerate tail. Never truncates.
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_DMABUF_ENABLE=0
export SGLANG_DISABLE_SYMMETRIC_ALLOCATIONS=1
export SGLANG_DSV41_AITER_PREFILL_SCHEDULE_COMPAT=1
export SGLANG_DSV41_DSPARK_SPEC_MOE_CONTEXT="$DSPARK" SGLANG_DSV41_DSPARK_DRAFT_INT4="$DSPARK"
# Draft MoE on Triton in BF16. Overridable like every other switch here:
# it was pinned to 0, which silently discarded a caller-supplied value.
export SGLANG_DSV41_DSPARK_TRITON_BF16_MOE="${SGLANG_DSV41_DSPARK_TRITON_BF16_MOE:-$DSPARK}"
if [[ "$PREFILL_CP" == 1 ]]; then
  export SGLANG_DSV41_HIP_PREFILL_CP=1
else
  unset SGLANG_DSV41_HIP_PREFILL_CP
fi

GRAPH_ARGS=()
case "$GRAPH" in
  full) GRAPH_ARGS=(--cuda-graph-backend-decode full --cuda-graph-backend-prefill breakable) ;;
  decode_only) GRAPH_ARGS=(--cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled) ;;
  off) GRAPH_ARGS=(--disable-cuda-graph) ;;
  *) die "GRAPH must be full, decode_only, or off" ;;
esac
RADIX_ARGS=()
case "$RADIX" in off) RADIX_ARGS=(--disable-radix-cache) ;; on) ;; *) die "RADIX must be on or off" ;; esac
SWA_ARGS=()
if [[ "$RADIX" == on && "$DSPARK" == 1 && "$SWA_PREFIX_TAILS" != auto && " $EXTRA_ARGS $* " != *" --swa-prefix-tails"* ]]; then
  SWA_ARGS=(--swa-prefix-tails "$SWA_PREFIX_TAILS")
fi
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
# prefill-CP flags are controlled only by PREFILL_CP; drop them from EXTRA_ARGS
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

# The overlap scheduler hides CPU scheduling behind GPU work; sglang leaves it
# on by default and this launcher used to force it off unconditionally.
OVERLAP_ARGS=(--disable-overlap-schedule)
[[ "${OVERLAP:-1}" != "1" ]] || OVERLAP_ARGS=()

CMD=("$PYTHON_BIN" -m sglang.launch_server
  --model-path "$MODEL" --trust-remote-code --tp 4 --ep-size "${EPSIZE:-1}"
  "${CONTEXT_ARGS[@]}" "${GRAPH_ARGS[@]}" "${RADIX_ARGS[@]}" "${SWA_ARGS[@]}" "${OVERLAP_ARGS[@]}"
  --max-running-requests "$MAXRUN" --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" --max-prefill-tokens "$MAX_PREFILL_TOKENS"
  --mem-fraction-static "$MEMFRAC" --disable-shared-experts-fusion
  --moe-runner-backend auto --reasoning-parser auto --tool-call-parser auto
  "${SPEC_ARGS[@]}" "${CP_ARGS[@]}" --host 0.0.0.0 --port "$PORT" --numa-node "${NUMA_ARR[@]}"
  "${EXTRA_ARGV[@]}" "$@")

if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 1 ]]; then
  DSV41_DSPARK="$DSPARK" DSV41_MEMFRAC="$MEMFRAC" DSV41_MEMFRAC_SOURCE="$MEMFRAC_SOURCE" \
  DSV41_PREFILL_CP="$PREFILL_CP" DSV41_GRAPH="$GRAPH" \
  "$PYTHON_BIN" - "${CMD[@]}" <<'PY'
import json, os, sys
keys = sorted(k for k in os.environ if k.startswith(("SGLANG_", "AITER_", "FLYDSL_", "NCCL_")) or k in {"HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "PYTHONPATH", "TMPDIR", "HOME", "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLASHINFER_CACHEDIR"})
print(json.dumps({"launcher":"server_dsv41flashptpc_tp4.sh","topology":"tp4","dspark":int(os.environ["DSV41_DSPARK"]),"memfrac":os.environ["DSV41_MEMFRAC"],"memfrac_source":os.environ["DSV41_MEMFRAC_SOURCE"],"prefill_cp":int(os.environ["DSV41_PREFILL_CP"]),"graph":os.environ["DSV41_GRAPH"],"environment":{k:os.environ[k] for k in keys},"argv":sys.argv[1:]}, indent=2, sort_keys=True))
PY
  exit 0
fi
printf '[dsv41-tp4] model=%s devices=%s port=%s dspark=%s memfrac=%s memfrac_source=%s prefill_cp=%s graph=%s mxfp4_int4=%s a16wi4_opt=%s a16wmix=%s a16wmix_fp8=%s a16wmix_fp8_s2=%s hip_torch_mhc=%s fp8_mqa_indexer=%s decode_indexer_block_l=%s swa_prefix_tails=%s\n' "$MODEL" "$DEVS" "$PORT" "$DSPARK" "$MEMFRAC" "$MEMFRAC_SOURCE" "$PREFILL_CP" "$GRAPH" "$MXFP4_INT4" "${AITER_MOE_A16WI4_OPT:-code-default}" "${AITER_GFX942_DSV41_A16WMIX:-code-default}" "${AITER_A16WMIX_FP8:-code-default}" "${AITER_A16WMIX_FP8_S2:-code-default}" "$SGLANG_DSV41_HIP_TORCH_MHC" "${SGLANG_DSV41_FP8_MQA_INDEXER:-code-default}" "${SGLANG_DSV41_DECODE_INDEXER_BLOCK_L:-code-default}" "${SWA_ARGS[1]:-none}"
exec "${CMD[@]}"
