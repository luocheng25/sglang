#!/usr/bin/env bash
# DeepSeek-V4.1-Flash, one 4-GPU instance of scheme C on gfx942 (MI325X):
#   prefill split by token (CP4, interleave: each rank runs all 64 heads on its share of the extend, the KV reaches
#   every rank, so every rank holds the whole KV cache); decode split by head over the same 4 ranks
#   (--enable-cp-decode-attn-tp, DECODE_ATTN_TP=1; 0 runs the whole decode batch on all 64 heads on every rank);
#   MoE on aiter MegaMoE behind --moe-a2a-backend megamoe (python/sglang/srt/layers/moe/mega_moe_gfx942.py):
#     MOE=tp  MegaMoeTPGfx942 (ag_rs, every expert on every rank at I/4, --ep-size 1, shared expert inside)
#     MOE=ep  MegaMoEGfx942 (EP4, 96 experts per rank at the full I, shared expert beside it)
#     MOE=base the guide's MoE (FlyDSL exact a16w4, TP4 / EP1, no a2a backend): control group for MegaMoE
# Two of these (GPUs 0-3, 4-7) behind a router make the 2x4 deployment (mytest/launch_2x4_c.sh).
# The serving settings and kernel switches follow evaluation/launch_server_flash.sh (the guide's TP8 / EP1 server);
# only its TP8-layout switches are left out (AITER_GFX942_DSV41_A16WMIX_TP8EP1 / TP8_KSPLIT_COMPILED: TP4 must not
# set them).
#
# Usage: [VAR=value ...] mytest/launch_server_c.sh [extra sglang args]
#   MOE (tp) | ep | base   DEVS (0,1,2,3)   PORT (30001)   NUMA (0)   HOST (127.0.0.1)
#   MEMFRAC (0.80)   MAXRUN (136)   CHUNKED_PREFILL_SIZE (16384)   MAX_PREFILL_TOKENS (16384)
#   CP (1) | 0             0: plain TP4 attention (no prefill CP), the MoE unchanged
#   SWA_REPLAY (1) | 0     with CP: --enable-decoder-swa-bounded-replay (the late layers of an extend run only each
#                          request's last 128 tokens; sglang's default for the guide's TP8, off under CP without it)
#   DECODE_ATTN_TP (1) | 0 1: decode attention head-split over the CP group (--enable-cp-decode-attn-tp); 0: every
#                          rank runs the whole decode batch on all 64 heads (attention weights replicated)
#   RADIX (on) | off   GRAPH (decode_only) | off   OVERLAP (1) | 0
#   MEGA_LOCAL_TOKENS (8192)  rows one rank passes to one MegaMoE call (SGLANG_GFX942_MEGA_MOE_MAX_LOCAL_TOKENS)
#   MEGA_TP_DECODE_AR (1) | 0  MOE=tp: decode's replicated rows on the comm_mode "ar" layer instead of ag_rs + AG
#   MEGA_TP_STREAM_HSPLIT (1) | 0  MOE=tp: the stream-tier H-split of M_r 256-864 (aiter M16; no memory of its own
#                          from M17: it reads the prefill H-split's w2h)
#   MEGA_TP_W2H_ONLY (1) | 0  MOE=tp: both layer instances w2h_only (aiter M20-M24): ~0.6 GB less per layer per rank,
#                          per-instance KV pool 21.1M -> 36.2M tokens; end to end on par with the default construction
#                          (0; group medians within 0.3%, REPORT_scheme_c_mi325x.md section 4)
#   SGLANG_LAUNCHER_DRY_RUN=1 prints the command and environment without starting the server.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }

# shellcheck disable=SC1091
. "$HERE/env_dsv41.sh"
MOE="${MOE:-tp}"
DEVS="${DEVS:-0,1,2,3}"
PORT="${PORT:-30001}"
NUMA="${NUMA:-0}"
HOST="${HOST:-127.0.0.1}"
MEMFRAC="${MEMFRAC:-0.80}"
MAXRUN="${MAXRUN:-136}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-16384}"
CP="${CP:-1}"
RADIX="${RADIX:-on}"
GRAPH="${GRAPH:-decode_only}"
MEGA_LOCAL_TOKENS="${MEGA_LOCAL_TOKENS:-8192}"
case "$MOE" in tp | base) EP_SIZE=1 ;; ep) EP_SIZE=4 ;; *) die "MOE must be tp, ep or base (got $MOE)" ;; esac
[[ "$CP" == 0 || "$CP" == 1 ]] || die "CP must be 0 or 1"
[[ -f "$MODEL/config.json" || "${SGLANG_LAUNCHER_DRY_RUN:-0}" == 1 ]] || die "missing model: $MODEL"
# Only the kernel tree (and MORI) the chosen MoE loads: MegaMoE TP needs neither the EP tree nor MORI.
case "$MOE" in
  tp) NEED=("$SGLANG_MEGA_TP_AITER_SRC") ;;
  ep) NEED=("$SGLANG_MEGA_EP_AITER_SRC" "$MORI_PYTHON") ;;
  *) NEED=() ;;
esac
for d in ${NEED[@]+"${NEED[@]}"}; do
  [[ -d "$d" ]] || die "missing $d (see the setup notes at the top of env_dsv41.sh)"
done

export PYTHONPATH="$PYTHONPATH:$MORI_PYTHON"
export HIP_VISIBLE_DEVICES="$DEVS" CUDA_VISIBLE_DEVICES="$DEVS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False PYTORCH_ALLOC_CONF=expandable_segments:False
export PYTHONDONTWRITEBYTECODE=1 AITER_CONFIG_STAMP=2 AITER_REBUILD=0

# ---- the guide's gfx942 kernel switches (evaluation/launch_server_flash.sh) ----------------------------------------
export SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=1 SGLANG_MOE_PADDING=1
export AITER_FLYDSL_FORCE_REDUCE=1 AITER_FORCE_A8W4=0 AITER_GFX942_FP4_LUT_DEQUANT=1
export SGLANG_GFX942_FUSED_DSV41=1
export SGLANG_GFX942_LOWRATIO_INDEX_CACHE=1 SGLANG_GFX942_WOB_STRIDED_QUANT=1
export SGLANG_GFX942_SHARED_ACT_QUANT=1 SGLANG_GFX942_RMSNORM_ROW_STRIDED=1 SGLANG_GFX942_RMSNORM_PTQ=1
export GPTOSS_SWIGLU_MXFP4_BF16_BOUND=0 AITER_FLYDSL_FORCE=1 AITER_KSPLIT=0
export AITER_GFX942_DSV41_DIRECT_MXFP4_REPACK=1 AITER_GFX942_DSV41_EXACT_MXFP4_A16W4=1
export AITER_GFX942_DSV41_EXACT_MXFP4_A16W4_EP1=0 AITER_GFX942_DSV41_EP1_LARGEM_SPLITK_BF16=1
export AITER_GFX942_DSV41_EP1_TUNED_FLYDSL=1 AITER_GEMM2_CTA_PER_CU="${AITER_GEMM2_CTA_PER_CU:-32}"
export SGLANG_USE_AITER_MOE_GU_ITLV=0 AITER_GFX942_REUSE_MOE_TMP=1 AITER_GFX942_MOE_TMP_TOKENS=512
export SGLANG_DSV41_HIP_TORCH_HC_COMBINE=0 SGLANG_DSV41_HIP_TORCH_MHC="${SGLANG_DSV41_HIP_TORCH_MHC:-0}"
export SGLANG_GFX942_ROUTED_SHARED_ADD=1 SGLANG_DSV41_DISABLE_FUSED_AR_MHC=1
export SGLANG_GFX942_TRITON_BF16_TO_FP32=1 SGLANG_GFX942_TRITON_MHC_POST=0
export SGLANG_GFX942_FUSED_MHC_STATS=1 SGLANG_GFX942_WORKSPACE_TOKENS=512
export SGLANG_GFX942_ENGRAM_GATHER=1 SGLANG_GFX942_ENGRAM_KERNELS=1
export SGLANG_DSV41_TEXT_ONLY=1 SGLANG_GFX942_CPU_ATTN_SINK=1
export SGLANG_GFX942_TRITON_CONTIGUOUS=1 SGLANG_GFX942_TRITON_FLAT_COPY=1
export ROCM_QUICK_REDUCE_QUANTIZATION=NONE SGLANG_GFX942_MXFP4_INT4=false
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false SGLANG_HACK_FLASHMLA_BACKEND=triton
export SGLANG_DSV41_TORCH_DECODE_INDEXER=0 SGLANG_DSV41_TORCH_PREFILL_INDEXER=0
export SGLANG_DSV41_TRITON_FP4_INDEXER=1 HSA_NO_SCRATCH_RECLAIM=1
export SGLANG_GFX942_HC_MIX_STATS="${SGLANG_GFX942_HC_MIX_STATS:-full}"
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_DMABUF_ENABLE=0
export SGLANG_DISABLE_SYMMETRIC_ALLOCATIONS=1 SGLANG_DSV41_AITER_PREFILL_SCHEDULE_COMPAT=1
export SGLANG_DSV41_DSPARK_SPEC_MOE_CONTEXT=0 SGLANG_DSV41_DSPARK_DRAFT_INT4=0 SGLANG_DSV41_DSPARK_TRITON_BF16_MOE=0

# ---- scheme C ------------------------------------------------------------------------------------------------------
MOE_ARGS=()
if [[ "$MOE" != base ]]; then
  export SGLANG_AMD_USE_FLYDSL_MEGA_MOE=1 SGLANG_GFX942_MEGA_MOE="$MOE"
  # tp: replicated decode rows on the layer's comm_mode "ar" instance (MEGA_TP_DECODE_AR=0: split into ag_rs + AG)
  export SGLANG_GFX942_MEGA_TP_DECODE_AR="${MEGA_TP_DECODE_AR:-1}"
  # tp: the stream-tier H-split (TUNE's dp_stream_hsplit, M_r 256-864) on: from aiter M17 it reads the prefill
  # H-split's w2h (before, its own w2 copy cost ~25 GB per rank of KV pool); MEGA_TP_STREAM_HSPLIT=0: off
  export SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT="${MEGA_TP_STREAM_HSPLIT:-1}"
  # tp: both instances w2h_only by default (no TP-layout w2: ~23 GB more KV pool per rank, same speed);
  # MEGA_TP_W2H_ONLY=0: the default construction
  export SGLANG_GFX942_MEGA_TP_W2H_ONLY="${MEGA_TP_W2H_ONLY:-1}"
  export SGLANG_GFX942_MEGA_MOE_MAX_LOCAL_TOKENS="$MEGA_LOCAL_TOKENS"
  export MORI_SHMEM_HEAP_SIZE="${MORI_SHMEM_HEAP_SIZE:-16G}"
  MOE_ARGS=(--moe-a2a-backend megamoe)
else
  unset SGLANG_AMD_USE_FLYDSL_MEGA_MOE SGLANG_GFX942_MEGA_MOE
fi
CP_ARGS=()
if [[ "$CP" == 1 ]]; then
  export SGLANG_DSV41_HIP_PREFILL_CP=1
  CP_ARGS=(--enable-prefill-cp --attn-cp-size 4 --cp-strategy interleave)
  [[ "${DECODE_ATTN_TP:-1}" == 1 ]] && CP_ARGS+=(--enable-cp-decode-attn-tp)
  # Decoder SWA bounded replay (late layers over each request's last 128 tokens of an extend): sglang turns it on by
  # itself only without CP (the guide's TP8 runs with it); under CP it needs the flag (CP tail gate, on by default).
  [[ "${SWA_REPLAY:-1}" == 1 ]] && CP_ARGS+=(--enable-decoder-swa-bounded-replay)
else
  unset SGLANG_DSV41_HIP_PREFILL_CP
fi
GRAPH_ARGS=()
case "$GRAPH" in
  decode_only) GRAPH_ARGS=(--cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled) ;;
  off) GRAPH_ARGS=(--disable-cuda-graph) ;;
  *) die "GRAPH must be decode_only or off" ;;
esac
RADIX_ARGS=()
case "$RADIX" in off) RADIX_ARGS=(--disable-radix-cache) ;; on) ;; *) die "RADIX must be on or off" ;; esac
OVERLAP_ARGS=(--disable-overlap-schedule)
[[ "${OVERLAP:-1}" != "1" ]] || OVERLAP_ARGS=()

# language_model_only: text only, as the guide's evaluation (SGLANG_DSV41_TEXT_ONLY); the V4.1 ViT can only be built
# without CP and MoE A2A.
CMD=("$VENV/bin/python" -m sglang.launch_server
  --model-path "$MODEL" --trust-remote-code --tp 4 --ep-size "$EP_SIZE"
  "${GRAPH_ARGS[@]}" "${RADIX_ARGS[@]}" "${OVERLAP_ARGS[@]}" "${CP_ARGS[@]}"
  "${MOE_ARGS[@]}"
  --json-model-override-args '{"language_model_only": true}'
  --max-running-requests "$MAXRUN" --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" --max-prefill-tokens "$MAX_PREFILL_TOKENS"
  --mem-fraction-static "$MEMFRAC" --disable-shared-experts-fusion
  --moe-runner-backend auto --reasoning-parser auto --tool-call-parser auto
  --host "$HOST" --port "$PORT" --numa-node "$NUMA" "$NUMA" "$NUMA" "$NUMA" "$@")

if [[ "${SGLANG_LAUNCHER_DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${CMD[@]}"; echo
  env | grep -E '^(SGLANG_|AITER_|MORI_|HIP_VISIBLE|PYTHONPATH|FLYDSL_)' | sort
  exit 0
fi
printf '[dsv41-c] moe=%s devices=%s port=%s cp=%s decode_attn_tp=%s radix=%s graph=%s memfrac=%s\n' \
  "$MOE" "$DEVS" "$PORT" "$CP" "${DECODE_ATTN_TP:-1}" "$RADIX" "$GRAPH" "$MEMFRAC"
exec "${CMD[@]}"
