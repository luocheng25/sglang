# Environment of the DeepSeek-V4.1-Flash scheme-C evaluation: the evaluation guide's stack
# (bozha1115/sglang dsv41-flash-gfx942, evaluation/setup/setup_env.sh) in an isolated venv.
# Usage: . /sgl-workspace/sglang/mytest/env_dsv41.sh
export VENV="${VENV:-/sgl-workspace/venv-dsv41}"
_SP="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export ROCM_HOME="$_SP/_rocm_sdk_devel" ROCM_PATH="$_SP/_rocm_sdk_devel"
export CPATH="$ROCM_HOME/include" LIBRARY_PATH="$ROCM_HOME/lib"
export LD_LIBRARY_PATH="$ROCM_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
case ":$PATH:" in *":$VENV/bin:"*) ;; *) export PATH="$VENV/bin:$ROCM_HOME/llvm/bin:$ROCM_HOME/bin:$PATH" ;; esac
export GPU_ARCHS=gfx942 PYTORCH_ROCM_ARCH=gfx942
export HIP_FORCE_DEV_KERNARG=1 TORCH_BLAS_PREFER_HIPBLASLT=1 TRITON_HIP_USE_NEW_STREAM_PIPELINE=1
export RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 AITER_USE_SYSTEM_TRITON=1
# The system-wide PIP_CONSTRAINT pins torch 2.11 (/opt/venv); this venv pins its own torch 2.12 stack.
export PIP_CONSTRAINT="$VENV/constraints.txt"
export AITER_ROOT="${AITER_ROOT:-/sgl-workspace/aiter-dsv41}"
export SGLANG_ROOT="${SGLANG_ROOT:-/sgl-workspace/sglang}"
export PYTHONPATH="$AITER_ROOT:$SGLANG_ROOT/python"
# FlyDSL 0.5.3 (both MegaMoE trees require it) in front of the venv's 0.4.0: the guide's AITER kernels give the same
# accuracy and speed on it (TP8 smoke: correctness 17.1 / 1k, 32K/512 TTFT P90 8.72 s, TPOT 24.25 ms either way).
export EXTRA_PYTHONPATH="${EXTRA_PYTHONPATH:-$VENV/flydsl053}"
export FLYDSL_RUNTIME_CACHE_DIR="${FLYDSL_RUNTIME_CACHE_DIR:-$VENV/flydsl053_cache}"
export PYTHONPATH="$EXTRA_PYTHONPATH:$PYTHONPATH"
# Triton autotune results on disk: a new key otherwise benchmarks every config in each new process (the V4.1
# attention kernels key on a token bucket: ~2 s on the first extend of a new size, ~40 s of CUDA graph capture).
export TRITON_CACHE_AUTOTUNING="${TRITON_CACHE_AUTOTUNING:-1}"
# MegaMoE trees loaded side by side with the base aiter (scheme C), and the FlyDSL / MORI they need.
# MegaMoE TP: luocheng/mega-tp-v41-tp4 M25 (30f5a30c5); M14c (9b48631c4) in /sgl-workspace/aiter-megatp-m14,
# M7 (7514d9211) in /sgl-workspace/aiter-megatp-m7, M6 (6df8b82e2) in /sgl-workspace/aiter-megatp
export SGLANG_MEGA_TP_AITER_SRC="${SGLANG_MEGA_TP_AITER_SRC:-/sgl-workspace/aiter-megatp-m25}"
export SGLANG_MEGA_EP_AITER_SRC="${SGLANG_MEGA_EP_AITER_SRC:-/sgl-workspace/aiter-megaep}"
export MODEL="${MODEL:-/data/models/DeepSeek-V4.1-Flash-1017}"
unset _SP
