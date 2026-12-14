# Environment of the DeepSeek-V4.1-Flash scheme-C evaluation: the evaluation guide's stack
# (bozha1115/sglang dsv41-flash-gfx942, evaluation/setup/setup_env.sh) in an isolated venv.
# Usage: . /sgl-workspace/sglang/mytest/env_dsv41.sh
#
# Another machine: what each variable below points at (all overridable; the defaults are this machine's paths).
#   VENV         Python 3.12 venv with the guide's stack: the steps of eval/setup/setup_env.sh (written for system
#                Python 3.10 in an ubuntu:22.04 container) into the venv -- ROCm SDK 10.0.0 (rocm-sdk init),
#                torch 2.12.0 / torchvision 0.27.0 / torchaudio 2.11.0 / triton 3.8.0+git4cff872c pinned in
#                $VENV/constraints.txt, amd-aiter editable from AITER_ROOT, sgl-kernel built from SGLANG_ROOT
#                (python/sglang/kernels/aot/setup_rocm.py install), fast-hadamard-transform 46efb7d and the
#                guide's pinned packages -- with SGLANG_ROOT (this branch) installed editable instead of /opt/sglang,
#                plus pip install sglang-router==0.3.2, and numactl from apt.
#   $VENV/flydsl053  pip install --no-deps --target "$VENV/flydsl053" flydsl==0.5.3 (the venv keeps the guide's 0.4.0)
#   AITER_ROOT   AFDEAPAC/aiter 2f8175a13e + eval/setup/patches/aiter-0001-*.patch, CK submodule checked out
#   SGLANG_ROOT  luocheng25/sglang deepseek_v4.1_mi325 (AFDEAPAC/sglang 3a2925feeb + patch sglang-0001 + this work)
#   SGLANG_MEGA_TP_AITER_SRC  luocheng25/aiter 30f5a30c5 (M25); the branch luocheng/mega-tp-v41-tp4 has moved on,
#                check out the commit
#   SGLANG_MEGA_EP_AITER_SRC, MORI_PYTHON  MOE=ep only: tingqli/aiter 5377daea3 (tmp/mega-gfx942-hybrid-eval) and
#                the python/ directory of ROCm/mori f39fa765e8
#   MODEL        DeepSeek-V4.1-Flash weights (the guide's checkpoint)
# The benchmark prompts (eval/data) and the tokenized corpus (eval/.corpus_ids_<model directory>.json) are generated
# on first use by eval/gen_dataset.py from wikitext-103 on Hugging Face (network once; corpus md5 in the guide).
# Raw results (eval/results, eval/pd_split/results) are git-ignored; results_scheme_c_mi325x.csv has every case's
# key metrics. Kernel-level A/B (bench_megatp_versions.sh, upstream pytest) uses another stack, see that script.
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
export MORI_PYTHON="${MORI_PYTHON:-/sgl-workspace/mori/python}"
export MODEL="${MODEL:-/data/models/DeepSeek-V4.1-Flash-1017}"
unset _SP
