#!/usr/bin/env bash
# Run as root inside a container started from ubuntu:22.04 (see ../README.md §1):
#   bash <repo>/setup/setup_env.sh 2>&1 | tee setup_env.log
# Result: Ubuntu 22.04 / system Python 3.10 / ROCm 10.0.0 / torch 2.12.0 / triton 3.8.0 (git 4cff872c),
#         AITER in /opt/aiter, SGLang in /opt/sglang (+ /opt/sglang-dev), launchers in /opt/scripts.
# Re-runnable: finished steps are skipped. Overridable environment variables:
#   SGLANG_COMMIT AITER_COMMIT  code versions (defaults below)
#   APPLY_PATCHES=1             apply patches/sglang-0001 and aiter-0001 (0 = pristine commits)
#   WITH_SGLANG_DEV=1           create /opt/sglang-dev for the Pro launcher
#   MAX_JOBS=64                 compile parallelism
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
GPU_ARCH="${GPU_ARCH:-gfx942}"
ROCM_INDEX_URL="${ROCM_INDEX_URL:-https://stable.repo.amd.com/rocm/whl-next/}"
ROCM_SDK_VERSION="${ROCM_SDK_VERSION:-10.0.0}"
TORCH_VERSION="${TORCH_VERSION:-2.12.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.27.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.11.0}"
TRITON_VERSION="${TRITON_VERSION:-3.8.0+git4cff872c}"
SGLANG_REPO="${SGLANG_REPO:-https://github.com/AFDEAPAC/sglang.git}"
SGLANG_COMMIT="${SGLANG_COMMIT:-3a2925feebe6314c15f49e52c7e4a6fe2de0c1eb}"
AITER_REPO="${AITER_REPO:-https://github.com/AFDEAPAC/aiter.git}"
AITER_COMMIT="${AITER_COMMIT:-2f8175a13ef88efb1d29ac46864d2cc0c944cbe0}"
FHT_REPO="${FHT_REPO:-https://github.com/jeffdaily/fast-hadamard-transform.git}"
FHT_COMMIT="${FHT_COMMIT:-46efb7d776d38638fc39f3c803eaee3dd7016bd1}"
APPLY_PATCHES="${APPLY_PATCHES:-1}"
WITH_SGLANG_DEV="${WITH_SGLANG_DEV:-1}"
export MAX_JOBS="${MAX_JOBS:-64}"
export DEBIAN_FRONTEND=noninteractive
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore

step() { echo; echo "========== $* =========="; }

step "1/8 apt packages + Python 3.10"
apt-get update
apt-get install -y --no-install-recommends \
  build-essential ca-certificates curl git git-lfs jq libdrm-dev libelf-dev \
  libnuma-dev libnuma1 libstdc++-12-dev numactl pciutils pkg-config procps wget \
  python3 python3-dev python3-pip python-is-python3
rm -rf /var/lib/apt/lists/*
PY=/usr/bin/python3
PIP=("$PY" -m pip install --no-cache-dir)
"${PIP[@]}" -U pip setuptools setuptools_scm wheel packaging "cmake>=3.26" ninja
hash -r
echo "python: $PY ($("$PY" -V)), cmake: $(cmake --version | head -1)"

step "2/8 ROCm ${ROCM_SDK_VERSION} SDK + torch ${TORCH_VERSION} + triton (AMD wheel index)"
"${PIP[@]}" --index-url "$ROCM_INDEX_URL" \
  "rocm-sdk-core==${ROCM_SDK_VERSION}" "rocm-sdk-libraries==${ROCM_SDK_VERSION}" \
  "rocm-sdk-devel==${ROCM_SDK_VERSION}" "rocm-sdk-device-${GPU_ARCH}==${ROCM_SDK_VERSION}" \
  "torch==${TORCH_VERSION}+rocm${ROCM_SDK_VERSION}" \
  "torchvision==${TORCHVISION_VERSION}+rocm${ROCM_SDK_VERSION}" \
  "torchaudio==${TORCHAUDIO_VERSION}+rocm${ROCM_SDK_VERSION}" \
  "amd-torch-device-${GPU_ARCH}==${TORCH_VERSION}+rocm${ROCM_SDK_VERSION}" \
  "amd-torchvision-device-${GPU_ARCH}==${TORCHVISION_VERSION}+rocm${ROCM_SDK_VERSION}" \
  "triton==${TRITON_VERSION}.rocm${ROCM_SDK_VERSION}"
rocm-sdk init
SP="$("$PY" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')"
CORE=$(ls "$SP"/_rocm_sdk_core/lib/libamd_smi.so.* 2>/dev/null | head -1 || true)
DEVEL="$SP/_rocm_sdk_devel/lib/libamd_smi.so"
if [[ -n "$CORE" && -e "$DEVEL" && ! -L "$DEVEL" ]]; then ln -sf "$CORE" "$DEVEL"; fi
mkdir -p /usr/lib64 && ln -sf /lib/x86_64-linux-gnu/libc.so /usr/lib64/libc.so
if [[ ! -e /opt/rocm ]]; then ln -s "$SP/_rocm_sdk_devel" /opt/rocm; fi

mkdir -p /opt/dsv4
cat > /opt/dsv4/env.sh <<'EOF'
export ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm
export CPATH=/opt/rocm/include LIBRARY_PATH=/opt/rocm/lib LD_LIBRARY_PATH=/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
case ":$PATH:" in *":/opt/rocm/bin:"*) ;; *) export PATH=/opt/rocm/llvm/bin:/opt/rocm/bin:$PATH ;; esac
export GPU_ARCHS=gfx942 PYTORCH_ROCM_ARCH=gfx942
export HIP_FORCE_DEV_KERNARG=1 TORCH_BLAS_PREFER_HIPBLASLT=1 TRITON_HIP_USE_NEW_STREAM_PIPELINE=1
export RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 PIP_BREAK_SYSTEM_PACKAGES=1
export AITER_USE_SYSTEM_TRITON=1
export PYTHONPATH=/opt/aiter:/opt/sglang/python
EOF
sed -i "s/gfx942/${GPU_ARCH}/g" /opt/dsv4/env.sh
grep -q /opt/dsv4/env.sh /etc/bash.bashrc || echo '. /opt/dsv4/env.sh' >> /etc/bash.bashrc
# shellcheck disable=SC1091
. /opt/dsv4/env.sh
"$PY" -m pip list --format=freeze | grep -E '^(torch|torchvision|torchaudio|triton)==' > /tmp/dsv4_constraints.txt
cat /tmp/dsv4_constraints.txt
CONS=(-c /tmp/dsv4_constraints.txt)

clone_at() {  # repo dir commit
  if [[ ! -d "$2/.git" ]]; then git clone "$1" "$2"; fi
  if [[ "$(git -C "$2" rev-parse HEAD)" != "$3"* ]]; then
    git -C "$2" fetch origin
    git -C "$2" checkout -f "$3"
  fi
}
apply_once() {  # dir patch
  if git -C "$1" apply --reverse --check "$2" 2>/dev/null; then echo "already applied: $(basename "$2")"
  else git -C "$1" apply "$2" && echo "applied: $(basename "$2")"; fi
}

step "3/8 AITER @ ${AITER_COMMIT:0:9} -> /opt/aiter"
clone_at "$AITER_REPO" /opt/aiter "$AITER_COMMIT"
git -C /opt/aiter submodule update --init --recursive
if [[ "$APPLY_PATCHES" == 1 ]]; then apply_once /opt/aiter "$HERE"/patches/aiter-0001-*.patch; fi
"${PIP[@]}" "${CONS[@]}" -r /opt/aiter/requirements.txt
cd /opt/aiter
GPU_ARCHS=$GPU_ARCH "${PIP[@]}" --no-build-isolation "${CONS[@]}" --config-settings editable_mode=compat -e .
cd /

step "4/8 SGLang @ ${SGLANG_COMMIT:0:9} -> /opt/sglang"
clone_at "$SGLANG_REPO" /opt/sglang "$SGLANG_COMMIT"
if [[ "$APPLY_PATCHES" == 1 ]]; then apply_once /opt/sglang "$HERE"/patches/sglang-0001-*.patch; fi

step "5/8 sgl-kernel (ROCm build from /opt/sglang)"
if "$PY" -c 'import sgl_kernel' 2>/dev/null; then echo "sgl_kernel already installed"; else
  cd /opt/sglang/python/sglang/kernels/aot
  AMDGPU_TARGET=$GPU_ARCH "$PY" setup_rocm.py install
  cd /
fi

step "6/8 SGLang python package"
cd /opt/sglang/python
cp pyproject.toml /tmp/dsv4_sglang_pyproject.toml && cp pyproject_other.toml pyproject.toml
# Rust extensions are optional (PIL / Python fallbacks) and were not built in the tested environment.
set +e; SGLANG_BUILD_RUST_EXTS="${SGLANG_BUILD_RUST_EXTS:-none}" SETUPTOOLS_SCM_PRETEND_VERSION=0.5.23 \
  "${PIP[@]}" "${CONS[@]}" -e ".[srt_hip_rocm101]"; rc=$?; set -e
cp /tmp/dsv4_sglang_pyproject.toml pyproject.toml; cd /
[[ $rc == 0 ]] || { echo "sglang install failed"; exit $rc; }

if [[ "$WITH_SGLANG_DEV" == 1 ]]; then
  if [[ ! -d /opt/sglang-dev ]]; then
    git -C /opt/sglang worktree add -B moe-blockscale-gfx942 /opt/sglang-dev "$SGLANG_COMMIT"
  fi
  apply_once /opt/sglang-dev "$HERE"/patches/sglang-dev-0001-*.patch
fi

step "7/8 fast-hadamard-transform + pinned packages"
if "$PY" -c 'import fast_hadamard_transform' 2>/dev/null; then echo "fast_hadamard_transform already installed"; else
  clone_at "$FHT_REPO" /opt/fast-hadamard-transform "$FHT_COMMIT"
  cd /opt/fast-hadamard-transform
  # FORCE_BUILD: skip the prebuilt-wheel lookup, which parses torch.version.cuda (None on ROCm).
  FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE PYTORCH_ROCM_ARCH=$GPU_ARCH \
    "${PIP[@]}" --no-build-isolation "${CONS[@]}" .
  cd /
fi
"${PIP[@]}" "${CONS[@]}" "transformers==5.12.1" "xgrammar==0.2.1" "deepseek-recipe==0.2.0" datasets pandas

step "8/8 launchers -> /opt/scripts"
mkdir -p /opt/scripts
cp "$HERE"/opt_scripts/*.sh /opt/scripts/
chmod 0755 /opt/scripts/*.sh

echo
echo "Setup finished. Run: source /opt/dsv4/env.sh   (new shells load it automatically)"
echo "Then:              bash $HERE/verify_env.sh"
