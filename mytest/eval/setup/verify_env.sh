#!/usr/bin/env bash
# Sanity checks inside the test container after setup_env.sh (needs the GPUs mapped in).
# Usage: bash <repo>/setup/verify_env.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
set -uo pipefail
fail=0
ok()  { echo "  OK   $*"; }
bad() { echo "  FAIL $*"; fail=1; }

echo "== versions"
python3 - <<'PY' || fail=1
import importlib.metadata as m, sys
print("  python", sys.version.split()[0])
for p in ["torch", "triton", "amd-aiter", "sglang", "sglang-kernel", "flydsl",
          "fast_hadamard_transform", "transformers", "xgrammar"]:
    try: print(f"  {p:24s} {m.version(p)}")
    except Exception as e: print(f"  {p:24s} MISSING ({e})")
PY

echo "== source commits"
for spec in "/opt/sglang 3a2925fee" "/opt/aiter 2f8175a13" "/opt/sglang-dev 3a2925fee"; do
  set -- $spec
  [[ -d $1 ]] || { echo "  --   $1 not present"; continue; }
  h=$(git -C "$1" rev-parse HEAD 2>/dev/null)
  [[ $h == $2* ]] && ok "$1 @ ${h:0:10} ($(git -C "$1" status --short | wc -l) modified files from patches)" \
                  || bad "$1 @ ${h:0:10}, expected $2"
done

echo "== imports and GPUs"
python3 - <<'PY' || fail=1
import torch
n = torch.cuda.device_count()
print(f"  torch {torch.__version__} hip {torch.version.hip} devices {n}")
assert n > 0, "no GPU visible (check --device=/dev/kfd --device=/dev/dri)"
print("  arch", torch.cuda.get_device_properties(0).gcnArchName)
import aiter, sgl_kernel, fast_hadamard_transform, flydsl  # noqa: F401
import sglang
print("  aiter from", aiter.__file__)
print("  sglang from", sglang.__file__)
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
torch.testing.assert_close((x @ x).float(), x.float() @ x.float(), atol=2.0, rtol=5e-2)
print("  bf16 matmul OK")
PY

echo "== launcher dry run"
SGLANG_LAUNCHER_DRY_RUN=1 bash "$HERE/../launch_server_flash.sh" >/dev/null \
  && ok "launch_server_flash.sh resolves" || bad "launch_server_flash.sh dry run"

[[ $fail == 0 ]] && echo "ALL CHECKS PASSED" || { echo "SOME CHECKS FAILED"; exit 1; }
