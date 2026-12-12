"""Tune the Triton block-FP8 GEMM (sglang.kernels.ops.gemm.fp8_kernel) for DeepSeek-V4.1-Flash on gfx942.

The checkpoint's dense weights carry 32x32 block scales; on gfx942 they run on the Triton kernel, whose default config
(BLOCK 64x32x32, no split-K) is slow at decode sizes once attention is not head-split (scheme C runs attention with
attn_tp_size 1: wo_b is 8192 -> 5120, wq_b 1280 -> 32768 on every rank). This script times candidate configs
(including the split-K / swap-AB kernel) with HIP graphs, cycling through enough weight copies to defeat the 256 MB
MALL, checks each result against the default kernel, and writes sglang config files
  N={N},K={K},device_name={dev},dtype=fp8_w8a8,block_shape=[32, 32].json
Usage: python mytest/tune_block32_fp8_gemm.py --shapes 5120,8192 1792,5120 --out <dir> [--ms 1 2 4 ...]
"""

import argparse
import itertools
import json
import os
import time

import torch
import triton

from sglang.kernels.ops.gemm.fp8_kernel import (
    _reduce_block_fp8_split_k,
    _w8a8_block_fp8_matmul,
    _w8a8_block_fp8_matmul_hopper,
)

FP8 = torch.float8_e4m3fnuz if "gfx94" in torch.cuda.get_device_properties(0).gcnArchName else torch.float8_e4m3fn
GROUP = 32
DEFAULT = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 32, "num_warps": 4, "num_stages": 3}


def launch(a, b, a_s, b_s, c, cfg):
    M, K = a.shape
    N = b.shape[0]
    split_k = cfg.get("SPLIT_K", 1)
    hopper = "SPLIT_K" in cfg or "SWAP_AB" in cfg
    parts = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32) if split_k > 1 else c
    blocks = triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"])
    kernel = _w8a8_block_fp8_matmul_hopper if hopper else _w8a8_block_fp8_matmul
    kernel[(blocks, split_k) if hopper else (blocks,)](
        a, b, parts, a_s, b_s, M, N, K, GROUP, GROUP,
        a.stride(-2), a.stride(-1), b.stride(1), b.stride(0), c.stride(-2), c.stride(-1),
        a_s.stride(-2), a_s.stride(-1), b_s.stride(1), b_s.stride(0),
        **cfg, needs_masking=bool(K % cfg["BLOCK_SIZE_K"]),
    )
    if split_k > 1:
        _reduce_block_fp8_split_k[(triton.cdiv(M * N, 256),)](parts, c, M * N, split_k, 256)


def candidates(m):
    out = []
    if m <= 64:
        bms = [16] if m <= 16 else [16, 32] if m <= 32 else [32, 64]
        for bm, bn, w, st, sk, swap in itertools.product(bms, [32, 64, 128, 256], [2, 4, 8], [2, 3], [1, 2, 4, 8, 16, 32, 64], [False, True]):
            if swap and bn < 32:
                continue
            cfg = {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 1, "num_warps": w, "num_stages": st}
            if sk > 1:
                cfg["SPLIT_K"] = sk
            if swap:
                cfg["SWAP_AB"] = True
            out.append(cfg)
    else:
        mid = m <= 512
        for bm, bn, w, st, gm, sk in itertools.product(
            [32, 64, 128], [32, 64, 128, 256], [4, 8], [2, 3], [1, 8], [1, 2, 4, 8, 16] if mid else [1, 2, 4]
        ):
            if bm * bn > 128 * 128 or (sk > 1 and m > 1024) or (mid and gm > 1):
                continue
            cfg = {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": gm, "num_warps": w, "num_stages": st}
            if sk > 1:
                cfg["SPLIT_K"] = sk
            out.append(cfg)
    return out


def bench(fn_list, reps):
    """Mean us per call of fn_list (cycled) in a HIP graph."""
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fn_list:
            f()
        with torch.cuda.graph(g, stream=s):
            for i in range(reps):
                fn_list[i % len(fn_list)]()
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(3):
        st.record()
        g.replay()
        en.record()
        en.synchronize()
        best = min(best, st.elapsed_time(en) * 1e3 / reps)
    del g
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", required=True, help="N,K pairs")
    ap.add_argument("--ms", nargs="+", type=int, default=[1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--out", required=True)
    ap.add_argument("--mall-bytes", type=int, default=768 << 20)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.cuda.get_device_name().replace(" ", "_")
    torch.manual_seed(0)
    for shape in args.shapes:
        N, K = map(int, shape.split(","))
        copies = max(2, -(-args.mall_bytes // (N * K)))
        ws = [(torch.randn(N, K, device="cuda") * 0.5).to(FP8) for _ in range(copies)]
        wss = [torch.rand(N // GROUP, K // GROUP, device="cuda") * 1e-2 + 1e-3 for _ in range(copies)]
        result, log = {}, []
        for m in args.ms:
            a = (torch.randn(m, K, device="cuda")).to(FP8)
            a_s = torch.rand(m, K // GROUP, device="cuda") * 1e-2 + 1e-3
            outs = [torch.empty(m, N, device="cuda", dtype=torch.bfloat16) for _ in range(min(copies, 8))]
            ref = torch.empty(m, N, device="cuda", dtype=torch.bfloat16)
            launch(a, ws[0], a_s, wss[0], ref, DEFAULT)
            reps = max(copies, 64 if m <= 256 else 16)
            t_def = bench([lambda i=i: launch(a, ws[i], a_s, wss[i], outs[i % len(outs)], DEFAULT) for i in range(copies)], reps)
            best_t, best_cfg = t_def, None
            t0 = time.time()
            for cfg in candidates(m):
                try:
                    c = torch.empty(m, N, device="cuda", dtype=torch.bfloat16)
                    launch(a, ws[0], a_s, wss[0], c, cfg)
                    torch.cuda.synchronize()
                    err = (c.float() - ref.float()).abs().max().item() / max(ref.float().abs().max().item(), 1e-6)
                    if not err < 2e-2:
                        continue
                    t = bench([lambda i=i, cfg=cfg: launch(a, ws[i], a_s, wss[i], outs[i % len(outs)], cfg) for i in range(copies)], reps)
                except Exception as e:  # noqa: BLE001  (resource limits etc.)
                    continue
                if t < best_t:
                    best_t, best_cfg = t, cfg
            gbs = N * K / (best_t * 1e-6) / 1e9
            print(f"N={N} K={K} M={m}: default {t_def:.1f} us -> best {best_t:.1f} us ({gbs:.0f} GB/s) {best_cfg} [{time.time()-t0:.0f}s]", flush=True)
            log.append({"M": m, "default_us": t_def, "best_us": best_t, "cfg": best_cfg})
            result[m] = best_cfg or dict(DEFAULT)
        name = os.path.join(args.out, f"N={N},K={K},device_name={dev},dtype=fp8_w8a8,block_shape=[32, 32].json")
        merged = {}
        if os.path.exists(name):  # re-tuning some M: keep the other entries
            merged = {int(k): v for k, v in json.load(open(name)).items()}
        merged.update(result)
        with open(name, "w") as f:
            json.dump({str(k): merged[k] for k in sorted(merged)}, f, indent=2)
        with open(os.path.join(args.out, f"tune_log_N{N}_K{K}.json"), "a") as f:
            json.dump(log, f, indent=1)
        del ws, wss
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
