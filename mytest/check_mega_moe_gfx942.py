"""Checks the gfx942 MegaMoE layers the way SGLang builds them (python/sglang/srt/layers/moe/mega_moe_gfx942.py: the
kernel trees imported next to the installed aiter, weights converted from SGLang's packed MXFP4 experts and the
replicated FP8 shared expert) against the FP32 reference of aiter's MegaMoE TP test, on DeepSeek-V4.1-Flash's shape
over 4 GPUs (H 5120, 384 experts, top-6, I 2304, SwiGLU limit 10, routed scale 1.5). TP: the reference's intermediate
quantized as on the path the layer ran (the tree's PATHS: FP8 per row, BF16 on the prefill tiers, BF16 per 1 x 128
group on the H-split, f32 per 1 x 128 group on the stream tier's H-split).

  tp: MegaMoeTPGfx942 ag_rs, every rank its own M_r rows, routed experts + the shared expert (last column).
  tp-ar: the same layer's comm_mode "ar" instance (SGLANG_GFX942_MEGA_TP_DECODE_AR: replicated decode rows, routed
         weights borrowed from the ag_rs one): every rank all W x M_r rows; also checks that every rank's output is
         bitwise the same.
  ep: MegaMoEGfx942 EP4 (96 experts per rank at the full I), routed experts only.

  --w2h-only: the TP layers built w2h_only (SGLANG_GFX942_MEGA_TP_W2H_ONLY; the ar instance borrows the ag_rs one).

Usage (GPUs 0-3 idle):  . mytest/env_dsv41.sh; python mytest/check_mega_moe_gfx942.py [--mode tp ep] [--tokens ...]
"""

import argparse
import importlib.util
import os
import socket
import sys
import traceback
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SHAPE = "ds_dp4"


def _test_module():
    path = os.path.join(
        os.environ["SGLANG_MEGA_TP_AITER_SRC"],
        "op_tests",
        "multigpu_tests",
        "test_mega_moe_tp_gfx942.py",
    )
    spec = importlib.util.spec_from_file_location("mega_moe_tp_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _param(t):
    return torch.nn.Parameter(t, requires_grad=False)


def _gather_rows(t, group, world):
    parts = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(parts, t.contiguous(), group=group)
    return parts


def _replicated_shared(shared, group, world):
    """The whole shared expert as SGLang holds it replicated: gate rows of every rank, then up rows; Down's columns in
    rank order; 32x32 E8M0 block scales alike."""
    w1, s1, w2, s2 = shared
    half, shalf = w1.shape[0] // 2, s1.shape[0] // 2
    w1s, s1s = (
        _gather_rows(w1.view(torch.uint8), group, world),
        _gather_rows(s1.view(torch.uint8), group, world),
    )
    w2s, s2s = (
        _gather_rows(w2.view(torch.uint8), group, world),
        _gather_rows(s2.view(torch.uint8), group, world),
    )
    gate_up = torch.cat([p[:half] for p in w1s] + [p[half:] for p in w1s]).view(
        w1.dtype
    )
    gate_up_s = torch.cat([p[:shalf] for p in s1s] + [p[shalf:] for p in s1s]).view(
        s1.dtype
    )
    down = torch.cat(w2s, 1).view(w2.dtype)
    down_s = torch.cat(s2s, 1).view(s2.dtype)
    return gate_up, gate_up_s, down, down_s


def _mid(inst) -> str:
    """The reference's intermediate for the path the TP layer just ran (as the tree's PATHS / _mid): FP8 per row on the
    decode and stream tiers, BF16 on the prefill tiers, BF16 per 1 x 128 group of each rank's slice on the H-split's
    down_lm, f32 per such group on the stream tier's H-split (aiter M17: its Down labelled ..._g128)."""
    path = ">".join(getattr(inst, "last_path", ()))
    if any(
        k.startswith("a8w4_down_stream_h") and k.endswith("_g128")
        for k in path.split(">")
    ):
        return "f32g"
    if "a8w4_down_lm" in path:
        return "bf16g"
    return "bf16" if "_prefill" in path else "row"


def _reference_tp(T, raw, shared, x, tw, ids, mid):
    """This rank's FP32 share of the TP layer's output with the intermediate ``mid`` (the tree's reference_rank;
    "bf16g" / "f32g" as its _group_reference: the routed and, for "f32g", the shared mid per 1 x 128 group)."""
    if mid not in ("bf16g", "f32g"):
        return T.reference_rank(SHAPE, raw, shared, x, tw, ids, mid=mid)
    s = T.SHAPES[SHAPE]
    k, limit = s.topk, T.LIMIT if s.ds else 0.0
    ref = T._reference_g(
        x,
        raw["w1"],
        raw["w1_scale"],
        raw["w2"],
        raw["w2_scale"],
        tw[:, :k],
        ids[:, :k],
        limit,
        **({"bf16": False} if mid == "f32g" else {}),
    )
    h = T.quant_rows_fp8(x) @ T.dequant_fp8(*shared[:2]).T
    quant = T._quant_slice_groups if mid == "f32g" else T.quant_rows_fp8
    y = quant(T._swiglu(h, limit)) @ T.dequant_fp8(*shared[2:]).T
    live = (ids[:, 0] >= 0) & (ids[:, -1] == s.E)
    return ref + y * torch.where(live, tw[:, -1].float(), 0.0).unsqueeze(-1)


def _ep_local_experts(raw, group, world):
    """This rank's E / world experts at the full I in SGLang's packed layout (w13 gate rows then up rows; w2 [H, I/2])
    from every rank's I slices of all experts."""
    out = {}
    for name in ("w1", "w1_scale", "w2", "w2_scale"):
        t = raw[name].view(torch.uint8)
        e = t.shape[0] // world
        sent = list(t.reshape(world, e, *t.shape[1:]).unbind(0))
        got = [torch.empty_like(sent[0]) for _ in range(world)]
        dist.all_to_all(got, [s.contiguous() for s in sent], group=group)
        if name.startswith("w1"):
            half = t.shape[1] // 2
            out[name] = torch.cat(
                [g[:, :half] for g in got] + [g[:, half:] for g in got], 1
            )
        else:
            out[name] = torch.cat(got, 2)
    return out


def worker(rank, world, port, args, results):
    try:
        os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "16G")
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world,
            device_id=dev,
        )
        group, cpu = dist.group.WORLD, dist.new_group(backend="gloo")
        T = _test_module()
        from sglang.srt.layers.moe import mega_moe_flydsl
        from sglang.srt.layers.moe import mega_moe_gfx942 as mm

        s = T.SHAPES[SHAPE]
        raw = T.make_weights(s.E, s.H, s.I, seed=T.weight_seed(SHAPE, rank), device=dev)
        shared = T.make_shared_weights(
            s.H, s.I, seed=T.weight_seed(SHAPE, rank, 1), device=dev, blocks=32
        )
        coord = SimpleNamespace(
            rank_in_group=rank, world_size=world, device_group=group, cpu_group=cpu
        )
        mm._tp_group = lambda: coord
        gate_up, gate_up_s, down, down_s = _replicated_shared(shared, group, world)
        config = SimpleNamespace(swiglu_limit=T.LIMIT, num_experts_per_tok=s.topk)
        rows = []
        for mode in args.mode:
            os.environ["SGLANG_GFX942_MEGA_MOE"] = (
                "tp" if mode.startswith("tp") else mode
            )
            os.environ["SGLANG_GFX942_MEGA_TP_DECODE_AR"] = (
                "1" if mode == "tp-ar" else "0"
            )
            os.environ["SGLANG_GFX942_MEGA_TP_W2H_ONLY"] = "1" if args.w2h_only else "0"
            if mode.startswith("tp"):
                layer = SimpleNamespace(
                    w13_weight=_param(raw["w1"].clone()),
                    w13_weight_scale_inv=_param(raw["w1_scale"].clone()),
                    w2_weight=_param(raw["w2"].clone()),
                    w2_weight_scale_inv=_param(raw["w2_scale"].clone()),
                )
            else:
                local = _ep_local_experts(raw, group, world)
                layer = SimpleNamespace(
                    w13_weight=_param(local["w1"].view(torch.float4_e2m1fn_x2)),
                    w13_weight_scale_inv=_param(
                        local["w1_scale"].view(torch.float8_e8m0fnu)
                    ),
                    w2_weight=_param(local["w2"].view(torch.float4_e2m1fn_x2)),
                    w2_weight_scale_inv=_param(
                        local["w2_scale"].view(torch.float8_e8m0fnu)
                    ),
                )
                if not mega_moe_flydsl._MORI_SHMEM_READY:
                    import mori.shmem as ms

                    uid = [ms.shmem_get_unique_id() if rank == 0 else None]
                    dist.broadcast_object_list(uid, src=0, group=cpu)
                    ms.shmem_init_attr(
                        ms.MORI_SHMEM_INIT_WITH_UNIQUEID, rank, world, uid[0]
                    )
                    mega_moe_flydsl._MORI_SHMEM_READY = True
                mm.get_parallel = lambda: SimpleNamespace(
                    moe_ep_rank=rank, moe_ep_size=world
                )
            shared_mlp = SimpleNamespace(
                gate_up_proj=SimpleNamespace(
                    weight=_param(gate_up), weight_scale_inv=_param(gate_up_s)
                ),
                down_proj=SimpleNamespace(
                    weight=_param(down), weight_scale_inv=_param(down_s)
                ),
            )
            moe = SimpleNamespace(
                config=config,
                top_k=s.topk,
                shared_experts=shared_mlp,
                experts=layer,
                _forward_shared_experts=lambda x: None,
            )
            layer.num_experts = s.E
            layer._gfx942_mega_parent = lambda moe=moe: moe
            mm.build_experts_weights(layer)
            for m in args.tokens:
                if mode == "tp-ar" and m > mm._AR_LOCAL_TOKENS:
                    continue  # beyond the ar instance; forward() keeps such batches on ag_rs
                x, tw, ids = T.make_inputs(
                    SHAPE, world * m, seed=T.input_seed(SHAPE, m, 0), device=dev
                )
                tw = tw.bfloat16().float()
                # make_inputs' torch.topk orders tied random scores differently from GPU to GPU (and call to call):
                # every rank takes rank 0's batch, else the summed reference mixes two routings of such a token.
                for t in (x, tw, ids):
                    dist.broadcast(t, 0, group=group)
                if mode == "ep":
                    ids = torch.cat([ids[:, :-1], torch.full_like(ids[:, -1:], -1)], 1)
                mine = slice(rank * m, (rank + 1) * m)
                k = s.topk
                if mode == "tp":
                    inst = layer._gfx942_mega_tp
                    y = mm._forward_tp(
                        moe,
                        x[mine],
                        ids[mine, :k].contiguous(),
                        tw[mine, :k].contiguous(),
                        m,
                    )
                elif mode == "tp-ar":
                    inst = layer._gfx942_mega_tp_ar
                    y = mm._forward_tp(
                        moe,
                        x,
                        ids[:, :k].contiguous(),
                        tw[:, :k].contiguous(),
                        world * m,
                        layer=inst,
                    )
                else:
                    y = mm._forward_ep(
                        moe,
                        x[mine],
                        ids[mine, :k].contiguous(),
                        tw[mine, :k].contiguous(),
                        m,
                    )
                if mode.startswith("tp"):
                    ref = _reference_tp(T, raw, shared, x, tw, ids, _mid(inst))
                else:
                    # Its quantization points: x and the intermediate per 1 x 128 group of the full I, on this
                    # rank's experts (global ids -> local, others masked), summed over the ranks.
                    e_local = s.E // world
                    routed = ids[:, : s.topk]
                    local_ids = torch.where(
                        (routed >= rank * e_local) & (routed < (rank + 1) * e_local),
                        routed - rank * e_local,
                        -1,
                    )
                    ref = T.reference(
                        x,
                        local["w1"].view(torch.float4_e2m1fn_x2),
                        local["w1_scale"].view(torch.float8_e8m0fnu),
                        local["w2"].view(torch.float4_e2m1fn_x2),
                        local["w2_scale"].view(torch.float8_e8m0fnu),
                        tw[:, : s.topk],
                        local_ids,
                        T.LIMIT,
                        mid="g128",
                    )
                dist.all_reduce(ref, group=group)
                if mode == "tp-ar":
                    ys = _gather_rows(y, group, world)
                    same = all(torch.equal(ys[0], o) for o in ys[1:])
                    torch.cuda.synchronize(dev)
                    r = T.check(y, ref)
                    rows.append(
                        {
                            "mode": mode,
                            "M_r": m,
                            **r,
                            "ok": r["ok"] and same,
                            "bitwise": same,
                        }
                    )
                    continue
                torch.cuda.synchronize(dev)
                r = T.check(y, ref[mine])
                rows.append({"mode": mode, "M_r": m, **r})
        results.put((rank, rows, None))
    except Exception:  # noqa: BLE001 (reported by the parent)
        results.put((rank, None, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--mode", nargs="+", default=["tp", "ep"], choices=["tp", "tp-ar", "ep"]
    )
    # M_r: the tiers of aiter M25's default and w2h_only layers (tp-ar: M = 4 x M_r, up to 256)
    ap.add_argument(
        "--tokens",
        nargs="+",
        type=int,
        default=[1, 3, 4, 13, 34, 256, 401, 864, 1024, 1120, 1280, 1536, 4096],
    )
    ap.add_argument(
        "--w2h-only",
        action="store_true",
        help="TP layers w2h_only (SGLANG_GFX942_MEGA_TP_W2H_ONLY)",
    )
    args = ap.parse_args()
    world = 4
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(r, world, port, args, results))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    got = [results.get(timeout=3600) for _ in procs]
    for p in procs:
        p.join()
    failed = False
    for rank, rows, err in sorted(got, key=lambda g: g[0]):
        if err:
            print(f"rank {rank} FAILED:\n{err}")
            failed = True
            continue
        for r in rows:
            status = "ok" if r["ok"] else "FAIL"
            failed |= not r["ok"]
            print(
                f"rank {rank} {r['mode']} M_r {r['M_r']:5d}: calc_diff {r['calc_diff']:.2e} "
                f"err/max {r['err_ratio']:.4f} {status}"
                + (f" bitwise-same={r['bitwise']}" if "bitwise" in r else "")
            )
    print("ALL OK" if not failed else "SOME CHECKS FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
