"""Stress of the MegaMoE TP ag_rs layer the way the server runs it, aimed at the stream tier (M_r 200-704; with
SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT=1 the stream-tier H-split of aiter M8 from 257): random batch sizes, half of them
bucketed with padding rows (mega_moe_gfx942._bucket_rows), the ranks entering at random skews; each batch twice (bitwise
the same?) and every tenth (and any that is not) against the FP32 reference; after every call a decode-sized call of
the comm_mode "ar" instance, bitwise its first output (does the ag_rs work disturb it?).
Usage: . mytest/env_dsv41.sh; HIP_VISIBLE_DEVICES=4,5,6,7 SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT=1 python mytest/stress_mega_tp.py [iters]
"""

import os
import random
import socket
import sys
import time
import traceback
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_mega_moe_gfx942 as C  # noqa: E402

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def worker(rank, world, port, q):
    try:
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
        T = C._test_module()
        from sglang.srt.layers.moe import mega_moe_gfx942 as mm

        s = T.SHAPES[C.SHAPE]
        raw = T.make_weights(
            s.E, s.H, s.I, seed=T.weight_seed(C.SHAPE, rank), device=dev
        )
        shared = T.make_shared_weights(
            s.H, s.I, seed=T.weight_seed(C.SHAPE, rank, 1), device=dev, blocks=32
        )
        mm._tp_group = lambda: SimpleNamespace(
            rank_in_group=rank, world_size=world, device_group=group, cpu_group=cpu
        )
        gate_up, gate_up_s, down, down_s = C._replicated_shared(shared, group, world)
        os.environ["SGLANG_GFX942_MEGA_MOE"] = "tp"
        os.environ["SGLANG_GFX942_MEGA_TP_DECODE_AR"] = "1"
        os.environ["SGLANG_GFX942_MEGA_MOE_MAX_LOCAL_TOKENS"] = "8192"
        layer = SimpleNamespace(
            w13_weight=C._param(raw["w1"].clone()),
            w13_weight_scale_inv=C._param(raw["w1_scale"].clone()),
            w2_weight=C._param(raw["w2"].clone()),
            w2_weight_scale_inv=C._param(raw["w2_scale"].clone()),
        )
        shared_mlp = SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=C._param(gate_up), weight_scale_inv=C._param(gate_up_s)
            ),
            down_proj=SimpleNamespace(
                weight=C._param(down), weight_scale_inv=C._param(down_s)
            ),
        )
        moe = SimpleNamespace(
            config=SimpleNamespace(swiglu_limit=T.LIMIT, num_experts_per_tok=s.topk),
            top_k=s.topk,
            shared_experts=shared_mlp,
            experts=layer,
            _forward_shared_experts=lambda x: None,
        )
        layer.num_experts = s.E
        layer._gfx942_mega_parent = lambda moe=moe: moe
        mm.build_experts_weights(layer)
        dp, ar = layer._gfx942_mega_tp, layer._gfx942_mega_tp_ar
        stream_on = getattr(dp, "_stream_hsplits", lambda: False)()
        k = s.topk

        def batch(m, seed):
            x, tw, ids = T.make_inputs(C.SHAPE, world * m, seed=seed, device=dev)
            tw = tw.bfloat16().float()
            for t in (x, tw, ids):
                dist.broadcast(t, 0, group=group)
            return x, tw, ids

        # the decode-sized ar call and its first output
        ax, atw, aids = batch(32, 777)
        aroute, awts = mm._build_routes(
            aids[:, :k].contiguous(), atw[:, :k].contiguous(), world * 32, s.E
        )
        ar_ref = ar.forward(ax, awts, aroute, out=torch.empty_like(ax)).clone()
        rng = random.Random(1234)  # same draws on every rank
        skew = random.Random(rank)
        lines, bad, ar_bad, nondet = [], 0, 0, 0
        for it in range(ITERS):
            n = rng.randint(200, 704)  # real rows per rank
            per = mm._bucket_rows(n)
            pad = rng.random() < 0.5 and per > n
            per = per if pad else n
            x, tw, ids = batch(per, 1000 + it)
            mine = slice(rank * per, (rank + 1) * per)
            route, wts = mm._build_routes(
                ids[mine, :k].contiguous(),
                tw[mine, :k].contiguous(),
                per,
                s.E,
                real_i=n if pad else None,
            )
            outs = []
            for rep in range(2):
                dist.barrier(group=cpu)
                time.sleep(skew.random() * 0.004)
                out = torch.full(
                    (per, s.H), float("nan"), dtype=torch.bfloat16, device=dev
                )
                outs.append(
                    dp.forward(x[mine].contiguous(), wts, route, out=out).clone()
                )
                a = ar.forward(ax, awts, aroute, out=torch.empty_like(ax))
                if not torch.equal(a, ar_ref):
                    ar_bad += 1
                    lines.append(
                        f"rank {rank} it {it} rep {rep}: ar output changed after an ag_rs call of M_r {per}"
                    )
            torch.cuda.synchronize(dev)
            same = torch.equal(outs[0][:n], outs[1][:n])
            nondet += not same
            path = ">".join(dp.last_path)
            if not same or it % 10 == 0:
                # the reference of the real rows (padding rows are routed nowhere)
                ids_r, tw_r = ids.clone(), tw.clone()
                if pad:
                    for r in range(world):
                        ids_r[r * per + n : (r + 1) * per] = -1
                ref = C._reference_tp(T, raw, shared, x, tw_r, ids_r, "row")
                dist.all_reduce(ref, group=group)
                for rep, o in enumerate(outs):
                    r_ = T.check(o[:n], ref[mine][:n])
                    if not r_["ok"]:
                        bad += 1
                        err = (o[:n].float() - ref[mine][:n]).abs().amax(1)
                        rows = (
                            (err > 0.045 * ref[mine][:n].abs().max())
                            .nonzero()
                            .flatten()
                            .tolist()
                        )
                        lines.append(
                            f"rank {rank} it {it} rep {rep} n {n} per {per}: FAIL calc_diff {r_['calc_diff']:.2e} "
                            f"err/max {r_['err_ratio']:.3f} rows {rows[:8]} path {path[:70]}"
                        )
            if not same:
                d = (outs[0][:n] != outs[1][:n]).any(1).nonzero().flatten().tolist()
                lines.append(
                    f"rank {rank} it {it} n {n} per {per}: two calls differ in rows {d[:8]} ({len(d)})"
                )
        lines.append(
            f"rank {rank}: stream H-split on={stream_on}, {ITERS} batches, ref failures {bad}, "
            f"non-deterministic {nondet}, ar disturbed {ar_bad}"
        )
        q.put((rank, lines, None))
    except Exception:
        q.put((rank, None, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    world = 4
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, world, port, q)) for r in range(world)]
    for p in ps:
        p.start()
    got = sorted([q.get(timeout=7200) for _ in ps], key=lambda g: g[0])
    for p in ps:
        p.join()
    for rank, lines, err in got:
        if err:
            print(f"rank {rank} FAILED\n{err}")
            continue
        for ln in lines:
            print(ln)


if __name__ == "__main__":
    main()
