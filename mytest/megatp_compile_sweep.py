"""Where MegaMoE TP compiles: runs the layer the way SGLang builds it (mytest/check_mega_moe_gfx942.py) over a sweep of
batch sizes and records every FlyDSL trace (FlyDSL 0.5.3 traces a kernel's Python body on its first use in a process,
before any cache lookup; for the MegaMoE kernels that is seconds per specialization).

Prints, per batch size that traced: the call's wall time and the traced kernels with their trace times; then the
batch sizes to warm up (the first of each new set of specializations) and the total trace time.
  ag_rs: M_r rows per rank (prefill under CP; a 16K-token chunk over 4 ranks is 4096), --ag-rs sizes
  ar:    M replicated rows (decode, up to 1024), --ar sizes
  --moe ep: the MegaMoE EP layer (mega_moe_gfx942._forward_ep) over the --ag-rs sizes as rows per rank
The layers are built with SGLang's load-time warm-up unless SGLANG_GFX942_MEGA_TP_WARMUP / _EP_WARMUP=0: what traces is
what the warm-up leaves to the first batches.
  --w2h-only: both TP instances w2h_only; --bucket: ag_rs batches padded as forward() pads them (what serving traces;
  without it the raw sizes show which tiers specialize per size); --graph: then one CUDA graph capture of the ar
  instance per sglang decode batch size (traces inside the capture must be none).
Usage (GPUs idle):  . mytest/env_dsv41.sh; HIP_VISIBLE_DEVICES=4,5,6,7 python mytest/megatp_compile_sweep.py [--moe ep] [--ag-rs ..] [--ar ..]
"""

import argparse
import os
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

EVENTS = []


def _patch_flydsl():
    from flydsl.compiler import jit_function as jf

    orig = jf.JitFunction._trace

    def timed(self, *a, **k):
        t0 = time.perf_counter()
        try:
            return orig(self, *a, **k)
        finally:
            EVENTS.append(
                (getattr(self.func, "__name__", "?"), time.perf_counter() - t0)
            )

    jf.JitFunction._trace = timed


# Tier edges of TUNE (ds_dp4; aiter M25 default and w2h_only layers) and neighbours: when both sizes of a pair trace,
# that tier specializes per batch size.
AG_RS_SIZES = (
    *(1, 2, 3, 4, 5, 6, 8, 15, 16, 17, 18, 32, 33, 64, 65, 66, 128, 129, 200, 201),
    *(
        255,
        256,
        257,
        258,
        400,
        401,
        402,
        512,
        513,
        704,
        705,
        706,
        800,
        801,
        863,
        864,
        865,
        866,
    ),
    *(
        1000,
        1001,
        1023,
        1024,
        1025,
        1119,
        1120,
        1121,
        1122,
        1200,
        1201,
        1247,
        1248,
        1249,
        1250,
    ),
    *(
        1280,
        1408,
        1409,
        1410,
        1535,
        1536,
        1537,
        1538,
        2047,
        2048,
        2049,
        3000,
        3001,
        4095,
        4096,
    ),
)
AR_SIZES = (
    *(
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        16,
        17,
        18,
        32,
        33,
        64,
        65,
        128,
        136,
        137,
        138,
    ),
    *(256, 257, 512, 513, 832, 833, 1000, 1001, 1024),
)
# sglang's decode CUDA graph batch sizes (launch_server_c.sh: max_running_requests 136).
GRAPH_SIZES = (
    1,
    2,
    4,
    8,
    12,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
    136,
)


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
        T = C._test_module()
        from sglang.srt.layers.moe import mega_moe_gfx942 as mm

        _patch_flydsl()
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
        os.environ["SGLANG_GFX942_MEGA_MOE"] = args.moe
        os.environ["SGLANG_GFX942_MEGA_TP_DECODE_AR"] = "1"
        os.environ["SGLANG_GFX942_MEGA_TP_W2H_ONLY"] = "1" if args.w2h_only else "0"
        os.environ["SGLANG_GFX942_MEGA_MOE_MAX_LOCAL_TOKENS"] = (
            "8192"  # launch_server_c.sh's MEGA_LOCAL_TOKENS
        )
        if args.moe == "ep":
            import mori.shmem as ms

            from sglang.srt.layers.moe import mega_moe_flydsl

            local = C._ep_local_experts(raw, group, world)
            layer = SimpleNamespace(
                w13_weight=C._param(local["w1"].view(torch.float4_e2m1fn_x2)),
                w13_weight_scale_inv=C._param(
                    local["w1_scale"].view(torch.float8_e8m0fnu)
                ),
                w2_weight=C._param(local["w2"].view(torch.float4_e2m1fn_x2)),
                w2_weight_scale_inv=C._param(
                    local["w2_scale"].view(torch.float8_e8m0fnu)
                ),
            )
            uid = [ms.shmem_get_unique_id() if rank == 0 else None]
            dist.broadcast_object_list(uid, src=0, group=cpu)
            ms.shmem_init_attr(ms.MORI_SHMEM_INIT_WITH_UNIQUEID, rank, world, uid[0])
            mega_moe_flydsl._MORI_SHMEM_READY = True
            mm.get_parallel = lambda: SimpleNamespace(
                moe_ep_rank=rank, moe_ep_size=world
            )
        else:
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
        t0 = time.perf_counter()
        mm.build_experts_weights(layer)
        build = time.perf_counter() - t0
        rows = [("build", 0, build, list(EVENTS))]
        EVENTS.clear()
        g = torch.Generator(device=dev).manual_seed(1234)
        if args.moe == "ep":
            plans = [("ep", m, None) for m in args.ag_rs]
        else:
            plans = [("ag_rs", m, None) for m in args.ag_rs]
            plans += [("ar", m, layer._gfx942_mega_tp_ar) for m in args.ar]
        if rank == 0:
            print(f"build: {build:.1f} s, traces {len(rows[0][3])}", flush=True)
        for mode, m, inst in plans:
            n = m if mode == "ar" else m
            x = (torch.randn((n, s.H), generator=g, device=dev) * 0.1).bfloat16()
            ids = (
                torch.stack(
                    [
                        torch.randperm(s.E, generator=g, device=dev)[: s.topk]
                        for _ in range(1)
                    ]
                )
                .repeat(n, 1)
                .to(torch.int32)
            )
            ids = (
                ids + torch.arange(n, device=dev, dtype=torch.int32).unsqueeze(1) * 7
            ) % s.E
            w = torch.full((n, s.topk), 1.0 / s.topk, device=dev)
            if mode == "ar":
                dist.broadcast(x, 0, group=group)
                dist.broadcast(ids, 0, group=group)
            torch.cuda.synchronize(dev)
            dist.barrier(group=cpu)
            t0 = time.perf_counter()
            # --bucket: padded as forward() pads an ag_rs batch (what serving traces).
            per = mm._bucket_rows(n) if args.bucket and mode == "ag_rs" else n
            if mode == "ep":
                mm._forward_ep(moe, x, ids, w, n)
            else:
                mm._forward_tp(moe, x, ids, w, per, layer=inst)
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            if rank == 0:
                tr = sum(d for _, d in EVENTS)
                names = ", ".join(f"{n} {d:.1f}s" for n, d in EVENTS)
                print(
                    f"{mode:6s} {m:5d}: call {dt:6.2f} s, traces {len(EVENTS)} ({tr:.1f} s) {names}",
                    flush=True,
                )
            if EVENTS:
                rows.append((mode, m, dt, list(EVENTS)))
                EVENTS.clear()
        if args.graph and args.moe == "tp":
            rows += _capture(mm, moe, layer._gfx942_mega_tp_ar, s, dev, group, rank)
        results[rank] = rows
        dist.barrier(group=cpu)
        dist.destroy_process_group()
    except Exception:
        traceback.print_exc()
        results[rank] = None


def _capture(mm, moe, inst, s, dev, group, rank):
    """Capture one CUDA graph per GRAPH_SIZES batch of the ar instance (as sglang's decode capture: eager runs on a
    side stream first, then the capture) and replay it: the traces inside the capture, and the error bits after."""
    rows = []
    stream = torch.cuda.Stream(device=dev)
    for m in GRAPH_SIZES:
        x = (torch.randn((m, s.H), device=dev) * 0.1).bfloat16()
        ids = (
            torch.arange(m, device=dev, dtype=torch.int32).unsqueeze(1) * 7
            + torch.arange(s.topk, device=dev, dtype=torch.int32) * 61
        ) % s.E
        w = torch.full((m, s.topk), 1.0 / s.topk, device=dev)
        for t in (x, ids):
            dist.broadcast(t, 0, group=group)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(2):
                mm._forward_tp(moe, x, ids, w, m, layer=inst)
        torch.cuda.current_stream(dev).wait_stream(stream)
        torch.cuda.synchronize(dev)
        EVENTS.clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            mm._forward_tp(moe, x, ids, w, m, layer=inst)
        captured = list(EVENTS)
        EVENTS.clear()
        graph.replay()
        torch.cuda.synchronize(dev)
        err = inst.poll_errors()
        if rank == 0:
            print(
                f"graph  {m:5d}: traces in capture {len(captured)}, error bits {err}, "
                f"path {'>'.join(inst.last_path)}",
                flush=True,
            )
        if captured or err:
            rows.append(("graph", m, 0.0, captured or [("error_bits", float(err))]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--ag-rs",
        type=int,
        nargs="*",
        default=list(AG_RS_SIZES),
        help="ag_rs rows per rank",
    )
    ap.add_argument(
        "--ar", type=int, nargs="*", default=list(AR_SIZES), help="ar replicated rows"
    )
    ap.add_argument(
        "--moe", choices=("tp", "ep"), default="tp", help="the MegaMoE layer to sweep"
    )
    ap.add_argument(
        "--w2h-only",
        action="store_true",
        help="both TP instances w2h_only (SGLANG_GFX942_MEGA_TP_W2H_ONLY)",
    )
    ap.add_argument(
        "--bucket",
        action="store_true",
        help="pad ag_rs batches as forward() does (_bucket_rows)",
    )
    ap.add_argument(
        "--graph",
        action="store_true",
        help="then capture the ar instance's decode CUDA graphs (GRAPH_SIZES)",
    )
    args = ap.parse_args()
    world = 4
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    results = mp.Manager().dict()
    mp.spawn(worker, args=(world, port, args, results), nprocs=world, join=True)
    if any(results.get(r) is None for r in range(world)):
        sys.exit(1)
    total = 0.0
    for mode, m, dt, events in results[0]:
        total += sum(d for _, d in events)
    warm = {
        mode: [m for md, m, _, _ in results[0] if md == mode]
        for mode in ("ag_rs", "ar", "ep", "graph")
    }
    print(
        f"sizes that traced: ag_rs M_r {warm['ag_rs']}; ar M {warm['ar']}; ep rows per rank {warm['ep']}"
        + (f"; graph capture M {warm['graph']}" if args.graph else "")
    )
    print(f"total trace time (rank 0): {total:.1f} s")


if __name__ == "__main__":
    main()
