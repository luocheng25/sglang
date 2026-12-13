"""_build_routes (mega_moe_gfx942.py's one-launch routing of the MegaMoE layers) against the torch ops it replaced,
over its padding modes: no count, the batch's non-padded count on device (less start) and a host count, with rows
past n (bucketed / split batches), int32 and int64 ids, a routed scale and rows routed nowhere; with the shared
expert's column (TP) and without it (EP).
Usage: . mytest/env_dsv41.sh; HIP_VISIBLE_DEVICES=0 python mytest/test_mega_routes.py
"""

import itertools
import sys

import torch

from sglang.srt.layers.moe import mega_moe_gfx942 as mm

E, K = 384, 6


def reference(ids, weights, per, scale, real, shared):
    n = ids.shape[0]
    ids = ids.to(torch.int32)
    weights = weights.to(torch.float32) * scale
    if real is not None:
        ids = ids.masked_fill(
            (torch.arange(n, device=ids.device) >= real).unsqueeze(1), -1
        )
    w = K + int(shared)
    route = torch.full((per, w), -1, dtype=torch.int32, device=ids.device)
    wts = torch.zeros((per, w), dtype=torch.float32, device=ids.device)
    route[:n, :K] = ids
    wts[:n, :K] = weights
    if shared:
        route[:n, K] = torch.where(ids[:, 0] >= 0, E, -1)
        wts[:n, K] = 1.0
    return route, wts


def main():
    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(0)
    failures = 0
    cases = itertools.product(
        (0, 1, 5, 16, 63, 64, 300),
        (0, 3, 256),
        ("none", "device", "host"),
        (torch.int32, torch.int64),
        (True, False),
    )
    for n, extra, mode, dtype, shared in cases:
        per = n + extra
        if per == 0:
            continue
        ids = (
            torch.stack(
                [torch.randperm(E, generator=g, device=dev)[:K] for _ in range(n)]
            )
            if n
            else torch.empty((0, K), dtype=torch.int64, device=dev)
        )
        ids = ids.to(dtype)
        if n > 2:
            ids[1] = -1  # a row the top-K routed nowhere
        weights = torch.rand((n, K), generator=g, device=dev)
        start = 2 if mode == "device" else 0
        non_padded = torch.tensor(
            [max(n - 1, 0) + start], dtype=torch.int64, device=dev
        )
        real = None
        real_t = real_i = None
        if mode == "device":
            real_t, real = non_padded, max(n - 1, 0)
        elif mode == "host":
            real_i = real = max(n - 2, 0)
        got = mm._build_routes(
            ids, weights, per, E, 1.5, real_t, real_i, start, shared=shared
        )
        want = reference(ids, weights, per, 1.5, real, shared)
        ok = torch.equal(got[0], want[0]) and torch.allclose(
            got[1], want[1], rtol=0, atol=0
        )
        if not ok:
            failures += 1
            print(f"FAIL n={n} per={per} mode={mode} dtype={dtype} shared={shared}")
    print("ALL OK" if failures == 0 else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
