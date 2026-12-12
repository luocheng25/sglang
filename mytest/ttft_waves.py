"""Per-request TTFT of ttft_details.sh runs, by arrival wave (closed loop at concurrency C with equal output lengths:
requests i*C .. i*C + C - 1 start together), next to the run's percentiles.

Usage: python3 mytest/ttft_waves.py [--conc 8] title=run.json [title=run.json ...]
"""

import argparse
import json
import statistics


def load(path):
    with open(path) as f:
        return json.loads(f.readlines()[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    runs = [(r.split("=", 1) + [r])[:2] for r in args.runs]
    data = {t: load(p) for t, p in runs}
    for t, d in data.items():
        tt = sorted(d["ttfts"])
        q = lambda p: tt[min(len(tt) - 1, int(p * len(tt)))]
        print(f"{t}: n {len(tt)}, mean {statistics.mean(tt):.3f} s, P50 {q(0.5):.3f}, P90 {q(0.9):.3f}, "
              f"P99 {q(0.99):.3f}, max {tt[-1]:.3f}")
    waves = max(len(d["ttfts"]) for d in data.values()) // args.conc
    print("\n| wave | " + " | ".join(f"{t}: TTFT per request (s), sorted" for t in data) + " |")
    print("|---|" + "---|" * len(data))
    for w in range(waves):
        cells = []
        for d in data.values():
            part = sorted(d["ttfts"][w * args.conc : (w + 1) * args.conc])
            cells.append(" ".join(f"{x:.2f}" for x in part))
        print(f"| {w} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
