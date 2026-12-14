"""Ranges of the per-case ratios of run_subset.sh tags against a baseline tag (the 结论 table of the report).

Usage: python3 mytest/summary_ratios.py [--median] BASE_TAG TAG [TAG ...]   e.g. tp8_tuned c2x4_tp_m7ar c2x4_ep c2x4_base
Groups: mixed serving at concurrency 8 (matrix), mixed serving at concurrency 16-64 (conc), pure prefill, pure decode.
Ratios are TAG / BASE (time: < 1 is faster; throughput: > 1 is higher), over the cases both tags have; --median also
prints each group's median ratio (×median（×min–max，cases）).
"""

import statistics
import sys

from compare_two import load, prefill_tps


def ratios(base, other, group, metric):
    out = []
    for case, b in base.items():
        o = other.get(case)
        if o is None or group(case) is False:
            continue
        x, y = metric(b), metric(o)
        if x:
            out.append(y / x)
    return out


MEDIAN = False


def span(rs):
    if not rs:
        return "—"
    if MEDIAN:
        return (
            f"×{statistics.median(rs):.3f}（×{min(rs):.2f}–{max(rs):.2f}，{len(rs)}）"
        )
    return f"×{min(rs):.2f}–{max(rs):.2f}（{len(rs)}）"


GROUPS = {
    "混合服务 c8": lambda c: "mode=" not in c and "conc=" not in c,
    "高并发 c16–64": lambda c: "mode=" not in c and "conc=" in c,
    "纯 prefill": lambda c: c.startswith("mode=P"),
    "纯 decode": lambda c: c.startswith("mode=D"),
}
METRICS = {
    "混合服务 c8": [
        ("TTFT P90", "p90_ttft_ms"),
        ("TPOT", "mean_tpot_ms"),
        ("吞吐", "output_throughput"),
    ],
    "高并发 c16–64": [
        ("TTFT P90", "p90_ttft_ms"),
        ("TPOT", "mean_tpot_ms"),
        ("吞吐", "output_throughput"),
    ],
    "纯 prefill": [("TTFT", "mean_ttft_ms"), ("吞吐", prefill_tps)],
    "纯 decode": [("TPOT", "mean_tpot_ms"), ("吞吐", "output_throughput")],
}


def main():
    global MEDIAN
    args = sys.argv[1:]
    if args and args[0] == "--median":
        MEDIAN, args = True, args[1:]
    base_tag, tags = args[0], args[1:]
    base = load(base_tag)
    print("| 配置 | " + " | ".join(GROUPS) + " |")
    print("|---" * (len(GROUPS) + 1) + "|")
    for tag in tags:
        other = load(tag)
        cells = []
        for g, sel in GROUPS.items():
            parts = []
            for name, m in METRICS[g]:
                f = m if callable(m) else (lambda d, k=m: d[k])
                parts.append(f"{name} {span(ratios(base, other, sel, f))}")
            cells.append("，".join(parts))
        print(f"| {tag} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
