"""Side-by-side tables (Markdown, Chinese) for the benchmark subset of mytest/run_subset.sh.

Usage: python3 mytest/compare_results.py TAG[=标题] [TAG[=标题] ...] > report.md
Columns: the guide's published TP8 numbers (dsv4.1-flash-mi325x-performance-1209.md, "文档 TP8") and every TAG's own
results from mytest/eval/results/<TAG>_{matrix,conc}.jsonl and mytest/eval/pd_split/results/<TAG>_{prefill,decode}_*.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R1 = os.path.join(HERE, "eval", "results")
R2 = os.path.join(HERE, "eval", "pd_split", "results")

# The guide's TP8 / EP1 results (dsv4.1-flash-mi325x-performance-1209.md) for the subset.
# matrix / conc: (TTFT P90 s, TPOT mean ms, TPOT P90 ms, output tok/s, total tok/s)
DOC_MIX = {
    "isl=32768;osl=512;cache=0": (8.92, 24.46, 32.01, 232.20, 15092.78),
    "isl=32768;osl=1024;cache=0": (8.97, 20.74, 24.53, 310.50, 10246.57),
    "isl=32768;osl=1024;cache=0.6": (3.74, 18.29, 20.04, 387.19, 12777.11),
    "isl=32768;osl=1024;cache=0.9": (1.22, 17.24, 17.73, 441.30, 14562.75),
    "isl=65536;osl=1024;cache=0": (18.15, 24.80, 32.46, 228.84, 14874.67),
    "isl=65536;osl=1024;cache=0.6": (7.60, 19.93, 23.17, 326.22, 21204.00),
    "isl=65536;osl=1024;cache=0.9": (2.08, 17.68, 18.62, 417.05, 27108.03),
    "isl=131072;osl=1024;cache=0": (37.68, 33.32, 49.23, 147.41, 19015.41),
    "isl=131072;osl=1024;cache=0.6": (15.79, 23.50, 30.01, 244.71, 31567.41),
    "isl=131072;osl=1024;cache=0.9": (4.21, 18.60, 20.53, 376.08, 48514.16),
    "isl=32768;osl=1024;cache=0;conc=16": (16.93, 27.25, 34.33, 436.04, 14389.19),
    "isl=32768;osl=1024;cache=0;conc=32": (33.03, 38.21, 52.18, 566.53, 18695.42),
    "isl=32768;osl=1024;cache=0;conc=64": (66.09, 59.62, 88.05, 668.77, 22069.36),
    "isl=65536;osl=1024;cache=0;conc=16": (34.46, 35.95, 50.42, 290.28, 18868.42),
    "isl=65536;osl=1024;cache=0;conc=64": (134.37, 96.37, 154.14, 377.22, 24519.62),
    "isl=131072;osl=1024;cache=0;conc=16": (71.35, 54.25, 84.36, 170.61, 22008.45),
}
# pure prefill: (TTFT mean s, TTFT P90 s, prefill tok/s)
DOC_P1 = {
    (32768, "0", 4): (4.24, 4.44, 29528), (32768, "0", 16): (15.83, 17.95, 29248),
    (32768, "0.9", 4): (0.52, 0.56, 24905), (32768, "0.9", 16): (1.80, 2.36, 27306),
    (65536, "0", 4): (8.65, 9.13, 28904), (65536, "0", 16): (32.30, 36.85, 28640),
    (65536, "0.9", 4): (0.98, 1.00, 26228), (65536, "0.9", 16): (3.56, 4.20, 27079),
    (131072, "0", 4): (17.96, 19.04, 27811), (131072, "0", 16): (67.05, 76.30, 27603),
    (131072, "0.9", 4): (2.01, 2.51, 25801), (131072, "0.9", 16): (7.35, 8.20, 25883),
}
# scenario 2 / 3 pure prefill: (TTFT mean, P50, P90, P95, P99 s, prefill tok/s)
DOC_P2 = {4: (1.41, 1.44, 1.81, 1.81, 1.94, 27285), 8: (2.68, 2.96, 2.96, 2.96, 3.33, 27446),
          16: (5.25, 5.94, 5.98, 5.98, 6.09, 27337), 32: (10.30, 11.33, 11.93, 11.95, 11.96, 27474)}
DOC_P3 = {4: (0.34, 0.34, 0.34, 0.40, 0.40, 23479), 8: (0.62, 0.64, 0.65, 0.79, 0.79, 24801),
          16: (1.15, 1.21, 1.40, 1.48, 1.48, 26383), 32: (2.21, 2.38, 2.38, 2.57, 2.77, 27053)}
# pure decode (fake prefill): (TPOT mean, P90 ms, output tok/s)
DOC_D1 = {8: (17.14, 17.21, 461), 32: (20.61, 20.86, 1493)}  # 32K / 1K
DOC_D2 = {4: (16.30, 16.42, 243), 16: (19.05, 19.26, 811)}  # 65536 / 800
DOC_D3 = {4: (16.18, 16.24, 245), 8: (17.07, 17.25, 454), 16: (18.79, 19.06, 813), 32: (20.21, 20.83, 1458)}  # 20480/350


def load(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            out[d["tag"]] = d
    return out


def kv(tag):
    return dict(x.split("=") for x in tag.split(";"))


def f(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def prefill_tps(d):
    cached = (d.get("cache_report") or {}).get("total_cached_tokens") or 0
    return (d["total_input_tokens"] - cached) / d["duration"]


def main():
    tags = [a.split("=", 1) for a in sys.argv[1:]]
    tags = [(t[0], t[1] if len(t) > 1 else t[0]) for t in tags]
    cols = ["文档 TP8"] + [t[1] for t in tags]
    head = lambda first: "| " + " | ".join(first + cols) + " |\n|" + "---|" * (len(first) + len(cols))

    mix = {t: {**load(f"{R1}/{t}_matrix.jsonl"), **load(f"{R1}/{t}_conc.jsonl")} for t, _ in tags}
    print("## 混合服务（matrix 并发 8 / conc 并发扫描）\n")
    for metric, idx, key, nd in [("TTFT P90 (s)", 0, "p90_ttft_ms", 2), ("TPOT mean (ms)", 1, "mean_tpot_ms", 2),
                                 ("TPOT P90 (ms)", 2, "p90_tpot_ms", 2), ("Output tok/s", 3, "output_throughput", 0),
                                 ("Total tok/s", 4, "total_throughput", 0)]:
        print(f"### {metric}\n")
        print(head(["ISL/OSL", "cache", "并发"]))
        for tag, doc in DOC_MIX.items():
            k = kv(tag)
            row = [f"{int(k['isl'])//1024}K/{int(k['osl'])//1024 or 0.5}K".replace("0.5K", "512"), k["cache"], k.get("conc", "8")]
            vals = [doc[idx]]
            for t, _ in tags:
                d = mix[t].get(tag)
                vals.append(None if d is None else d[key] / (1e3 if key.endswith("ttft_ms") else 1))
            print("| " + " | ".join(row + [f(v, nd) for v in vals]) + " |")
        print()

    print("## 纯 Prefill（输出 1）\n")
    print("### 场景 1：TTFT mean (s) / 实际 prefill tok/s\n")
    print(head(["ISL", "cache", "并发"]))
    p1 = {t: load(f"{R2}/{t}_prefill_scen1.jsonl") for t, _ in tags}
    for (isl, c, conc), doc in DOC_P1.items():
        tag = f"mode=P;isl={isl};osl=1;cache={c};conc={conc}"
        vals = [f"{doc[0]:.2f} / {doc[2]:.0f}"]
        for t, _ in tags:
            d = p1[t].get(tag)
            vals.append("—" if d is None else f"{d['mean_ttft_ms']/1e3:.2f} / {prefill_tps(d):.0f}")
        print("| " + " | ".join([f"{isl//1024}K", c, str(conc)] + vals) + " |")
    print()
    for name, docs, isl, c in [("场景 2（65536，命中 85%）", DOC_P2, 65536, "0.85"), ("场景 3（20480，命中 90%）", DOC_P3, 20480, "0.9")]:
        print(f"### {name}：TTFT mean / P90 / P99 (s)，实际 prefill tok/s\n")
        print(head(["并发"]))
        res = {t: load(f"{R2}/{t}_prefill_scen{2 if isl == 65536 else 3}.jsonl") for t, _ in tags}
        for conc, doc in docs.items():
            tag = f"mode=P;isl={isl};osl=1;cache={c};conc={conc}"
            vals = [f"{doc[0]:.2f} / {doc[2]:.2f} / {doc[4]:.2f}，{doc[5]}"]
            for t, _ in tags:
                d = res[t].get(tag)
                vals.append("—" if d is None else
                            f"{d['mean_ttft_ms']/1e3:.2f} / {d['p90_ttft_ms']/1e3:.2f} / {d['p99_ttft_ms']/1e3:.2f}，{prefill_tps(d):.0f}")
            print("| " + " | ".join([str(conc)] + vals) + " |")
        print()

    print("## 纯 Decode（文档：fake prefill；本次：warm，真实缓存 KV）\n")
    for name, docs, isl, osl, n in [("场景 1（32K / 1K）", DOC_D1, 32768, 1024, 1), ("场景 2（65536 / 800）", DOC_D2, 65536, 800, 2),
                                    ("场景 3（20480 / 350）", DOC_D3, 20480, 350, 3)]:
        print(f"### {name}：TPOT mean / P90 (ms)，output tok/s\n")
        print(head(["并发"]))
        res = {t: load(f"{R2}/{t}_decode_scen{n}.jsonl") for t, _ in tags}
        for conc, doc in docs.items():
            vals = [f"{doc[0]:.2f} / {doc[1]:.2f}，{doc[2]}"]
            for t, _ in tags:
                d = next((v for k, v in res[t].items() if k.endswith(f"isl={isl};osl={osl};cache=1;conc={conc}")), None)
                vals.append("—" if d is None else f"{d['mean_tpot_ms']:.2f} / {d['p90_tpot_ms']:.2f}，{d['output_throughput']:.0f}")
            print("| " + " | ".join([str(conc)] + vals) + " |")
        print()


if __name__ == "__main__":
    main()
