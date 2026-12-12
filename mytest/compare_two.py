"""Case-by-case comparison of two result tags of mytest/run_subset.sh (e.g. one deployment before / after a kernel
update): the key metric of each case for A and B and the ratio B / A, as Markdown.

Usage: python3 mytest/compare_two.py <tag_a>[=title] <tag_b>[=title]
"""

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(tag):
    out = {}
    pats = [f"{HERE}/eval/results/{tag}_*.jsonl", f"{HERE}/eval/pd_split/results/{tag}_*.jsonl"]
    for pat in pats:
        for f in glob.glob(pat):
            if ".orig." in f or "rerun" in f or "probe" in f or "smoke" in f:
                continue
            part = os.path.splitext(os.path.basename(f))[0][len(tag) + 1 :].split("_")[0]
            if part not in ("matrix", "conc", "prefill", "decode"):
                continue  # another tag sharing the prefix (c2x4_tp_m7_* under c2x4_tp)
            for line in open(f):
                d = json.loads(line)
                out[d["tag"]] = d
    return out


def prefill_tps(d):
    cached = (d.get("cache_report") or {}).get("total_cached_tokens") or 0
    return (d["total_input_tokens"] - cached) / d["duration"]


def label(tag):
    kv = dict(x.split("=") for x in tag.split(";"))
    isl = f"{int(kv['isl']) // 1024}K"
    osl = kv.get("osl", "")
    osl = {"1": "1", "512": "512", "350": "350", "800": "800"}.get(osl, f"{int(osl) // 1024}K" if osl else "")
    cache = kv.get("cache", "0")
    conc = kv.get("conc", "8")
    return isl, osl, cache, conc


def main():
    (ta, na), (tb, nb) = [(a.split("=", 1) + [a])[:2] for a in sys.argv[1:3]]
    a, b = load(ta), load(tb)
    groups = [
        ("混合服务（matrix c8 / 高并发）", lambda k: not k.startswith("mode="),
         [("TTFT P90 (s)", lambda d: d["p90_ttft_ms"] / 1e3, 2), ("TPOT mean (ms)", lambda d: d["mean_tpot_ms"], 2),
          ("Output tok/s", lambda d: d["output_throughput"], 0)]),
        ("纯 prefill", lambda k: k.startswith("mode=P"),
         [("TTFT mean (s)", lambda d: d["mean_ttft_ms"] / 1e3, 2), ("prefill tok/s", prefill_tps, 0)]),
        ("纯 decode", lambda k: k.startswith("mode=D"),
         [("TPOT mean (ms)", lambda d: d["mean_tpot_ms"], 2), ("Output tok/s", lambda d: d["output_throughput"], 0)]),
    ]
    for title, pick, metrics in groups:
        keys = [k for k in a if pick(k) and k in b]
        keys.sort(key=lambda k: (label(k)[3].zfill(3), int(label(k)[0][:-1]), label(k)[1], label(k)[2]))
        if not keys:
            continue
        print(f"#### {title}\n")
        head = "| ISL/OSL | cache | 并发 | " + " | ".join(f"{m} {na} / {nb} / 比值" for m, _, _ in metrics) + " |"
        print(head)
        print("|---|---|---|" + "---|" * len(metrics))
        for k in keys:
            isl, osl, cache, conc = label(k)
            cells = []
            for _, f, nd in metrics:
                va, vb = f(a[k]), f(b[k])
                cells.append(f"{va:.{nd}f} / {vb:.{nd}f} / {vb / va:.3f}")
            print(f"| {isl}/{osl} | {cache} | {conc} | " + " | ".join(cells) + " |")
        print()


if __name__ == "__main__":
    main()
