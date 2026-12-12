"""把通用矩阵结果压成透视表（行 = ISL×cache 或 ISL×OSL，列 = 并发）。
用法: python3 pivot_pd.py results/pure_prefill.jsonl [results/pure_decode_fake.jsonl ...]
纯P 输出：TTFT mean(s)，TTFT P90(s)，实际 prefill tok/s（每行取各并发的平均）。
纯D 输出：TPOT mean(ms)，TPOT P90(ms)，output tok/s；有 accept_length 时再加接受长度。
"""
import json
import sys


def load(path):
    res = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            kv = dict(x.split("=") for x in r.get("tag", "").split(";") if "=" in x)
            if "mode" in kv:
                res[(kv["mode"], int(kv["isl"]), int(kv["osl"]), float(kv["cache"]), int(kv["conc"]))] = r
    return res


K = lambda n: f"{n // 1024}K" if n >= 1024 else str(n)


def table(title, rows_keys, concs, cell, row_label, extra=None):
    head = ["", *[f"并发 {c}" for c in concs]] + ([extra[0]] if extra else [])
    out = [f"**{title}**\n", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for rk, by_c in rows_keys:
        cells = [cell(by_c[c]) if c in by_c else "—" for c in concs]
        if extra:
            cells.append(extra[1](list(by_c.values())))
        out.append("| " + " | ".join([row_label(rk), *cells]) + " |")
    return "\n".join(out) + "\n"


for path in sys.argv[1:]:
    res = load(path)
    for mode in ("P", "D"):
        items = {k: r for k, r in res.items() if k[0] == mode}
        if not items:
            continue
        concs = sorted({k[4] for k in items})
        groups = {}
        for k, r in items.items():
            gk = (k[1], k[3]) if mode == "P" else (k[1], k[2])
            groups.setdefault(gk, {})[k[4]] = r
        rows = sorted(groups.items())
        print(f"<!-- {path} -->\n")
        if mode == "P":
            lab = lambda g: f"{K(g[0])} / cache {g[1]:.0%}"
            eff = lambda r: (r["total_input_tokens"] - (r.get("cache_report") or {}).get("total_cached_tokens", 0)) / r["duration"]
            print(table("TTFT mean (s)", rows, concs, lambda r: f"{r['mean_ttft_ms'] / 1000:.2f}", lab,
                        ("实际 prefill tok/s", lambda rs: f"{sum(map(eff, rs)) / len(rs):.0f}")))
            print(table("TTFT P90 (s)", rows, concs, lambda r: f"{r['p90_ttft_ms'] / 1000:.2f}", lab))
        else:
            lab = lambda g: f"{K(g[0])} / {K(g[1])}"
            print(table("TPOT mean (ms)", rows, concs, lambda r: f"{r['mean_tpot_ms']:.2f}", lab))
            print(table("TPOT P90 (ms)", rows, concs, lambda r: f"{r['p90_tpot_ms']:.2f}", lab))
            print(table("Output tok/s", rows, concs, lambda r: f"{r['output_throughput']:.0f}", lab))
            if any(r.get("accept_length") for r in items.values()):
                print(table("接受长度", rows, concs, lambda r: f"{r.get('accept_length') or 0:.2f}", lab))
