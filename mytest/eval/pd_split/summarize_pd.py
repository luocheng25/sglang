"""汇总纯P / 纯D 压测结果，按 SLO 判定，并给出每组"满足 SLO 的最大并发"。
用法: python3 summarize_pd.py results/xxx.jsonl [--slo ttft_mean=2000,ttft_p95=4000,...] [--out 前缀]
  SLO 键 = {ttft,tpot,itl,e2e}_{mean,p50,p90,p95,p99}，单位 ms（对应 bench_serving 的 mean/median/p90/... 字段）。
  不给 --slo 时用场景 1 的 SLO：ttft_mean=8000,tpot_mean=50（纯P、纯D 都用这两项）。
输出：stdout 和 <前缀>.md / <前缀>.csv，前缀默认是结果文件名去掉 .jsonl 加 _summary。
"""
import argparse
import csv
import json

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--slo", default="")
ap.add_argument("--out")
a = ap.parse_args()
out = a.out or a.src.removesuffix(".jsonl") + "_summary"
STAT = {"mean": "mean", "p50": "median", "p90": "p90", "p95": "p95", "p99": "p99"}
# 场景 1 的 SLO：avg TTFT ≤ 8 s 且 avg TPOT ≤ 50 ms，纯P、纯D 都按这两项判断。
# 纯P 输出只有 1 个 token，bench_serving 记 TPOT = 0，所以对纯P 实际只有 TTFT 起作用。
DEFAULT_SLO = {"P": "ttft_mean=8000,tpot_mean=50", "D": "ttft_mean=8000,tpot_mean=50"}


def parse_slo(s):
    return {k: float(v) for k, v in (x.split("=") for x in s.split(",") if x)}


def field(r, key):  # "ttft_p95" -> r["p95_ttft_ms"]
    m, st = key.split("_")
    return r[f"{STAT[st]}_{m}_ms"]


res = {}
for line in open(a.src):
    if line.strip():
        r = json.loads(line)
        kv = dict(x.split("=") for x in r.get("tag", "").split(";") if "=" in x)
        if "mode" in kv:
            res[(kv["mode"], int(kv["isl"]), int(kv["osl"]), float(kv["cache"]), int(kv["conc"]))] = (kv, r)

fmt_len = lambda n: f"{n // 1024}K" if n >= 1024 else str(n)
s = lambda ms: f"{ms / 1000:.2f}"
md, csv_rows = [], []
for mode in ("P", "D"):
    items = sorted((k, v) for k, v in res.items() if k[0] == mode)
    if not items:
        continue
    slo = parse_slo(a.slo or DEFAULT_SLO[mode])
    slo_txt = ", ".join(f"{k} ≤ {v:g} ms" for k, v in slo.items())
    accept = any(r.get("accept_length") for _, (_, r) in items)
    if mode == "P":
        title = "纯 Prefill（输出=1）"
        head = ["并发", "目标 cache", "实际 cache", "TTFT mean(s)", "P50(s)", "P90(s)", "P95(s)", "P99(s)",
                "input tok/s", "实际 prefill tok/s", "成功", "SLO"]
        group = lambda k: (k[1], k[3])
        gname = lambda g: f"输入 {fmt_len(g[0])}，cache {g[1]:.0%}"
    else:
        title = "纯 Decode（cache 100%）"
        head = ["并发", "TPOT mean(ms)", "P50(ms)", "P90(ms)", "P95(ms)", "P99(ms)", "ITL P99(ms)",
                "output tok/s", "单用户 tok/s"] + ["接受长度"] * accept + ["成功", "SLO"]
        group = lambda k: (k[1], k[2])
        gname = lambda g: f"输入 {fmt_len(g[0])} / 输出 {fmt_len(g[1])}"
    method = {kv.get("method") for _, (kv, _) in items} - {None}
    csv_rows.append(["mode", "isl", "cache" if mode == "P" else "osl"] + head)
    md += [f"# {title}{'，方法 ' + '/'.join(sorted(method)) if method else ''}\n", f"SLO：{slo_txt}。\n"]
    for g in sorted({group(k) for k, _ in items}):
        rows, best = [], None
        for k, (kv, r) in items:
            if group(k) != g:
                continue
            bad = [x for x, lim in slo.items() if field(r, x) > lim]
            ok = not bad and r["completed"] > 0
            # 超标原因：指标名 实测值 > 上限（TTFT 用秒，TPOT / ITL 用毫秒）
            def why(x):
                m, st = x.split("_"); v, lim = field(r, x), slo[x]
                name = f"{m.upper()} {'mean' if st == 'mean' else st.upper()}"
                return f"{name} {v / 1000:.2f} s > {lim / 1000:g} s" if m in ("ttft", "e2e") else f"{name} {v:.2f} ms > {lim:g} ms"
            if ok:
                best = max(best or 0, k[4])
            st = "通过" if ok else ("超标：" + "，".join(map(why, bad)) if bad else "失败：无成功请求")
            if mode == "P":
                cr = r.get("cache_report") or {}
                eff = (r["total_input_tokens"] - cr.get("total_cached_tokens", 0)) / r["duration"]
                row = [k[4], f"{k[3]:.0%}", f"{cr.get('cache_hit_rate_pct', float('nan')):.1f}%",
                       s(r["mean_ttft_ms"]), s(r["median_ttft_ms"]), s(r["p90_ttft_ms"]), s(r["p95_ttft_ms"]),
                       s(r["p99_ttft_ms"]), f"{r['input_throughput']:.0f}", f"{eff:.0f}", r["completed"], st]
            else:
                row = [k[4]] + [f"{r[f'{x}_tpot_ms']:.2f}" for x in ("mean", "median", "p90", "p95", "p99")] + [
                    f"{r['p99_itl_ms']:.2f}", f"{r['output_throughput']:.0f}", f"{1000 / r['mean_tpot_ms']:.1f}"]
                row += [f"{r.get('accept_length') or 0:.2f}"] * accept + [r["completed"], st]
            rows.append([str(x) for x in row])
            csv_rows.append([mode, g[0], g[1]] + rows[-1])
        md += [f"\n## {gname(g)} — 满足 SLO 的最大并发：{best if best else '无'}\n",
               "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        md += ["| " + " | ".join(r) + " |" for r in rows]
    md.append("")
text = "\n".join(md) + "\n"
print(text)
open(out + ".md", "w").write(text)
with open(out + ".csv", "w", newline="", encoding="utf-8-sig") as f:
    csv.writer(f).writerows(csv_rows)
