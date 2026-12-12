"""把 run_matrix.sh 的结果汇总成 Markdown / CSV 表格。
状态判定：TPOT 均值 <= 50ms 且 P90 <= 70ms 为“数值通过”。
输出：stdout（Markdown 表格），同时写出同名的 .md（可在 VS Code 里预览）和 .csv（Excel 可以直接打开）。
用法: [MODEL_TITLE=...] [PREFILL_COL=1] python3 summarize_matrix.py [results/matrix.jsonl] [输出前缀，默认 results/matrix_summary]
  MODEL_TITLE  表格标题里的模型名，默认 DeepSeek-V4.1-Flash
  PREFILL_COL  =1 时多输出一列“实际 prefill tok/s”（不算命中 cache 的输入 token）
  如果结果里有投机解码的 accept_length（例如 DSpark），会自动加一列“接受长度”。
  tag 里带 conc=N（run_conc_sweep.sh 写的）时按并发分组输出，并多一列“并发”；没有 conc 的按 8 处理。
"""
import csv
import json
import os
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "results/matrix.jsonl"
out_prefix = sys.argv[2] if len(sys.argv) > 2 else "results/matrix_summary"
TITLE = os.environ.get("MODEL_TITLE", "DeepSeek-V4.1-Flash")
TPOT_MEAN_MAX, TPOT_P90_MAX = 50, 70
PREFILL_COL = os.environ.get("PREFILL_COL") == "1"

res = {}
for line in open(src):
    if not line.strip():
        continue
    r = json.loads(line)
    kv = dict(x.split("=") for x in r.get("tag", "").split(";") if "=" in x)
    if not kv:
        continue
    res[(int(kv.get("conc", 8)), int(kv["isl"]), int(kv["osl"]), float(kv["cache"]))] = r  # 同一场景重跑过的话，取最后一次
ACCEPT_COL = any(r.get("accept_length") for r in res.values())
CONCS = sorted({k[0] for k in res})
CONC_COL = CONCS != [8]
CONC_STR = "/".join(map(str, CONCS))

fmt_len = lambda n: f"{n // 1024}K" if n >= 1024 else str(n)
HEAD = (["并发"] * CONC_COL + ["ISL/OSL", "目标 cache", "实际 cache", "TTFT P90(s)", "TPOT mean(ms)", "TPOT P90(ms)",
         "Output tok/s", "Total tok/s"] + (["实际 prefill tok/s"] if PREFILL_COL else [])
        + (["接受长度"] if ACCEPT_COL else []) + ["成功", "状态"])

rows = []  # ((conc, isl), row)
for (n, i, o, c), r in sorted(res.items()):
    cr = r.get("cache_report", {})
    hit = cr.get("cache_hit_rate_pct", float("nan"))
    mean, p90 = r["mean_tpot_ms"], r["p90_tpot_ms"]
    bad = [n for n, b in (("mean", mean > TPOT_MEAN_MAX), ("P90", p90 > TPOT_P90_MAX)) if b]
    status = "数值通过" if not bad else f"TPOT {'/'.join(bad)} 超标"
    row = [str(n)] * CONC_COL + [f"{fmt_len(i)}/{fmt_len(o)}", f"{c:.0%}", f"{hit:.2f}%", f"{r['p90_ttft_ms'] / 1000:.2f}",
           f"{mean:.2f}", f"{p90:.2f}", f"{r['output_throughput']:.2f}", f"{r['total_throughput']:.2f}"]
    if PREFILL_COL:
        row.append(f"{(r['total_input_tokens'] - cr.get('total_cached_tokens', 0)) / r['duration']:.2f}")
    if ACCEPT_COL:
        row.append(f"{r.get('accept_length') or 0:.2f}")
    rows.append(((n, i), row + [str(r["completed"]), status]))

md = [f"# {TITLE} SGLang 压测汇总（Concurrency {CONC_STR}）\n",
      f"判定标准：TPOT mean ≤ {TPOT_MEAN_MAX} ms 且 TPOT P90 ≤ {TPOT_P90_MAX} ms 为“数值通过”。"
      + ("“实际 prefill tok/s” = (输入 token − 命中 cache 的 token) / 测试时长。" if PREFILL_COL else "")
      + ("“接受长度”= 每次验证平均接受的 token 数（含验证步本身产出的 1 个）。" if ACCEPT_COL else "")
      + f"共 {len(rows)} 组，超标 {sum(r[-1] != '数值通过' for _, r in rows)} 组。"]
for g in sorted({g for g, _ in rows}):
    md += [f"\n## {fmt_len(g[1])}，Concurrency {g[0]}\n", "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    md += ["| " + " | ".join(r) + " |" for k, r in rows if k == g]
text = "\n".join(md) + "\n"
print(text)
open(out_prefix + ".md", "w").write(text)
with open(out_prefix + ".csv", "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig：Excel 打开中文不乱码
    w = csv.writer(f)
    w.writerow(HEAD)
    w.writerows(r for _, r in rows)
