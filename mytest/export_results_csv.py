"""Key metrics of every case of run_subset.sh tags as CSV (results_scheme_c_mi325x.csv behind the report).

Usage: python3 mytest/export_results_csv.py TAG [TAG ...] > mytest/results_scheme_c_mi325x.csv
Reads mytest/eval/pd_split/results/<TAG>_{decode,prefill}_scen<N>.jsonl and mytest/eval/results/<TAG>_{conc,matrix}.jsonl
(re-runs already merged in; the *.orig.jsonl backups and the <TAG>_rerun* / probe files are skipped).
"""

import csv
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PART = re.compile(r"(matrix|conc|(prefill|decode)_scen\d)")
COLS = [
    "config", "part", "case", "completed", "max_concurrency",
    "ttft_mean_s", "ttft_p50_s", "ttft_p90_s", "ttft_p99_s", "tpot_mean_ms", "tpot_p90_ms",
    "output_tok_s", "total_tok_s", "prefill_tok_s", "cache_hit_pct", "duration_s",
]


def files(tag):
    for d in ("eval/pd_split/results", "eval/results"):
        for f in sorted(glob.glob(f"{HERE}/{d}/{tag}_*.jsonl")):
            part = os.path.basename(f)[len(tag) + 1 : -len(".jsonl")]
            if PART.fullmatch(part):
                yield part, f


def row(tag, part, d):
    cache = d.get("cache_report") or {}
    cached = cache.get("total_cached_tokens") or 0
    ms = lambda k: round(d[k] / 1000, 3)
    return [
        tag, part, d["tag"], d["completed"], d["max_concurrency"],
        ms("mean_ttft_ms"), ms("median_ttft_ms"), ms("p90_ttft_ms"), ms("p99_ttft_ms"),
        round(d["mean_tpot_ms"], 2), round(d["p90_tpot_ms"], 2),
        round(d["output_throughput"], 1), round(d["total_throughput"], 1),
        round((d["total_input_tokens"] - cached) / d["duration"], 1),
        cache.get("cache_hit_rate_pct", 0.0), round(d["duration"], 1),
    ]


def main():
    out = csv.writer(sys.stdout)
    out.writerow(COLS)
    for tag in sys.argv[1:]:
        for part, f in files(tag):
            for line in open(f):
                out.writerow(row(tag, part, json.loads(line)))


if __name__ == "__main__":
    main()
