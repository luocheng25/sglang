"""Per-decode-step GPU time by kernel category from rocprofv3 kernel traces (mytest/profile_decode_pair.sh).

Usage: python3 mytest/analyze_kernel_trace.py <dir_a> [<dir_b> ...]
Each dir holds one instance's <pid>_kernel_trace.csv files (one per rank); steps are counted by the embedding
kernel, which every rank runs once per forward. Prints ms per step per category (mean over ranks) and the top
kernels of the first rank.
"""
import collections
import csv
import glob
import os
import re
import sys

CATEGORIES = [
    ("block-FP8 GEMM", r"_w8a8_block_fp8_matmul|_reduce_block_fp8_split_k"),
    ("attention core", r"_fused_gather_attn_dsv4|flash_mla|_fwd_kernel|sparse_attn|sparse_mla"),
    ("bf16 GEMM (wo_a etc.)", r"^Cijk_|wv_splitk|wvSplitK"),
    ("indexer", r"fp4_decode_logits|topk_split|topk_main|_index_q|_rope_tail_fake_quant|flash_index|_map_compact_selection|_gather_candidate|_candidate_|indexer"),
    ("MoE (MegaMoE / router)", r"a8w4_|mega_moe|topk_gating|_router_gemv|moe_|fused_moe|flydsl_moe|_moe|gemm[12]_a16w4"),
    ("collectives", r"ar_ll|allgather|all_gather|cross_device_reduce|ncclDevKernel|allreduce|all_reduce|reduce_scatter|quick_ar"),
]
STEP = re.compile(r"_vocab_parallel_embedding_kernel")


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append((r["Kernel_Name"], int(r["End_Timestamp"]) - int(r["Start_Timestamp"])))
    return rows


def categorize(name):
    for cat, pat in CATEGORIES:
        if re.search(pat, name):
            return cat
    return "other (mHC, norms, quant, elementwise, ...)"


def analyze(d):
    files = sorted(glob.glob(os.path.join(d, "*_kernel_trace.csv")))
    per_rank = []
    top = None
    for f in files:
        rows = load(f)
        steps = sum(1 for n, _ in rows if STEP.search(n))
        if steps == 0:
            continue
        cats = collections.Counter()
        for n, t in rows:
            cats[categorize(n)] += t
        per_rank.append({c: v / steps / 1e6 for c, v in cats.items()} | {"_steps": steps})
        if top is None:
            agg = collections.Counter()
            for n, t in rows:
                agg[n[:70]] += t
            top = [(n, v / steps / 1e6) for n, v in agg.most_common(12)]
    return per_rank, top


def main():
    # RANK=<i>: only the i-th trace file of each dir (windows are per process, so ranks can land outside decode)
    rank = os.environ.get("RANK")
    results = {d: analyze(d) for d in sys.argv[1:]}
    if rank is not None:
        results = {d: ([r[int(rank)]] if len(r) > int(rank) else [], t) for d, (r, t) in results.items()}
    cats = [c for c, _ in CATEGORIES] + ["other (mHC, norms, quant, elementwise, ...)"]
    print("| category (ms / step, mean over ranks) | " + " | ".join(os.path.basename(d.rstrip("/")) for d in results) + " |")
    print("|---|" + "---|" * len(results))
    for c in cats + ["TOTAL GPU time"]:
        cells = []
        for d, (ranks, _) in results.items():
            if not ranks:
                cells.append("—")
                continue
            if c == "TOTAL GPU time":
                v = sum(sum(x for k, x in r.items() if not k.startswith("_")) for r in ranks) / len(ranks)
            else:
                v = sum(r.get(c, 0.0) for r in ranks) / len(ranks)
            cells.append(f"{v:.2f}")
        print(f"| {c} | " + " | ".join(cells) + " |")
    for d, (ranks, top) in results.items():
        print(f"\n{d}: steps per rank {[r['_steps'] for r in ranks]}; top kernels (rank 0, ms / step):")
        for n, v in top or []:
            print(f"  {v:6.3f}  {n}")


if __name__ == "__main__":
    main()
