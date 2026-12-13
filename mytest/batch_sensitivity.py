"""How much the prefill re-scoring of eval/correctness_check.py depends on what it is batched with: the same 48
prompt + output sequences (a correctness run's *_gen.json) re-scored alone (one at a time) and twice concurrently
(CONC at a time, the order shuffled), then compared position by position on the logprob of the output token.
Reported: positions whose token probability differs by more than 10x / 100x between two passes, positions whose
top-1 differs, and 'flips' (the token under 1% in one pass, over 10% in another: a severe event in one pass only).
Usage: URL=http://127.0.0.1:30000 TOKENIZER_MODEL=$MODEL python3 -I mytest/batch_sensitivity.py <gen.json> <tag> [conc]
  -> mytest/eval/results/batchsens_<tag>.json
"""

import json
import math
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval")
sys.path.insert(0, EVAL)
import correctness_check as cc  # noqa: E402


def score_all(items, conc, seed=None):
    order = list(range(len(items)))
    if seed is not None:
        random.Random(seed).shuffle(order)
    fresh = [
        {"prompt_ids": items[i]["prompt_ids"], "output_ids": items[i]["output_ids"]}
        for i in order
    ]
    with ThreadPoolExecutor(conc) as ex:
        done = list(ex.map(cc.score, fresh))
    out = [None] * len(items)
    for i, d in zip(order, done):
        out[i] = [(lp, top1) for _, lp, top1, _ in d["scored"]]
    return out


def compare(a, b):
    n = big10 = big100 = top = flips = 0
    worst = []
    for i, (sa, sb) in enumerate(zip(a, b)):
        for j, ((la, ta), (lb, tb)) in enumerate(zip(sa, sb)):
            n += 1
            d = abs(la - lb)
            big10 += d > math.log(10)
            big100 += d > math.log(100)
            top += ta != tb
            lo, hi = min(la, lb), max(la, lb)
            if lo < math.log(0.01) and hi > math.log(0.1):
                flips += 1
            worst.append((d, i, j, math.exp(la), math.exp(lb)))
    worst.sort(reverse=True)
    return {
        "positions": n,
        "diff_over_10x": big10,
        "diff_over_100x": big100,
        "top1_differs": top,
        "flips": flips,
        "worst": [
            {"seq": i, "pos": j, "p_a": pa, "p_b": pb} for _, i, j, pa, pb in worst[:5]
        ],
    }


def main(gen, tag, conc):
    items = json.load(open(gen))
    cc.urllib.request.urlopen(
        cc.urllib.request.Request(cc.URL + "/flush_cache", b"", method="POST"),
        timeout=60,
    ).read()
    alone = score_all(items, 1)
    b1 = score_all(items, conc, seed=1)
    b2 = score_all(items, conc, seed=2)
    alone2 = score_all(items, 1)
    res = {
        "tag": tag,
        "conc": conc,
        "alone_vs_alone": compare(alone, alone2),
        "alone_vs_batched": compare(alone, b1),
        "batched_vs_batched": compare(b1, b2),
    }
    json.dump(
        res, open(os.path.join(EVAL, "results", f"batchsens_{tag}.json"), "w"), indent=1
    )
    for k in ("alone_vs_alone", "alone_vs_batched", "batched_vs_batched"):
        r = res[k]
        print(
            f"{tag} {k}: {r['positions']} positions, >10x {r['diff_over_10x']}, >100x {r['diff_over_100x']}, "
            f"top1 differs {r['top1_differs']}, flips {r['flips']}; worst {r['worst'][:2]}"
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
