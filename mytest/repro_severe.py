"""Reproduces the 'severe' events of eval/correctness_check.py: a greedy-generated token that the model's own prefill
re-scoring gives under 1%. Repeats its generation (48 prompts, greedy, CONC concurrent) and re-scoring for a number of
rounds, then probes every event on the same deployment:
  rescore  the same prompt + output re-scored again (is the prefill side stable?);
  alone    the prompt generated again alone, 3 times (does decode repeat the token without concurrent requests?);
  next     prompt + output[:pos], one token by prefill (what prefill picks there);
  redecode prompt + output[:pos - 8], 9 tokens: the last 9 by decode steps (does decode pick the token again, given
           the same context, with nothing else running?).
Usage (any dir): URL=http://127.0.0.1:30000 TOKENIZER_MODEL=$MODEL python3 -I mytest/repro_severe.py <tag> [rounds] [conc]
  -> mytest/eval/results/severe_<tag>.json and a summary on screen
"""

import json
import math
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval")
sys.path.insert(0, EVAL)
import correctness_check as cc  # noqa: E402


def flush():
    req = urllib.request.Request(cc.URL + "/flush_cache", b"", method="POST")
    urllib.request.urlopen(req, timeout=60).read()
    time.sleep(2)


def one_round(conc):
    with ThreadPoolExecutor(conc) as ex:
        items = list(ex.map(cc.generate, cc.PROMPTS))
    flush()
    with ThreadPoolExecutor(conc) as ex:
        items = list(ex.map(cc.score, items))
    return items


def events_of(items):
    out, mismatches = [], 0
    for i, it in enumerate(items):
        for j, (t, lp, top1, top1_lp) in enumerate(it["scored"]):
            if t != top1:
                mismatches += 1
                if lp < cc.SEVERE_LP:
                    out.append(
                        {
                            "prompt_index": i,
                            "prompt": it["prompt"],
                            "pos": j,
                            "token": t,
                            "p_token": math.exp(lp),
                            "top1": top1,
                            "p_top1": math.exp(top1_lp),
                            "prompt_ids": it["prompt_ids"],
                            "output_ids": it["output_ids"],
                        }
                    )
    return out, mismatches


def gen(ids, n):
    r = cc.post(
        "/generate",
        {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": n}},
    )
    return r["output_ids"]


def probe(ev):
    ids, out, pos, tok = ev["prompt_ids"], ev["output_ids"], ev["pos"], ev["token"]
    res = {}
    rescored = [
        cc.score({"prompt_ids": ids, "output_ids": out})["scored"][pos]
        for _ in range(2)
    ]
    res["rescore_p_token"] = [math.exp(s[1]) for s in rescored]
    res["rescore_top1"] = [cc.TOK.decode([s[2]]) for s in rescored]
    alone = []
    for _ in range(3):
        o = cc.generate(ev["prompt"])["output_ids"]
        div = next((k for k, (a, b) in enumerate(zip(o, out)) if a != b), None)
        alone.append(
            {
                "first_diff": div,
                "token_at_pos": cc.TOK.decode([o[pos]]) if len(o) > pos else None,
            }
        )
    res["alone"] = alone
    res["next_by_prefill"] = cc.TOK.decode(gen(ids + out[:pos], 1))
    k = min(8, pos)
    red = gen(ids + out[: pos - k], k + 1)
    res["redecode_tail"] = cc.TOK.decode(red)
    res["redecode_token_at_pos"] = cc.TOK.decode([red[k]]) if len(red) > k else None
    res["redecode_matches_prefix"] = red[:k] == out[pos - k : pos]
    return res


def main(tag, rounds, conc):
    t0 = time.time()
    rounds_log, events = [], []
    for r in range(rounds):
        items = one_round(conc)
        ev, mismatches = events_of(items)
        n_tok = sum(len(it["output_ids"]) for it in items)
        rounds_log.append(
            {"round": r, "tokens": n_tok, "mismatch": mismatches, "severe": len(ev)}
        )
        for e in ev:
            e["round"] = r
        events += ev
        print(
            f"[{time.time() - t0:6.0f} s] round {r}: mismatch {1000 * mismatches / n_tok:.2f}/1k, severe {len(ev)} "
            + " ".join(
                f"{e['prompt'][:24]!r}@{e['pos']}:{cc.TOK.decode([e['token']])!r}"
                for e in ev
            ),
            flush=True,
        )
    for e in events:
        e["probe"] = probe(e)
        p = e["probe"]
        print(
            f"event round {e['round']} {e['prompt'][:40]!r} pos {e['pos']}: {cc.TOK.decode([e['token']])!r} "
            f"p={e['p_token']:.2e} vs {cc.TOK.decode([e['top1']])!r} p={e['p_top1']:.2f} | rescore p {p['rescore_p_token']} "
            f"top1 {p['rescore_top1']} | alone {[a['token_at_pos'] for a in p['alone']]} "
            f"first diffs {[a['first_diff'] for a in p['alone']]} | next by prefill {p['next_by_prefill']!r} | "
            f"redecode at pos {p['redecode_token_at_pos']!r} (prefix kept {p['redecode_matches_prefix']})",
            flush=True,
        )
    for e in events:
        e["token_text"], e["top1_text"] = (
            cc.TOK.decode([e["token"]]),
            cc.TOK.decode([e["top1"]]),
        )
        e["context"] = cc.TOK.decode(
            e["output_ids"][max(0, e["pos"] - 15) : e["pos"] + 1]
        )
    total = sum(x["tokens"] for x in rounds_log)
    summary = {
        "tag": tag,
        "rounds": rounds,
        "conc": conc,
        "tokens": total,
        "severe": len(events),
        "severe_rounds": sum(1 for x in rounds_log if x["severe"]),
        "mismatch_per_1k": 1000 * sum(x["mismatch"] for x in rounds_log) / total,
    }
    out = {"summary": summary, "rounds": rounds_log, "events": events}
    json.dump(
        out,
        open(os.path.join(EVAL, "results", f"severe_{tag}.json"), "w"),
        ensure_ascii=False,
        indent=1,
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main(
        sys.argv[1],
        int(sys.argv[2]) if len(sys.argv) > 2 else 15,
        int(sys.argv[3]) if len(sys.argv) > 3 else cc.CONC,
    )
