"""长上下文正确性（大海捞针）：在 L token 的文本里，按深度埋一个 6 位暗号，最后让模型回答。
直接在 token 层拼接（避免 decode/encode 长度漂移），chat 模式格式：
  <bos><User> filler[:d] + needle + filler[d:] + question <Assistant></think>
用法: python3 -I needle_check.py <tag> <tokenizer_dir> <corpus_ids_json> [lengths] [depths]
结果: results/needle_<tag>.json + 屏幕汇总
"""
import json
import os
import random
import re
import sys
import time
import urllib.request

from tokenizers import Tokenizer

URL = os.environ.get("URL", "http://127.0.0.1:30000")  # 多实例时用 URL=http://127.0.0.1:<port> 指定
tag, tok_dir, corpus = sys.argv[1], sys.argv[2], sys.argv[3]
LENS = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "32768,65536,131072").split(",")]
DEPTHS = [float(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0.1,0.5,0.9").split(",")]
tok = Tokenizer.from_file(f"{tok_dir}/tokenizer.json")
ids = json.load(open(corpus))
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
head = enc("<｜begin▁of▁sentence｜><｜User｜>")
tail_q = enc("\n\nQuestion: What is the secret passcode mentioned in the text above? Answer with only the number.")
tail_a = enc("<｜Assistant｜></think>")


def post(body):
    req = urllib.request.Request(URL + "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def flush():
    urllib.request.urlopen(urllib.request.Request(URL + "/flush_cache", b"", method="POST"), timeout=60).read()


rng = random.Random(1234)
res = []
for L in LENS:
    for d in DEPTHS:
        code = str(rng.randrange(100000, 999999))
        needle = enc(f"\n\nImportant note: the secret passcode is {code}. Remember this passcode.\n\n")
        n_fill = L - len(head) - len(needle) - len(tail_q) - len(tail_a)
        s = rng.randrange(0, len(ids) - n_fill - 1)
        filler = ids[s:s + n_fill]
        cut = int(n_fill * d)
        prompt = head + filler[:cut] + needle + filler[cut:] + tail_q + tail_a
        flush()
        t0 = time.time()
        r = post({"input_ids": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": 24}})
        out = tok.decode(r["output_ids"])
        ok = re.search(rf"\b{code}\b", out) is not None
        res.append({"len": len(prompt), "depth": d, "code": code, "output": out, "ok": ok, "sec": round(time.time() - t0, 1)})
        print(f"[{'PASS' if ok else 'FAIL'}] len={len(prompt):>6} depth={d:.0%} code={code} -> {out.strip()[:60]!r} ({res[-1]['sec']}s)", flush=True)
summary = {"tag": tag, "cases": len(res), "pass": sum(r["ok"] for r in res)}
json.dump({"summary": summary, "cases": res}, open(f"results/needle_{tag}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(summary))
