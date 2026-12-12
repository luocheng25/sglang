"""DSpark 正确性检查：贪心生成 + 主模型 prefill 逐 token 复核。

1) 生成：N 道题，temperature=0 贪心，每题最多 MAX_NEW token，并发 CONC（与压测一致）。
2) 复核：把 (题目 + 生成输出) 整段作为输入做一次 prefill，取主模型在每个输出位置的
   top-1 token 及该输出 token 的 logprob。prefill 只走主模型，不经过 DSpark 的草稿/验证。
   贪心解码下每个输出 token 都应是主模型的 top-1：
     - mismatch：输出 token != prefill top-1（浮点误差在接近平局时也会造成，少量正常）
     - severe  ：输出 token 在主模型下概率 < 1%（"zon" 这类错误 token；正常解码不应出现）
用法：python3 -I correctness_check.py <tag>   -> results/correctness_<tag>.json + 屏幕汇总
"""
import json
import math
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from tokenizers import Tokenizer

URL = os.environ.get("URL", "http://127.0.0.1:30000")  # 多实例时用 URL=http://127.0.0.1:<port> 指定
# Flash 与 Pro 的 chat 模式格式和特殊 token id 相同（已核对），只需换 tokenizer
TOK = Tokenizer.from_file(os.environ.get("TOKENIZER_MODEL", "/models/DeepSeek-V4-Pro-0813") + "/tokenizer.json")
MAX_NEW, CONC = 512, int(os.environ.get("CONC", "8"))
SEVERE_LP = math.log(0.01)

CODE = ["binary search on a sorted list", "merging two sorted linked lists", "checking whether a string is a palindrome",
        "computing the n-th Fibonacci number iteratively", "an LRU cache class", "parsing a CSV line with quoted fields",
        "depth-first search on a graph given as an adjacency dict", "computing the greatest common divisor",
        "reversing the words in a sentence", "counting word frequencies in a text file",
        "a thread-safe counter class", "validating an IPv4 address string"]
MATH = ["A train travels 180 km in 2.5 hours. What is its average speed in km/h, and how far will it go in 4 hours at that speed?",
        "Solve for x: 3x + 7 = 2x - 5. Show the steps.",
        "What is the sum of all integers from 1 to 250? Explain the method.",
        "A rectangle has a perimeter of 54 cm and its length is twice its width. Find its area.",
        "Compute 47 * 38 step by step.",
        "If a shirt costs $40 after a 20% discount, what was the original price?",
        "How many ways can 5 different books be arranged on a shelf? Explain.",
        "Find the derivative of f(x) = x^3 * sin(x).",
        "What is the probability of getting exactly two heads in three fair coin flips?",
        "Convert 0.375 to a fraction in lowest terms and explain.",
        "Is 221 a prime number? Justify your answer.",
        "A recipe needs 3 eggs for 12 cookies. How many eggs for 50 cookies? Round sensibly."]
PROSE = ["Explain how a hash table handles collisions.", "Describe the water cycle for a ten-year-old.",
         "What are the main differences between TCP and UDP?", "Summarize the causes of World War I in one paragraph.",
         "Explain what a transformer neural network is in simple terms.", "Give five tips for writing clear technical documentation.",
         "Explain the difference between a process and a thread.", "What is photosynthesis? Answer in about 100 words.",
         "Describe how public-key cryptography works.", "List the planets of the solar system with one fact each.",
         "Explain why the sky is blue.", "Write a short story (about 150 words) about a robot learning to paint."]
ZH = ["用三句话解释什么是区块链。", "把这句话翻译成英文：学而不思则罔，思而不学则殆。", "写一首关于秋天的五言绝句，并解释其含义。",
      "解释一下快速排序的原理和时间复杂度。", "列出提高睡眠质量的五个建议。", "简要介绍长城的历史。",
      "什么是机器学习中的过拟合？如何避免？", "用 Python 写一个函数，判断一个年份是否为闰年，并解释。",
      "比较一下 Python 和 C++ 的主要区别。", "解释一下牛顿第二定律，并举一个例子。",
      "写一段 100 字左右的自我介绍。", "解释什么是 HTTP 状态码 404 和 500。"]
PROMPTS = [f"Write a Python function for {c}. Include a docstring and a short usage example." for c in CODE] + MATH + PROSE + ZH


def post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def prompt_ids(p):
    text = "<｜begin▁of▁sentence｜><｜User｜>" + p + "<｜Assistant｜></think>"
    return TOK.encode(text, add_special_tokens=False).ids


def generate(p):
    ids = prompt_ids(p)
    r = post("/generate", {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": MAX_NEW}})
    return {"prompt": p, "prompt_ids": ids, "output_ids": r["output_ids"],
            "spec": {k: v for k, v in r["meta_info"].items() if "spec" in k or "accept" in k}}


def score(item):
    ids, out = item["prompt_ids"], item["output_ids"]
    start = len(ids) - 1
    r = post("/generate", {"input_ids": ids + out, "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                           "return_logprob": True, "logprob_start_len": start, "top_logprobs_num": 1})
    tl, top = r["meta_info"]["input_token_logprobs"], r["meta_info"]["input_top_logprobs"]
    toks = []
    for j, t in enumerate(out):
        k = j + 1  # input_token_logprobs[k] 对应位置 start+k = len(ids)+j，即 out[j]
        lp, tid = tl[k][0], tl[k][1]
        assert tid == t, f"alignment error at {j}: {tid} != {t}"
        top1_lp, top1 = top[k][0][0], top[k][0][1]
        toks.append((t, lp, top1, top1_lp))
    item["scored"] = toks
    return item


def main(tag):
    t0 = time.time()
    with ThreadPoolExecutor(CONC) as ex:
        items = list(ex.map(generate, PROMPTS))
    t1 = time.time()
    json.dump(items, open(f"results/correctness_{tag}_gen.json", "w"), ensure_ascii=False)
    # /flush_cache 返回纯文本，不是 JSON
    urllib.request.urlopen(urllib.request.Request(URL + "/flush_cache", b"", method="POST"), timeout=60).read()
    time.sleep(2)
    with ThreadPoolExecutor(CONC) as ex:
        items = list(ex.map(score, items))
    n_tok = n_mis = n_sev = 0
    severe = []
    for it in items:
        out = it["output_ids"]
        for j, (t, lp, top1, top1_lp) in enumerate(it["scored"]):
            n_tok += 1
            if t != top1:
                n_mis += 1
                if lp < SEVERE_LP:
                    n_sev += 1
                    severe.append({"prompt": it["prompt"][:60], "pos": j, "token": TOK.decode([t]), "p_token": math.exp(lp),
                                   "top1": TOK.decode([top1]), "p_top1": math.exp(top1_lp),
                                   "context": TOK.decode(out[max(0, j - 15):j]) + " [[" + TOK.decode([t]) + "]] " + TOK.decode(out[j + 1:j + 8])})
        it["text"] = TOK.decode(out)
        it.pop("scored")
    summary = {"tag": tag, "prompts": len(items), "tokens": n_tok, "mismatch": n_mis, "severe": n_sev,
               "mismatch_per_1k": 1000 * n_mis / n_tok, "severe_per_1k": 1000 * n_sev / n_tok,
               "gen_seconds": round(t1 - t0, 1)}
    json.dump({"summary": summary, "severe": severe, "items": items}, open(f"results/correctness_{tag}.json", "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))
    for s in severe:
        print(f"  SEVERE p={s['p_token']:.2e} (top1 {s['top1']!r} p={s['p_top1']:.2f}) | {s['prompt']!r} | {s['context']!r}")


if __name__ == "__main__":
    main(sys.argv[1])
