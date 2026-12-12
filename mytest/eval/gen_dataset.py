"""生成固定长度、prefix cache 命中率可控的自然文本压测数据（sglang custom 格式）。

每条 prompt = 共享前缀(input_len*cache_ratio tokens) + 独立后缀(其余 tokens)。
所有请求共用同一个前缀 -> 预热后命中；后缀各不相同 -> 不命中。
同时输出 *_warmup.jsonl：同一前缀 + 另一段后缀，用于把前缀写入 radix cache。

语料缓存（--corpus-cache）存的是 token id，和 tokenizer 绑定：
  Flash 默认用 <脚本目录>/.corpus_ids.json；
  其他模型默认用 <脚本目录>/.corpus_ids_<模型目录名>.json，避免误用别的 tokenizer 的 id
  （id 对不上时解码出来是乱码文本，但长度检查照样能通过，不会报错）。
  Pro-0813 和 V4.1-Flash 的 tokenizer 只有少量特殊 token 不同，vocab 和 merges 一样，
  所以两者生成的语料缓存逐字节相同（已核对），不过文件名还是分开放。
首次生成缓存需要联网下载 wikitext；缓存文件存在后可以设 HF_DATASETS_OFFLINE=1 离线运行。
"""
import argparse
import json
import os
import random

from datasets import load_dataset
from sglang.srt.utils.hf_transformers_utils import get_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--input-len", type=int, default=32768)
ap.add_argument("--cache-ratio", type=float, required=True)
ap.add_argument("--num-prompts", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--corpus-cache", default=None, help="token 化语料缓存路径，默认按模型区分，见文件头说明")
a = ap.parse_args()
if a.corpus_cache is None:
    name = os.path.basename(os.path.normpath(a.model))
    _here = os.path.dirname(os.path.abspath(__file__))
    a.corpus_cache = (os.path.join(_here, ".corpus_ids.json") if name == "DeepSeek-V4.1-Flash"
                      else os.path.join(_here, f".corpus_ids_{name}.json"))

tok = get_tokenizer(a.model, trust_remote_code=True)

# 语料：wikitext-103 前约 30MB 文本，token 化后缓存
if os.path.exists(a.corpus_cache):
    ids = json.load(open(a.corpus_cache))
else:
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    text, n = [], 0
    for t in ds["text"]:
        text.append(t)
        n += len(t)
        if n > 30_000_000:
            break
    ids = tok.encode("".join(text), add_special_tokens=False)
    json.dump(ids, open(a.corpus_cache, "w"))

rng = random.Random(a.seed)
L = a.input_len
pre_len = int(L * a.cache_ratio)


def piece(n):
    s = rng.randrange(0, len(ids) - n - 1)
    return tok.decode(ids[s : s + n])


# 前缀以换行结尾，保证前缀在不同请求中切分出的 token 完全一致
prefix = piece(pre_len) + "\n\n" if pre_len > 0 else ""


def make_prompt():
    """拼接后缀并微调长度，使总 token 数精确等于 input_len。"""
    suf_len = L - len(tok.encode(prefix, add_special_tokens=False))
    for _ in range(20):
        p = prefix + piece(suf_len)
        n = len(tok.encode(p, add_special_tokens=False))
        if n == L:
            return p
        suf_len += L - n
    raise RuntimeError("cannot hit exact length")


def write(path, n):
    with open(path, "w") as f:
        for _ in range(n):
            f.write(json.dumps({"conversations": [{"content": make_prompt()}, {"content": "ok"}]}) + "\n")


write(a.out, a.num_prompts)
write(a.out.replace(".jsonl", "_warmup.jsonl"), 1)
real_pre = len(tok.encode(prefix, add_special_tokens=False))
print(f"{a.out}: {a.num_prompts} prompts x {L} tokens, shared prefix {real_pre} tokens ({real_pre / L:.1%})")
