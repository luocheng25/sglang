# DeepSeek-V4.1-Flash performance evaluation on MI325X

## Test conditions

- Hardware: 8 × AMD Instinct MI325X, gfx942, 304 CUs and 256 GiB per GPU; 2 × AMD EPYC 9655 (96 cores); host kernel Linux 6.8.0-147-generic.
- Target model: [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), `DeepseekV41ForCausalLM`; routed experts MXFP4, other weights FP8 with 32 × 32 block scales.
- Source: SGLang [`3a2925feebe6314c15f49e52c7e4a6fe2de0c1eb`](https://github.com/AFDEAPAC/sglang/tree/3a2925feebe6314c15f49e52c7e4a6fe2de0c1eb) and AITER [`2f8175a13ef88efb1d29ac46864d2cc0c944cbe0`](https://github.com/AFDEAPAC/aiter/tree/2f8175a13ef88efb1d29ac46864d2cc0c944cbe0).
- Environment: built from `ubuntu:22.04` with [setup/setup_env.sh](setup/setup_env.sh) as described in the [evaluation guide](dsv4.1-flash-evaluation-guide.md) §1–2.
- Runtime: Python 3.10, ROCm 10.0.0 (`rocm-sdk` wheels), PyTorch `2.12.0+rocm10.0.0`, Triton `3.8.0+git4cff872c.rocm10.0.0`, FlyDSL `0.4.0`, SGLang kernel `0.4.10` (built from the SGLang tree above), transformers `5.12.1`; patches from `setup/patches/` applied (they do not change the configurations measured here).
- Measurement dates: 2026-12-10 (accuracy, prefix-cache matrix, high concurrency), 2026-12-11 (high concurrency, pure prefill / decode, DSpark).

## Accuracy verification

Greedy re-check: 48 prompts (12 each of code, math, English QA and Chinese QA), temperature 0, up to 512 output tokens each, concurrency 8. Each output is re-scored with one prefill pass of prompt + output. A *mismatch* is an output token that is not the top-1 token of that pass; a *severe* token has probability < 1% under that pass.

Needle: a 6-digit code is placed at depth 10 / 50 / 90% of a 32K / 64K / 128K wikitext context; the model must return it.

Pass criteria: severe ≤ 2 per run with every severe token fluent in context, mismatch about 17–21 per 1k tokens, needle 9 / 9.

| Server | Runs | Output tokens | Mismatch / 1k tokens (mean, range) | Severe (total; per run) | Needle |
| --- | ---: | ---: | --- | --- | ---: |
| default | 10 | 168134 | 19.16 (17.74–20.75) | 4; 0–2 | **9 / 9** |
| DSpark on | 1 | 17125 | 20.03 | 0 | — |
| Reference: MoE without swiglu clamp (known bug) | 1 | 16857 | 33.40 | 20 | — |

Severe tokens appear in 3 of 10 runs (0.024 per 1k tokens). All of them are fluent alternatives such as punctuation (`（` vs `，`) or a synonym (` When` vs ` Tiny`), with probability 0.5–1% under the re-score pass; the known-bug configuration produces about 20 per run, unrelated to the context. The root cause of these occasional severe tokens is under investigation.

## Performance benchmark on MI325X

- Serving: TP8 / EP1, MXFP4 experts on FlyDSL exact a16w4 (`--moe-runner-backend auto`), FP8 E4M3 KV cache, page size **256**, static memory fraction **0.80**, chunked prefill **16384**, max running requests **136**, overlap scheduler on, CUDA graph for decode only, radix cache on. Launcher: [launch_server_flash.sh](launch_server_flash.sh) with default settings.
- Client: `sglang.bench_serving --backend sglang --dataset-name custom --request-rate inf`.
- Workload: `Salesforce/wikitext` `wikitext-103-raw-v1` text, seed **0**, tokenized corpus md5 `e7febad79977a341ba3179fd3673bc53`. All requests in a case share a prefix of length input × target cache, followed by a unique suffix; total input length is exact. The model continues the text freely.
- Cache control: `/flush_cache` before each case; for cache > 0, one request with the same prefix fills the cache first. One excluded warmup round per input length. Actual cache is the server-reported cached prompt tokens; prefixes are aligned to 256-token pages, so actual cache is 0.1–1.4 percentage points below target.
- Kernel compilation: after a server start, the first request of a new shape compiles kernels, which inflates the TTFT of a few requests in that case. Two cases were affected and re-run on a warmed server: 32K/512 at cache 90% (matrix) and scenario 3 pure prefill; the tables show the re-runs.
- Output tok/s and Total tok/s are aggregate for all eight GPUs. Total tok/s includes prompt tokens, including cached tokens, plus output tokens. TTFT is in seconds; TPOT is in milliseconds.

### Mixed serving: prefix-cache matrix

Concurrency **8**, **64 measured requests** per case.

#### 32K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|---|
| 32K/512 | 0% | 0.00% | 8.92 | 24.46 | 32.01 | 232.20 | 15092.78 | 64/64 |
| 32K/512 | 30% | 29.22% | 6.40 | 22.04 | 27.04 | 266.16 | 17300.61 | 64/64 |
| 32K/512 | 60% | 59.08% | 3.75 | 19.66 | 23.12 | 326.93 | 21250.75 | 64/64 |
| 32K/512 | 90% | 88.60% | 1.25 | 17.48 | 18.48 | 416.10 | 27046.82 | 64/64 |
| 32K/1K | 0% | 0.00% | 8.97 | 20.74 | 24.53 | 310.50 | 10246.57 | 64/64 |
| 32K/1K | 30% | 29.22% | 6.41 | 19.39 | 22.01 | 343.51 | 11335.74 | 64/64 |
| 32K/1K | 60% | 59.08% | 3.74 | 18.29 | 20.04 | 387.19 | 12777.11 | 64/64 |
| 32K/1K | 90% | 88.60% | 1.22 | 17.24 | 17.73 | 441.30 | 14562.75 | 64/64 |
| 32K/2K | 0% | 0.00% | 8.95 | 18.85 | 20.74 | 374.39 | 6364.59 | 64/64 |
| 32K/2K | 30% | 29.22% | 6.41 | 18.18 | 19.47 | 397.14 | 6751.45 | 64/64 |
| 32K/2K | 60% | 59.08% | 3.77 | 17.63 | 18.50 | 424.97 | 7224.47 | 64/64 |
| 32K/2K | 90% | 88.60% | 1.26 | 17.12 | 17.35 | 455.38 | 7741.47 | 64/64 |

#### 64K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|---|
| 64K/512 | 0% | 0.00% | 18.19 | 32.48 | 47.88 | 151.79 | 19580.79 | 64/64 |
| 64K/512 | 30% | 29.61% | 13.06 | 27.61 | 38.94 | 187.78 | 24223.18 | 64/64 |
| 64K/512 | 60% | 59.61% | 7.56 | 22.78 | 29.25 | 250.57 | 32323.63 | 64/64 |
| 64K/512 | 90% | 89.38% | 2.09 | 18.27 | 20.07 | 375.97 | 48499.74 | 64/64 |
| 64K/1K | 0% | 0.00% | 18.15 | 24.80 | 32.46 | 228.84 | 14874.67 | 64/64 |
| 64K/1K | 30% | 29.61% | 13.06 | 22.33 | 27.97 | 267.95 | 17416.66 | 64/64 |
| 64K/1K | 60% | 59.61% | 7.60 | 19.93 | 23.17 | 326.22 | 21204.00 | 64/64 |
| 64K/1K | 90% | 89.38% | 2.08 | 17.68 | 18.62 | 417.05 | 27108.03 | 64/64 |
| 64K/2K | 0% | 0.00% | 18.31 | 20.92 | 24.78 | 307.62 | 10151.40 | 64/64 |
| 64K/2K | 30% | 29.61% | 13.05 | 19.68 | 22.51 | 341.28 | 11262.24 | 64/64 |
| 64K/2K | 60% | 59.61% | 7.58 | 18.46 | 20.08 | 385.50 | 12721.44 | 64/64 |
| 64K/2K | 90% | 89.38% | 2.09 | 17.35 | 17.82 | 441.87 | 14581.68 | 64/64 |

#### 128K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|---|
| 128K/512 | 0% | 0.00% | 37.84 | 49.58 | 81.65 | 87.37 | 22453.61 | 64/64 |
| 128K/512 | 30% | 29.81% | 27.17 | 39.76 | 62.94 | 113.46 | 29159.57 | 64/64 |
| 128K/512 | 60% | 59.81% | 15.79 | 29.86 | 42.90 | 165.80 | 42610.63 | 64/64 |
| 128K/512 | 90% | 89.77% | 4.18 | 20.08 | 23.93 | 315.29 | 81030.25 | 64/64 |
| 128K/1K | 0% | 0.00% | 37.68 | 33.32 | 49.23 | 147.41 | 19015.41 | 64/64 |
| 128K/1K | 30% | 29.81% | 27.07 | 28.41 | 39.93 | 182.89 | 23592.99 | 64/64 |
| 128K/1K | 60% | 59.81% | 15.79 | 23.50 | 30.01 | 244.71 | 31567.41 | 64/64 |
| 128K/1K | 90% | 89.77% | 4.21 | 18.60 | 20.53 | 376.08 | 48514.16 | 64/64 |
| 128K/2K | 0% | 0.00% | 37.65 | 25.20 | 33.14 | 224.33 | 14581.34 | 64/64 |
| 128K/2K | 30% | 29.81% | 27.18 | 22.76 | 28.56 | 262.83 | 17084.06 | 64/64 |
| 128K/2K | 60% | 59.81% | 15.82 | 20.29 | 23.56 | 321.33 | 20886.23 | 64/64 |
| 128K/2K | 90% | 89.77% | 4.22 | 17.86 | 18.83 | 416.75 | 27088.68 | 64/64 |

### Mixed serving: high concurrency

Cache 0%, concurrency 16 / 32 / 64, 4 × concurrency requests per case; otherwise the same as the matrix above. Concurrency 8 rows are copied from the matrix for comparison.

#### 32K input

| Concurrency | ISL/OSL | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|
| 8 | 32K/512 | 8.92 | 24.46 | 32.01 | 232.20 | 15092.78 | 64/64 |
| 16 | 32K/512 | 16.85 | 35.29 | 49.43 | 296.26 | 19256.95 | 64/64 |
| 32 | 32K/512 | 33.08 | 55.38 | 83.34 | 347.92 | 22614.87 | 128/128 |
| 64 | 32K/512 | 65.95 | 94.59 | 151.30 | 384.01 | 24960.92 | 256/256 |
| 8 | 32K/1K | 8.97 | 20.74 | 24.53 | 310.50 | 10246.57 | 64/64 |
| 16 | 32K/1K | 16.93 | 27.25 | 34.33 | 436.04 | 14389.19 | 64/64 |
| 32 | 32K/1K | 33.03 | 38.21 | 52.18 | 566.53 | 18695.42 | 128/128 |
| 64 | 32K/1K | 66.09 | 59.62 | 88.05 | 668.77 | 22069.36 | 256/256 |
| 8 | 32K/2K | 8.95 | 18.85 | 20.74 | 374.39 | 6364.59 | 64/64 |
| 16 | 32K/2K | 16.94 | 23.13 | 26.67 | 574.37 | 9764.36 | 64/64 |
| 32 | 32K/2K | 32.98 | 29.62 | 36.55 | 825.08 | 14026.42 | 128/128 |
| 64 | 32K/2K | 66.02 | 42.11 | 56.27 | 1064.20 | 18091.48 | 256/256 |

#### 64K input

| Concurrency | ISL/OSL | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|
| 8 | 64K/512 | 18.19 | 32.48 | 47.88 | 151.79 | 19580.79 | 64/64 |
| 16 | 64K/512 | 34.32 | 52.71 | 81.52 | 176.05 | 22710.14 | 64/64 |
| 32 | 64K/512 | 67.15 | 91.30 | 147.96 | 193.10 | 24910.17 | 128/128 |
| 64 | 64K/512 | 134.21 | 167.64 | 283.15 | 203.77 | 26286.19 | 256/256 |
| 8 | 64K/1K | 18.15 | 24.80 | 32.46 | 228.84 | 14874.67 | 64/64 |
| 16 | 64K/1K | 34.46 | 35.95 | 50.42 | 290.28 | 18868.42 | 64/64 |
| 32 | 64K/1K | 67.14 | 56.26 | 84.62 | 342.45 | 22258.93 | 128/128 |
| 64 | 64K/1K | 134.37 | 96.37 | 154.14 | 377.22 | 24519.62 | 256/256 |
| 8 | 64K/2K | 18.31 | 20.92 | 24.78 | 307.62 | 10151.40 | 64/64 |
| 16 | 64K/2K | 34.52 | 27.56 | 34.80 | 430.77 | 14215.33 | 64/64 |
| 32 | 64K/2K | 67.06 | 38.76 | 52.91 | 557.89 | 18410.50 | 128/128 |
| 64 | 64K/2K | 134.19 | 60.64 | 89.40 | 657.61 | 21701.25 | 256/256 |

#### 128K input

| Concurrency | ISL/OSL | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|
| 8 | 128K/512 | 37.84 | 49.58 | 81.65 | 87.37 | 22453.61 | 64/64 |
| 16 | 128K/512 | 71.28 | 89.10 | 149.29 | 95.20 | 24465.55 | 64/64 |
| 32 | 128K/512 | 138.53 | 166.40 | 283.32 | 100.07 | 25717.41 | 128/128 |
| 64 | 128K/512 | 276.92 | 320.41 | 558.67 | 102.77 | 26410.72 | 256/256 |
| 8 | 128K/1K | 37.68 | 33.32 | 49.23 | 147.41 | 19015.41 | 64/64 |
| 16 | 128K/1K | 71.35 | 54.25 | 84.36 | 170.61 | 22008.45 | 64/64 |
| 32 | 128K/1K | 138.46 | 94.03 | 152.46 | 187.36 | 24169.98 | 128/128 |
| 64 | 128K/1K | 276.04 | 172.69 | 291.27 | 197.86 | 25523.64 | 256/256 |
| 8 | 128K/2K | 37.65 | 25.20 | 33.14 | 224.33 | 14581.34 | 64/64 |
| 16 | 128K/2K | 71.21 | 36.74 | 51.75 | 283.39 | 18420.53 | 64/64 |
| 32 | 128K/2K | 138.20 | 57.76 | 86.89 | 333.10 | 21651.80 | 128/128 |
| 64 | 128K/2K | 276.03 | 99.21 | 158.46 | 366.43 | 23817.88 | 256/256 |

## Pure prefill / pure decode

Prefill and decode are measured separately to estimate the capacity of prefill and decode nodes in a PD-disaggregated deployment. Server configuration as above.

- Pure prefill: the default server, output length 1 (TTFT ≈ request latency). Cache control as above. Requests per case = max(4 × concurrency, 32). *Prefill tok/s* = (input tokens − cached tokens) / duration.
- Pure decode: the default server plus `--disaggregation-mode decode --disaggregation-transfer-backend fake` ([pd_split/launch_decode_fake.sh](pd_split/launch_decode_fake.sh)); the client sends requests with `--fake-prefill`. The node skips prefill and KV transfer and allocates KV for the full input, so memory footprint and traffic match a real decode node. Requests per case = max(2 × concurrency, 16), cache ratio 0. At 20K input and concurrency 4 this method gives TPOT 16.36 ms vs 16.19 ms with real cached KV.

| Scenario | Pure prefill (output 1) | Pure decode (cache hit 100%) | Prefill SLO | Decode SLO |
| --- | --- | --- | --- | --- |
| 1 | input 32K / 64K / 128K × cache 0 / 30 / 60 / 90% | input 32K / 64K / 128K × output 512 / 1K / 2K | TTFT mean ≤ 8 s | TTFT mean ≤ 8 s and TPOT mean ≤ 50 ms |
| 2 | input 65536, cache 85% | input 65536, output 800 | TTFT mean ≤ 2 s, P50 ≤ 1.5 s, P90 ≤ 3.5 s, P95 ≤ 4 s, P99 ≤ 4.5 s | TPOT mean ≤ 8.33 ms |
| 3 | input 20480, cache 90% | input 20480, output 350 | TTFT P95 ≤ 7 s | TPOT P95 ≤ 30 ms |

### Scenario 1: pure prefill

Maximum concurrency that meets the scenario 1 SLO:

| Input | Cache 0% | Cache 30% | Cache 60% | Cache 90% |
|---|---|---|---|---|
| 32K | 8 | 8 | 16 | ≥ 32 |
| 64K | none (8.65 s at concurrency 4) | 4 | 8 | ≥ 32 |
| 128K | none (17.96 s at concurrency 4) | none (12.97 s at concurrency 4) | 4 | 16 |

Details:

| Input | Target cache | Concurrency | Actual cache | TTFT mean (s) | TTFT P90 (s) | Prefill tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|
| 32K | 0% | 4 | 0.0% | 4.24 | 4.44 | 29528 | 32 | Pass |
| 32K | 0% | 8 | 0.0% | 7.95 | 8.92 | 29429 | 32 | Pass |
| 32K | 0% | 16 | 0.0% | 15.83 | 17.95 | 29248 | 64 | Fail: TTFT mean 15.83 s > 8 s |
| 32K | 0% | 32 | 0.0% | 31.66 | 36.16 | 29097 | 128 | Fail: TTFT mean 31.66 s > 8 s |
| 32K | 30% | 4 | 28.8% | 3.12 | 3.40 | 28871 | 32 | Pass |
| 32K | 30% | 8 | 28.8% | 5.84 | 6.80 | 28863 | 32 | Pass |
| 32K | 30% | 16 | 29.2% | 11.38 | 13.01 | 28991 | 64 | Fail: TTFT mean 11.38 s > 8 s |
| 32K | 30% | 32 | 29.5% | 22.54 | 25.60 | 28923 | 128 | Fail: TTFT mean 22.54 s > 8 s |
| 32K | 60% | 4 | 59.4% | 1.82 | 2.28 | 28466 | 32 | Pass |
| 32K | 60% | 8 | 59.4% | 3.41 | 4.00 | 28485 | 32 | Pass |
| 32K | 60% | 16 | 59.4% | 6.61 | 7.40 | 28759 | 64 | Pass |
| 32K | 60% | 32 | 59.4% | 13.11 | 14.90 | 28700 | 128 | Fail: TTFT mean 13.11 s > 8 s |
| 32K | 90% | 4 | 89.8% | 0.52 | 0.56 | 24905 | 32 | Pass |
| 32K | 90% | 8 | 89.8% | 0.94 | 1.12 | 26387 | 32 | Pass |
| 32K | 90% | 16 | 89.8% | 1.80 | 2.36 | 27306 | 64 | Pass |
| 32K | 90% | 32 | 89.8% | 3.49 | 4.13 | 27515 | 128 | Pass |
| 64K | 0% | 4 | 0.0% | 8.65 | 9.13 | 28904 | 32 | Fail: TTFT mean 8.65 s > 8 s |
| 64K | 0% | 8 | 0.0% | 16.31 | 18.39 | 28630 | 32 | Fail: TTFT mean 16.31 s > 8 s |
| 64K | 0% | 16 | 0.0% | 32.30 | 36.85 | 28640 | 64 | Fail: TTFT mean 32.30 s > 8 s |
| 64K | 0% | 32 | 0.0% | 64.75 | 74.01 | 28455 | 128 | Fail: TTFT mean 64.75 s > 8 s |
| 64K | 30% | 4 | 29.5% | 6.27 | 6.95 | 28216 | 32 | Pass |
| 64K | 30% | 8 | 29.5% | 11.70 | 13.29 | 28301 | 32 | Fail: TTFT mean 11.70 s > 8 s |
| 64K | 30% | 16 | 29.6% | 23.14 | 26.20 | 28233 | 64 | Fail: TTFT mean 23.14 s > 8 s |
| 64K | 30% | 32 | 29.6% | 46.08 | 52.76 | 28159 | 128 | Fail: TTFT mean 46.08 s > 8 s |
| 64K | 60% | 4 | 59.5% | 3.67 | 4.11 | 27940 | 32 | Pass |
| 64K | 60% | 8 | 59.5% | 6.84 | 7.60 | 28042 | 32 | Pass |
| 64K | 60% | 16 | 59.6% | 13.46 | 15.27 | 27953 | 64 | Fail: TTFT mean 13.46 s > 8 s |
| 64K | 60% | 32 | 59.7% | 26.64 | 30.56 | 27947 | 128 | Fail: TTFT mean 26.64 s > 8 s |
| 64K | 90% | 4 | 89.8% | 0.98 | 1.00 | 26228 | 32 | Pass |
| 64K | 90% | 8 | 89.8% | 1.85 | 2.39 | 26691 | 32 | Pass |
| 64K | 90% | 16 | 89.8% | 3.56 | 4.20 | 27079 | 64 | Pass |
| 64K | 90% | 32 | 89.8% | 7.00 | 7.83 | 27088 | 128 | Pass |
| 128K | 0% | 4 | 0.0% | 17.96 | 19.04 | 27811 | 32 | Fail: TTFT mean 17.96 s > 8 s |
| 128K | 0% | 8 | 0.0% | 33.82 | 38.09 | 27612 | 32 | Fail: TTFT mean 33.82 s > 8 s |
| 128K | 0% | 16 | 0.0% | 67.05 | 76.30 | 27603 | 64 | Fail: TTFT mean 67.05 s > 8 s |
| 128K | 0% | 32 | 0.0% | 133.89 | 152.80 | 27526 | 128 | Fail: TTFT mean 133.89 s > 8 s |
| 128K | 30% | 4 | 29.7% | 12.97 | 13.92 | 27160 | 32 | Fail: TTFT mean 12.97 s > 8 s |
| 128K | 30% | 8 | 29.7% | 24.38 | 27.44 | 27012 | 32 | Fail: TTFT mean 24.38 s > 8 s |
| 128K | 30% | 16 | 29.8% | 48.23 | 54.86 | 26983 | 64 | Fail: TTFT mean 48.23 s > 8 s |
| 128K | 30% | 32 | 29.8% | 95.98 | 109.72 | 26959 | 128 | Fail: TTFT mean 95.98 s > 8 s |
| 128K | 60% | 4 | 59.6% | 7.61 | 8.04 | 26625 | 32 | Pass |
| 128K | 60% | 8 | 59.6% | 14.19 | 15.95 | 26726 | 32 | Fail: TTFT mean 14.19 s > 8 s |
| 128K | 60% | 16 | 59.8% | 27.93 | 31.78 | 26696 | 64 | Fail: TTFT mean 27.93 s > 8 s |
| 128K | 60% | 32 | 59.9% | 55.68 | 63.58 | 26592 | 128 | Fail: TTFT mean 55.68 s > 8 s |
| 128K | 90% | 4 | 89.8% | 2.01 | 2.51 | 25801 | 32 | Pass |
| 128K | 90% | 8 | 89.8% | 3.78 | 4.43 | 25644 | 32 | Pass |
| 128K | 90% | 16 | 89.8% | 7.35 | 8.20 | 25883 | 64 | Pass |
| 128K | 90% | 32 | 89.8% | 14.56 | 16.48 | 25854 | 128 | Fail: TTFT mean 14.56 s > 8 s |

### Scenario 1: pure decode

| Input | Output | Concurrency | TTFT mean (s) | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Per-user tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|---|
| 32K | 512 | 4 | 0.08 | 0.13 | 16.21 | 16.26 | 244 | 61.7 | 16 | Pass |
| 32K | 512 | 8 | 0.17 | 0.26 | 17.13 | 17.24 | 456 | 58.4 | 16 | Pass |
| 32K | 512 | 16 | 0.27 | 0.47 | 18.92 | 19.12 | 815 | 52.9 | 32 | Pass |
| 32K | 512 | 32 | 0.55 | 0.99 | 20.39 | 20.86 | 1464 | 49.1 | 64 | Pass |
| 32K | 1K | 4 | 0.08 | 0.14 | 16.21 | 16.23 | 246 | 61.7 | 16 | Pass |
| 32K | 1K | 8 | 0.17 | 0.25 | 17.14 | 17.21 | 461 | 58.4 | 16 | Pass |
| 32K | 1K | 16 | 0.30 | 0.52 | 18.99 | 19.15 | 825 | 52.7 | 32 | Pass |
| 32K | 1K | 32 | 0.61 | 1.08 | 20.61 | 20.86 | 1493 | 48.5 | 64 | Pass |
| 32K | 2K | 4 | 0.09 | 0.14 | 16.21 | 16.23 | 246 | 61.7 | 16 | Pass |
| 32K | 2K | 8 | 0.18 | 0.26 | 17.17 | 17.21 | 463 | 58.2 | 16 | Pass |
| 32K | 2K | 16 | 0.29 | 0.49 | 19.01 | 19.09 | 833 | 52.6 | 32 | Pass |
| 32K | 2K | 32 | 0.59 | 1.06 | 20.68 | 20.80 | 1518 | 48.4 | 64 | Pass |
| 64K | 512 | 4 | 0.11 | 0.16 | 16.24 | 16.32 | 243 | 61.6 | 16 | Pass |
| 64K | 512 | 8 | 0.23 | 0.30 | 17.13 | 17.30 | 451 | 58.4 | 16 | Pass |
| 64K | 512 | 16 | 0.34 | 0.43 | 18.95 | 19.10 | 804 | 52.8 | 32 | Pass |
| 64K | 512 | 32 | 0.75 | 1.32 | 20.39 | 21.03 | 1426 | 49.1 | 64 | Pass |
| 64K | 1K | 4 | 0.13 | 0.19 | 16.25 | 16.30 | 244 | 61.5 | 16 | Pass |
| 64K | 1K | 8 | 0.25 | 0.36 | 17.18 | 17.27 | 457 | 58.2 | 16 | Pass |
| 64K | 1K | 16 | 0.39 | 0.69 | 19.07 | 19.22 | 816 | 52.4 | 32 | Pass |
| 64K | 1K | 32 | 0.78 | 1.37 | 20.70 | 21.05 | 1472 | 48.3 | 64 | Pass |
| 64K | 2K | 4 | 0.12 | 0.19 | 16.26 | 16.29 | 245 | 61.5 | 16 | Pass |
| 64K | 2K | 8 | 0.24 | 0.34 | 17.23 | 17.28 | 460 | 58.0 | 16 | Pass |
| 64K | 2K | 16 | 0.42 | 0.66 | 19.17 | 19.26 | 822 | 52.2 | 32 | Pass |
| 64K | 2K | 32 | 0.76 | 1.29 | 20.85 | 21.05 | 1497 | 48.0 | 64 | Pass |
| 128K | 512 | 4 | 0.16 | 0.25 | 16.17 | 16.28 | 242 | 61.8 | 16 | Pass |
| 128K | 512 | 8 | 0.31 | 0.50 | 17.09 | 17.30 | 447 | 58.5 | 16 | Pass |
| 128K | 512 | 16 | 0.50 | 0.88 | 18.94 | 19.33 | 789 | 52.8 | 32 | Pass |
| 128K | 512 | 32 | 0.86 | 1.59 | 20.57 | 21.28 | 1400 | 48.6 | 64 | Pass |
| 128K | 1K | 4 | 0.16 | 0.24 | 16.21 | 16.27 | 244 | 61.7 | 16 | Pass |
| 128K | 1K | 8 | 0.30 | 0.49 | 17.22 | 17.33 | 454 | 58.1 | 16 | Pass |
| 128K | 1K | 16 | 0.55 | 1.02 | 19.26 | 19.39 | 801 | 51.9 | 32 | Pass |
| 128K | 1K | 32 | 0.83 | 1.56 | 20.95 | 21.29 | 1451 | 47.7 | 64 | Pass |
| 128K | 2K | 4 | 0.15 | 0.22 | 16.23 | 16.25 | 245 | 61.6 | 16 | Pass |
| 128K | 2K | 8 | 0.30 | 0.47 | 17.22 | 17.27 | 459 | 58.1 | 16 | Pass |
| 128K | 2K | 16 | 0.51 | 0.90 | 19.21 | 19.33 | 819 | 52.1 | 32 | Pass |
| 128K | 2K | 32 | 0.86 | 1.58 | 21.12 | 21.38 | 1476 | 47.4 | 64 | Pass |

### Scenario 2: input 65536

Pure prefill, cache 85%:

| Concurrency | Actual cache | TTFT mean (s) | P50 (s) | P90 (s) | P95 (s) | P99 (s) | Prefill tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 84.8% | 1.41 | 1.44 | 1.81 | 1.81 | 1.94 | 27285 | 32 | Pass |
| 8 | 84.8% | 2.68 | 2.96 | 2.96 | 2.96 | 3.33 | 27446 | 32 | Fail: TTFT mean 2.68 s > 2 s, TTFT P50 2.96 s > 1.5 s |
| 16 | 84.8% | 5.25 | 5.94 | 5.98 | 5.98 | 6.09 | 27337 | 64 | Fail: TTFT mean 5.25 s > 2 s, TTFT P50 5.94 s > 1.5 s, TTFT P90 5.98 s > 3.5 s, TTFT P95 5.98 s > 4 s, TTFT P99 6.09 s > 4.5 s |
| 32 | 84.8% | 10.30 | 11.33 | 11.93 | 11.95 | 11.96 | 27474 | 128 | Fail: TTFT mean 10.30 s > 2 s, TTFT P50 11.33 s > 1.5 s, TTFT P90 11.93 s > 3.5 s, TTFT P95 11.95 s > 4 s, TTFT P99 11.96 s > 4.5 s |

Pure decode, output 800:

| Concurrency | TPOT mean (ms) | P50 (ms) | P90 (ms) | P95 (ms) | P99 (ms) | ITL P99 (ms) | Output tok/s | Per-user tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 16.30 | 16.26 | 16.42 | 16.47 | 16.50 | 16.61 | 243 | 61.4 | 16 | Fail: TPOT mean 16.30 ms > 8.33 ms |
| 8 | 17.19 | 17.22 | 17.30 | 17.36 | 17.36 | 18.08 | 454 | 58.2 | 16 | Fail: TPOT mean 17.19 ms > 8.33 ms |
| 16 | 19.05 | 19.14 | 19.26 | 19.27 | 19.30 | 23.38 | 811 | 52.5 | 32 | Fail: TPOT mean 19.05 ms > 8.33 ms |
| 32 | 20.72 | 20.82 | 21.17 | 21.24 | 21.47 | 46.28 | 1453 | 48.3 | 64 | Fail: TPOT mean 20.72 ms > 8.33 ms |

### Scenario 3: input 20480

Pure prefill, cache 90%:

| Concurrency | Actual cache | TTFT mean (s) | P50 (s) | P90 (s) | P95 (s) | P99 (s) | Prefill tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 90.0% | 0.34 | 0.34 | 0.34 | 0.40 | 0.40 | 23479 | 32 | Pass |
| 8 | 90.0% | 0.62 | 0.64 | 0.65 | 0.79 | 0.79 | 24801 | 32 | Pass |
| 16 | 90.0% | 1.15 | 1.21 | 1.40 | 1.48 | 1.48 | 26383 | 64 | Pass |
| 32 | 90.0% | 2.21 | 2.38 | 2.38 | 2.57 | 2.77 | 27053 | 128 | Pass |

Pure decode, output 350:

| Concurrency | TPOT mean (ms) | P50 (ms) | P90 (ms) | P95 (ms) | P99 (ms) | ITL P99 (ms) | Output tok/s | Per-user tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 16.18 | 16.18 | 16.24 | 16.25 | 16.25 | 16.92 | 245 | 61.8 | 16 | Pass |
| 8 | 17.07 | 17.12 | 17.25 | 17.28 | 17.29 | 18.61 | 454 | 58.6 | 16 | Pass |
| 16 | 18.79 | 18.92 | 19.06 | 19.12 | 19.14 | 27.27 | 813 | 53.2 | 32 | Pass |
| 32 | 20.21 | 20.47 | 20.83 | 20.85 | 20.89 | 33.35 | 1458 | 49.5 | 64 | Pass |

## DSpark speculative decoding

- Server: the default server with `DSPARK=1` (block size 5, 6 tokens verified per step; draft MoE on Triton BF16). `dspark_config.json` is a copy of the model's `config.json`.
- Pure decode uses real cached KV (`METHOD=warm`): each case first runs the same prompts with output 16 to fill the radix cache, then runs the measured requests. Actual cache hit of the measured requests is 98.8–99.8%. "Off" values are the fake-prefill results above.
- Accept length is the mean number of tokens accepted per verification step, including the token produced by the verification step. It depends on the generated text, which differs between runs, and TPOT follows it: between repeated runs accept length varied by up to about ±14% while TPOT × accept length (time per decode step) stayed within ±2%.

### Scenario 1: pure decode, DSpark off → on

| Input | Output | Concurrency | TPOT mean (ms): off → on | Change | TPOT P90 (ms): off → on | Output tok/s: off → on | Accept length | Actual cache | SLO (on) |
|---|---|---|---|---|---|---|---|---|---|
| 32K | 512 | 4 | 16.21 → **10.00** | -38% | 16.26 → 12.04 | 244 → 355 | 2.30 | 99.2% | Pass |
| 32K | 512 | 8 | 17.13 → **11.74** | -31% | 17.24 → 14.35 | 456 → 578 | 2.21 | 99.2% | Pass |
| 32K | 512 | 16 | 18.92 → **15.27** | -19% | 19.12 → 18.87 | 815 → 876 | 2.18 | 99.2% | Pass |
| 32K | 512 | 32 | 20.39 → **19.95** | -2% | 20.86 → 24.25 | 1464 → 1348 | 2.12 | 99.2% | Pass |
| 32K | 1K | 4 | 16.21 → **8.98** | -45% | 16.23 → 11.41 | 246 → 389 | 2.52 | 99.2% | Pass |
| 32K | 1K | 8 | 17.14 → **10.43** | -39% | 17.21 → 13.11 | 461 → 631 | 2.42 | 99.2% | Pass |
| 32K | 1K | 16 | 18.99 → **12.81** | -33% | 19.15 → 15.37 | 825 → 1048 | 2.51 | 99.2% | Pass |
| 32K | 1K | 32 | 20.61 → **16.24** | -21% | 20.86 → 21.65 | 1493 → 1586 | 2.46 | 99.2% | Pass |
| 32K | 2K | 4 | 16.21 → **7.93** | -51% | 16.23 → 11.17 | 246 → 468 | 2.84 | 99.2% | Pass |
| 32K | 2K | 8 | 17.17 → **9.08** | -47% | 17.21 → 12.09 | 463 → 735 | 2.75 | 99.2% | Pass |
| 32K | 2K | 16 | 19.01 → **10.21** | -46% | 19.09 → 12.49 | 833 → 1298 | 3.10 | 99.2% | Pass |
| 32K | 2K | 32 | 20.68 → **12.71** | -39% | 20.80 → 16.88 | 1518 → 2065 | 3.07 | 99.2% | Pass |
| 64K | 512 | 4 | 16.24 → **10.96** | -33% | 16.32 → 13.54 | 243 → 320 | 2.11 | 99.6% | Pass |
| 64K | 512 | 8 | 17.13 → **12.73** | -26% | 17.30 → 15.49 | 451 → 524 | 2.06 | 99.6% | Pass |
| 64K | 512 | 16 | 18.95 → **16.23** | -14% | 19.10 → 20.18 | 804 → 832 | 2.08 | 99.6% | Pass |
| 64K | 512 | 32 | 20.39 → **20.93** | +3% | 21.03 → 26.61 | 1426 → 1279 | 2.08 | 99.6% | Pass |
| 64K | 1K | 4 | 16.25 → **9.59** | -41% | 16.30 → 11.66 | 244 → 401 | 2.40 | 99.6% | Pass |
| 64K | 1K | 8 | 17.18 → **10.38** | -40% | 17.27 → 13.29 | 457 → 662 | 2.48 | 99.6% | Pass |
| 64K | 1K | 16 | 19.07 → **13.86** | -27% | 19.22 → 17.98 | 816 → 978 | 2.34 | 99.6% | Pass |
| 64K | 1K | 32 | 20.70 → **16.91** | -18% | 21.05 → 22.46 | 1472 → 1545 | 2.46 | 99.6% | Pass |
| 64K | 2K | 4 | 16.26 → **7.28** | -55% | 16.29 → 8.73 | 245 → 466 | 3.09 | 99.6% | Pass |
| 64K | 2K | 8 | 17.23 → **7.78** | -55% | 17.28 → 10.11 | 460 → 763 | 3.22 | 99.6% | Pass |
| 64K | 2K | 16 | 19.17 → **10.65** | -44% | 19.26 → 13.66 | 822 → 1218 | 2.99 | 99.6% | Pass |
| 64K | 2K | 32 | 20.85 → **13.72** | -34% | 21.05 → 19.63 | 1497 → 1966 | 2.93 | 99.6% | Pass |
| 128K | 512 | 4 | 16.17 → **11.55** | -29% | 16.28 → 12.96 | 242 → 318 | 2.04 | 99.8% | Pass |
| 128K | 512 | 8 | 17.09 → **13.44** | -21% | 17.30 → 15.39 | 447 → 491 | 2.00 | 99.8% | Pass |
| 128K | 512 | 16 | 18.94 → **16.69** | -12% | 19.33 → 19.98 | 789 → 807 | 2.11 | 99.8% | Pass |
| 128K | 512 | 32 | 20.57 → **21.56** | +5% | 21.28 → 27.16 | 1400 → 1238 | 2.17 | 99.8% | Pass |
| 128K | 1K | 4 | 16.21 → **9.94** | -39% | 16.27 → 12.00 | 244 → 351 | 2.32 | 99.8% | Pass |
| 128K | 1K | 8 | 17.22 → **11.74** | -32% | 17.33 → 14.10 | 454 → 584 | 2.24 | 99.8% | Pass |
| 128K | 1K | 16 | 19.26 → **13.47** | -30% | 19.39 → 17.25 | 801 → 933 | 2.50 | 99.8% | Pass |
| 128K | 1K | 32 | 20.95 → **17.49** | -17% | 21.29 → 22.89 | 1451 → 1453 | 2.51 | 99.8% | Pass |
| 128K | 2K | 4 | 16.23 → **7.33** | -55% | 16.25 → 9.51 | 245 → 508 | 3.14 | 99.8% | Pass |
| 128K | 2K | 8 | 17.22 → **8.37** | -51% | 17.27 → 11.29 | 459 → 696 | 3.07 | 99.8% | Pass |
| 128K | 2K | 16 | 19.21 → **11.36** | -41% | 19.33 → 15.61 | 819 → 1059 | 2.91 | 99.8% | Pass |
| 128K | 2K | 32 | 21.12 → **13.96** | -34% | 21.38 → 18.68 | 1476 → 1834 | 3.04 | 99.8% | Pass |

### Scenario 2: pure decode, DSpark off → on

| Concurrency | TPOT mean (ms): off → on | Change | P90 (ms) | P95 (ms) | ITL P99 (ms) | Output tok/s: off → on | Accept length | SLO |
|---|---|---|---|---|---|---|---|---|
| 4 | 16.30 → **10.34** | -37% | 12.46 | 12.51 | 23.15 | 243 → 356 | 2.21 | Fail: TPOT mean 10.34 ms > 8.33 ms |
| 8 | 17.19 → **10.70** | -38% | 13.11 | 13.97 | 26.69 | 454 → 600 | 2.40 | Fail: TPOT mean 10.70 ms > 8.33 ms |
| 16 | 19.05 → **14.61** | -23% | 18.60 | 19.00 | 59.02 | 811 → 897 | 2.26 | Fail: TPOT mean 14.61 ms > 8.33 ms |
| 32 | 20.72 → **18.63** | -10% | 24.51 | 25.50 | 73.85 | 1453 → 1414 | 2.25 | Fail: TPOT mean 18.63 ms > 8.33 ms |

### Scenario 3: pure decode, DSpark off → on

| Concurrency | TPOT mean (ms): off → on | Change | P90 (ms) | P95 (ms) | ITL P99 (ms) | Output tok/s: off → on | Accept length | SLO |
|---|---|---|---|---|---|---|---|---|
| 4 | 16.18 → **11.54** | -29% | 13.70 | 14.15 | 28.66 | 245 → 313 | 2.00 | Pass |
| 8 | 17.07 → **13.02** | -24% | 15.56 | 16.00 | 56.46 | 454 → 542 | 2.02 | Pass |
| 16 | 18.79 → **16.06** | -15% | 20.47 | 20.62 | 67.50 | 813 → 843 | 2.11 | Pass |
| 32 | 20.21 → **21.77** | +8% | 27.22 | 28.11 | 126.45 | 1458 → 1223 | 2.04 | Pass |

### Pure prefill with DSpark

The 8 pure prefill cases of scenarios 2 and 3 were re-run with DSpark on. TTFT mean changed by −0.4% to +1.6% (mean +0.44%), and the maximum concurrency that meets each SLO is unchanged. Scenario 1 pure prefill was not re-run with DSpark.

## Reproduction

Use the [evaluation guide](dsv4.1-flash-evaluation-guide.md) for environment setup. From this folder, start a fresh server (guide §3), then:

```bash
# accuracy and mixed serving (guide §4–6)
TOKENIZER_MODEL=$MODEL python3 -I correctness_check.py flash_check
python3 -I needle_check.py flash_needle $MODEL .corpus_ids.json
./run_matrix.sh 64 results/flash_matrix.jsonl
./run_conc_sweep.sh results/flash_conc_sweep.jsonl
```

Pure prefill / pure decode and DSpark: guide §7 and §8.
