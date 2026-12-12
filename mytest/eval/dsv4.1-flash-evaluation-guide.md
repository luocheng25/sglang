## DeepSeek-V4.1-Flash Evaluation Guide on MI325X

**Base docker image:** `ubuntu:22.04`

**Target model:** [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

| Script | Purpose |
| --- | --- |
| `setup/setup_env.sh` | Install ROCm 10.0.0, PyTorch 2.12.0, SGLang, AITER and dependencies in the base container |
| `setup/verify_env.sh` | Check versions, source commits, GPUs, imports and the launcher |
| `launch_server_flash.sh` | Launch DeepSeek-V4.1-Flash, TP8 / EP1, port 30000 |
| `gen_dataset.py` | Generate the benchmark prompts (shared prefix + unique suffix) |
| `correctness_check.py` | Accuracy check: greedy generation re-scored by prefill |
| `needle_check.py` | Accuracy check: long-context needle retrieval at 32K / 64K / 128K |
| `run_matrix.sh` | Prefix-cache performance matrix, 36 cases |
| `run_conc_sweep.sh` | High-concurrency sweep at cache 0%, 27 cases |
| `summarize_matrix.py` | Summarize matrix results into Markdown / CSV |
| `pd_split/` | Pure prefill / pure decode benchmarks (scenarios 1–3, DSpark) |
| `launch_server_pro_dspark.sh` | Launch DeepSeek-V4-Pro-0813 + DSpark (not covered by this guide) |

All commands below run from `sglang/evaluation` unless noted otherwise.

### 1. Start docker container

```bash
docker run -it --name dsv4-flash-mi325x --ipc=host --network=host --privileged --security-opt seccomp=unconfined \
  --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem \
  -v $HOME:/root/workspace -v /data/models:/models ubuntu:22.04
```

Replace `/data/models` with the host directory that contains `DeepSeek-V4.1-Flash`. The scripts default to `/models/DeepSeek-V4.1-Flash`; set `MODEL=...` for another path.

### 2. Setup evaluation environment

In the container, clone this branch and install the environment:

```bash
apt-get update && apt-get install -y git ca-certificates
cd /root/workspace
git clone https://github.com/bozha1115/sglang -b dsv41-flash-gfx942
cd sglang/evaluation
bash setup/setup_env.sh 2>&1 | tee setup_env.log
source /opt/dsv4/env.sh
bash setup/verify_env.sh          # last line must be: ALL CHECKS PASSED
```

**Save the image (required).** As soon as `verify_env.sh` passes for the first time, run on the host (not in the container):

```bash
docker commit dsv4-flash-mi325x dsv4-flash-mi325x:env
```

Everything `setup_env.sh` installs lives only inside this container; if the container is removed, the setup has to be run again. Start later containers from the saved image; the environment from `/opt/dsv4/env.sh` is loaded automatically:

```bash
docker run -it --name dsv4-flash-mi325x-2 --ipc=host --network=host --privileged --security-opt seccomp=unconfined \
  --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem \
  -v $HOME:/root/workspace -v /data/models:/models dsv4-flash-mi325x:env
```

`setup_env.sh` installs:

| Component | Version / source | Location |
| --- | --- | --- |
| Python | 3.10 (Ubuntu 22.04 system Python) | `/usr/bin/python3` |
| ROCm | `rocm-sdk` 10.0.0 from `https://stable.repo.amd.com/rocm/whl-next/` | `/opt/rocm` |
| PyTorch / Triton | torch 2.12.0+rocm10.0.0, torchvision 0.27.0, torchaudio 2.11.0, triton 3.8.0+git4cff872c | system site-packages |
| AITER | `https://github.com/AFDEAPAC/aiter` @ `2f8175a13` + `setup/patches/aiter-0001-*.patch` | `/opt/aiter` |
| SGLang | `https://github.com/AFDEAPAC/sglang` @ `3a2925fee` + `setup/patches/sglang-0001-*.patch` | `/opt/sglang` |
| SGLang (Pro) | same commit, git worktree + `setup/patches/sglang-dev-0001-*.patch` | `/opt/sglang-dev` |
| sgl-kernel | built from `/opt/sglang` | system site-packages |
| fast-hadamard-transform | `https://github.com/jeffdaily/fast-hadamard-transform` @ `46efb7d7` | `/opt/fast-hadamard-transform` |
| Others | flydsl 0.4.0, transformers 5.12.1, xgrammar 0.2.1, deepseek-recipe 0.2.0 | system site-packages |
| Other launchers | `setup/opt_scripts/` (TP4, V4-Flash, V4-Pro, sweep) | `/opt/scripts` |

Options (set before the command): `SGLANG_COMMIT`, `AITER_COMMIT`, `APPLY_PATCHES=0` (skip `sglang-0001` / `aiter-0001`), `WITH_SGLANG_DEV=0` (skip `/opt/sglang-dev`), `MAX_JOBS` (default 64). The script can be re-run; finished steps are skipped. Behind a proxy, export `http_proxy` / `https_proxy` first. If huggingface.co is not reachable, export `HF_ENDPOINT=https://hf-mirror.com`.

Disable NUMA balancing on the host before benchmarking:

```bash
sudo sh -c 'echo 0 > /proc/sys/kernel/numa_balancing'
```

### 3. Launch SGLang server

```bash
mkdir -p logs results data
./launch_server_flash.sh > logs/server_flash.log 2>&1 &
until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 10; done   # wait until this returns
grep "The server is fired up and ready to roll" logs/server_flash.log
```

**The server is up only after the `until` command has finished.** Do not start the next steps while it is still running. The loop polls `/health` every 10 s and finishes when `/health` answers HTTP 200, which happens at the same time as the log line **`The server is fired up and ready to roll!`**. Before that, the log already shows `Uvicorn running on http://127.0.0.1:30000`, but warmup is still running and `/health` returns 503 — the server is not up yet. Follow progress with `tail -f logs/server_flash.log`. If the loop never ends, check whether the server process is still alive (`pgrep -f sglang.launch_server`) and look for errors at the end of the log.

The first launch JIT-compiles the AITER kernels into `/opt/aiter/aiter/jit/`, so it takes much longer than later launches. After the first successful launch, save the container again on the host so that later containers skip this compilation:

```bash
docker commit dsv4-flash-mi325x dsv4-flash-mi325x:sglang_3a2925fe_aiter_2f8175a1
```

Defaults: TP8 / EP1, MXFP4 experts on FlyDSL exact a16w4, `--mem-fraction-static 0.80`, chunked prefill 16384, max running requests 136, overlap scheduler on, CUDA graph for decode only, radix cache on. Every setting can be overridden by an environment variable (see the header of `launch_server_flash.sh`). `SGLANG_LAUNCHER_DRY_RUN=1 ./launch_server_flash.sh` prints the resolved command and environment without using a GPU.

Run the following steps in a second terminal from the same folder.

### 4. Generate benchmark data

```bash
MODEL=/models/DeepSeek-V4.1-Flash
for ISL in 32768 65536 131072; do
  for C in 0 0.3 0.6 0.9; do
    python3 gen_dataset.py --model $MODEL --input-len $ISL --cache-ratio $C \
      --num-prompts 64 --out data/in$((ISL/1024))k_c${C}.jsonl
  done
done
md5sum .corpus_ids.json
```

Each case produces `data/in{K}k_c{C}.jsonl` (64 measured prompts) and `data/in{K}k_c{C}_warmup.jsonl` (1 prompt that writes the shared prefix into the cache). Seed 0 is fixed.

The text comes from the Hugging Face dataset `Salesforce/wikitext` (`wikitext-103-raw-v1`):

- The first run downloads it and stores the tokenized corpus as `.corpus_ids.json` in this folder. Later runs reuse the file and do not download again.
- **The download is not pinned to a dataset revision.** If the dataset changes upstream, a new download yields a different corpus and different prompts, and the results are not directly comparable.
- The reference results were generated from a corpus with md5 `e7febad79977a341ba3179fd3673bc53`. Compare the `md5sum` above with it. To compare several runs, keep the same `.corpus_ids.json`.

### 5. Run accuracy verification

```bash
TOKENIZER_MODEL=$MODEL python3 -I correctness_check.py flash_check
python3 -I needle_check.py flash_needle $MODEL .corpus_ids.json
```

Results: `results/correctness_flash_check.json` and `results/needle_flash_needle.json`. The greedy re-check prints one summary line and one `SEVERE` line per severe token.

Pass criteria:

- Greedy re-check: **severe ≤ 2** per run, and every `SEVERE` line shows a fluent token in context (for example a different punctuation mark or a synonym).
- Mismatch: about **17–21 per 1k tokens**.
- Needle: **9 / 9**.

If a run has more than 2 severe tokens, or a `SEVERE` line shows a token that does not fit the context, run the re-check two more times with new tags (`flash_check2`, `flash_check3`). The setup fails if the problem repeats.

| Check | Reference result |
| --- | --- |
| Greedy re-check (48 prompts, max 512 tokens each, concurrency 8), 10 runs | mismatch 17.7–20.8 per 1k tokens; severe 0–2 per run (4 in 10 runs) |
| Needle (32K / 64K / 128K × depth 10 / 50 / 90%) | **9 / 9** |

A configuration with a real numerical error (MoE without the swiglu clamp) gives about 20 severe tokens and 33 mismatches per 1k tokens in a single run, and its severe tokens are unrelated to the context.

### 6. Run performance benchmark

```bash
./run_matrix.sh 64 results/flash_matrix.jsonl
```

Defaults reproduce the 36 reference cases:

- Input: **32768 / 65536 / 131072** tokens, including the shared prefix.
- Output: **512 / 1024 / 2048** tokens.
- Target cache: **0 / 30 / 60 / 90%**.
- Concurrency **8**, **64 measured requests**, request rate `inf`.
- Before each case: `/flush_cache`, then 1 warmup request with the same prefix when cache > 0. One excluded warmup round per input length.

Outputs: `results/flash_matrix_summary.md` / `.csv` and one log per case under `logs/`. Cases already present in the result file are skipped, so an interrupted run can be resumed; use a new result file name for a full re-run.

Single case or subset:

```bash
ISLS="32768" OSLS="512" CACHES="0" ./run_matrix.sh 64 results/flash_32k_512_c0.jsonl
```

High-concurrency sweep (cache 0%, concurrency 16 / 32 / 64, 4 × concurrency requests per case; prompts are generated automatically from `.corpus_ids.json`):

```bash
./run_conc_sweep.sh results/flash_conc_sweep.jsonl
```

Output: `results/flash_conc_sweep_summary.md` / `.csv`.

### 7. Run pure prefill / pure decode benchmark

All commands in this section run from `pd_split/`. Results are written to `pd_split/results/`.

| Scenario | Pure prefill (output 1) | Pure decode (cache hit 100%) | Prefill SLO | Decode SLO |
| --- | --- | --- | --- | --- |
| 1 | input 32K / 64K / 128K × cache 0 / 30 / 60 / 90% | input 32K / 64K / 128K × output 512 / 1K / 2K | TTFT mean ≤ 8 s | TTFT mean ≤ 8 s and TPOT mean ≤ 50 ms |
| 2 | input 65536, cache 85% | input 65536, output 800 | TTFT mean ≤ 2 s, P50 ≤ 1.5 s, P90 ≤ 3.5 s, P95 ≤ 4 s, P99 ≤ 4.5 s | TPOT mean ≤ 8.33 ms |
| 3 | input 20480, cache 90% | input 20480, output 350 | TTFT P95 ≤ 7 s | TPOT P95 ≤ 30 ms |

Every scenario runs concurrency 4 / 8 / 16 / 32.

**Pure prefill** — normal server (the server from step 3):

```bash
cd pd_split && mkdir -p logs results
./run_pure_prefill.sh            # scenario 1   -> results/pure_prefill_summary.md
./run_scenarios.sh P             # scenarios 2, 3 -> results/scen1_prefill_summary.md, results/scen2_prefill_summary.md
```

**Pure decode** — stop the normal server first, then start a decode node with the fake transfer backend:

```bash
pkill -f sglang.launch_server; sleep 30
./launch_decode_fake.sh > logs/server_decode_fake.log 2>&1 &
until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 10; done   # wait until this returns
METHOD=fake ./run_pure_decode.sh       # scenario 1   -> results/pure_decode_fake_summary.md
METHOD=fake ./run_scenarios.sh D       # scenarios 2, 3 -> results/scen1_decode_fake_summary.md, results/scen2_decode_fake_summary.md
```

Result file names: `pure_*` = scenario 1, `scen1_*` = scenario 2, `scen2_*` = scenario 3.

`round1_prefill.sh` (pure prefill) and `round2_decode.sh` (pure decode) run the two blocks above end to end, including starting and stopping the server. Example: `setsid nohup ./round1_prefill.sh > logs/round1.log 2>&1 &`. Progress is written to `status.txt`.

### 8. Run DSpark speculative decoding benchmark

The DSpark launcher needs `dspark_config.json` in the model folder. For DeepSeek-V4.1-Flash it is a copy of `config.json`:

```bash
[ -f $MODEL/dspark_config.json ] || cp $MODEL/config.json $MODEL/dspark_config.json
```

Stop any running server, then from `pd_split/`:

```bash
DSPARK=1 ../launch_server_flash.sh > logs/server_dspark.log 2>&1 &
until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 10; done   # wait until this returns
TOKENIZER_MODEL=$MODEL python3 -I ../correctness_check.py flash_dspark   # same pass criteria as section 5
METHOD=warm SUFFIX=_dspark ./run_scenarios.sh D
SUFFIX=_dspark ./run_scenarios.sh P
METHOD=warm ./run_pure_decode.sh results/pure_decode_warm_dspark.jsonl
./run_pure_prefill.sh results/pure_prefill_dspark.jsonl
```

Pure decode uses `METHOD=warm` with DSpark: each case first runs the same prompts with output 16 to fill the radix cache, then runs the measured requests against the cached prompts. `round3_dspark.sh` runs this block end to end.

### 9. Evaluation result reference

Please refer to [dsv4.1-flash-mi325x-performance-1209.md](dsv4.1-flash-mi325x-performance-1209.md).
