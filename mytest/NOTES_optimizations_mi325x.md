# 方案 C（2×4，MI325X）实现与优化记录

本文记录方案 C 的代码改动和主要优化过程。最终性能见[性能报告](REPORT_scheme_c_mi325x.md)，三个遗留问题的调查与修复见[问题调查与修复](NOTES_investigations_mi325x.md)。

## 1. 代码改动

| 文件 | 内容 |
|---|---|
| `python/sglang/srt/layers/moe/mega_moe_gfx942.py`（新） | gfx942 MegaMoE 接入：从两棵 aiter 树（`$SGLANG_MEGA_TP_AITER_SRC`、`$SGLANG_MEGA_EP_AITER_SRC`）并排加载 kernel；TP/EP 权重转换（含 shared expert 切片）；CP 下直接用本卡的行；decode（行复制）时 TP 走 ar 实例（`SGLANG_GFX942_MEGA_TP_DECODE_AR=1`，借用 ag_rs 实例的权重，第 5 节），否则按行切分再 all-gather。[问题调查与修复](NOTES_investigations_mi325x.md)中的修复：加载时预热所有档（`SGLANG_GFX942_MEGA_TP_WARMUP`）、每卡 ≥ 1024 行的批补齐到 256 的倍数、TP 路由改为 split-K router + 一个 Triton kernel（`_routes_kernel`）。12-13：stream H 切开关（`SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT`，开启时这一档补齐到 64 行的倍数，第 6 节）；EP 改用与 TP 相同的路由和加载时预热（`SGLANG_GFX942_MEGA_EP_WARMUP`，第 7 节）。12-14（M25，第 8 节）：ar 实例用上游的 `weights_from` 读 ag_rs 实例的权重；加载时预热改用层的 `prepare()`（含 CUDA graph 捕获里改走 stream 档的 decode 批）；分桶按建层方式选区间、每倍程 8 个桶；`w2h_only` 开关（`SGLANG_GFX942_MEGA_TP_W2H_ONLY`） |
| `layers/moe/mega_moe_flydsl.py`、`models/deepseek_v2.py`、`arg_groups/overrides.py`、`environ.py` | `--moe-a2a-backend megamoe` 在 `SGLANG_GFX942_MEGA_MOE=tp|ep` 时转到上面的实现；TP 模式保留 `--ep-size 1`；新增环境变量 `SGLANG_GFX942_MEGA_TP_DECODE_AR`（默认关，`launch_server_c.sh` 对 `MOE=tp` 默认打开）、`SGLANG_GFX942_MEGA_TP_WARMUP`（默认开）、`SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT`（默认开即上游 TUNE；`launch_server_c.sh` 12-13 默认关，12-14 起默认开）、`SGLANG_GFX942_MEGA_TP_W2H_ONLY`（默认关，`launch_server_c.sh` 12-14 起缺省开）和 `SGLANG_GFX942_MEGA_EP_WARMUP`（默认开）；`mytest/env_dsv41.sh` 设 `TRITON_CACHE_AUTOTUNING=1`，MegaMoE TP 树默认 M25 |
| `kernels/ops/gemm/fp8_kernel.py` | HIP 上按调优配置使用已有的 split-K / swap-AB 块量化 FP8 kernel |
| `kernels/ops/attention/dsv4/triton_sparse_decode/triton_mla_kernels_decode_fused.py` | `SGLANG_GFX942_HIP_SPARSE_DECODE_HEAD_GROUPS=1`（默认关闭）：CUDA graph 中 > 16 头的 decode 走 HIP head-group kernel（第 3 节） |
| `kernels/ops/gemm/configs/*AMD_Instinct_MI325X*block_shape=[32, 32].json`（15 个） | MI325X 上 V4.1 32×32 块量化线性层的调优配置（第 2 节） |
| `mytest/` | 启动脚本（`launch_server_c.sh`、`launch_2x4_c.sh`）、MegaMoE 独立校验（`check_mega_moe_gfx942.py`，含 `tp-ar`）、GEMM 调优、压测子集（`run_subset.sh`）、对比表（`compare_results.py`、`compare_two.py`、`summary_ratios.py`、`export_results_csv.py`）、MegaMoE TP 两版 kernel A/B（`bench_megatp_versions.sh`）、单实例纯 decode A/B（`probe_decode_single.sh`）、预热后补测（`rerun_firstwave.sh`）、调度器停顿抓栈（`stall_watch.py`）、MegaMoE 编译扫描（`megatp_compile_sweep.py`）、decode kernel 剖析（`profile_decode_cmp.sh`）、逐请求 TTFT（`ttft_details.sh`、`ttft_waves.py`）、路由 kernel 单测（`test_mega_routes.py`）、全部配置顺序重测（`rerun_all.sh`）、MegaMoE 接入的一键校验（`validate_megatp.sh`）；评测文档脚本的副本（支持多实例逐个 flush / 预热） |

## 2. 块量化 FP8 GEMM 调优

rocprof 显示，attention 不按头切时（attn_tp=1），bs 4 的 decode 一步约 27.9 ms，其中 Triton `_w8a8_block_fp8_matmul` 占 11.5 ms（41%）：

| kernel（调优前，单实例 bs 4，32K） | 每步 | 说明 |
|---|---|---|
| `_w8a8_block_fp8_matmul` | 11.5 ms（41%） | `wo_b` 136 µs、`wqkv_a` 85 µs、`wq_b` 49 µs（每层） |
| `_fused_gather_attn_dsv4_dual_scope` | 4.8 ms | 稀疏注意力核，64 头 |
| MegaMoE TP（gate-up + down） | 2.0 ms | 每层 49 µs |
| hipBLASLt bf16（`wo_a`） | 1.0 ms | |
| `ar_ll_gfx9` | 0.9 ms | 每步一次，主要是等待 |

原因是 V4.1 的稠密权重用 32×32 块缩放，gfx942 上只能走这个 Triton kernel，而这些形状没有 MI325X 配置：默认配置 BLOCK 64×32×32、无 split-K，K=8192 的 `wo_b` 在 M=4 时只有 40–160 个 program、每个串行 256 步。

调优后（单次调用 µs，默认 → 调优；CUDA graph 计时，轮换权重副本以避开 256 MB MALL；数值与 fp32 参考的相对误差均约 1.7e-3）：

| N×K | 用途 | M=1 | M=4 | M=16 | M=64 | M=256 | M=4096 |
|---|---|---|---|---|---|---|---|
| 1792×5120 | `wqkv_a`（不切分；TP8 与 C 都用） | 84 → 8.0 | 85 → 8.8 | 99 → 10.3 | 101 → 18.0 | 104 → 35.0 | 742 → 260.8 |
| 32768×1280 | `wq_b`（全宽，prefill CP） | 48 → 17.3 | 50 → 18.2 | 58 → 21.3 | 66 → 35.0 | 209 → 77.6 | 3144 → 1065.3 |
| 8192×1280 | `wq_b`（decode 按头切 1/4） | 24 → 8.0 | 24 → 8.9 | 24 → 10.4 | 25 → 19.1 | — | — |
| 4096×1280 | indexer `wq_b`；TP8 `wq_b` | 23 → 6.3 | 24 → 7.1 | 24 → 8.2 | 24 → 13.7 | 33 → 26.4 | 405 → 146.8 |
| 1024×1280 | indexer `wq_b` 1/4（未用到） | 23 → 5.0 | 23 → 5.4 | 24 → 5.8 | 24 → 8.6 | — | — |
| 5120×8192 | `wo_b`（全宽，prefill CP） | 130 → 20.6 | 134 → 22.0 | 158 → 27.3 | 188 → 44.8 | 360 → 146.3 | 3601 → 1456.8 |
| 5120×2048 | `wo_b`（decode 按头切 1/4） | 36 → 8.9 | 36 → 9.6 | 42 → 10.9 | 44 → 19.4 | — | — |
| 5120×1024 | TP8 `wo_b` | 19 → 6.5 | 20 → 7.0 | 22 → 8.3 | 24 → 14.2 | 47 → 29.8 | 434 → 170.9 |
| 25600×6144 | engram | 170 → 69.3 | 177 → 74.2 | 225 → 80.9 | 267 → 122.7 | 889 → 363.8 | 12486 → 4653.7 |
| 576×5120 | TP8 shared gate/up | 83 → 6.0 | 84 → 6.4 | 98 → 6.7 | 100 → 11.5 | 99 → 21.0 | 254 → 145.7 |
| 5120×288 | TP8 shared down | 8 → 5.0 | 8 → 5.4 | 8 → 5.4 | 9 → 8.0 | 15 → 12.0 | 123 → 61.5 |
| 1152×5120 | TP4 shared gate/up（C + base） | 84 → 7.0 | 85 → 7.4 | 99 → 9.0 | 100 → 15.3 | 100 → 29.8 | 494 → 186.8 |
| 5120×576 | TP4 shared down（C + base） | 13 → 5.5 | 13 → 6.0 | 13 → 6.9 | 14 → 11.3 | 24 → 18.3 | 214 → 100.5 |
| 4608×5120 | 不切分 shared gate/up（C + EP） | 84 → 12.6 | 86 → 14.0 | 100 → 15.9 | 102 → 27.8 | 158 → 65.2 | 1898 → 617.9 |
| 5120×2304 | 不切分 shared down（C + EP） | 40 → 8.3 | 40 → 9.3 | 40 → 10.9 | 41 → 19.1 | 78 → 41.4 | 885 → 337.0 |


这些形状里 `wqkv_a`（1792×5120）、`wq_b`（4096×1280）、`wo_b`（5120×1024）、shared expert（576×5120、5120×288）、engram（25600×6144）是 TP8 也会用的，所以[性能报告](REPORT_scheme_c_mi325x.md)的基线是“TP8 + GEMM 调优（本机重测）”，而不是文档的原始 TP8 数字。

## 3. decode 方式：按头切 vs 严格 token-split

单实例（4 卡）纯 decode，32K 上下文，调优后的 GEMM：

| decode 方式 | bs 4 | bs 16 |
|---|---|---|
| 不按头切（每卡对全部行算全部 64 头，计算冗余 4 倍） | 14.53 ms | 约 18.7 ms（P50） |
| 按头切（`--enable-cp-decode-attn-tp`，当前采用） | **8.82 ms** | **13.06 ms** |
| 文档 TP8（8 卡，未调优，参考） | 16.2 ms | 18.9 ms |

严格 token-split decode（每个 token 只由 owner 卡算全部 64 头，KV 和状态每步复制到所有卡）没有完整实现，先做了**等效测量**：总批量 B 时，严格方案每卡的计算是“自己的 B/4 行 × 64 头 × 全量权重”，与“不按头切、批量 B/4”的每卡计算完全相同；只有 MoE 不同（严格方案每卡 M_r = B/4），用同日实测的 MegaMoE TP 耗时修正（M_r = 1/2/4/8/16：47/75/129/200/280 µs/层，40 层）。两边的小 all-gather（MoE 输出 / 新 KV）相互抵消。

| 每实例批量 B | 按头切（实测） | 不按头切 @ B/4（实测） | MoE 修正 | 严格 token-split（估算） | 相对按头切 |
|---|---|---|---|---|---|
| 4 | 9.02 ms | 13.27 ms | +0 | 13.3 ms | +47% |
| 8 | 10.36 ms | 13.82 ms | +1.1 ms | 14.9 ms | +44% |
| 16 | 13.04 ms | 14.44 ms | +3.3 ms | 17.7 ms | +36% |
| 32 | 14.89 ms | 15.92 ms | +5.0 ms | 20.9 ms | +40% |
| 64 | 19.26 ms | 18.91 ms | +6.0 ms | 24.9 ms | +29% |

rocprof 归因（rank 0，ms/步；集合通信和 MoE 含 rocprof 造成的跨卡等待，计算类 kernel 可靠）：

| 类别 | 不按头切 bs 4（= 严格方案 B=16 的每卡计算） | 按头切 bs 16 |
|---|---|---|
| 块量化 GEMM | 2.53 | 1.89 |
| **注意力核** | **4.86**（Triton `_fused_gather_attn_dsv4_dual_scope`） | **0.55**（HIP `sparse_mla_decode_gfx942`） |
| bf16 GEMM（`wo_a`） | 1.38 | 0.85 |
| indexer | 0.36 | 0.43 |
| 其他（mHC、norm、量化等） | 4.87 | 5.12 |
| MoE | 2.55（M_r=1） | 5.68（M_r=4） |
| 集合通信 | 0.98 | 2.42 |

差距主要来自注意力核：两边的工作量（行 × 头）相同，但 gfx942 的 HIP 稀疏 decode kernel 只支持 ≤ 16 头，64 头的 decode 会回退到 Triton kernel，慢约 9 倍。fork 里已有的 head-group 开关（`SGLANG_GFX942_HIP_SPARSE_SPLITK_HEAD_GROUPS=1`）同时作用于 prefill CP 的 late-layer tail，服务会在第一批 extend 里卡住。所以新增了只在 CUDA graph 捕获（即 decode）时生效的 `SGLANG_GFX942_HIP_SPARSE_DECODE_HEAD_GROUPS=1`（默认关闭），64 头的 decode 改为按 16 头一组调用 HIP kernel；正确性 mismatch 16.0 / 16.7 per 1k，severe 0。

不按头切的 decode（= 严格方案的每卡计算）提速 20–33%（ms）：

| bs | 默认（Triton） | head groups | head groups + 一次启动（`SGLANG_GFX942_HIP_SPARSE_HG_ONE_LAUNCH=1`） |
|---|---|---|---|
| 1 | 13.27 | 10.21 | 8.96 |
| 2 | 13.82 | 10.80 | 9.57 |
| 4 | 14.44 | 11.52 | 10.33 |
| 8 | 15.92 | 13.25 | 12.13 |
| 16 | 18.91 | 16.33 | 15.54 |

据此重算严格 token-split decode（一次启动的 head groups）：

| 每实例批量 B | 按头切（实测） | 严格 token-split（估算） | 相对按头切 |
|---|---|---|---|
| 4 | 9.02 ms | 8.96 ms | −1% |
| 8 | 10.36 ms | 10.68 ms | +3% |
| 16 | 13.04 ms | 13.61 ms | +4% |
| 32 | 14.89 ms | 17.10 ms | +15% |
| 64 | 19.26 ms | 21.55 ms | +12% |

结论：有了 64 头的快速 kernel，严格 token-split decode 在 B ≤ 16 时与按头切持平，B = 32–64 时慢 12–15%。扣除 MoE 后剩下的差距来自全宽 GEMM 的 4 倍权重读量，省下的 o_proj all-reduce 补不回来。所以 decode 继续用按头切；严格 token-split 的完整实现（owner 行切分、每步 KV / 压缩器 / indexer 状态复制）没有性能收益，暂不实施。

## 4. MegaMoE TP 版本：M6 → M7（及 M13a）

M7（`7514d9211`）在 M6（`6df8b82e2`）之上只改 ds_dp4（ag_rs）的 prefill 档：

- H 切档（大批路径）从 M_r ≥ 2049 提前到 M_r ≥ 1536，GateUp 换成大行 tile（`gateup_lm`）；
- 输入 x 的 all-gather 改由 SDMA 引擎完成（KFD 用户态队列），M_r 1024–1535 的 Down_tp 档也用；
- M_r 401–704 出口融合；M_r ≥ 65 按 XCD 分组调度；有效行 ≤ 16 的块 Down 只算 16 行。

对外接口不变，sglang 加载器不用改；`env_dsv41.sh` 当时默认指向 M7（`/sgl-workspace/aiter-megatp-m7`，M6 在 `/sgl-workspace/aiter-megatp`），12-13 起默认 M14c（第 6 节）。代价是每卡多约 0.5 GB 的 SDMA 落地槽，每实例 KV 池 21.52M → 20.50M token（−4.7%）。正确性 18.40/1k，severe 0，needle 9/9。

**kernel**：两棵树各用自己的冻结 bench（`bench_megatp_versions.sh`：每次调用前 512 MiB flush 并空等，128 B all-reduce 对齐各卡，取最慢卡；4 组输入共 30 次的中位数）。ds_dp4（Flash 4 卡），ABBA 两轮，每版本 4 次取中位数，GPU 4–7：

| M_r（每卡行数） | M6 µs | M7 µs | M7 / M6 |
|---|---|---|---|
| 1 | 46.8 | 46.9 | 1.004 |
| 2 | 73.8 | 74.3 | 1.006 |
| 4 | 129.0 | 130.2 | 1.010 |
| 8 | 200.2 | 200.7 | 1.002 |
| 12 | 246.9 | 246.5 | 0.998 |
| 16 | 278.7 | 279.3 | 1.002 |
| 32 | 384.8 | 384.5 | 0.999 |
| 64 | 447.6 | 447.4 | 1.000 |
| 128 | 504.0 | 502.5 | 0.997 |
| 256 | 590.1 | 588.3 | 0.997 |
| 512 | 744.6 | 666.2 | **0.895** |
| 1024 | 1110.7 | 1063.2 | **0.957** |
| 2048 | 1828.8 | 1694.3 | **0.926** |
| 4096 | 3039.9 | 2780.9 | **0.915** |
| 8192 | 5669.7 | 5061.2 | **0.893** |

sglang 的 prefill 每批 16384 个新 token，CP4 下每卡 M_r = 4096，正是 M7 快 8.5% 的档；decode 时每卡 M_r = ⌈B/4⌉ ≤ 34，M7 没有变化。

**端到端**（2×4，同一子集，decode 仍走 ag_rs；两版都按同样规则补测了首批长尾用例）。M7 / M6 的中位数：

- 纯 prefill：吞吐 ×1.014（cache 0 的 6 例 ×1.021–1.026），TTFT ×0.985；
- 混合服务：TTFT P90 ×0.977，TPOT ×0.994，output tok/s ×1.012（16 例全部 ≥ ×1.00）；
- 纯 decode：TPOT ×0.998（×0.984–1.001），不变。
- 差异大的两例：32K/512 c0 的 TTFT P90 2.03 → 3.90 s 是 M6 那次偏低（同负载的 32K/1K c0 在两版都是约 3.9–4.0 s，M7 + ar 再测为 3.91 s）；32K/1K c64 的 TTFT P90 28.65 → 19.53 s、TPOT 31.20 → 35.07 ms 是高并发下 TTFT 与 TPOT 此消彼长，output tok/s 只差 ×1.019。

**M7 之后的 M13 / M13a**（`e586eae5d` / `5bacca05a`，测试期间新出）：M13 只改 H 切档（M_r ≥ 1536）里 shared expert 的发射顺序，以及只走 Down_tp 的层的工作区，作者验证输出与 M7 逐位相同；M13a 只改 bench。用同样的 ABBA（两轮，分别在 GPU 4–7 / 0–3 上并行），M13a / M7：M_r 2048 ×0.980、4096 ×0.977、8192 ×1.009、1024 ×0.996，其余档和 ar 模式 ×0.98–1.00，无失败用例。prefill 每卡 M_r = 4096 这一档的 MoE 快 2.3%；MoE 约占一个 16K 块 prefill 时间的 22%（40 层 × 2.73 ms ≈ 109 ms / 约 490 ms），折算端到端约 0.5%，在噪声以内，所以默认仍用经过端到端测试的 M7（worktree `/sgl-workspace/aiter-megatp-m13a` 已建好，`SGLANG_MEGA_TP_AITER_SRC` 指过去即可切换）。

### 混合服务（matrix c8 / 高并发）（M6 / M7）

| ISL/OSL | cache | 并发 | TTFT P90 (s) M6 / M7 / 比值 | TPOT mean (ms) M6 / M7 / 比值 | Output tok/s M6 / M7 / 比值 |
|---|---|---|---|---|---|
| 32K/1K | 0 | 8 | 4.00 / 3.88 / 0.971 | 9.93 / 9.91 / 0.998 | 628 / 633 / 1.007 |
| 32K/1K | 0.6 | 8 | 2.06 / 1.68 / 0.812 | 9.21 / 9.08 / 0.987 | 745 / 763 / 1.025 |
| 32K/1K | 0.9 | 8 | 1.04 / 1.02 / 0.973 | 8.85 / 8.84 / 0.999 | 842 / 848 / 1.008 |
| 32K/512 | 0 | 8 | 2.03 / 3.90 / 1.924 | 12.96 / 11.03 / 0.851 | 480 / 485 / 1.010 |
| 64K/1K | 0 | 8 | 8.14 / 7.94 / 0.976 | 11.50 / 11.44 / 0.995 | 475 / 480 / 1.011 |
| 64K/1K | 0.6 | 8 | 3.45 / 3.34 / 0.970 | 9.60 / 9.59 / 1.000 | 643 / 656 / 1.021 |
| 64K/1K | 0.9 | 8 | 1.13 / 1.10 / 0.973 | 8.92 / 8.94 / 1.002 | 805 / 807 / 1.002 |
| 128K/1K | 0 | 8 | 16.80 / 16.42 / 0.978 | 14.77 / 14.62 / 0.990 | 315 / 320 / 1.014 |
| 128K/1K | 0.6 | 8 | 7.07 / 6.99 / 0.989 | 10.89 / 10.83 / 0.995 | 503 / 507 / 1.009 |
| 128K/1K | 0.9 | 8 | 1.98 / 1.97 / 0.992 | 9.19 / 9.20 / 1.001 | 738 / 739 / 1.002 |
| 32K/1K | 0 | 16 | 7.93 / 7.78 / 0.981 | 13.33 / 13.25 / 0.994 | 882 / 891 / 1.010 |
| 64K/1K | 0 | 16 | 16.19 / 15.87 / 0.980 | 16.97 / 16.76 / 0.987 | 608 / 617 / 1.015 |
| 128K/1K | 0 | 16 | 33.57 / 32.85 / 0.979 | 24.62 / 24.24 / 0.985 | 367 / 374 / 1.018 |
| 32K/1K | 0 | 32 | 15.34 / 15.08 / 0.983 | 19.83 / 19.62 / 0.990 | 1121 / 1136 / 1.013 |
| 32K/1K | 0 | 64 | 28.65 / 19.53 / 0.682 | 31.20 / 35.07 / 1.124 | 1394 / 1420 / 1.019 |
| 64K/1K | 0 | 64 | 53.52 / 52.27 / 0.977 | 54.29 / 53.38 / 0.983 | 812 / 828 / 1.020 |

### 纯 prefill（M6 / M7）

| ISL/OSL | cache | 并发 | TTFT mean (s) M6 / M7 / 比值 | prefill tok/s M6 / M7 / 比值 |
|---|---|---|---|---|
| 20K/1 | 0.9 | 4 | 0.25 / 0.24 / 0.969 | 32474 / 33566 / 1.034 |
| 32K/1 | 0 | 4 | 1.96 / 1.92 / 0.979 | 65752 / 67161 / 1.021 |
| 32K/1 | 0.9 | 4 | 0.34 / 0.33 / 0.987 | 39223 / 39734 / 1.013 |
| 64K/1 | 0 | 4 | 3.96 / 3.86 / 0.977 | 64588 / 66201 / 1.025 |
| 64K/1 | 0.85 | 4 | 0.76 / 0.76 / 0.998 | 52162 / 52234 / 1.001 |
| 64K/1 | 0.9 | 4 | 0.57 / 0.56 / 0.987 | 46759 / 47451 / 1.015 |
| 128K/1 | 0 | 4 | 8.18 / 7.99 / 0.977 | 62246 / 63762 / 1.024 |
| 128K/1 | 0.9 | 4 | 1.01 / 1.01 / 0.996 | 52560 / 52753 / 1.004 |
| 20K/1 | 0.9 | 8 | 0.38 / 0.40 / 1.040 | 40994 / 41143 / 1.004 |
| 64K/1 | 0.85 | 8 | 1.31 / 1.31 / 0.997 | 58637 / 58961 / 1.006 |
| 20K/1 | 0.9 | 16 | 0.62 / 0.65 / 1.036 | 50287 / 49280 / 0.980 |
| 32K/1 | 0 | 16 | 7.20 / 7.03 / 0.976 | 65709 / 67394 / 1.026 |
| 32K/1 | 0.9 | 16 | 0.93 / 0.99 / 1.067 | 56528 / 53030 / 0.938 |
| 64K/1 | 0 | 16 | 14.57 / 14.23 / 0.977 | 64449 / 66050 / 1.025 |
| 64K/1 | 0.85 | 16 | 2.52 / 2.48 / 0.986 | 59810 / 60381 / 1.010 |
| 64K/1 | 0.9 | 16 | 1.80 / 1.77 / 0.984 | 56629 / 57491 / 1.015 |
| 128K/1 | 0 | 16 | 30.26 / 29.51 / 0.975 | 61765 / 63393 / 1.026 |
| 128K/1 | 0.9 | 16 | 3.52 / 3.45 / 0.980 | 56135 / 57457 / 1.024 |
| 20K/1 | 0.9 | 32 | 1.09 / 1.08 / 0.988 | 58208 / 58777 / 1.010 |
| 64K/1 | 0.85 | 32 | 4.78 / 4.70 / 0.984 | 61095 / 61380 / 1.005 |

### 纯 decode（M6 / M7）

| ISL/OSL | cache | 并发 | TPOT mean (ms) M6 / M7 / 比值 | Output tok/s M6 / M7 / 比值 |
|---|---|---|---|---|
| 20K/350 | 1 | 4 | 8.23 / 8.21 / 0.998 | 438 / 454 / 1.035 |
| 64K/800 | 1 | 4 | 8.26 / 8.26 / 1.001 | 467 / 467 / 1.000 |
| 20K/350 | 1 | 8 | 8.82 / 8.82 / 1.000 | 781 / 827 / 1.060 |
| 32K/1K | 1 | 8 | 8.91 / 8.92 / 1.001 | 609 / 870 / 1.428 |
| 20K/350 | 1 | 16 | 10.35 / 10.32 / 0.997 | 1416 / 1423 / 1.005 |
| 64K/800 | 1 | 16 | 10.55 / 10.49 / 0.994 | 1445 / 1454 / 1.006 |
| 20K/350 | 1 | 32 | 13.10 / 13.05 / 0.997 | 2225 / 2241 / 1.007 |
| 32K/1K | 1 | 32 | 13.22 / 13.00 / 0.984 | 2253 / 2364 / 1.049 |

## 5. decode 的 MoE：ag_rs → ar

换 M7 后 decode 没有变化，原因是 decode 的 MoE 走的仍是 ag_rs。decode 时 4 卡持有相同的行（行复制），原来的做法是每卡取 ⌈B/4⌉ 行调用 ag_rs（kernel 内 AG 输入、RS 输出），sglang 再把输出 all-gather 回全部行；而 M_r ≤ 34 的小档 M7 没有改。

`MegaMoeTPGfx942` 的另一种模式 ar（bench 里的 ds_layer_tp4）正好对应行复制：每卡传入相同的全部行，跨卡求和融合在最后的 kernel 里，每卡得到完整且逐位相同的输出，sglang 侧的 all-gather 也省掉了。

**kernel**（M7 树，冻结 bench，2 次的均值；B 为每实例的 decode 批量）：

| B | ar（M = B）µs | ag_rs（M_r = ⌈B/4⌉）µs | ar / ag_rs |
|---|---|---|---|
| 1 | 18.4 | 46.0 | 0.400 |
| 2 | 25.4 | 46.0 | 0.551 |
| 4 | 42.6 | 46.0 | 0.925 |
| 8 | 69.7 | 73.9 | 0.943 |
| 16 | 122.9 | 128.8 | 0.954 |
| 32 | 187.0 | 201.1 | 0.930 |
| 64 | 272.9 | 277.9 | 0.982 |
| 128 | 372.1 | 384.1 | 0.969 |
| 256 | 438.5 | 446.4 | 0.982 |

ag_rs 每层还要再加一次 sglang 的 all-gather（约 7–15 µs）。

**实现**（`SGLANG_GFX942_MEGA_TP_DECODE_AR=1`；`launch_server_c.sh` 在 `MOE=tp` 时默认打开，`MEGA_TP_DECODE_AR=0` 关闭）：

- 每个 MoE 层在 ag_rs 实例之外再建一个 `comm_mode="ar"`、`max_local_tokens=256` 的实例。行复制（decode）且行数 ≤ 1024 时整批交给 ar 实例，不切行、不 all-gather；prefill 仍走 ag_rs（interleave CP 对 ≥ 4 个新 token 的 extend 都生效）。
- 两种模式的权重转换只有 `w2_scale` 不同（ar 在末尾附加 shared expert 的部分）。ar 实例构造后用 `torch.equal` 校验其余 routed 张量（`w1`、`w1_delta`、`w1_scale`、`w2`、`w2_delta`）与 ag_rs 实例相同，再直接引用 ag_rs 实例的张量、释放自己那份，权重不会翻倍。每实例 KV 池 20.50M → 20.30M token（−1%，ar 实例的工作区）。
- 校验：独立数值校验 `check_mega_moe_gfx942.py --mode tp tp-ar`（1/2/4/16/34/64/256 行），ar 的 calc_diff ≤ 4.3e-6、err ≤ 0.53%，4 卡输出逐位相同；服务正确性 mismatch 19.00/1k（同时运行的 ag_rs 实例 18.45/1k），severe 0，needle 9/9；CUDA graph 中每卡登记的地址 1599 → 759（少了切行、拼接和 all-gather）。

**单实例 A/B**（两个实例同时运行：第 1 轮 ar 在 GPU 0–3、ag_rs 在 GPU 4–7，第 2 轮交换；32K / OSL 512，warm，TPOT mean，ms）：

| 每实例并发 | ar 第 1 轮 | ag_rs 第 1 轮 | ar 第 2 轮 | ag_rs 第 2 轮 | ar / ag_rs（两轮平均） |
|---|---|---|---|---|---|
| 4 | 8.39 | 8.80 | 8.50 | 8.95 | **0.951** |
| 8 | 9.88 | 10.39 | 9.95 | 10.40 | **0.954** |
| 16 | 12.56 | 13.09 | 12.53 | 13.10 | **0.958** |
| 32 | 14.48 | 14.91 | 14.41 | 14.86 | **0.971** |
| 64 | 19.10 | 19.78 | 19.33 | 19.82 | **0.970** |

单实例并发 c 相当于 2×4 的并发 2c。第 2 轮 ar 的 c64 第一次运行遇到约 13 s 的停顿（服务日志里，正式压测的第二个 extend 批之后 13 s 没有任何批次），output tok/s 只有 1843；表中是两个实例同时重测的值（原值 ar 20.35 / ag_rs 19.81 ms）。

**2×4 端到端**（`c2x4_tp_m7`（ag_rs）→ `c2x4_tp_m7ar`（ar），同一子集，同样补测；ar / ag_rs 的中位数）：

- 纯 decode：TPOT ×0.956（×0.929–0.986），c4 降 6–7%，c32 降 1–4%；output tok/s ×1.046。
- 混合服务 c8：TPOT ×0.957（×0.950–0.973），output tok/s ×1.037（×1.019–1.050），TTFT P90 不变（×0.985–1.004）。
- 高并发：32K c16 / c32、64K c16 的 TPOT ×0.966–0.974；c64 与 128K c16 的 TTFT 和 TPOT 此消彼长（如 32K c64：TTFT P90 19.53 → 27.98 s，TPOT 35.07 → 30.36 ms），output tok/s ×1.006–1.027。
- 纯 prefill：不变（×1.000，×0.979–1.047）。两次部署的 prefill 都走 ag_rs：interleave CP 下 ≥ 4 个新 token 的 extend 都按 token 切分，各卡的行不同，进不了 ar 实例（ar 只接各卡相同的行，且 ≤ 1024 行），所以这一组只是对照，差别是测量波动。prefill 也不适合用 ar：要先把各卡的行 all-gather 成相同的输入，输出又要发到每一卡，输出通信量是 reduce-scatter 的 4 倍。

相对 TP8 + 调优，纯 decode 从 ×1.01–1.07 变为 ×0.95–1.06：c4–c8 领先 3–5%，c16 持平，c32 仍慢 3–6%；融合路由修复之后全部领先（×0.83–0.95，[问题调查与修复](NOTES_investigations_mi325x.md)第 3 节）。

注：本节的数字都是融合路由修复（[问题调查与修复](NOTES_investigations_mi325x.md)第 3 节）之前的；修复后纯 decode 又快约 12%（[性能报告](REPORT_scheme_c_mi325x.md)第 3、4 节）。

以下各表的 ag_rs / ar 指部署的 decode MoE 模式；两次部署的 prefill 都走 ag_rs。

### 混合服务（matrix c8 / 高并发）（decode 走 ag_rs / ar）

| ISL/OSL | cache | 并发 | TTFT P90 (s) ag_rs / ar / 比值 | TPOT mean (ms) ag_rs / ar / 比值 | Output tok/s ag_rs / ar / 比值 |
|---|---|---|---|---|---|
| 32K/1K | 0 | 8 | 3.88 / 3.87 / 0.995 | 9.91 / 9.64 / 0.973 | 633 / 655 / 1.034 |
| 32K/1K | 0.6 | 8 | 1.68 / 1.68 / 1.004 | 9.08 / 8.65 / 0.952 | 763 / 796 / 1.043 |
| 32K/1K | 0.9 | 8 | 1.02 / 1.02 / 1.001 | 8.84 / 8.40 / 0.950 | 848 / 890 / 1.050 |
| 32K/512 | 0 | 8 | 3.90 / 3.91 / 1.003 | 11.03 / 10.60 / 0.961 | 485 / 497 / 1.026 |
| 64K/1K | 0 | 8 | 7.94 / 7.89 / 0.994 | 11.44 / 11.01 / 0.963 | 480 / 494 / 1.028 |
| 64K/1K | 0.6 | 8 | 3.34 / 3.33 / 0.997 | 9.59 / 9.14 / 0.953 | 656 / 682 / 1.039 |
| 64K/1K | 0.9 | 8 | 1.10 / 1.09 / 0.985 | 8.94 / 8.49 / 0.950 | 807 / 845 / 1.047 |
| 128K/1K | 0 | 8 | 16.42 / 16.39 / 0.998 | 14.62 / 14.17 / 0.969 | 320 / 326 / 1.019 |
| 128K/1K | 0.6 | 8 | 6.99 / 6.91 / 0.989 | 10.83 / 10.41 / 0.961 | 507 / 522 / 1.030 |
| 128K/1K | 0.9 | 8 | 1.97 / 1.95 / 0.993 | 9.20 / 8.75 / 0.950 | 739 / 771 / 1.044 |
| 32K/1K | 0 | 16 | 7.78 / 7.70 / 0.990 | 13.25 / 12.79 / 0.966 | 891 / 916 / 1.027 |
| 64K/1K | 0 | 16 | 15.87 / 15.79 / 0.995 | 16.76 / 16.32 / 0.974 | 617 / 628 / 1.018 |
| 128K/1K | 0 | 16 | 32.85 / 29.24 / 0.890 | 24.24 / 28.36 / 1.170 | 374 / 377 / 1.010 |
| 32K/1K | 0 | 32 | 15.08 / 15.07 / 1.000 | 19.62 / 19.10 / 0.973 | 1136 / 1157 / 1.019 |
| 32K/1K | 0 | 64 | 19.53 / 27.98 / 1.433 | 35.07 / 30.36 / 0.866 | 1420 / 1431 / 1.008 |
| 64K/1K | 0 | 64 | 52.27 / 39.22 / 0.750 | 53.38 / 60.20 / 1.128 | 828 / 833 / 1.006 |

### 纯 prefill（两次部署都走 ag_rs，对照）

| ISL/OSL | cache | 并发 | TTFT mean (s) ag_rs / ar / 比值 | prefill tok/s ag_rs / ar / 比值 |
|---|---|---|---|---|
| 20K/1 | 0.9 | 4 | 0.24 / 0.25 / 1.018 | 33566 / 32921 / 0.981 |
| 32K/1 | 0 | 4 | 1.92 / 1.92 / 1.000 | 67161 / 67212 / 1.001 |
| 32K/1 | 0.9 | 4 | 0.33 / 0.34 / 1.007 | 39734 / 39451 / 0.993 |
| 64K/1 | 0 | 4 | 3.86 / 3.87 / 1.001 | 66201 / 66128 / 0.999 |
| 64K/1 | 0.85 | 4 | 0.76 / 0.77 / 1.005 | 52234 / 51980 / 0.995 |
| 64K/1 | 0.9 | 4 | 0.56 / 0.57 / 1.019 | 47451 / 46464 / 0.979 |
| 128K/1 | 0 | 4 | 7.99 / 8.00 / 1.001 | 63762 / 63611 / 0.998 |
| 128K/1 | 0.9 | 4 | 1.01 / 0.99 / 0.988 | 52753 / 53336 / 1.011 |
| 20K/1 | 0.9 | 8 | 0.40 / 0.40 / 1.012 | 41143 / 40660 / 0.988 |
| 64K/1 | 0.85 | 8 | 1.31 / 1.30 / 0.995 | 58961 / 59142 / 1.003 |
| 20K/1 | 0.9 | 16 | 0.65 / 0.65 / 1.004 | 49280 / 48980 / 0.994 |
| 32K/1 | 0 | 16 | 7.03 / 7.03 / 1.000 | 67394 / 67383 / 1.000 |
| 32K/1 | 0.9 | 16 | 0.99 / 0.94 / 0.956 | 53030 / 55528 / 1.047 |
| 64K/1 | 0 | 16 | 14.23 / 14.26 / 1.002 | 66050 / 65898 / 0.998 |
| 64K/1 | 0.85 | 16 | 2.48 / 2.46 / 0.990 | 60381 / 61371 / 1.016 |
| 64K/1 | 0.9 | 16 | 1.77 / 1.73 / 0.981 | 57491 / 58897 / 1.024 |
| 128K/1 | 0 | 16 | 29.51 / 29.45 / 0.998 | 63393 / 63535 / 1.002 |
| 128K/1 | 0.9 | 16 | 3.45 / 3.45 / 1.001 | 57457 / 57552 / 1.002 |
| 20K/1 | 0.9 | 32 | 1.08 / 1.08 / 0.997 | 58777 / 59096 / 1.005 |
| 64K/1 | 0.85 | 32 | 4.70 / 4.70 / 0.999 | 61380 / 61898 / 1.008 |

### 纯 decode（decode 走 ag_rs / ar）

| ISL/OSL | cache | 并发 | TPOT mean (ms) ag_rs / ar / 比值 | Output tok/s ag_rs / ar / 比值 |
|---|---|---|---|---|
| 20K/350 | 1 | 4 | 8.21 / 7.74 / 0.943 | 454 / 485 / 1.070 |
| 64K/800 | 1 | 4 | 8.26 / 7.68 / 0.929 | 467 / 502 / 1.073 |
| 20K/350 | 1 | 8 | 8.82 / 8.44 / 0.957 | 827 / 870 / 1.052 |
| 32K/1K | 1 | 8 | 8.92 / 8.40 / 0.942 | 870 / 924 / 1.062 |
| 20K/350 | 1 | 16 | 10.32 / 9.93 / 0.962 | 1423 / 1479 / 1.039 |
| 64K/800 | 1 | 16 | 10.49 / 10.01 / 0.955 | 1454 / 1382 / 0.950 |
| 20K/350 | 1 | 32 | 13.05 / 12.87 / 0.986 | 2241 / 2271 / 1.013 |
| 32K/1K | 1 | 32 | 13.00 / 12.47 / 0.959 | 2364 / 2457 / 1.040 |

## 6. MegaMoE TP 版本：M7 → M14c（stream H 切的取舍）

M14c（`9b48631c4`，12-13 测试时的最新版）在 M7 之上的改动（M13 / M13a 见第 4 节末）：

- **M8**（`117d41fb6`）：ds_dp4 的 stream 档（M_r 5–704）三项改动：① Gate/Up 收尾时直接量化 mid，省掉单独的 `row_quant_fp8` 和一次 f32 往返；② M_r 256–704 改走 stream 版 H 切（TUNE 的 `dp_stream_hsplit`：mid 按紧凑行由 SDMA 全收集，每卡算全部 token 的 1/4 列，再把对端 token 的那 1/4 列推回 home 卡）；③ 入口直写的 WG 从 16 个增到最多 64 个，M_r 16–704 的排序并进入口 kernel。
- **M14**（`a4f9dcc10`）：显存整理。H 切用的两份 w2 只给能走到对应档的层建；大 M H 切的落地槽推迟到第一次 H 切批次再分配（这样的第一个批次不能在 CUDA graph 捕获里：sglang 的加载时预热会先跑过，decode 的捕获也走不到这些档）。
- M14a–c：只改文档。

### stream H 切要多存一份 w2

ag_rs 层的 Down 权重在 M14c 里有三份（每层每卡）：

| 名称 | 内容 | 布局 | 用途 | 大小 |
|---|---|---|---|---|
| TP 路径的 w2 | 本卡的 I 切片（576）× 全部 5120 列 | 8 B | decode、stream、Down_tp | 621 MB |
| w2h（M5 起就有） | 本卡 1280 列 × 全部 2304 个 K | 16 B，K 按 1×128 组重排 | 大 M H 切（M_r ≥ 1536）的 `down_lm` | 608 MB |
| w2s（M8 新增） | 与 w2h 相同的 1280 列 × 2304 K，按来源卡的 I 切片分 4 片，片内 K 自然序 | 8 B | stream H 切（M_r 256–704）的 Down | 624 MB（含 shared 行） |

w2s 与 w2h 的数值相同，只是布局不同：stream 档的 mid 按来源卡分段到达，Down 按片累加，与传输重叠；如果按片直接读 w2h，一片的 64-K 尾与另一片的尾在同一个 128-K 块里，只能整块读、另一半激活置 0，MFMA 和权重读量都多约 11%。上游 M14 实测比读 w2s 慢 1.5–2.7%（bench）和 2–4%（连续调用），所以保留两份。40 层合计每卡多约 25 GB，方案 C 的 KV 在实例内 4 卡复制，这部分显存直接从 KV 池里出。

### sglang 侧

- `SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT`（默认 1，即上游 TUNE）；设为 0 时在建层之前把 TUNE 的 `dp_stream_hsplit` 关掉（`_tune_overrides`），层就不建 w2s，这一档回到 TP 路径，M8 的另外两项仍然生效。`launch_server_c.sh` 默认 `MEGA_TP_STREAM_HSPLIT=0`，这是 12-13 的主配置（12-14 起默认 1，第 8 节）。
- 开启 stream H 切时，它的一个 kernel 按确切批量特化（编译扫描：M_r 257–704 每个新尺寸追踪 1 个 kernel，约 0.13 s），所以这一档的批补到 64 行的倍数（`_STREAM_BUCKET`），7 个桶都在加载时预热。关闭时，预热之后 M_r 1–4096 的所有尺寸都不再追踪（H 切档仍按 256 行分桶，同 M7）。
- `env_dsv41.sh` 默认指向 M14c（`/sgl-workspace/aiter-megatp-m14`）。加载器和 ar 实例借用权重的逻辑都不用改。

### 数值校验

`check_mega_moe_gfx942.py`（按 sglang 的方式建层，M_r 1–4096，覆盖全部档界），两种配置都 ALL OK：

- stream 档（≤ 704）：calc_diff ≤ 4.3e-6；
- prefill 与 H 切档：约 3.2e-4，err/max ≤ 0.027（上游判据：≤ 1e-3 / ≤ 0.045）；
- ar 模式：calc_diff ≤ 4.3e-6，各卡逐位相同。

上游自己的 `test_basic`（ds_dp4 401 / 704 / 1536 / 2048 / 2049 / 4096）在 MI325X 上跑 3 次，全部通过。

这次对校验脚本做了两处修改：

1. **参考的 mid 量化方式按层实际走的路径选**：stream 档按行 FP8，prefill 档 BF16，H 切按 1×128 组，与上游的 PATHS 表一致。之前一律按行 FP8 时，H 切档的 calc_diff 是 4.9e-4；按对应口径算是 3.2e-4，与其他 prefill 档相同，在上游判据（≤ 1e-3）以内。
2. **各卡的输入改由 rank 0 广播**。这修正了一次误报：`make_inputs` 用 `torch.rand(...).topk(6)` 生成路由，个别 token 的两个随机分数恰好相等时，不同 GPU（甚至同一 GPU 的两次调用）排出的 id 顺序不同，而权重顺序不变，等于这个 token 在各卡上的路由不同。kernel 只用 home 卡的路由，参考却把各卡按自己路由算的部分和相加，于是这一行偶尔“出错”：M_r 2048 时是 rank 1 的第 1364 行，M_r 401 时是 rank 0 的第 362 行，err/max 0.05–0.10。M7、M13a 上同样会出现，广播输入后消失；kernel 输出本身是确定的。

### kernel

用第 4 节的同一个 bench。

- M7 对 M14c（关闭 stream H 切）：ABBA 两轮，每版本 4 次取中位数，GPU 0–3。
- 关闭对开启：三轮，每种 6 次，GPU 4–7，与前一组并行。

| 层 / 行数（ag_rs：每卡 M_r；ar：每卡相同的 M 行） | M7 µs | M14c µs | M14c / M7 |
|---|---|---|---|
| ag_rs M_r 1 | 46.7 | 46.1 | 0.987 |
| ag_rs M_r 2 | 74.0 | 73.5 | 0.993 |
| ag_rs M_r 4 | 128.8 | 128.5 | 0.998 |
| ag_rs M_r 8 | 199.5 | 198.8 | 0.996 |
| ag_rs M_r 12 | 244.5 | 243.2 | 0.995 |
| ag_rs M_r 16 | 276.7 | 272.3 | 0.984 |
| ag_rs M_r 32 | 381.4 | 375.5 | 0.985 |
| ag_rs M_r 64 | 444.0 | 433.4 | **0.976** |
| ag_rs M_r 128 | 499.0 | 486.1 | **0.974** |
| ag_rs M_r 256 | 585.4 | 561.9 | **0.960** |
| ag_rs M_r 512 | 665.9 | 644.6 | **0.968** |
| ag_rs M_r 1024 | 1062.9 | 1067.4 | 1.004 |
| ag_rs M_r 2048 | 1702.1 | 1666.5 | **0.979** |
| ag_rs M_r 4096 | 2781.4 | 2722.1 | **0.979** |
| ag_rs M_r 8192 | 5092.8 | 5095.6 | 1.001 |
| ar M 1 | 18.4 | 18.5 | 1.008 |
| ar M 4 | 42.9 | 43.2 | 1.007 |
| ar M 16 | 123.0 | 122.9 | 0.999 |
| ar M 64 | 273.4 | 272.3 | 0.996 |
| ar M 128 | 373.5 | 372.3 | 0.997 |
| ar M 256 | 439.3 | 438.3 | 0.998 |
| ar M 1024 | 550.0 | 549.7 | 0.999 |

stream H 切开启 / 关闭（M14c）：

| ag_rs M_r | 关闭 µs | 开启 µs | 开启 / 关闭 |
|---|---|---|---|
| 128 | 490.1 | 491.0 | 1.002 |
| 256 | 565.7 | 536.5 | **0.948** |
| 512 | 648.1 | 627.7 | **0.968** |
| 1024 | 1062.1 | 1068.1 | 1.006 |

- **M14c 对 M7**：
  - stream 档 M_r 16–512 快 1.5–4%（M8 的收尾量化和排序并进入口）；
  - H 切档 2048 / 4096 快 2.1%（M13 把 shared 链移出关键路径，与第 4 节 M13a 的测量一致）；
  - 1024、8192 和 decode 的 ar 模式持平。
- **开启 stream H 切**：再快 256 ×0.948、512 ×0.968，128 与 1024 不变。

在 sglang 里，prefill 每批 16384 个新 token，CP4 下每卡 M_r 4096（H 切档）；只有一批新 token 约 1K–2.8K 时才落在 stream H 切档（例如 20K / cache 90% 的单条请求，每卡 512）；decode 走 ar，不受影响。

### 显存

| 每卡 / 每实例 | M7 最终版 | M14c，stream H 切关闭（主配置） | M14c，stream H 切开启 |
|---|---|---|---|
| 加载后占用（权重 + MegaMoE 缓冲） | 163.35 GB | 163.35 GB | 186.68 GB（+23.3） |
| 可用于 KV 的显存（其中 SWA 固定 7.55 GB） | 37.2 GB | 37.2 GB | 13.9 GB |
| 每实例 KV 池（全量 token） | 19.53M | 19.53M | **4.18M（−79%）** |
| 加载时预热 | 202 个尺寸，42 s | 202 个尺寸，44 s | 184 个尺寸，54 s |

SWA 池固定占 7.55 GB，不随可用显存变化，所以全量 token 部分从 29.7 GB 降到 6.4 GB，token 容量降得比显存更多。按 128K 上下文计，开启后每实例只能同时容纳约 32 条请求（关闭时约 149 条，已超过 max_running_requests 136）。本次测试负载最大约每实例 110 万 token，两种配置都放得下。

### 端到端

2×4 全量子集（12-13）。

**M7 最终版（12-12，`c2x4_tp_final`）→ M14c 关闭（`c2x4_tp_m14`）**，各组比值的中位数（范围）：

- 混合服务 c8：TTFT P90 ×0.999（×0.988–1.091），TPOT ×1.001，吞吐 ×1.000；
- 高并发：吞吐 ×1.000（×0.999–1.002）。c64 两例的 TTFT P90 与 TPOT 此消彼长，吞吐不变：32K 为 18.3 → 26.5 s、33.3 → 29.1 ms；64K 为 53.8 → 37.2 s、46.2 → 56.0 ms。
- 纯 prefill：吞吐 ×1.000（×0.988–1.023）。场景 3 c4 / c8 ×1.023 / ×1.013，这两例每卡 512 行，正是 M8 收尾量化和排序并进入口的档。
- 纯 decode：TPOT ×1.003（×1.000–1.027）。场景 3 c4 / c8 慢 2.5–2.7%，其余 6 例持平。decode 走的 ar kernel 在上表里完全持平，所以按测量波动处理（单次测量，未复测）。

MoE kernel 快 2–4%，但 MoE 只占一个 16K prefill 块的约 22%，折算到端到端约 0.5%，在噪声以内。

**M14c 关闭 → 开启（`c2x4_tp_m14sh`，只测 matrix / conc / prefill）**：

- 混合服务、高并发：中位数 ×0.999–1.005，持平；
- 纯 prefill：18 例在 ±0.8% 以内；只有会走 stream H 切的场景 3 c4 / c8 两例变慢：吞吐 ×0.955 / ×0.961，TTFT +1.1% / +3.1%。这与 kernel bench 快 3% 相反，原因未查清。可能是实际服务中 stream H 切额外的 SDMA 传输和跨卡推送与 CP 的 KV all-gather 争用，或补到 64 行的开销；这是单次测量，未复测。
- 正确性：第一次检查有 1 个 severe（世界大战那题的第 26 个 token，生成 “ (”，复核时 “,” 的概率为 0.997）。同一部署上又测了 4 次（并发 8 / 8 / 16 / 1），都是 0，没有复现。另外做了压力测试 `stress_mega_tp.py`，开、关各 200 批，参考比对失败 0，两次调用全部逐位相同，ar 实例的输出也没有变化，所以按偶发处理。最终代码的冒烟测试里，EP 也出现过 1 个 severe（另一道题的第 283 个 token）。之后的复现中，各配置连续 15 轮，TP8 + 调优反而有 3 个，这类事件与 stream H 切无关（[问题调查与修复](NOTES_investigations_mi325x.md)第 5 节）。压力测试的做法：
  - M_r 在 200–704 之间随机取，开启时一半补齐到 64 行的桶（带补齐行；关闭时不分桶）；
  - 各卡随机错开 0–4 ms 进入，每批跑两次，每 10 批与参考比对一次；
  - 每次调用之后跑一次 ar 实例，检查它是否受到干扰。

**结论**（12-13）：stream H 切在端到端没有收益，还要占掉 79% 的 KV 容量，所以主配置关闭（当时 `launch_server_c.sh` 默认 `MEGA_TP_STREAM_HSPLIT=0`），M14c 的其余改动保留。M17 起它不再多占显存，12-14 起打开（第 8 节）。

## 7. EP 接入层与 TP 对齐

12-13 重测前检查各配置享受到的优化时发现，MegaMoE EP 的接入层还停留在最初的写法：
- 路由用标准 gate（hipBLASLt）加 topk，再接类型转换、masked_fill、乘 routed scale 等小算子；
- 输出先补零、拷贝，再加上 shared expert。

TP 侧同类开销修复前约占 decode TPOT 的 12%（[问题调查与修复](NOTES_investigations_mi325x.md)第 3 节）。为了让对比公平，EP 也做了同样的改动：

- **路由**：与 TP 共用 `_gate_topk`（base MoE 路径的 split-K router `forward_gate` + topk）和 `_build_routes`（`shared=False`：不带 shared 列，补齐行 id 为 -1，权重乘 routed scale），一次 launch。`test_mega_routes.py` 覆盖两种形式，252 例全部逐位一致。
- **输出**：常见情况（本卡行数等于 per）只剩一次 `y + shared`（同时完成从层缓冲区的拷贝）。
- **加载时预热**：`SGLANG_GFX942_MEGA_EP_WARMUP`（默认开），用第一层的权重把 EP 层按 `_warmup_sizes` 跑一遍。
  - 编译扫描：预热共追踪 10 个 kernel（约 22 s），之后 1–4096 行的所有尺寸都不再追踪。EP 不按批量逐个特化，不需要分桶。
  - 服务里预热 115 个尺寸用时 31 s。

验证结果：`check_mega_moe_gfx942.py --mode ep` 数值校验 ALL OK（calc_diff ≤ 7.5e-5）；服务端正确性 17.77/1k、severe 0，needle 9/9。

**端到端**：12-13 的 EP 对 12-12 的 EP，各组中位数（范围）：

| 场景 | TTFT | TPOT | 吞吐 |
|---|---|---|---|
| 混合服务 c8 | P90 ×0.966 | ×0.945（×0.92–0.98） | output ×1.08（×1.05–1.10） |
| 高并发 | — | — | output ×1.04（×1.03–1.06） |
| 纯 prefill | — | — | ×1.04（×1.02–1.17） |
| 纯 decode | — | ×0.92（×0.91–0.93） | — |

相对 TP8 + 调优，EP 的纯 decode TPOT 从 ×1.15–1.35 改善到 ×1.07–1.23，prefill 吞吐为 ×1.21–1.47。对齐之后 EP 仍落后 MegaMoE TP（[性能报告](REPORT_scheme_c_mi325x.md)第 5 节）。

仍然存在、属于 EP 实现本身的差别：
- decode 时 EP 只能各卡处理自己那份行再 all-gather，没有 ar 模式；
- shared expert 在 kernel 外不切分计算；small_M kernel 要占满整卡，不能与 shared expert 并行；
- kernel 是 12-12 的评估分支，没有 MegaMoE TP 那样针对这个形状的多轮优化。

## 8. MegaMoE TP 版本：M14c → M25（stream H 切不再多占显存、w2h_only）

M25（`30f5a30c5`，12-14 测试时的最新版）在 M14c 之上的改动：

- **M16**（`2b628bb13`）与 **M23**（`b1c80eb44`）：ag_rs 每卡 705–1535 行重新分档。stream H 切延到 864，865–1408 走 `Down_tp`（x 全部由 SDMA 收集），1409 起走 H 切（原来是 1536）。上游同窗测量快 4–10%。这一段对应每实例一次 2.8K–6K 新 token 的 extend。
- **M17**（`8de61be59`，M15 的后续）：stream H 切改读大 M H 切的 w2h（mid 按每卡 I 切片的 1×128 组量化），删掉了第 6 节那份 624 MB 的 w2s。sglang 的层每层每卡 w2 共 1.232 GB，与关闭时相同：**打开 stream H 切不再多占显存**。
- **M18**（`7781b581f`）：ar 的 decode 档（M 2–6）Gate/Up 与 Down 合成一个 kernel。Down 先发出权重读，再等 mid。上游在 CUDA graph 下测得 M4 的 MoE 层 ×0.94–0.95，输出逐位不变。
- **M19 / M25**（`82f886d4b` / `30f5a30c5`）：CUDA graph 捕获里，ar 的 M 10–16 改走 stream 档；eager 仍走 decode 档到 16。上游测得的 MoE：bs 10–12 在 sglang 一步 decode 一张图的层间上下文里是原来的 ×0.88–0.93（M25）；13–16 在 CUDA graph 下是 ×0.82–0.96（M19，随计时口径不同）。代价是这几个 bs 的 graph 重放与 eager 不再逐位相同，只在判据内一致。层的 `prepare()` 会把这些批在 stream 档上预跑一遍。
- **M20–M22**（`3e9a84c08` / `f2192dc66` / `4e674240c`）：构造选项 `w2h_only`，不建 TP 排法的 w2，各档都读 w2h。
  - ar：decode 档用读 w2h 的整层单 kernel，过了 decode 档走 stream 档 H 切。
  - ag_rs：decode 档用单 kernel 的 DP 版；5–1120 行走 stream H 切；1121 起走 prefill H 切。
  - 上游实测代价（÷ 默认构造）：ar bs 1 慢 1.5–4%，bs 2–136 持平；ag_rs 每卡 1–4 行 bench 慢 3–8%，5–64 行慢 3–11%，1024 行慢约 3.5%，偏斜路由下 1121–1408 慢 4–6%。
- **M24**（`1ae5f6dd8`）：
  - 权重按 expert 分块转换，构造峰值和分配器碎片都下降；
  - 新增构造参数 `weights_from`：ar 实例直接读 ag_rs 实例转换好的权重，不转换、不复制。
- M16a：只改测试。

### sglang 侧

- **ar 实例**：改用 `weights_from=ag_rs 实例`。之前是先自己转换一份，再换成 ag_rs 实例的张量。
- **加载时预热**：改用层的 `prepare()`。ag_rs 按 `_warmup_sizes`；ar 按 M ≤ 1024 各批的每卡行数，`prepare()` 会顺带在 stream 档上预跑 graph 捕获时会改走 stream 档的 M 10–16。不这样做的话，这些 kernel 会在 CUDA graph 捕获里第一次编译。
- **分桶按建层方式选区间**（`_PER_SIZE_ROWS`，来自下面的编译扫描）：

  | 建层方式 | 按尺寸逐个特化的每卡行数 |
  |---|---|
  | 默认 + stream H 切（主配置） | 256–864、≥ 1409 |
  | 默认，stream H 切关闭 | ≥ 1409 |
  | `w2h_only` | 5–1120、≥ 1121 |

  区间内补到每个倍程 8 个桶中的下一个（补齐 < 12.5%，不跨出区间）。这替代了原来的 64 行桶（M_r 257 补到 320，+25%）和 1024 起的 256 行桶（1025 补到 1280）。`w2h_only` 若仍用 64 行桶，5 行的短 extend 要补到 64 行。区间外不补齐。EP 和 ar 实例的预热尺寸不变。
- **开关**：
  - `SGLANG_GFX942_MEGA_TP_W2H_ONLY`（新，默认关）：两个实例都按 `w2h_only` 建；
  - `launch_server_c.sh`：`MEGA_TP_STREAM_HSPLIT` 默认改为 1；新增 `MEGA_TP_W2H_ONLY`，端到端测完后缺省改为 1（见本节结论）；
  - `env_dsv41.sh` 默认指向 M25（`/sgl-workspace/aiter-megatp-m25`）。
- **工具**：
  - `check_mega_moe_gfx942.py`：增加 `f32g` 参考（stream H 切的 mid 从 f32 按 1×128 组量化，同上游 M16a）和 `--w2h-only`；
  - `megatp_compile_sweep.py`：增加新档界、`--bucket`（按 `forward()` 的补齐方式）、`--graph`（逐个捕获 sglang 的 21 个 decode 图）和 `--w2h-only`；
  - 新增 `validate_megatp.sh`，依次跑路由单测、数值校验和编译扫描。

### 数值校验

`validate_megatp.sh` 在 MI325X 上全部通过（各卡最大值）：

| 档（每卡行数） | 默认构造 | `w2h_only` |
|---|---|---|
| ag_rs decode / stream（1–34） | calc_diff ≤ 4.2e-6 | ≤ 2.8e-6 |
| ag_rs stream H 切（`f32g`） | ≤ 2.9e-6（256–864） | ≤ 2.9e-6（5–1120） |
| ag_rs `Down_tp` / prefill H 切 | 3.1–3.2e-4，err/max ≤ 0.029（1024–4096） | 3.2e-4，≤ 0.027（1280–4096） |
| ar（M 4–1024） | ≤ 4.3e-6，各卡逐位相同 | ≤ 2.8e-6，各卡逐位相同 |

上游判据是 calc_diff ≤ 1e-3、err/max ≤ 0.045。EP 与路由单测（逐位一致）也都通过。上游自己的 basic 用例（`-m basic -k ds_`，39 例）在 MI325X 上全部通过（115 s）。它们覆盖默认构造、`w2h_only` 和借权重层的每条路径的首行（核路径、各卡与两次调用逐位、补齐行为 0），以及工作区填垃圾后的复跑。运行环境与 `bench_megatp_versions.sh` 相同（`/opt/venv`，见复现）。

### 编译与预热

`megatp_compile_sweep.py`，预热关闭、不补齐时看哪些尺寸会追踪：
- 默认构造（stream H 切开启）：256–864 与 1409 起每个新尺寸追踪 1 / 3 个 kernel（约 0.03–0.3 s）；865–1408（`Down_tp`）与 ar 只在档的第一个尺寸追踪；
- `w2h_only`：5–1120 与 1121 起每个新尺寸都追踪。

按上表分桶并预热之后，两种构造在 ag_rs 1–4096（含全部档界）、ar 1–1024 都不再追踪。sglang 的 21 个 decode 图（bs 1–136）逐个捕获，捕获中追踪 0 次，错误位 0。捕获里走的路径：
- 默认构造：bs 2 / 4 是 M18 的整层单 kernel，bs 12 起是 stream 档；
- `w2h_only`：bs ≤ 8 是读 w2h 的整层单 kernel，bs 12 起是 ar 的 stream H 切。

### 显存

| 每卡 / 每实例 | M14c，stream H 切关闭 | M14c，stream H 切开启 | **M25 默认构造，stream H 切开启（主配置）** | M25 `w2h_only` |
|---|---|---|---|---|
| 加载后占用 | 163.35 GB | 186.68 GB | **160.93 GB** | 137.91 GB（−23.0） |
| 每实例 KV 池 | 19.53M | 4.18M | **21.12M（+8%）** | 36.24M（+72%） |
| 加载时预热 | 202 个尺寸，44 s | 184 个尺寸，54 s | 333 个尺寸（含 ar 的每个 M），38 s | 313 个尺寸，38 s |

M25 主配置比 M14c 关闭时还少 2.4 GB：M24 分块转换减少了碎片，ar 实例借权重也不再先转换一份。`w2h_only` 再少 23.0 GB，即 40 层 × 约 0.58 GB 的 TP 排法 w2（上游估计每层每卡 596 MB），每实例 KV 池 +72%。按 128K 上下文计，每实例可同时容纳的请求从约 161 条增到约 276 条。本次测试负载最大约每实例 110 万 token，两种构造都远远放得下，所以端到端数据里体现不出 KV 容量的差别。

### 端到端

2×4 全量子集（12-14），每个配置独占 8 卡。

**M14c，stream H 切关闭（12-13，`c2x4_tp_m14`）→ M25 主配置（`c2x4_tp_m25`）**，各组比值的中位数（范围）：

| 场景 | TTFT | TPOT | 吞吐 |
|---|---|---|---|
| 混合服务 c8 | P90 ×1.009（×1.002–1.025） | ×0.981（×0.978–0.986） | output ×1.014（×1.006–1.020） |
| 高并发 | — | — | output ×1.001（×0.998–1.043） |
| 纯 prefill | mean ×1.001（×0.98–1.06） | — | ×0.998（×0.947–1.019） |
| 纯 decode | — | ×0.980（×0.905–0.997） | output ×1.012（×1.00–1.09） |

- **纯 decode 按每实例的批量看**（每实例的并发是总并发的一半；CUDA graph 按 bs 捕获）：
  - bs 2（c4）×0.975 / ×0.997，bs 4（c8）×0.953 / ×0.986：M18 的整层单 kernel；
  - bs 8（c16）×0.995 / ×0.995：仍是两个 kernel，没有变化；
  - bs 16（c32）×0.905 / ×0.908：M19 / M25 在 graph 里改走 stream 档。上游在 CUDA graph 下测得这一档 MoE ×0.82–0.88（M16）。按 bs 16 时 MoE 约占 decode 一步的 36%（[问题调查与修复](NOTES_investigations_mi325x.md)第 3 节的剖析）折算，TPOT 应快 4–6.5%，实测快约 9.5%，差额没有拆分。
- **混合服务**：每实例 4 条并发，decode 批 ≤ 4，走 M18 的单 kernel，TPOT 快约 2%；TTFT P90 慢 0–2.5%，吞吐仍 +1.4%。
- **高并发**：32K c32 吞吐 ×1.043（TTFT P90 14.15 → 13.17 s）。32K c64 的 TTFT P90 与 TPOT 又一次此消彼长（26.45 → 18.35 s、29.13 → 33.72 ms），吞吐不变，与 M7 → M14c 时方向相反，说明这一例的 TTFT / TPOT 分配本身不稳定。
- **纯 prefill**：只有场景 3 c4 慢（×0.947，TTFT 0.20 → 0.21 s），其余 19 例在 ±2% 以内。
  - 这一例每实例 2 条并发、每条约 2K 新 token：单条 extend 时每卡 512 行，正是 stream H 切的档。12-13 的 M14c 开关对比里，打开后这一例同样慢（×0.955），而 kernel bench 在 512 行快 3%。
  - 原因仍未查清；可能是 stream H 切额外的 SDMA 传输和跨卡推送与 CP 的 KV all-gather 争用。两版之间还有 M16 等改动，没有单独拆分。
- **KV 池**：19.53M → 21.12M（+8%），见上节。
- **正确性**：17.68/1k，severe 0，needle 9/9。

**M25 默认构造 → `w2h_only`（`c2x4_tp_m25w2h`）**，各组比值的中位数（范围）：

| 场景 | TTFT | TPOT | 吞吐 |
|---|---|---|---|
| 混合服务 c8 | P90 ×1.000（×0.997–1.008） | ×1.003（×1.002–1.004） | output ×0.998（×0.995–1.000） |
| 高并发 | P90 ×1.001（×0.72–1.50） | ×0.997（×0.81–1.11） | output ×1.000（×0.998–1.004） |
| 纯 prefill | mean ×0.999（×0.986–1.063） | — | ×0.999（×0.938–1.014） |
| 纯 decode | — | ×1.001（×0.988–1.007） | output ×0.997（×0.852–1.015） |

- **测量过程**：混合服务和高并发在第一次部署里测完（02:37–03:17）。开始纯 prefill 时会话中断，部署被一起终止。03:25 重新部署后，补测了纯 prefill 和纯 decode（`rerun_all.sh` 的 `ONLY_PARTS="prefill decode" CHECKS=0`）。两次部署的加载显存、KV 池和预热都相同。
- **单例偏差**：
  - 纯 decode 20K/350 c4：output tok/s ×0.852，TPOT ×0.988。
    - 服务端日志显示，并发名额在 03:52:09 前后都已空出，但 16 条请求里的最后一条到 03:52:11 才到达实例 g1，而且正好在同一连接上的前一条请求结束之后。它的 TTFT 约 1.9 s，实例本身没有停顿。
    - router 没有日志，无法确认延迟出在 router 还是客户端；与 kernel 无关。
  - 纯 prefill 32K 命中 90% c4：×0.938（TTFT 0.27 → 0.29 s），单次测量。同一例 M25 默认对 M14c 是 ×1.019，这类 TTFT 只有零点几秒的用例波动有几个百分点。
  - 高并发 32K c32 / c64：TTFT P90 与 TPOT 此消彼长（×0.72 / ×1.11，×1.50 / ×0.81），吞吐 ×0.998 / ×0.999，与前几次对比里这一例的表现相同。
- **与上游实测的代价对照**：上游测得 ar bs 1 慢 1.5–4%，ag_rs 每卡 1–64 行慢 3–11%。本子集 decode 每实例 bs ≥ 2，没有 bs 1；每卡 ≤ 64 行的短 extend 只出现在纯 decode 每条请求开头（256 token，每卡 64 行），只影响 TTFT，不计入 TPOT。
- **正确性**：17.27/1k，severe 0，needle 9/9。

**结论**：本子集上 `w2h_only` 的 KV 池多 72%，性能与默认构造持平，所以 `launch_server_c.sh` 缺省改为 `w2h_only`（`MEGA_TP_W2H_ONLY=0` 用默认构造）。性能报告的表格仍是默认构造的测量（`c2x4_tp_m25`），两者各组中位数相差 ≤ 0.3%。

## 复现

```bash
cd mytest
# MegaMoE TP 两版 kernel A/B（第 4 节）
A=/sgl-workspace/aiter-megatp B=/sgl-workspace/aiter-megatp-m7 LA=M6 LB=M7 OUT=logs/megatp_ab_r1 ./bench_megatp_versions.sh
A=/sgl-workspace/aiter-megatp-m7 B=/sgl-workspace/aiter-megatp-m13a LA=M7 LB=M13a GPUS=0,1,2,3 OUT=$PWD/logs/megatp_ab_m13a_r2 \
  CASES="ds_dp4_m{1,...,8192} ds_layer_tp4_m{1,4,16,64,256}" ./bench_megatp_versions.sh   # 第二轮与第一轮（GPU 4–7）并行
python3 compare_two.py c2x4_tp=M6 c2x4_tp_m7=M7                       # 端到端（第 4 节）
# ar vs ag_rs kernel（第 5 节；与 bench_megatp_versions.sh 相同的环境）
T=/sgl-workspace/aiter-megatp-m7; HIP_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=$T:/root/hybcmp/pylib:/sgl-workspace/mori \
  MEGA_TP_REF_SRC=/root/hybcmp/wt/ptpc TMPDIR=/root/hybcmp/tmp /opt/venv/bin/python $T/op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py \
  --cases ds_layer_tp4_m{1,2,4,8,16,32,64,128,256} ds_dp4_m{1,2,4,8,16,32,64}
# decode MoE ar vs ag_rs 单实例 A/B（第 5 节；第 2 轮交换 GPU）
MOE=tp DEVS=0,1,2,3 PORT=30001 NUMA=0 MEGA_TP_DECODE_AR=1 ./launch_server_c.sh &
MOE=tp DEVS=4,5,6,7 PORT=30002 NUMA=1 MEGA_TP_DECODE_AR=0 ./launch_server_c.sh &
PORT=30001 NAME=probe_ar_r1 ./probe_decode_single.sh & PORT=30002 NAME=probe_agrs_r1 ./probe_decode_single.sh
python3 compare_two.py c2x4_tp_m7=ag_rs c2x4_tp_m7ar=ar               # 端到端（第 5 节）
# MegaMoE TP M7 → M14c（第 6 节）。aiter-megatp-m14-nosh 是 M14c 只把 TUNE 的 dp_stream_hsplit 改成 False 的对照树（只给 kernel A/B 用）
A=/sgl-workspace/aiter-megatp-m7 B=/sgl-workspace/aiter-megatp-m14-nosh LA=M7 LB=M14 GPUS=0,1,2,3 OUT=$PWD/logs/megatp_ab_m14_r1 \
  CASES="ds_dp4_m{1,...,8192} ds_layer_tp4_m{1,4,16,64,128,256,1024}" ./bench_megatp_versions.sh
A=/sgl-workspace/aiter-megatp-m14-nosh B=/sgl-workspace/aiter-megatp-m14 LA=M14off LB=M14on GPUS=4,5,6,7 OUT=$PWD/logs/megatp_ab_m14sh_r1 \
  CASES="ds_dp4_m128 ds_dp4_m256 ds_dp4_m512 ds_dp4_m1024" ./bench_megatp_versions.sh
SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT=0 python check_mega_moe_gfx942.py --mode tp tp-ar --tokens 1 2 ... 704 705 1023 1024 1535 1536 2048 4096
SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT=1 python megatp_compile_sweep.py           # 预热之后还会追踪的尺寸
SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT=1 python stress_mega_tp.py 200            # 随机批量、补齐行、各卡错开
python3 compare_two.py c2x4_tp_final=M7 c2x4_tp_m14=M14c; python3 compare_two.py c2x4_tp_m14=关闭 c2x4_tp_m14sh=开启
# EP 接入层对齐（第 7 节；EP 需要 PYTHONPATH 里有 $MORI_PYTHON，见 env_dsv41.sh）
python test_mega_routes.py; python check_mega_moe_gfx942.py --mode ep; python megatp_compile_sweep.py --moe ep
python3 compare_two.py c2x4_ep=12-12 c2x4_ep_r2=12-13
# MegaMoE TP M14c → M25（第 8 节；env_dsv41.sh 默认 M25 树）
./validate_megatp.sh                                                       # 路由单测、两种构造的数值校验、EP、编译扫描
SGLANG_GFX942_MEGA_TP_WARMUP=0 python megatp_compile_sweep.py [--w2h-only]   # 不预热、不补齐：哪些尺寸逐个特化
python megatp_compile_sweep.py --bucket --graph [--w2h-only]                # 服务路径：预热之后不应再追踪（含 21 个 decode 图）
T=/sgl-workspace/aiter-megatp-m25; W=/root/hybcmp; cp -r $W/jit /tmp/jit_m25   # 上游 basic 用例（DS 形状，GPU 0-3）
(cd $T && HIP_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$T:$W/pylib:/sgl-workspace/mori" AITER_JIT_DIR=/tmp/jit_m25 TMPDIR=$W/tmp \
  MEGA_TP_REF_SRC=$W/wt/ptpc /opt/venv/bin/python -m pytest op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py -m basic -k ds_ -q)
python3 compare_two.py c2x4_tp_m14=M14c c2x4_tp_m25=M25; python3 compare_two.py c2x4_tp_m25=默认 c2x4_tp_m25w2h=w2h_only
python3 summary_ratios.py --median c2x4_tp_m14 c2x4_tp_m25; python3 summary_ratios.py --median c2x4_tp_m25 c2x4_tp_m25w2h
# 严格 token-split decode 的等效测量（第 3 节）
./profile_decode_pair.sh
```
