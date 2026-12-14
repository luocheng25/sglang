# 方案 C（2×4，MI325X）问题调查与修复

报告完成后，对三个遗留问题做了调查：两个是缺陷，已经修复（提交 `c36bba7088` 及其后续）；另一个是压测口径带来的现象，不是 CP 的开销。12-13 又复现了正确性检查里偶发的 severe（第 5 节）：所有配置都有，原始 TP8 最多，是模型在少数位置上对数值噪声的敏感，不是实现缺陷。[性能报告](REPORT_scheme_c_mi325x.md)的主表用的是修复后的运行（12-13 起为 `c2x4_tp_m14`，全量子集，不需要补测）。实现和其他优化见[实现与优化记录](NOTES_optimizations_mi325x.md)。

## 1. 首批约 10 s 的长尾：两种 JIT 冷启动（已修复）

**现象**：每次全量运行中，场景 3 prefill c4（换到 20K 后的第一个用例）和纯 decode 的第一个用例几乎都有约 10 s 的长尾；预热后补测从不复现；单实例直连同样出现。

**定位**：

- 在全新的单实例上直接跑场景 3 c4 就能复现（TTFT P90 12.1 / 12.4 s，两次）。日志里请求到达后约 11 s 才出现第一个 prefill 批，停在调度之前，所以按日志间隔触发抓不到。
- `stall_watch.py --continuous`（每秒对 4 个调度进程做 py-spy 快照）抓到：停顿期间 4 个进程都在 FlyDSL 的 kernel 追踪里（`flydsl/compiler/jit_function.py: _compile_impl`、`flydsl/expr/*`），调用来自 `aiter/ops/flydsl/kernels/mega_moe_tp_gfx942`。
- 机制：FlyDSL 0.5.3 的每个 kernel 特化在进程内第一次使用时，都要先运行 Python 追踪生成 MLIR，再按 MLIR 的哈希查磁盘缓存（源码注释：“Every ordinary JIT/compile request traces before ANY artifact hit”），磁盘缓存只省掉 LLVM 编译。MegaMoE TP 按批量分档（decode / stream / prefill / H 切等），每档有若干 kernel。`megatp_compile_sweep.py` 在独立进程里实测，每档第一次 1–4 s，全部档合计约 17 s；服务进程的 Python 调用栈更深，追踪更慢（FlyDSL 为每个 op 记录源码位置）。场景 3 c4 第一次遇到 M_r ≈ 512 和 1536 两档，合计约 12 s。另外，H 切档（M_r ≥ 1536）有 3 个小 kernel 按确切批量特化（`compile_push(BYTES=m·cols·2)`、`compile_y` 的偏移），每个新批量还要再追踪一次（约 0.1 s），真实流量里批量各不相同，会反复出现。
- 第二个来源（约 2 s，纯 decode 的第一个用例）：V4.1 的 Triton 注意力 kernel（`_fused_gather_attn_dsv4_dual_scope_kernel` 等）按 `total_tokens` 的 2 的幂分桶做 autotune。CUDA graph 捕获覆盖了 decode 的桶，但 extend 批（如 7 条 × 256 新 token）是新桶，每个新桶都要对全部配置 `do_bench` 一遍（快照里的 `triton/testing.py: do_bench`）。

**修复**：

1. `mega_moe_gfx942.py`：构建第一层 MoE 时，用全零输入把 TP 层在所有档上各跑一遍（ag_rs 115 个批量：1–32 逐个，之后约 8% 间隔，2^k 与 2^k + 1，1024 起每 256 一个；ar 87 个）。所有层共用编译结果，启动多约 42 s。ag_rs 每卡 ≥ 1024 行的批补齐到 256 的倍数（补齐行路由为 -1），H 切档的特化从“每个批量一个”变成 29 个，全部在预热里覆盖。开关 `SGLANG_GFX942_MEGA_TP_WARMUP`（默认开）。12-14（M25）起预热改用层的 `prepare()`（含 CUDA graph 捕获里改走 stream 档的 decode 批），分桶改为按建层方式选区间、每倍程 8 个桶（[实现与优化记录](NOTES_optimizations_mi325x.md)第 8 节）。
2. `env_dsv41.sh`：`TRITON_CACHE_AUTOTUNING=1`，autotune 结果写盘，之后的进程不再重测（同一台机器第一次仍要测一次）。附带效果：CUDA graph 捕获从约 30 s 降到 11 s。

**验证**：

| | 修复前 | 修复后 |
|---|---|---|
| 全新单实例：场景 3 prefill c4 的 TTFT P90 | 12.1 / 12.4 s | 0.45 s（同一服务再跑一次 0.37 s） |
| 全新单实例：第一个纯 decode 用例（32K c8）的 TTFT mean | 9.5 s（不预热）/ 2.0 s（预热，无 autotune 缓存） | 0.42 s |
| 2×4 全量的原始值（不补测）：场景 3 prefill c4 / 纯 decode 场景 1 c8 / 32K/1K cache 90% 的 TTFT P90 | 11.75 / 9.13 / 2.88 s | 0.29 / 0.29 / 1.01 s（只加预热的 `c2x4_tp_m7ar_w`，与之前的补测值一致） |
| 启动到 healthy | 约 125 s | 136–152 s（预热 +42 s，graph 捕获 −19 s） |
| 每实例 KV 池 | 20.30M token | 19.53M（−3.8%） |

KV 池变小，是因为 MegaMoE 的工作区（如 H 切的落地槽）原来在 KV 分配之后才按需创建，现在在预热里提前建好、计入了 KV 的预算：同样负载之后，不预热的实例显存反而多用 1.1 GiB（220.2 vs 219.1 GiB）。2×4 全量的其余用例与修复前一致（各指标中位数 ×0.999–1.002）；正确性 18.42/1k，severe 0。

## 2. 32K / cache 90% 的 TTFT P90：首批请求的前缀命中不全（不是 CP 的开销）

- 这一例里，C 的 TTFT mean 和 P50 本来就比 TP8 + 调优低（0.60 / 0.53 s vs 0.65 / 0.72 s），只有 P90 高（1.02 vs 0.85 s）；同命中率的纯 prefill，C 在各并发下都更快。
- `ttft_details.sh`（同一用例加 `--output-details`）给出逐请求 TTFT。闭环压测、输出长度相同，请求按波到达（每波 8 条）：第 0 波 8 条为 1.01–1.26 s，之后 7 波都是 0.47–0.54 s（两次重复一致）。64 条里有 8 条超过 1 s，P90 正好落在第 0 波上。
- 原因：每个用例开始前先 flush，再用一条“同前缀、不同后缀”的预热请求写入共享前缀。V4.1 的 hybrid SWA radix cache 只能在滑动窗口 KV 还在的位置续用前缀，而预热请求在分叉点（约 29.4K）的窗口 KV 已经释放，所以第 0 波的前几条只能命中到预热请求第一个 16K chunk 的边界（日志：`#new-token: 16384, #cached-token: 16384`），每条要多算约 13K token，同一实例的其余请求排在后面。两个实例各有 4 条第 0 波请求，于是 64 条里 8 条慢。
- 验证：在第 0 波之前先发一波形状相同、但与被测请求不重复的请求（`PREWAVE=1`），第 0 波降到 0.53–0.54 s，P90 从 1.02 s 降到 0.54 s（两次），整体命中率从 87.35% 升到 89.84%。
- TP8 同口径（`ttft_details.sh`，同一台机器，预热过的服务；C 为最终版本）：

| 32K/1K cache 90%，c8，64 条（s） | mean | P50 | P90 | P99 |
|---|---|---|---|---|
| TP8 + 调优 | 0.65 | 0.73 | 0.88 | 1.30 |
| TP8 + 调优，先发一波（`PREWAVE=1`） | 0.58 | 0.72 | 0.74 | 0.74 |
| C（最终） | 0.49 | 0.44 | 0.62 | 1.20 |
| C（最终），先发一波 | 0.37 | 0.32 | 0.50 | 0.50 |

  TP8 的第 0 波同样有 6 条在 1.27–1.30 s。修复前 C 的 P90 更高，一是两个实例的第 0 波合计 8 条慢请求（TP8 为 6 条），P90 正好落进慢的一组；二是当时 C 的稳态 TTFT 也更高（0.47–0.54 s，见第 3 节的同步拷贝）。最终版本的稳态是 0.28–0.50 s，各分位都低于 TP8。
- 结论：不是 CP 的固定开销，稳态下 C 每条请求 0.47–0.54 s。实际部署中，“一个前缀第一次被多条请求同时使用”时也会遇到同样的问题；可行的改进是在 radix cache 里为分叉点补算一个窗口（128 token）的 SWA KV，而不是退回到上一个 16K chunk 边界。这是 sglang 的通用问题，与方案 C 无关。

## 3. 高并发纯 decode：MoE 前后的接入开销（已修复）

rocprof（每实例 16 条 32K decode；rank 0，ms / 步；集合通信和 MegaMoE kernel 含跨卡等待，计算类 kernel 可靠。base 和 TP8 的 shared expert 在 block-FP8 GEMM 里，MegaMoE 的在 MoE 里）：

| 类别 | C + MegaMoE ar（修复前） | C + base MoE | TP8 + 调优（32 条） | C + MegaMoE ar（修复后） |
|---|---|---|---|---|
| block-FP8 GEMM | 1.90 | 2.81 | 2.66 | 1.95 |
| 注意力核 | 0.57 | 0.57 | 0.72 | 0.59 |
| bf16 GEMM | 0.86 | 0.56 | 0.47 | 0.57 |
| indexer | 0.44 | 0.44 | 0.57 | 0.46 |
| MoE（含 router） | 5.14 | 3.67 | 3.58 | 5.06 |
| 集合通信 | 1.03 | 1.91 | 1.75 | 1.75 |
| 其他（mHC、norm、量化、elementwise 等） | 4.93 | 4.32 | 4.01 | 3.72 |
| 合计 | 14.87 | 14.28 | 13.77 | 14.09 |

- MegaMoE kernel 本身并不慢：每层 gate/up + down（含 shared expert 和跨卡求和）约 122 µs；base 的 routed（sorting + gemm1 + gemm2）+ shared expert GEMM + all-reduce 约 126 µs。冻结 bench 的 ar M = 16 为 123 µs，与 trace 一致，所以 MoE kernel 的单元测试不能解释差距。
- 差距在接入代码：router top-K 之后、MegaMoE 之前有约 10 个 PyTorch 小 kernel（dtype 转换、padding 行置 -1、routed scale、拼 shared expert 列的 full / zeros / 切片赋值），各约 4 µs，合计约 42 µs / 层，40 层约 1.7 ms / 步。另外 router 用的是 hipBLASLt GEMM 加单独的 top-K（15.5 µs），而 base 用 split-K GEMV 加融合 gate（10.6 µs）。
- 修复：`_tp_routes` 改用与 base 相同的 split-K router（`forward_gate` + `moe.topk(..., router_logits_partials)`），之后的整理全部并进一个 Triton kernel（`_routes_kernel`：padding 行、routed scale、shared expert 列、补齐行一次写好）。每层 MoE 前只剩 3 个小 kernel（6.1 + 5.1 + 4.2 µs），“其他”从 4.93 降到 3.72 ms / 步。`test_mega_routes.py` 对照旧实现 126 种情况逐位一致；`check_mega_moe_gfx942.py` 的误差与修改前完全相同；服务正确性 18.74 / 19.01 per 1k，severe 0。
- 单实例效果（32K / OSL 512，两组 GPU 各一次，TPOT mean，ms）：

| 每实例并发 | 修复前（ar） | 修复后 | 比值 | 参照：ag_rs |
|---|---|---|---|---|
| 4 | 8.45 | 7.40 | **0.877** | 8.80 |
| 8 | 9.92 | 8.83 | **0.890** | 10.39 |
| 16 | 12.55 | 11.52 | **0.918** | 13.09 |
| 32 | 14.45 | 13.53 | **0.936** | 14.91 |
| 64 | 19.2 | 18.57 | **0.966** | 19.78 |

- CP prefill 的接入代码原来每层还要把本卡的真实行数做成 GPU 张量（`torch.tensor(int, device=...)`）。这是一次同步的 host→device 拷贝：微测试中 GPU 排着 33 ms 的工作时，这个调用要等 33 ms 才返回。每层一次，CPU 无法提前发射。现在行数作为 kernel 参数传入。与只加预热的运行（`c2x4_tp_m7ar_w`）相比，prefill 吞吐 cache 0 时 ×1.04–1.05，高命中、并发 4（新 token 少，CPU 发射占比大）时 ×1.14–1.22，主要就来自这里；EP 路径的 `_real_rows` 也改成了 host int。
- 2×4 的最终运行（`c2x4_tp_final`）与修复前（`c2x4_tp_m7ar`）相比：纯 decode TPOT ×0.883（×0.855–0.921），prefill 吞吐 ×1.064（×1.037–1.212），混合服务 TPOT ×0.919、output tok/s ×1.090。纯 decode 与 TP8 + 调优：

| 用例 | TP8 + 调优 | C（修复前） | C（最终） | 最终 / TP8 |
|---|---|---|---|---|
| 20K/350 c4 | 7.97 | 7.74 | 6.62 | **0.831** |
| 64K/800 c4 | 8.07 | 7.68 | 6.67 | **0.827** |
| 20K/350 c8 | 8.70 | 8.44 | 7.38 | **0.849** |
| 32K/1K c8 | 8.73 | 8.40 | 7.37 | **0.845** |
| 20K/350 c16 | 9.84 | 9.93 | 8.81 | **0.896** |
| 64K/800 c16 | 9.91 | 10.01 | 8.98 | **0.906** |
| 20K/350 c32 | 12.18 | 12.87 | 11.52 | **0.945** |
| 32K/1K c32 | 12.13 | 12.47 | 11.48 | **0.947** |

  （TPOT mean，ms）

12-13：同样的路由改法（split-K router + `_build_routes`，不带 shared 列）也用到了 MegaMoE EP 上，EP 的加载时预热也一并补上（[实现与优化记录](NOTES_optimizations_mi325x.md)第 7 节）。

## 4. 修复前的补测记录

第 1 节的修复之前，首批请求的长尾会拉高少数用例（文档也做过同样处理）。修复前的每个 MegaMoE TP 版本都补测了同一组用例，原始结果保留在 `*.orig.jsonl`（`rerun_firstwave.sh`）；最终版本（`c2x4_tp_final`）和只加预热的 `c2x4_tp_m7ar_w` 不需要补测。

| 配置 | 用例 | 原值 | 补测值 |
|---|---|---|---|
| C + MegaMoE TP（M7 + ar） | 32K/1K cache 60%、90% | TTFT P90 1.84 / 2.88 s，TPOT 8.70 / 8.41 ms | 1.68 / 1.02 s，8.65 / 8.40 ms |
| C + MegaMoE TP（M7 + ar） | 场景 3 prefill c4 | TTFT P90 11.75 s | 0.27 s |
| C + MegaMoE TP（M7 + ar） | 纯 decode 场景 1 c8 / c32 | TTFT P90 9.13 / 0.64 s，TPOT 8.49 / 12.45 ms | 0.25 / 0.69 s，8.40 / 12.47 ms |
| C + MegaMoE TP（M7） | 32K/1K cache 60%、90% | TTFT P90 2.13 / 2.11 s，TPOT 9.53 / 8.85 ms | 1.68 / 1.02 s，9.08 / 8.84 ms |
| C + MegaMoE TP（M7） | 场景 3 prefill c4 | TTFT P90 11.34 s | 0.26 s |
| C + MegaMoE TP（M7） | 纯 decode 场景 1 c8 / c32 | TTFT P90 8.52 / 2.06 s，TPOT 8.84 / 13.00 ms | 0.33 / 0.68 s，8.92 / 13.00 ms |
| C + MegaMoE TP（M6） | 32K/1K cache 60%、90% | TTFT P90 2.06 / 1.48 s，TPOT 9.90 / 9.11 ms | 2.06 / 1.04 s，9.21 / 8.85 ms |
| C + MegaMoE TP（M6） | 场景 3 prefill c4 | TTFT P90 9.84 s | 0.28 s |
| C + MegaMoE TP（M6） | 纯 decode 场景 1 c8 / c32 | TPOT 9.19 / 13.20 ms | 8.91 / 13.22 ms |
| C + MegaMoE EP | 32K/1K cache 90% | TTFT P90 9.44 s | 1.15 s |
| C + MegaMoE EP | 纯 decode 场景 1 c8 / c32 | TPOT 11.39 / 13.94 ms | 11.18 / 13.94 ms |

这些长尾的原因已经查明并修复：MegaMoE TP 各档 kernel 的首次 FlyDSL 追踪（约 10–13 s）和 Triton 注意力 kernel 新 token 桶的 autotune（约 2 s），见第 1 节。

12-13 的重测（`rerun_all.sh`）不再合并补测：MegaMoE TP 和 EP 都在加载时预热；TP8 和 base 没有预热，所以在正式测试之后又补测了同一组用例（`rerun_firstwave.sh` 的 `MERGE=0`），补测值与正式结果一致，没有长尾。

## 5. 偶发 severe：复现与成因（12-13）

**现象**：正确性检查（48 题贪心生成，再把题目 + 输出整段 prefill 复核）里，偶尔有生成的 token 在复核时概率 < 1%，记为 severe。12-13 的检查出现过两次：
- C + MegaMoE TP 开启 stream H 切：一道题的第 26 个 token 生成 “ (”，复核时 “,” 为 0.997；
- C + MegaMoE EP 的冒烟测试：另一道题的第 283 个 token 生成 “ help”，复核时 “ become” 为 0.979。

文档的 TP8 也有，10 次里出现 4 个，都是语境通顺的替代说法，文档写的是根因仍在调查。

**复现**（`repro_severe.py`）：对每个配置在热身后的部署上连续跑 15 轮检查（每轮约 1.6 万 token，共约 24 万），每个事件都在同一部署上探测：
- 同一序列再复核两次；
- 同一道题单独重新生成 3 次；
- 对前缀做 prefill，取下一个 token；
- 从前 8 个 token 开始重新 decode。

| 配置 | severe（15 轮） | mismatch / 1k |
|---|---|---|
| C + MegaMoE EP | 0 | 17.75 |
| C + MegaMoE TP，开启 stream H 切 | 1 | 19.20 |
| C + MegaMoE TP（主配置） | 0 | 18.74 |
| **TP8 + GEMM 调优（文档的部署）** | **3** | 17.75 |

所有配置都会出现，原始 TP8 反而最多，所以这不是方案 C、MegaMoE 或 stream H 切引入的。事件仍然都是通顺的替代说法：“ Time” 对 “ `”，“med” 对 “ from”，“在” 对 “力的”，“ Does” 对 “ Turns”。

探测结果：

- **C（开启 stream H 切）那一例**（第 259 个 token 生成 “ Time”）：
  - 原始复核（48 条序列以并发 8 合批）说 “ `” 0.97、“ Time” 0.008；
  - 同一序列单独复核两次，结果逐位相同：“ **” 第一，“ Time” 0.24；
  - 对前缀单独 prefill 取下一个 token、从前 8 个 token 开始重新 decode，结果都是 “ Time”。
  - 同一道题单独重新生成 3 次，3 次一致（都在同一位置、以同一个 token 偏离原输出）。
  - 也就是说 decode 没有错，偏离的是合批时的那次复核：同一个上下文，换一种批次组成，这个位置的分布就大幅摆动。
- **TP8 的三例**：同一序列单独复核两次就会不同（73% 对 1.8%，11.5% 对 0.5%）；同一道题单独重新生成 3 次，与原输出分别在第 7–68 个 token 处分叉，3 次之间也互不相同。TP8 对完全相同的请求也不确定。

**批次敏感度**（`batch_sensitivity.py`）：同一批 48 条序列（16214 个位置），分别逐条单独复核、以并发 8 合批复核（两次，顺序不同），逐位置比较输出 token 的概率。“翻转”指一次低于 1%、另一次高于 10%，也就是只在其中一次被判为 severe：

| 比较 | TP8 + 调优：top-1 不同 / 概率差 >10× / 翻转 | C + MegaMoE TP：top-1 不同 / 概率差 >10× / 翻转 |
|---|---|---|
| 单独 对 单独（同一请求跑两次） | 283 / 4 / 1 | 5 / 0 / 0 |
| 单独 对 合批 | 307 / 2 / 1 | 211 / 2 / 0 |
| 合批 对 合批 | 304 / 3 / 0 | 230 / 3 / 1 |

**成因**：
- 合批会改变数值：同一序列和不同的请求合批时，各 kernel 的分档、切分和累加次序都会变，约 1.3–1.9% 的位置 top-1 会变。
- 少数位置会翻转：在有几种合理续写的位置上，这些微小差异很可能经 MoE 的 top-6 专家选择、稀疏注意力的 top-k 这类离散选择放大（没有逐一定位是哪一处），分布会大幅摆动；每 1.6 万个位置约有 0–1 处翻转。
- 翻转的是固定的“脆弱位置”：两套部署里差异最大的是同样几处，例如第 36 条序列的第 137 个 token，TP8 为 0.5% 对 20%，C 为 0.8% 对 28%。
- 正确性检查的生成和复核正好落在一次翻转的两侧时，就记一个 severe。翻转的频率与观察到的 severe 频率（每轮 0–0.2 个）一致。
- TP8 还有一层运行间的不确定（完全相同的请求就有 283 处 top-1 不同；C + MegaMoE TP 只有 5 处），所以它的 severe 最多。

**结论**：severe 是推理栈和模型本身的性质，各配置都在文档的判据以内（每次 ≤ 2 个、语境通顺）。C + MegaMoE TP 的确定性比原始 TP8 更好。要进一步减少，需要让 kernel 的结果不随批次组成变化（batch-invariant），这超出了本次范围。

## 6. 后续

- 第 2 节的 SWA 前缀续用：在 radix cache 里为分叉点补算一个窗口的 SWA KV，避免首批请求退回到上一个 chunk 边界（sglang 通用改进）。
- MegaMoE TP 的 H 切档按确切批量特化（`compile_push` / `compile_y` 等）：建议 aiter 侧改成运行时参数；本分支用分桶绕开（12-14 起每倍程 8 个桶，补齐 < 12.5%；默认构造每卡 256–864 与 ≥ 1409 行，`w2h_only` 5–1120 与 ≥ 1121 行）。
- 严格 token-split decode：等效测量显示没有收益（[实现与优化记录](NOTES_optimizations_mi325x.md)第 3 节），暂不实施；若 decode 批量和 GEMM 权重读量的取舍变化（例如权重用 FP4 或更低精度），可以用 `profile_decode_pair.sh` 和同一节的方法复测。
- `SGLANG_GFX942_HIP_SPARSE_SPLITK_HEAD_GROUPS=1` 在 prefill CP 的 late-layer tail 里卡住的原因还没查（本次用只作用于 decode 的新开关绕开了）。
- decode 时 indexer 和 `wqkv_a` 仍在每卡全量计算，可以按 token 切分（不涉及权重读量），这也是 token-split decode 有可能占优的地方。
- MegaMoE TP 的 ar 小批 decode：M25 的整层单 kernel（bs 2–6）和 graph 里 bs 10–16 改走 stream 档，让纯 decode TPOT 快 2–9%（12-14）；bs 1 与 7–9 仍是两个 kernel，是下一步可看的档。
- stream H 切在 kernel bench 里快 3–5%，端到端唯一用到它的 prefill 场景 3 c4 却慢约 5%，M14c 与 M25 都是如此，原因未查（可能与 CP 的 KV all-gather 争用 SDMA / XGMI）。M17 起它不再多占显存，主配置 12-14 起打开（[实现与优化记录](NOTES_optimizations_mi325x.md)第 8 节）。要查可以用两个单实例（`MEGA_TP_STREAM_HSPLIT=0` / `1`）对比这一例。

## 复现

```bash
cd mytest
# 第 1 节：全新实例上复现首批长尾，每秒 py-spy 快照
MOE=tp DEVS=0,1,2,3 PORT=30001 NUMA=0 SGLANG_GFX942_MEGA_TP_WARMUP=0 ./launch_server_c.sh &
python3 stall_watch.py --continuous 150 --every 1.0 --out logs/stalls &
(cd eval/pd_split && PORT=30001 ISLS=20480 CACHES=0.9 CONCS=4 ./run_pure_prefill.sh results/repro.jsonl)
HIP_VISIBLE_DEVICES=4,5,6,7 python megatp_compile_sweep.py                 # MegaMoE TP 各档的首次追踪
# 修复前的版本：预热后补测首批长尾用例并合并（第 4 节）
TAG=c2x4_tp_m7ar PORT=30000 WORKER_PORTS="30001 30002" ./rerun_firstwave.sh
# 第 2 节：逐请求 TTFT（PREWAVE=1：先发一波同形状的请求）
PORT=30000 WORKER_PORTS="30001 30002" [PREWAVE=1] OUT=logs/x.json ./ttft_details.sh && python3 ttft_waves.py C=logs/x.json
# 第 3 节：decode kernel 剖析与融合路由单测
LAYOUT=c MOE_A=tp MOE_B=base BS_A=16 BS_B=16 ./profile_decode_cmp.sh       # C 的两种 MoE
LAYOUT=tp8 BS_TP8=32 ./profile_decode_cmp.sh                               # TP8
HIP_VISIBLE_DEVICES=0 python test_mega_routes.py
python3 compare_two.py c2x4_tp_m7ar=修复前 c2x4_tp_final=最终
# 第 5 节：severe 复现（15 轮 + 每个事件的探测）与批次敏感度，对 router / 实例的 30000 端口
URL=http://127.0.0.1:30000 TOKENIZER_MODEL=$MODEL python3 -I repro_severe.py tp 15
URL=http://127.0.0.1:30000 TOKENIZER_MODEL=$MODEL python3 -I batch_sensitivity.py eval/results/correctness_c2x4_tp_m14_gen.json tp
```
