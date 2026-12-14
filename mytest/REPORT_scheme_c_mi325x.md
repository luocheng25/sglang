# DeepSeek-V4.1-Flash 方案 C（2×4）在 MI325X 上的性能报告

分支：[luocheng25/sglang `deepseek_v4.1_mi325`](https://github.com/luocheng25/sglang/tree/deepseek_v4.1_mi325)（基于评测文档的 SGLang `3a2925feeb` + `setup/patches/sglang-0001`）。
对照：[评测文档](eval/dsv4.1-flash-mi325x-performance-1209.md)（TP8 / EP1）。测试脚本都在本目录 `mytest/`。
相关文档：
- [实现与优化记录](NOTES_optimizations_mi325x.md)：代码改动、GEMM 调优、decode 方式、MegaMoE 各版本与 decode 模式、M7 → M14c 与 stream H 切的取舍、EP 接入层对齐、M14c → M25 与 `w2h_only`、SWA bounded replay；
- [问题调查与修复](NOTES_investigations_mi325x.md)：首批长尾、高命中 TTFT、decode 接入开销、偶发 severe。

## 摘要

**方案 C**：一台 8×MI325X 拆成两个 4 卡实例，前面一个 router。
- prefill 按 token 切（CP4，每卡算自己那 1/4 token 的全部 64 个头），并打开 SGLang 的 decoder SWA bounded replay（后 20 层只算每条请求最后 128 个新 token）；
- decode 按头切；
- MoE 用 MegaMoE TP（aiter `luocheng/mega-tp-v41-tp4` M25 `30f5a30c5`，`w2h_only` 构造，stream H 切打开；prefill 走 ag_rs，decode 走 ar），加上本分支的修复（提交 `c36bba7088` 起）；
- 以上都是启动脚本的缺省（`MOE=tp`），本报告的表格测的就是这个配置（`c2x4_tp_m25swa`）。每实例 KV 池 36.2M token。

**基线**：TP8 + GEMM 调优，即文档的 TP8 部署加上与 C 相同的 GEMM 调优。表里也列出文档原始的 TP8 数字。SGLang 在不开 CP 时自动打开 bounded replay，所以两列 TP8（包括文档的数字）都开着它；C 用了 CP，需要显式打开（第 1 节）。

**测试方式**：
- TP8 + 调优、C + MegaMoE EP、C + base MoE：12-13 在同一台机器上用同一套脚本（`rerun_all.sh`）依次重测。TP8 + 调优与 12-12 的测量相比，各组中位数相差不超过 0.1%。
- C + MegaMoE TP：12-14 升级到 M25 后，用同一脚本测了主配置，以及不开 replay 的默认构造和 `w2h_only`（第 4 节）。
- EP 和 base 只测了不开 replay 的情况，所以 MoE 之间的对比（第 5 节）用不开 replay 的 MegaMoE TP。为了拆分收益，另外补测了 TP8 + 调优关掉 replay 时的纯 prefill（32K，cache 0；第 6 节）。
- 这台机器上还有其他容器的任务，所以 12-14 的测量都等 8 卡空闲后独占进行。

**方案 C 在评测子集的全部 44 个用例上都优于基线**（C / 基线；时间 < 1 更快，吞吐 > 1 更高）：

| 场景（用例数） | TTFT | TPOT | 吞吐 |
|---|---|---|---|
| 混合服务 c8（10） | P90 ×0.37–0.71（中位 ×0.39） | ×0.54–0.82（中位 ×0.72） | output ×1.24–2.03（中位 ×1.51） |
| 高并发 c16–64（6） | P90 ×0.27–0.41 | ×0.50–0.69 | output ×1.61–2.24（中位 ×1.94） |
| 纯 prefill（20） | mean ×0.38–0.72 | — | prefill ×1.42–2.70（cache 0 ×2.58–2.70） |
| 纯 decode（8） | — | ×0.83–0.89（c4–c8 ×0.83，c16 ×0.88–0.89，c32 ×0.86–0.87） | output ×1.13–1.23 |

**代表用例**：

| 用例 | 指标 | 文档 TP8 | TP8 + GEMM 调优 | **方案 C** | C / 调优 | C / 文档 |
|---|---|---|---|---|---|---|
| 混合服务 32K/1K，cache 0，c8 | TTFT P90 (s) | 8.97 | 5.87 | **2.27** | ×0.39 | ×0.25 |
|  | TPOT mean (ms) | 20.74 | 11.12 | **7.86** | ×0.71 | ×0.38 |
|  | output tok/s | 310 | 554 | **845** | ×1.53 | ×2.73 |
| 混合服务 32K/1K，cache 90%，c8 | TTFT P90 (s) | 1.22 | 0.86 | **0.61** | ×0.71 | ×0.50 |
|  | TPOT mean (ms) | 17.24 | 8.85 | **7.24** | ×0.82 | ×0.42 |
| 混合服务 128K/1K，cache 0，c8 | TTFT P90 (s) | 37.68 | 25.17 | **9.41** | ×0.37 | ×0.25 |
|  | TPOT mean (ms) | 33.32 | 19.56 | **10.56** | ×0.54 | ×0.32 |
| 高并发 32K/1K，cache 0，c64 | output tok/s | 669 | 1030 | **2063** | ×2.00 | ×3.08 |
|  | TTFT P90 (s) / TPOT mean (ms) | 66.09 / 59.62 | 43.04 / 38.55 | **15.07 / 24.04** | ×0.35 / ×0.62 | ×0.23 / ×0.40 |
| 纯 prefill 32K，cache 0，c16 | prefill tok/s | 29248 | 44604 | **115332** | ×2.59 | ×3.94 |
| 纯 prefill 128K，cache 0，c16 | prefill tok/s | 27603 | 41377 | **111568** | ×2.70 | ×4.04 |
| 纯 prefill 64K，命中 85%，c16 | TTFT mean (s) | 5.25 | 3.60 | **1.45** | ×0.40 | ×0.28 |
| 纯 decode 32K/1K，c8 | TPOT mean (ms) | 17.14 | 8.74 | **7.23** | ×0.83 | ×0.42 |
| 纯 decode 32K/1K，c32 | TPOT mean (ms) | 20.61 | 12.06 | **10.48** | ×0.87 | ×0.51 |
|  | output tok/s | 1493 | 2502 | **2921** | ×1.17 | ×1.96 |

**要点**：

1. **GEMM 调优是 TPOT 上最大的单项收益，对 TP8 同样有效。** 从文档 TP8 到 TP8 + 调优，TTFT 降约 30%，TPOT 降约 45–50%，prefill 吞吐约 +50%。C 相对文档 TP8 的 TPOT 提升里约 75% 来自调优（32K/1K：20.74 → 11.12 ms 是调优，11.12 → 7.86 ms 是 C 本身）。
2. **prefill 的领先来自部署结构和 MegaMoE TP**（第 6 节；32K，cache 0，c16，8 卡合计）：
   - 两边都不开 replay：TP8 + 调优 23.7K tok/s，C + base MoE 44.4K（结构 ×1.87），C + MegaMoE TP 70.3K（再 ×1.58）；
   - replay 对 TP8 是 ×1.89，对 C 是 ×1.64。两边都开时，C 主配置 115.3K，是 TP8 + 调优（44.6K）的 ×2.59；
   - 之前的报告比较的是开 replay 的 TP8 和不开 replay 的 C，因而得出“部署结构与 TP8 大体相当、领先主要来自 MegaMoE TP”。这低估了结构本身，已更正。
3. **decode 全部领先 11–17%**：c4–c8 快约 17%，c16 快 11–12%，c32 快 13–14%。replay 不影响 decode；结构本身持平（C + base 对 TP8 + 调优 TPOT ×0.98–1.05），领先来自 MegaMoE TP（第 6 节）。
4. **SWA bounded replay**（第 4 节）：数值上不等价于完整 prefill，要 prompt logprob 的请求照常算全部行。对同一配置不开 replay：
   - 纯 prefill 吞吐中位 ×1.57（cache 0 ×1.64–1.69）；
   - 混合服务 TTFT P90 ×0.61、TPOT ×0.93、吞吐 ×1.14；高并发吞吐 ×1.35；
   - 纯 decode 不变。
5. **MegaMoE TP 升级到 M25**（第 4 节）：相对 M14c，decode TPOT 中位 ×0.98，每实例 16 条（c32）×0.91；混合服务 TPOT ×0.98；prefill 持平，只有场景 3 c4 慢约 5%（M14c 打开 stream H 切时也是这一例变慢）。stream H 切从 M17 起不再多占显存，改为打开。
6. **`w2h_only` 构造**（只存一份 w2）：每实例 KV 池 36.2M token（默认构造 21.1M，+72%），性能与默认构造持平（各组中位数差 ≤ 0.3%），正确性相同（第 4 节）。
7. **三种 MoE 的对比是公平的**（第 5 节，三者都不开 replay）：
   - 同一分支、同一套 GEMM 调优和脚本；EP 的接入层补上了与 TP 相同的路由融合和加载时预热；12-12 到 12-14 机器状态没有漂移。
   - MegaMoE TP 对 base：prefill 吞吐中位 ×1.51，decode TPOT 中位 ×0.85；对 EP：×1.14、×0.75。
   - 剩下的差别属于各实现本身：通信方式、shared expert 的处理和 kernel 成熟度。
8. **正确性与文档一致**（第 2 节）：主配置 mismatch 19.16/1k，severe 0，needle 9/9；不开 replay 时 17.27/1k。文档 TP8 测了 10 次，17.74–20.75/1k（平均 19.16），每次 severe 0–2。

## 1. 部署与测试条件

一台 8×MI325X 拆成两个 4 卡实例（GPU 0–3 / NUMA 0，GPU 4–7 / NUMA 1），前面一个 `sglang-router`（round_robin）。每个实例：

| | 做法 | 通信（每层） |
|---|---|---|
| prefill | **按 token 切（CP4，interleave）**：每卡处理 1/4 新 token，算这些 token 的全部 64 个头；KV 汇集到 4 卡，每卡都有完整 KV。**decoder SWA bounded replay**（`--enable-decoder-swa-bounded-replay`）：0–19 层算全部新 token；第 20 层（最后一个 KV 源层）先为全部行写入压缩 KV，从这层起到第 39 层只算每条请求最后 128 个新 token（SWA 窗口），这部分仍按 CP 分到 4 卡（`SGLANG_DSV41_HIP_PREFILL_CP_TAIL`，缺省开） | 无 attention all-reduce，只有 KV all-gather；MoE 为 AG(输入) + RS(输出) |
| decode | **按头切**（`--enable-cp-decode-attn-tp`）：4 卡都持有整个 decode 批，每卡算 16 个头（`wq_b`、`wo_a`、`wo_b` 切 1/4） | o_proj 后 all-reduce；MoE 用 MegaMoE TP 的 ar 模式：4 卡传入相同的全部行，kernel 内完成跨卡求和，不再切行和 all-gather（[实现与优化记录](NOTES_optimizations_mi325x.md)第 5 节） |
| MoE | MegaMoE TP M25（`MegaMoeTPGfx942`）：每卡全部 384 个专家的 I/4，shared expert 切 1/4 放进同一 kernel；prefill 用 ag_rs 模式，decode 用 ar 模式（ar 实例用 `weights_from` 直接读 ag_rs 实例的权重）；stream H 切打开（M17 起不再多占显存）；启动脚本缺省两个实例都按 `w2h_only` 建，只存 H 切布局的 w2（`MEGA_TP_W2H_ONLY=0` 用默认构造，[实现与优化记录](NOTES_optimizations_mi325x.md)第 8 节） | ag_rs：kernel 内部 AG(FP8 输入) + RS(bf16 输出)；ar：kernel 内部跨卡求和 |
| KV | 实例内 4 卡复制 | |

对照的两种 MoE，部署相同：
- MegaMoE EP（`MegaMoEGfx942`）：EP4，每卡 96 个专家，shared expert 不切分；
- base MoE：文档的 MoE kernel，即 FlyDSL A16WMIX（`fused_moe_a16wmix`，文档称为 exact a16w4）。输入是 bf16，但在 gfx942 上两段 GEMM 默认都先把激活按 token 量化成 FP8，再与 MXFP4 权重相乘（服务日志：`stage1_a=fp8 stage2_a=fp8`）。文档 TP8 用的是同一个 kernel（TP8 形状由文档启动脚本的 `AITER_GFX942_DSV41_A16WMIX_TP8EP1=1` 打开，TP4 形状缺省打开）。TP4，prefill CP 时 AG / RS 在 kernel 外、传 bf16。

这两种 MoE 只测了不开 replay 的情况（第 5 节）。

decode 选按头切而不是严格的 token-split（owner 算全部 64 头），见[实现与优化记录](NOTES_optimizations_mi325x.md)第 3 节。

### 测试条件

- 硬件：8 × MI325X（gfx942，304 CU，256 GiB），与文档同型号。
- 软件：与文档相同的 SGLang / AITER 提交和补丁。差异：
  - Python 3.12（文档 3.10）；
  - FlyDSL 0.5.3（文档 0.4.0）：两棵 MegaMoE 树需要 0.5.3；本机 TP8 冒烟两个版本结果一致（32K/512 c8 TTFT P90 8.72 s、TPOT 24.25 ms，文档 8.92 s / 24.46 ms）；
  - `language_model_only`（文档也是纯文本评测）。
- NUMA balancing 关闭（同文档）。
- 负载：文档的数据集和脚本（wikitext，seed 0，corpus md5 一致），子集见 `run_subset.sh`。
  - 多实例时，每个用例前两个实例都 flush；cache > 0 的用例两个实例都预热前缀。
  - router 关闭健康检查、熔断和重试：繁忙实例的 `/health` 会超时，router 会把流量全打到另一个实例。
- **decoder SWA bounded replay**：SGLang 在不开 CP 时自动打开（服务日志 `decoder SWA bounded replay resolved to True`；文档的 SGLang 提交已包含，文档启动脚本没有关），所以文档和本次的 TP8 都开着它。CP 下不会自动打开，C 要加 `--enable-decoder-swa-bounded-replay`，12-14 之前 C 的测量都没开。
- 纯 decode：本次所有配置都用 warm 方法（真实缓存的 KV，命中 98.8–99.6%）；文档 TP8 原表用 fake prefill（文档注明两种方法在 20K/c4 上相差约 1%）。
- **12-13 重测**：TP8 + 调优、EP、base 等配置由 `rerun_all.sh` 依次运行，每个配置独占 8 卡，流程为启动 → 正确性检查（48 题贪心 + prefill 复核）和 needle → 子集 → 停止。
  - MegaMoE TP 和 EP 在加载时预热全部 kernel。
  - TP8 和 base 没有预热，所以另外补测了首批长尾常出现的用例（`rerun_firstwave.sh`，结果不合并）。补测值与正式结果一致，没有长尾。
- **12-14 重测**：MegaMoE TP 升级到 M25 后，`validate_megatp.sh` 校验通过，再由 `rerun_all.sh` 测三种配置，流程同上：
  - 主配置 `w2h_only` + replay（`c2x4_tp_m25swa`）；
  - 不开 replay 的默认构造（`c2x4_tp_m25`）和 `w2h_only`（`c2x4_tp_m25w2h`）。
- **TP8 关掉 replay 的补测**（12-14）：文档的启动脚本加 `--no-enable-decoder-swa-bounded-replay`，与不加的部署先后运行，各测纯 prefill 32K、cache 0、c4 / c16（`probe_tp8_replay.sh`，第 6 节）。

## 2. 正确性

C 的各行除主配置外都不开 replay；TP8 两行开着（自动打开）。

| 配置 | mismatch / 1k token | severe | needle | 每实例 KV 池（token） |
|---|---|---|---|---|
| 文档 TP8 | 19.16（17.74–20.75，10 次） | 0–2 / 次 | 9 / 9 | 71M |
| TP8 + GEMM 调优 | 16.89 | 0 | — | 71.15M |
| **C + MegaMoE TP（M25，`w2h_only` + replay，主配置）** | **19.16** | **0** | **9 / 9** | **36.24M（×2 实例）** |
| C + MegaMoE TP（M25，`w2h_only`） | 17.27 | 0 | 9 / 9 | 36.24M（×2 实例） |
| C + MegaMoE TP（M25，默认构造） | 17.68 | 0 | 9 / 9 | 21.12M（×2 实例） |
| C + MegaMoE TP（M14c，12-13） | 19.30 | 0 | 9 / 9 | 19.53M（×2 实例） |
| C + MegaMoE TP（M14c，开启 stream H 切） | 17.35；同一部署补测 4 次 17.60–18.78 | 1；补测 0 | 9 / 9 | 4.18M（×2 实例） |
| C + MegaMoE EP | 17.77 | 0 | 9 / 9 | 29.74M（×2 实例） |
| C + base MoE | 17.78 | 0 | — | 25.96M（×2 实例） |

**replay 的正确性**：检查里的生成走 replay，复核用 prompt logprob，而要 prompt logprob 的请求照常算全部行，所以 mismatch 里包含了 replay 与完整 prefill 的差别。主配置 19.16/1k 比同一构造不开 replay 的 17.27 高，但仍在文档 TP8 十次的范围（17.74–20.75）内，没有 severe（M14c 不开 replay 时也测到过 19.30）。只测了一次。

**偶发 severe**：12-13 开启 stream H 切的第一次检查（M14c）、以及最终代码的 EP 冒烟测试，各出现过 1 个 severe（生成的 token 在复核时概率 < 1%）。为此做了复现（[问题调查与修复](NOTES_investigations_mi325x.md)第 5 节），每个配置连续跑 15 轮、约 24 万 token：

| 配置 | severe（15 轮） |
|---|---|
| C + MegaMoE EP | 0 |
| C + MegaMoE TP（M14c 主配置） | 0 |
| C + MegaMoE TP（M14c，开启 stream H 切） | 1 |
| **TP8 + GEMM 调优** | **3** |

- 所有配置都会出现，原始 TP8 反而最多，事件都是语境通顺的替代说法（与文档描述相同），所以不是方案 C 或 MegaMoE 引入的。
- 成因：同一个上下文在不同的批次组成下数值略有差异，在少数有几种合理续写的“脆弱位置”被放大；生成和复核正好落在两侧时就记一个 severe。
- C + MegaMoE TP 对完全相同的请求几乎是确定的：同一批序列单独复核两次，只有 5 处 top-1 不同，TP8 有 283 处。这也是 TP8 的 severe 更多的原因。
- stream H 切的压力测试同样没有发现数值误差（[实现与优化记录](NOTES_optimizations_mi325x.md)第 6 节）。

12-12 测过的旧版本（M6、M7、M7 + ar、M7 最终版）都是 severe 0、needle 9/9（[实现与优化记录](NOTES_optimizations_mi325x.md)第 4、5 节）。

## 3. 性能数据

列：文档 TP8（原文数字）| TP8 + GEMM 调优 | C + MegaMoE TP（主配置：M25 `w2h_only` + replay，`c2x4_tp_m25swa`，12-14）| C + MegaMoE EP | C + base MoE。后三列都是方案 C 的部署。两列 TP8 和 MegaMoE TP 列都开着 replay，EP 和 base 两列没开：后两列与前三列的 prefill、混合服务和高并发数据不能直接比较，MoE 之间的公平对比见第 5 节。除文档列和 MegaMoE TP 列外都是 12-13 的测量。吞吐是 8 卡合计。replay 开关、M25 对 M14c、`w2h_only` 对默认构造的逐例对比见[实现与优化记录](NOTES_optimizations_mi325x.md)第 8、9 节。

所有用例的关键指标（含 P50 / P99、实际命中率）见 [results_scheme_c_mi325x.csv](results_scheme_c_mi325x.csv)，表格由 `compare_results.py` 生成。CSV 的 config 列：
- 12-14：`c2x4_tp_m25swa`（主配置）、`c2x4_tp_m25`（默认构造，不开 replay）、`c2x4_tp_m25w2h`（`w2h_only`，不开 replay）；`tp8_tuned_swaon_probe` / `tp8_tuned_swaoff_probe`（TP8 + 调优开 / 关 replay 的纯 prefill 补测，第 6 节）；
- 12-13：`tp8_tuned_r2`、`c2x4_tp_m14`（M14c）、`c2x4_tp_m14sh`（M14c 开启 stream H 切）、`c2x4_ep_r2`、`c2x4_base_r2`；
- 12-12：`tp8_tuned`、`c2x4_tp_final` 等（第 4 节）。

### 混合服务（matrix 并发 8 / conc 并发扫描）

#### TTFT P90 (s)

| ISL/OSL | cache | 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|---|---|
| 32K/512 | 0 | 8 | 8.92 | 5.88 | 2.29 | 4.34 | 5.85 |
| 32K/1K | 0 | 8 | 8.97 | 5.87 | 2.27 | 4.34 | 2.99 |
| 32K/1K | 0.6 | 8 | 3.74 | 2.52 | 0.99 | 0.94 | 2.43 |
| 32K/1K | 0.9 | 8 | 1.22 | 0.86 | 0.61 | 0.69 | 0.78 |
| 64K/1K | 0 | 8 | 18.15 | 12.02 | 4.64 | 8.85 | 6.02 |
| 64K/1K | 0.6 | 8 | 7.60 | 5.10 | 1.96 | 3.64 | 4.91 |
| 64K/1K | 0.9 | 8 | 2.08 | 1.46 | 0.68 | 1.05 | 1.38 |
| 128K/1K | 0 | 8 | 37.68 | 25.17 | 9.41 | 18.18 | 12.30 |
| 128K/1K | 0.6 | 8 | 15.79 | 10.82 | 4.02 | 7.65 | 10.10 |
| 128K/1K | 0.9 | 8 | 4.21 | 2.94 | 1.16 | 1.98 | 2.63 |
| 32K/1K | 0 | 16 | 16.93 | 11.08 | 4.52 | 5.55 | 7.39 |
| 32K/1K | 0 | 32 | 33.03 | 21.61 | 8.79 | 10.93 | 14.70 |
| 32K/1K | 0 | 64 | 66.09 | 43.04 | 15.07 | 30.57 | 28.79 |
| 64K/1K | 0 | 16 | 34.46 | 22.69 | 6.10 | 17.68 | 14.93 |
| 64K/1K | 0 | 64 | 134.37 | 88.10 | 32.73 | 64.72 | 58.28 |
| 128K/1K | 0 | 16 | 71.35 | 47.47 | 18.76 | 36.42 | 30.51 |

#### TPOT mean (ms)

| ISL/OSL | cache | 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|---|---|
| 32K/512 | 0 | 8 | 24.46 | 13.57 | 8.49 | 13.21 | 13.03 |
| 32K/1K | 0 | 8 | 20.74 | 11.12 | 7.86 | 11.68 | 12.34 |
| 32K/1K | 0.6 | 8 | 18.29 | 9.55 | 7.42 | 11.23 | 9.50 |
| 32K/1K | 0.9 | 8 | 17.24 | 8.85 | 7.24 | 10.28 | 8.83 |
| 64K/1K | 0 | 8 | 24.80 | 13.80 | 8.76 | 13.36 | 16.60 |
| 64K/1K | 0.6 | 8 | 19.93 | 10.65 | 7.70 | 11.30 | 10.30 |
| 64K/1K | 0.9 | 8 | 17.68 | 9.14 | 7.33 | 10.47 | 9.14 |
| 128K/1K | 0 | 8 | 33.32 | 19.56 | 10.56 | 16.87 | 24.91 |
| 128K/1K | 0.6 | 8 | 23.50 | 13.13 | 8.40 | 12.71 | 12.16 |
| 128K/1K | 0.9 | 8 | 18.60 | 9.80 | 7.50 | 10.91 | 9.70 |
| 32K/1K | 0 | 16 | 27.25 | 14.99 | 10.38 | 16.42 | 17.15 |
| 32K/1K | 0 | 32 | 38.21 | 23.01 | 14.27 | 23.84 | 28.00 |
| 32K/1K | 0 | 64 | 59.62 | 38.55 | 24.04 | 34.19 | 47.96 |
| 64K/1K | 0 | 16 | 35.95 | 20.77 | 14.12 | 18.78 | 25.91 |
| 64K/1K | 0 | 64 | 96.37 | 62.83 | 32.86 | 49.53 | 83.21 |
| 128K/1K | 0 | 16 | 54.25 | 33.10 | 16.63 | 26.93 | 42.31 |

#### TPOT P90 (ms)

| ISL/OSL | cache | 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|---|---|
| 32K/512 | 0 | 8 | 32.01 | 18.54 | 9.99 | 16.33 | 17.35 |
| 32K/1K | 0 | 8 | 24.53 | 13.59 | 8.62 | 13.25 | 13.11 |
| 32K/1K | 0.6 | 8 | 20.04 | 10.70 | 7.70 | 11.82 | 10.49 |
| 32K/1K | 0.9 | 8 | 17.73 | 9.18 | 7.28 | 10.47 | 9.12 |
| 64K/1K | 0 | 8 | 32.46 | 18.90 | 10.36 | 16.56 | 20.41 |
| 64K/1K | 0.6 | 8 | 23.17 | 12.84 | 8.33 | 12.58 | 12.05 |
| 64K/1K | 0.9 | 8 | 18.62 | 9.76 | 7.43 | 10.83 | 9.68 |
| 128K/1K | 0 | 8 | 49.23 | 30.23 | 13.93 | 23.50 | 32.73 |
| 128K/1K | 0.6 | 8 | 30.01 | 17.61 | 9.67 | 15.26 | 15.62 |
| 128K/1K | 0.9 | 8 | 20.53 | 11.16 | 7.80 | 11.65 | 10.68 |
| 32K/1K | 0 | 16 | 34.33 | 19.60 | 12.26 | 18.55 | 20.07 |
| 32K/1K | 0 | 32 | 52.18 | 32.15 | 17.81 | 28.60 | 36.29 |
| 32K/1K | 0 | 64 | 88.05 | 56.98 | 31.71 | 47.69 | 65.77 |
| 64K/1K | 0 | 16 | 50.42 | 30.29 | 16.33 | 26.23 | 33.54 |
| 64K/1K | 0 | 64 | 154.14 | 100.67 | 47.01 | 76.75 | 118.03 |
| 128K/1K | 0 | 16 | 84.36 | 53.08 | 24.56 | 42.34 | 58.30 |

#### Output tok/s

| ISL/OSL | cache | 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|---|---|
| 32K/512 | 0 | 8 | 232 | 396 | 684 | 429 | 396 |
| 32K/1K | 0 | 8 | 310 | 554 | 845 | 556 | 547 |
| 32K/1K | 0.6 | 8 | 387 | 716 | 974 | 666 | 720 |
| 32K/1K | 0.9 | 8 | 441 | 844 | 1050 | 741 | 842 |
| 64K/1K | 0 | 8 | 229 | 390 | 678 | 425 | 385 |
| 64K/1K | 0.6 | 8 | 326 | 582 | 864 | 580 | 589 |
| 64K/1K | 0.9 | 8 | 417 | 784 | 1009 | 709 | 788 |
| 128K/1K | 0 | 8 | 147 | 239 | 483 | 285 | 239 |
| 128K/1K | 0.6 | 8 | 245 | 412 | 710 | 450 | 427 |
| 128K/1K | 0.9 | 8 | 376 | 684 | 947 | 652 | 700 |
| 32K/1K | 0 | 16 | 436 | 756 | 1218 | 813 | 744 |
| 32K/1K | 0 | 32 | 567 | 914 | 1662 | 1075 | 921 |
| 32K/1K | 0 | 64 | 669 | 1030 | 2063 | 1288 | 1048 |
| 64K/1K | 0 | 16 | 290 | 479 | 901 | 559 | 478 |
| 64K/1K | 0 | 64 | 377 | 577 | 1291 | 750 | 587 |
| 128K/1K | 0 | 16 | 171 | 269 | 587 | 340 | 275 |

#### Total tok/s

| ISL/OSL | cache | 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|---|---|
| 32K/512 | 0 | 8 | 15093 | 25732 | 44457 | 27887 | 25753 |
| 32K/1K | 0 | 8 | 10247 | 18284 | 27895 | 18339 | 18061 |
| 32K/1K | 0.6 | 8 | 12777 | 23633 | 32130 | 21990 | 23750 |
| 32K/1K | 0.9 | 8 | 14563 | 27859 | 34638 | 24458 | 27787 |
| 64K/1K | 0 | 8 | 14875 | 25350 | 44079 | 27612 | 25009 |
| 64K/1K | 0.6 | 8 | 21204 | 37803 | 56162 | 37670 | 38291 |
| 64K/1K | 0.9 | 8 | 27108 | 50947 | 65612 | 46079 | 51230 |
| 128K/1K | 0 | 8 | 19015 | 30784 | 62342 | 36771 | 30850 |
| 128K/1K | 0.6 | 8 | 31567 | 53102 | 91631 | 58089 | 55077 |
| 128K/1K | 0.9 | 8 | 48514 | 88216 | 122154 | 84070 | 90360 |
| 32K/1K | 0 | 16 | 14389 | 24934 | 40207 | 26825 | 24567 |
| 32K/1K | 0 | 32 | 18695 | 30157 | 54855 | 35484 | 30383 |
| 32K/1K | 0 | 64 | 22069 | 33980 | 68086 | 42497 | 34580 |
| 64K/1K | 0 | 16 | 18868 | 31136 | 58570 | 36354 | 31067 |
| 64K/1K | 0 | 64 | 24520 | 37495 | 83912 | 48736 | 38179 |
| 128K/1K | 0 | 16 | 22008 | 34716 | 75668 | 43832 | 35502 |

### 纯 Prefill（输出 1）

#### 场景 1：TTFT mean (s) / 实际 prefill tok/s

| ISL | cache | 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|---|---|
| 32K | 0 | 4 | 4.24 / 29528 | 2.81 / 44585 | 1.12 / 115084 | 2.10 / 60500 | 2.85 / 44435 |
| 32K | 0 | 16 | 15.83 / 29248 | 10.39 / 44604 | 4.11 / 115332 | 7.75 / 60346 | 10.48 / 44375 |
| 32K | 0.9 | 4 | 0.52 / 24905 | 0.36 / 36387 | 0.26 / 51521 | 0.30 / 43869 | 0.37 / 34791 |
| 32K | 0.9 | 16 | 1.80 / 27306 | 1.24 / 39644 | 0.60 / 85176 | 0.91 / 54783 | 1.20 / 41025 |
| 64K | 0 | 4 | 8.65 / 28904 | 5.74 / 43563 | 2.24 / 113918 | 4.27 / 59528 | 5.76 / 43949 |
| 64K | 0 | 16 | 32.30 / 28640 | 21.27 / 43535 | 8.21 / 114470 | 15.80 / 59143 | 21.25 / 43774 |
| 64K | 0.9 | 4 | 0.98 / 26228 | 0.69 / 37541 | 0.39 / 67142 | 0.51 / 50598 | 0.67 / 38647 |
| 64K | 0.9 | 16 | 3.56 / 27079 | 2.47 / 39042 | 1.01 / 99685 | 1.77 / 55667 | 2.32 / 41960 |
| 128K | 0 | 4 | 17.96 / 27811 | 12.05 / 41507 | 4.56 / 111642 | 8.82 / 57607 | 11.87 / 42648 |
| 128K | 0 | 16 | 67.05 / 27603 | 44.73 / 41377 | 16.79 / 111568 | 32.61 / 57262 | 43.72 / 42628 |
| 128K | 0.9 | 4 | 2.01 / 25801 | 1.42 / 36700 | 0.62 / 86269 | 0.97 / 53225 | 1.28 / 40277 |
| 128K | 0.9 | 16 | 7.35 / 25883 | 5.18 / 36792 | 2.01 / 98196 | 3.63 / 53337 | 4.74 / 40473 |

#### 场景 2（65536，命中 85%）：TTFT mean / P90 / P99 (s)，实际 prefill tok/s

| 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|
| 4 | 1.41 / 1.81 / 1.94，27285 | 0.96 / 1.24 / 1.24，39816 | 0.49 / 0.56 / 0.57，81131 | 0.74 / 0.84 / 0.88，51976 | 0.96 / 1.05 / 1.06，40171 |
| 8 | 2.68 / 2.96 / 3.33，27446 | 1.86 / 2.04 / 2.30，39698 | 0.78 / 1.06 / 1.06，98119 | 1.37 / 1.73 / 2.01，54808 | 1.76 / 2.31 / 2.40，41592 |
| 16 | 5.25 / 5.98 / 6.09，27337 | 3.60 / 4.09 / 4.19，39908 | 1.45 / 1.61 / 2.14，104843 | 2.60 / 2.92 / 3.28，56672 | 3.44 / 3.92 / 4.28，42309 |
| 32 | 10.30 / 11.93 / 11.96，27474 | 7.08 / 8.17 / 8.18，40005 | 2.77 / 3.15 / 3.58，105071 | 5.03 / 5.76 / 6.06，57047 | 6.70 / 7.75 / 7.95，42477 |

#### 场景 3（20480，命中 90%）：TTFT mean / P90 / P99 (s)，实际 prefill tok/s

| 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|
| 4 | 0.34 / 0.34 / 0.40，23479 | 0.28 / 0.27 / 0.34，29019 | 0.20 / 0.22 / 0.25，41211 | 0.22 / 0.27 / 0.31，36084 | 0.25 / 0.27 / 0.32，32552 |
| 8 | 0.62 / 0.65 / 0.79，24801 | 0.48 / 0.60 / 0.62，32014 | 0.28 / 0.31 / 0.31，58275 | 0.34 / 0.38 / 0.38，47106 | 0.42 / 0.49 / 0.49，36293 |
| 16 | 1.15 / 1.40 / 1.48，26383 | 0.82 / 0.86 / 1.10，37100 | 0.44 / 0.56 / 0.57，72271 | 0.60 / 0.75 / 0.80，51096 | 0.77 / 0.87 / 0.90，39408 |
| 32 | 2.21 / 2.38 / 2.77，27053 | 1.54 / 1.65 / 1.98，38932 | 0.69 / 0.84 / 1.00，91098 | 1.09 / 1.39 / 1.39，56007 | 1.42 / 1.73 / 1.81，42273 |

### 纯 Decode（文档：fake prefill；本次：warm，真实缓存 KV）

#### 场景 1（32K / 1K）：TPOT mean / P90 (ms)，output tok/s

| 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|
| 8 | 17.14 / 17.21，461 | 8.74 / 8.80，882 | 7.23 / 7.27，1067 | 10.24 / 10.35，760 | 8.70 / 8.75，890 |
| 32 | 20.61 / 20.86，1493 | 12.06 / 12.42，2502 | 10.48 / 10.68，2921 | 12.90 / 13.02，2379 | 11.76 / 12.12，2606 |

#### 场景 2（65536 / 800）：TPOT mean / P90 (ms)，output tok/s

| 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|
| 4 | 16.30 / 16.42，243 | 8.06 / 8.15，473 | 6.69 / 6.71，573 | 9.82 / 9.86，396 | 8.39 / 8.42，458 |
| 16 | 19.05 / 19.26，811 | 9.90 / 10.02，1507 | 8.82 / 8.95，1698 | 11.34 / 11.47，1341 | 10.09 / 10.21，1496 |

#### 场景 3（20480 / 350）：TPOT mean / P90 (ms)，output tok/s

| 并发 | 文档 TP8 | TP8 + GEMM 调优 | C + MegaMoE TP | C + MegaMoE EP | C + base MoE |
|---|---|---|---|---|---|
| 4 | 16.18 / 16.24，245 | 7.98 / 7.99，464 | 6.63 / 6.65，555 | 9.78 / 9.83，386 | 8.36 / 8.42，444 |
| 8 | 17.07 / 17.25，454 | 8.70 / 8.82，834 | 7.20 / 7.21，1024 | 10.23 / 10.42，733 | 8.68 / 8.74，852 |
| 16 | 18.79 / 19.06，813 | 9.83 / 10.15，1437 | 8.69 / 8.91，1672 | 11.19 / 11.38，1323 | 10.22 / 10.62，1435 |
| 32 | 20.21 / 20.83，1458 | 12.16 / 12.53，2281 | 10.47 / 10.76，2714 | 13.04 / 13.39，2229 | 12.01 / 12.53，2414 |

## 4. 方案 C + MegaMoE TP 的版本演进

同一子集的 2×4 全量运行，相对基线的范围。12-12 的版本对 12-12 的基线，M14c、M25 对 12-13 重测的基线（两次基线各组中位数相差 ≤ 0.1%）。前三个版本已按[问题调查与修复](NOTES_investigations_mi325x.md)第 4 节补测了首批长尾用例，之后的版本不需要补测。除最后的主配置外，各版本都没开 replay（基线开着，第 6 节），版本之间的比较不受影响。

| 版本 | 混合 c8 TTFT P90 | 混合 c8 TPOT | 纯 prefill 吞吐 | 纯 decode TPOT | 32K/1K c8 TPOT (ms) | 32K c16 prefill tok/s | decode 32K c8 / c32 TPOT (ms) |
|---|---|---|---|---|---|---|---|
| M6 初版（decode ag_rs） | ×0.35–1.23 | ×0.76–1.00 | ×1.08–1.53 | ×1.01–1.09 | 9.93 | 65709 | 8.91 / 13.22 |
| M7 | ×0.65–1.20 | ×0.75–1.00 | ×1.09–1.57 | ×1.01–1.07 | 9.91 | 67394 | 8.92 / 13.00 |
| + decode ar | ×0.64–1.20 | ×0.73–0.95 | ×1.09–1.57 | ×0.95–1.06 | 9.64 | 67383 | 8.40 / 12.47 |
| + 加载时预热 / 行分桶 / autotune 缓存 | ×0.64–1.20 | ×0.73–0.95 | ×1.09–1.58 | ×0.96–1.06 | 9.49 | 67350 | 8.42 / 12.51 |
| + 融合路由（M7 最终版，12-12） | ×0.57–0.73 | ×0.67–0.84 | ×1.31–1.66 | ×0.83–0.95 | 8.66 | 70353 | 7.37 / 11.48 |
| M14c，stream H 切关闭（12-13） | ×0.62–0.72 | ×0.68–0.84 | ×1.31–1.65 | ×0.83–0.95 | 8.67 | 70323 | 7.39 / 11.50 |
| M14c，开启 stream H 切（12-13，未测 decode） | ×0.62–0.72 | ×0.68–0.84 | ×1.32–1.64 | — | 8.66 | 69900 | — |
| M25，默认构造，stream H 切打开（12-14） | ×0.62–0.72 | ×0.67–0.82 | ×1.33–1.65 | ×0.83–0.90 | 8.51 | 70222 | 7.29 / 10.44 |
| M25，`w2h_only`（12-14） | ×0.62–0.72 | ×0.67–0.83 | ×1.25–1.65 | ×0.82–0.90 | 8.53 | 70275 | 7.34 / 10.45 |
| **M25，`w2h_only` + SWA bounded replay（主配置，12-14）** | **×0.37–0.71** | **×0.54–0.82** | **×1.42–2.70** | **×0.83–0.89** | **7.86** | **115332** | **7.23 / 10.48** |
| TP8 + GEMM 调优（基线，12-12 / 12-13） | ×1 | ×1 | ×1 | ×1 | 11.12 / 11.12 | 44604 / 44604 | 8.73 / 12.13；8.74 / 12.06 |

- **M6 → M7**：MegaMoE TP 的 prefill 档 kernel 快 4–11%，prefill 吞吐 +1.4%（cache 0 +2.5%），decode 不变（[实现与优化记录](NOTES_optimizations_mi325x.md)第 4 节）。
- **decode ar**：decode 时 4 卡的行相同，整批交给 MegaMoE TP 的 ar 实例，省掉切行、kernel 内的 AG / RS 和 MoE 后的 all-gather。纯 decode TPOT ×0.956（[实现与优化记录](NOTES_optimizations_mi325x.md)第 5 节）。
- **加载时预热 / 行分桶 / autotune 缓存**：消除首批约 10 s 的 JIT 长尾，全量运行不再需要补测，稳态性能不变（[问题调查与修复](NOTES_investigations_mi325x.md)第 1 节）。
- **融合路由**：把 MoE 前后的接入开销合成一个 kernel（每层约 10 个小 kernel，CP 下每层一次同步的 host→device 拷贝）。相对修复前，纯 decode TPOT ×0.88，prefill 吞吐 ×1.06（高命中最多 ×1.22），混合服务 TPOT ×0.92（[问题调查与修复](NOTES_investigations_mi325x.md)第 3 节）。
- **M14c**（M8 / M13 / M14）：
  - MoE kernel 在 prefill 的部分档位快 1.5–4%，decode 的 ar 模式不变；
  - 端到端与 M7 最终版持平：各组中位数差 ≤ 0.3%，prefill 场景 3 c4 / c8 快 1–2%；纯 decode 场景 3 c4 / c8 慢约 2.5%，但其余 decode 用例持平，decode 的 ar kernel 也没有变化，所以按测量波动处理（单次测量）；
  - 详见[实现与优化记录](NOTES_optimizations_mi325x.md)第 6 节。
- **stream H 切**（M8；12-13 默认关闭，12-14 起打开）：
  - kernel 在每卡 256 / 512 行时快 5% / 3%；
  - M14c 里代价是每层每卡多存一份 624 MB 的 w2，每实例 KV 池从 19.5M 降到 4.2M token，所以当时关闭；M17 改读大 M H 切的 w2h，不再多占显存；
  - 端到端只有 prefill 场景 3（20K、命中 90%，每卡 512–2048 行的小 extend）会用到它，打开后反而变慢：
    - M14c 开关对比（只差这一项）：c4 / c8 ×0.955 / ×0.961；
    - M25（打开）对 M14c（关闭）：c4 ×0.947、c8 ×0.994。两版之间还有 M16 等改动（每卡约 1024 行的 x 改由 SDMA 收集），没有单独拆分；
    - 其余用例持平（[实现与优化记录](NOTES_optimizations_mi325x.md)第 6、8 节）。
- **M25**（M15–M25，[实现与优化记录](NOTES_optimizations_mi325x.md)第 8 节），对 M14c 各组的中位数（范围）：
  - 纯 decode TPOT ×0.980（×0.905–0.997），其中每实例 bs 16（c32）×0.905 / ×0.908、bs 2–4（c4–c8）×0.953–0.997、bs 8（c16）×0.995；
    - bs 2–6 是 M18 的整层单 kernel；
    - bs 10–16 是 M19 / M25 在 CUDA graph 里改走 stream 档；
  - 混合服务 c8：TPOT ×0.981（×0.978–0.986），output 吞吐 ×1.014，TTFT P90 ×1.009（×1.00–1.03）；
  - 高并发：output 吞吐 ×1.001；32K c64 的 TTFT P90 与 TPOT 又一次此消彼长（26.45 → 18.35 s、29.13 → 33.72 ms，吞吐不变），M7 → M14c 时也见过反方向的这种变化；
  - 纯 prefill：吞吐 ×0.998（×0.947–1.019），只有场景 3 c4 慢 5%（见上）；
  - 每实例 KV 池 19.53M → 21.12M（+8%）：权重分块转换减少了碎片，ar 实例借权重时也不再先转换一份。
- **`w2h_only`**（M20–M24，构造选项；12-14 起是启动脚本的缺省）：两个实例都只存 H 切布局的 w2（w2h），ar 实例直接读 ag_rs 实例的权重：
  - 每卡少 23.0 GB，每实例 KV 池 21.12M → 36.24M（+72%）；
  - 对默认构造，各组中位数差 ≤ 0.3%：混合服务 TPOT ×1.003、吞吐 ×0.998，高并发吞吐 ×1.000，纯 prefill 吞吐 ×0.999，纯 decode TPOT ×1.001；
  - 单例偏差：
    - 纯 prefill 32K 命中 90% c4 ×0.938（单次测量）；
    - 纯 decode 20K/350 c4 的 output tok/s ×0.85，TPOT 却快 1%：最后一条请求晚约 2 s 才到达实例，服务端没有停顿，与 kernel 无关；
  - 正确性 17.27/1k，severe 0，needle 9/9；
  - 上游测得的代价（ar bs 1 慢 1.5–4%，ag_rs 每卡 1–64 行的短 extend 慢 3–11%）在本子集里几乎碰不到：decode 每实例 bs ≥ 2，短 extend 只出现在纯 decode 每条请求开头，不计入 TPOT（[实现与优化记录](NOTES_optimizations_mi325x.md)第 8 节）。
- **SWA bounded replay**（SGLang 已有的选项；12-14 起启动脚本在 CP 下缺省打开，`SWA_REPLAY=0` 关闭）：
  - 机制见第 1 节。TP8 不开 CP，SGLang 自动打开，所以基线一直开着；CP 下要显式打开，之前 C 的版本都没开；
  - 对同一构造不开 replay（`c2x4_tp_m25w2h`），各组的中位数（范围）：
    - 纯 prefill：吞吐 ×1.569（×1.06–1.69），cache 0 ×1.64–1.69；命中 90% 的小 extend 提升小（20K c4 ×1.06，32K c4 ×1.13）；
    - 混合服务 c8：TTFT P90 ×0.610（×0.59–0.98），TPOT ×0.929（×0.81–0.99），output 吞吐 ×1.140（×1.02–1.39）。prefill 变快后，插在 decode 步之间的 prefill 时间变短，所以 TPOT 也降，128K 最明显（×0.81）；
    - 高并发：TTFT P90 ×0.598（×0.40–0.93），TPOT ×0.810（×0.60–0.93），output 吞吐 ×1.354（×1.22–1.48）；
    - 纯 decode：TPOT ×0.997（×0.99–1.02），不受影响；
  - 正确性 19.16/1k，severe 0，needle 9/9（第 2 节）；KV 池和加载时预热与不开时相同（36.24M，313 个尺寸 38 s）；
  - 详见[实现与优化记录](NOTES_optimizations_mi325x.md)第 9 节。

## 5. 与其他 MoE 的对比

同为方案 C 部署，只换 MoE，**三者都不开 replay**（EP 和 base 没有测开 replay 的情况）。MegaMoE TP 用 M25 默认构造（`c2x4_tp_m25`，12-14；`w2h_only` 与之持平，第 4 节），EP 与 base 是 12-13 的测量。下表是相对基线的范围；基线开着 replay，所以表里 prefill、混合服务和高并发的比值都偏向基线，但不影响 MoE 之间的比较：

| MoE | 混合服务 c8 | 高并发 c16–64 | 纯 prefill | 纯 decode |
|---|---|---|---|---|
| **MegaMoE TP（M25，不开 replay）** | TTFT P90 ×0.62–0.72，TPOT ×0.67–0.82，吞吐 ×1.22–1.47 | TTFT P90 ×0.42–0.67，TPOT ×0.68–0.87，吞吐 ×1.32–1.51 | TTFT ×0.61–0.76，吞吐 ×1.33–1.65 | TPOT ×0.83–0.90，吞吐 ×1.12–1.22 |
| MegaMoE EP | TTFT P90 ×0.37–0.80，TPOT ×0.86–1.18，吞吐 ×0.88–1.19 | TTFT P90 ×0.50–0.78，TPOT ×0.79–1.10，吞吐 ×1.08–1.30 | TTFT ×0.69–0.83，吞吐 ×1.21–1.47 | TPOT ×1.07–1.23，吞吐 ×0.83–0.98 |
| base MoE | TTFT P90 ×0.49–0.99，TPOT ×0.93–1.27，吞吐 ×0.99–1.04 | TTFT P90 ×0.64–0.68，TPOT ×1.14–1.32，吞吐 ×0.99–1.02 | TTFT ×0.88–1.03，吞吐 ×0.96–1.13 | TPOT ×0.98–1.05，吞吐 ×0.96–1.06 |

**公平性**：三种 MoE 用同一个分支、同一套 GEMM 调优（含各自的 shared expert 形状）、同样的部署和脚本，都不开 replay。MegaMoE TP 比 EP、base 晚一天测，机器状态没有漂移：基线在 12-12 与 12-13 两次测量的各组中位数差 ≤ 0.1%；M25 中 kernel 没变的路径（cache 0 的 prefill、decode 每实例 bs 8）对 12-13 的 M14c 都在 ±0.5% 以内。
- 路由：base 走文档原有路径（split-K router）；MegaMoE TP 和 EP 用同样的 split-K router 加一个融合 kernel。EP 的这部分是 12-13 补上的（[实现与优化记录](NOTES_optimizations_mi325x.md)第 7 节）。
- 预热：MegaMoE TP 和 EP 在加载时预热；base 没有预热，但补测没有发现首批长尾。

剩下的差别属于各实现本身：
- **decode**：MegaMoE TP 的 ar 模式在 kernel 内跨卡求和；base 是 TP4 MoE 加 all-reduce；EP 只能各卡处理自己那份行，再 all-gather。
- **shared expert**：MegaMoE TP 切 1/4 融进 kernel；base 在另一个流上与 routed MoE 重叠；EP 不切分，在 EP kernel 之后串行计算（EP 的 small_M kernel 要占满整卡，不能并行）。
- **计算精度相同，差在通信和融合**：三者的 GEMM 都是 FP8 激活 × MXFP4 权重（base 的 A16WMIX 见第 1 节）。
  - 两种 MegaMoE 的跨卡通信在 kernel 内、与计算重叠；MegaMoE TP 只把本卡的行量化一次，AG 传 FP8。
  - base 在 prefill CP 时先把整个 extend 的 bf16 行 all-gather 到每卡，每卡对全部行路由、量化两次（routed 和 shared expert 各一次），算完再 bf16 reduce-scatter；两次集合通信都在 kernel 外，下一层要等它们完成。
- **成熟度**：MegaMoE TP 针对这个形状迭代到了 M25；EP 是 12-12 的评估分支。

结论：

- **MegaMoE TP 对 base**：prefill 吞吐中位 ×1.51（×1.18–1.58），纯 decode TPOT 中位 ×0.85（×0.79–0.89），混合服务 output 吞吐中位 ×1.32，高并发 ×1.42。
- **MegaMoE TP 对 EP**：prefill 吞吐中位 ×1.14（×1.05–1.16），纯 decode TPOT 中位 ×0.75（×0.68–0.81），混合服务 output 吞吐中位 ×1.32，高并发 ×1.18。
  - EP 的 prefill 也明显快于 base（中位 ×1.33），不开 replay 也快于基线：它与 MegaMoE TP 一样在 kernel 内通信（只把路由到的行发给专家所在的卡）。
  - EP 的 decode 在三者里最慢，比基线慢 7–23%：每卡要处理自己那份行再 all-gather，shared expert 不切分且在 kernel 之后串行；同日的 kernel 对比也显示，M_r ≤ 64 时 MegaMoE TP 更快。
- **EP 接入层对齐的效果**（12-13 的 EP 对 12-12 的 EP）：纯 decode TPOT 中位 ×0.92（×0.91–0.93），prefill 吞吐 ×1.04（×1.02–1.17），混合服务 output 吞吐 ×1.08，高并发 ×1.04。也就是说，12-12 的 EP 数据因为接入层原因偏保守约 4–9%；对齐之后 EP 仍落后 MegaMoE TP，结论不变。

## 6. 分析

**收益拆分**。纯 prefill 32K、cache 0、c16 的 prefill 吞吐（tok/s，8 卡合计）：

| 配置 | 不开 replay | 开 replay |
|---|---|---|
| 文档 TP8 | — | 29248 |
| TP8 + GEMM 调优 | 23681（12-14 补测） | 44604（12-13）；44747（12-14 补测） |
| C + base MoE | 44375 | 未测 |
| C + MegaMoE EP | 60346 | 未测 |
| C + MegaMoE TP（M25） | 70222（默认构造）；70275（`w2h_only`） | **115332（主配置）** |

TP8 + 调优的补测是同一天先后两次部署（`probe_tp8_replay.sh`），c4 的结果相同（不开 / 开：23810 / 44806）。

1. **GEMM 调优（对两种部署都有效）**：TP8 自身 TTFT 降约 30%、TPOT 降约 45–50%，prefill 吞吐 29.2K → 44.6K tok/s。C 相对文档 TP8 的 TPOT 提升里约 75% 来自这里。
2. **方案 C 的部署结构**（C + base MoE 对 TP8 + 调优，两边都不开 replay）：
   - **prefill ×1.87**（44.4K / 23.7K；TP8 不开 replay 只补测了这一组用例）。
     - 收益：按 token 切省掉了 V4.1 attention 中不按头切分的冗余计算，也没有 attention 的 all-reduce。这部分计算包括 `wqkv_a`、indexer 的 `wq_b` / `weights_proj` 和打分（长上下文时 O(S²)）、压缩器和 engram，在 TP8 上每卡都要对全部 token 各算一遍。
     - 开销：CP 要 all-gather KV；base MoE 要在 kernel 外把全部 token 以 bf16 all-gather 到每卡，再 reduce-scatter 输出。
   - **decode 持平**：TPOT ×0.98–1.05，每卡的注意力工作量（头 × 行）与 TP8 相同。replay 不影响 decode，这个比较是对等的。
   - **更正**：之前的报告拿开 replay 的 TP8 与不开 replay 的 C + base 比较（prefill cache 0 ×0.995–1.03），得出“结构本身与 TP8 大体相当”。实际上是结构的 ×1.87 被 replay 对 TP8 的 ×1.89 抵消了。第 5 节表中 EP、base 两行对基线的 prefill、混合服务和高并发比值，也因为同样的原因偏向基线。
3. **MegaMoE TP**（对 C + base，都不开 replay）：prefill 吞吐中位 ×1.51（×1.18–1.58，这一例 ×1.58），decode TPOT 中位 ×0.85（×0.79–0.89）。
   - prefill：计算精度与 base 相同（都是 FP8 激活 × MXFP4 权重），差在通信和融合。MegaMoE TP 只把本卡的行量化一次，AG（FP8，字节数约为 base 的一半）和 RS 都在 kernel 内、与计算重叠，shared expert 也在同一个 kernel 里；base 的 bf16 AG / RS 在 kernel 外、与计算串行，每卡还要对全部行各做一次路由和两次量化（第 5 节）。各部分各占多少没有单独测。
   - decode：用 ar 模式在 kernel 内跨卡求和，省掉 MoE 后的 all-reduce；shared expert 也融进同一个 kernel。
   - 旁证：MegaMoE EP 也在 kernel 内通信，它的 prefill 吞吐同样比 base 高（中位 ×1.33）。
4. **SWA bounded replay**：TP8 + 调优 ×1.89，C ×1.64（C 的纯 prefill 中位 ×1.57，第 4 节）。
   - 粗略估算（假设只算尾部 128 个 token 的开销可以忽略）：被省掉的后 20 层约占 TP8 prefill 时间的 47%，占 C 的 39%。差别的来源没有拆分。
   - 所以两边都不开 replay 时 C 领先 ×2.97（70.3K / 23.7K），都开时 ×2.59（115.3K / 44.6K）。
5. **两个实例**：每个实例的 radix cache 独立、KV 池小（主配置 36.2M、默认构造 21.1M，TP8 71M token），实际部署需要按前缀路由。
6. **decode 的优势随并发变化**：c4–c8 ×0.83，c16 ×0.88–0.89，c32 ×0.86–0.87。
   - 总体上并发越高，TP8 越占便宜：它每卡读的按头切权重只有 C 的一半，一个批里的专家复用也更多。
   - c32 反而比 c16 好，来自 M25：每实例 bs 10–16 在 CUDA graph 里改走 stream 档，上游测得 bs 16 的 MoE 快 12–18%（M14c 时 c32 是 ×0.95）。

## 7. 已知限制

- 每实例的 KV 容量和 radix cache 分成两份，实际部署需要按前缀路由。每实例 KV 池：MegaMoE TP 36.2M token（启动脚本缺省的 `w2h_only`；默认构造 21.1M），EP 29.7M，base 26.0M。
- SWA bounded replay 与完整 prefill 数值上不等价（SGLang 选项说明）。要求与完整 prefill 一致的场景（例如 RL rollout 的 logprob 要与训练端对齐）用 `SWA_REPLAY=0`；只要 prompt logprob 的请求本来就会算全部行。CP 下的 replay 依赖 `SGLANG_DSV41_HIP_PREFILL_CP_TAIL`（缺省开）。
- C + base 和 C + EP 没有测开 replay 的情况，第 5 节的 MoE 对比都是不开 replay 的数据。
- prefill 场景 3 c4（每卡 512–2048 行的小 extend）在打开 stream H 切后慢约 5%：M14c 的开关对比、M25 对 M14c 都是如此，与 kernel 单测（快 3–5%）相反，原因未查清（第 4 节）。
- 启动时间变长：MegaMoE TP 的加载时预热约 38 s，EP 约 31 s（[问题调查与修复](NOTES_investigations_mi325x.md)第 1 节）。
- 首批请求的 SWA 前缀命中不全（[问题调查与修复](NOTES_investigations_mi325x.md)第 2 节）：flush 后，或新前缀第一次被多条请求同时使用时，前几条请求会退回到上一个 16K chunk 边界重算。两种部署都有这个问题；C 有两个独立的 radix cache，各遇到一次。

## 复现

```bash
cd mytest
# 新机器：先按 env_dsv41.sh 开头的说明准备环境（各组件的版本和提交），再 . ./env_dsv41.sh。
# 压测数据和 needle 语料首次运行时自动生成（需要联网一次）。原始结果不在 git 里，每个用例的关键指标见 results_scheme_c_mi325x.csv。
# MegaMoE TP 接入校验（路由单测、两种构造的数值校验、EP、编译扫描；GPU 0-3 空闲）
./validate_megatp.sh
# MegaMoE TP M25 重测（12-14 的数据）：主配置，以及不开 replay 的默认构造和 w2h_only。
# 全部配置：./rerun_all.sh（tpswa → tp → tpw2h → tp8 → ep → base），每个配置等 8 卡空闲 15 分钟后开始
ONLY="tpswa tp tpw2h" ./rerun_all.sh
# TP8 + 调优开 / 关 replay 的纯 prefill 补测（第 6 节；8 卡空闲）
./probe_tp8_replay.sh tp8_tuned_swaon_probe; ./probe_tp8_replay.sh tp8_tuned_swaoff_probe --no-enable-decoder-swa-bounded-replay
# 单独启动方案 C 2x4（MOE=tp | ep | base），router 在 30000。MOE=tp 缺省为主配置：MegaMoE TP M25 + w2h_only + decode ar + stream H 切 + SWA bounded replay：
#   SWA_REPLAY=0 关闭 replay；MEGA_TP_W2H_ONLY=0 用默认构造；MEGA_TP_STREAM_HSPLIT=0 关闭 stream H 切；MEGA_TP_DECODE_AR=0 关闭 ar；
#   SGLANG_GFX942_MEGA_TP_WARMUP=0 / SGLANG_GFX942_MEGA_EP_WARMUP=0 关闭加载时预热；
#   SGLANG_MEGA_TP_AITER_SRC=/sgl-workspace/aiter-megatp-m14 换回 M14c（12-13 的 c2x4_tp_m14* 用提交 6450e3a959 的 rerun_all.sh 测得）
MOE=tp ./launch_2x4_c.sh &     # 第 5 节的 c2x4_tp_m25：SWA_REPLAY=0 MEGA_TP_W2H_ONLY=0；EP / base：MOE=ep|base SWA_REPLAY=0
TAG=c2x4_tp_m25swa PORT=30000 WORKER_PORTS="30001 30002" ./run_subset.sh
# TP8 + GEMM 调优（文档的启动脚本，调优配置已在分支里；SGLang 自动打开 replay）
(cd eval && . ../env_dsv41.sh && MODEL=$MODEL ./launch_server_flash.sh) &
TAG=tp8_tuned_r2 PORT=30000 ./run_subset.sh
# 表格
python3 compare_results.py tp8_tuned_r2="TP8 + GEMM 调优" c2x4_tp_m25swa="C + MegaMoE TP" c2x4_ep_r2="C + MegaMoE EP" c2x4_base_r2="C + base MoE"  # 第 3 节
python3 summary_ratios.py tp8_tuned_r2 c2x4_tp_m25swa c2x4_tp_m25 c2x4_tp_m25w2h c2x4_tp_m14 c2x4_tp_m14sh c2x4_ep_r2 c2x4_base_r2  # 摘要、第 4、5 节
python3 summary_ratios.py --median tp8_tuned_r2 c2x4_tp_m25swa    # 摘要的中位数
python3 summary_ratios.py --median c2x4_tp_m25w2h c2x4_tp_m25swa  # 第 4 节 replay 开 / 关（c2x4_tp_m14 c2x4_tp_m25：M25 对 M14c；c2x4_tp_m25 c2x4_tp_m25w2h：w2h_only 对默认）
python3 summary_ratios.py --median c2x4_base_r2 c2x4_tp_m25       # 第 5、6 节（c2x4_ep_r2 c2x4_tp_m25：对 EP；c2x4_base_r2 c2x4_ep_r2：EP 对 base）
python3 summary_ratios.py tp8_tuned c2x4_tp_final c2x4_tp_m7ar_w c2x4_tp_m7ar c2x4_tp_m7 c2x4_tp  # 第 4 节 12-12 的版本
python3 export_results_csv.py c2x4_tp_m25swa c2x4_tp_m25 c2x4_tp_m25w2h tp8_tuned_r2 tp8_tuned_swaon_probe tp8_tuned_swaoff_probe \
  c2x4_tp_m14 c2x4_tp_m14sh c2x4_ep_r2 c2x4_base_r2 tp8_tuned c2x4_tp_final c2x4_tp_m7ar_w c2x4_tp_m7ar c2x4_tp_m7 c2x4_tp c2x4_ep c2x4_base \
  > results_scheme_c_mi325x.csv
```

其他实验（GEMM 调优、kernel A/B、decode 模式、stream H 切、M25 的编译扫描、问题调查）的命令见两份记录文档。
