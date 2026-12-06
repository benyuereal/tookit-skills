# op-moe-layer-l1 工作简报

<!-- auto:begin summary -->
- **当前最强（event_batched 口径）**：pub-2048 **0.1772 ms**（`impl-d`，比 base 快 4.9%）— runs/loop/20261203.jsonl:19
- 参考（旧口径 event_isolated，**不可混比**）：0.1824 ms（impl-a）— knowledge/best_known.json:10
- ⚠️ 账本最快 `impl-b` **0.1755 ms** 但**当前不可运行**（不在 `_common.py::VARIANTS`）—— 别追它，先把源码恢复到 `baselines/impl-b.py` 并注册 — runs/loop/20261203.jsonl:11
- pub-4096 未测（账本里没有 pub-4096 的可采纳记录）
- 账本 184 条 / 9 轮（重跑 175）· 最近 2026-12-03T06:58:20 impl-a REJECTED_NO_GAIN — runs/loop/20261203.jsonl:22
- 分析层记录 binding=occupancy bound=mixed layer=implementation；实测 95.80 µs vs 地板 95.44 µs（**分析输出，非定论**）— roofline.json:7,46,45
- ⚠️ **分析数据可能不准（自己核对，别直接采信）**：① `layer_why`/`task.md` 的 LDS 叙述与 `roofline.json` 的 `pmc_crosscheck` **不一致**（模型 64 KB vs PMC 实测 32 KB）；② 里面还有 `residency_by_lds` / `residency_by_vgpr` / `likely_limiter` 几个实测数。**先把两边对一遍再定方向** — roofline.json:pmc_crosscheck
- 候选 7 条 / 默认 base lightop-1000-128 / 口径 event_batched — candidates.yaml:2,29
- 变体 9 个：impl-d ref-heavy impl-a lightop-1000-128 lightop-577-64 lightop-568-32 lightop-500-16 lightop-persist fused-gate — _common.py:37
<!-- auto:end summary -->

<!-- auto:begin reusable -->
| 变体 | 耗时（当前口径） | 相对基线 | 怎么用 |
|---|---|---|---|
| `impl-d` | 0.1772 ms | -4.4% | `loop.py run impl-d --bench-std results/bench_std.json` |

- **已注册**：`_common.py::VARIANTS` 里有，**不用改 `_common.py`**
- 源码：`baselines/impl-d.py`（入口 `evaluate`）
- ⚠️ **`impl-d` 是起点，不是终点**：你的任务是**超越它** —— pub-2048 < 0.1824、pub-4096 < 0.288（`must_beat` 硬判，见 `tasks/moe-layer-l1-opt/definition.json`）。直接交它的数字 = `no_progress`，不算完成。
- 上一轮：`impl-d` pub-2048 → **ACCEPTED_NUMERICS_PENDING_E2E**，cand 0.1772 ms — runs/loop/20261203.jsonl:19
<!-- auto:end reusable -->

## 这张卡是什么（**人工维护**）

MoE 整层前向（E=8, topk=2, H=1024, I=512）：`x[M,1024] / gate_w[8,1024] / w1,w3[8,512,1024] / w2[8,1024,512]` → `y[M,1024]`，bf16。
四段流水线，一次 CUDA graph 放四个 launch（`baselines/impl.py:5-8`）：

① `gate_route` `x@gw.T`→softmax→top-2→按专家压实 ② `gemm1_swiglu` grouped `x@[w1;w3]`+融合 SwiGLU→`h` **← 最大头**
③ `gemm2` grouped `h@w2`，路由权重在 epilogue→`c3` ④ `combine` `y=c3[2m]+c3[2m+1]`
整层 185.8 µs 里 gemm1 占 **95.8 µs**（`task.md:23`）；roofline 实测 95.80 vs 地板 95.44 µs。

**起点 impl-a = 0.1824 ms（pub-2048）**，比题面 lightop 基线 0.943 ms 快 5.17×；活是在它之上继续压（`SKILL.md:18-27`）。

⚠️ **瓶颈分析有两份互相矛盾的资料，自己核对**：`task.md:24` 的说法与
`roofline.json::pmc_crosscheck` 的 PMC 实测值（`lds_bytes_model` vs `lds_bytes_pmc`、
`residency_by_lds`、`residency_by_vgpr`、`likely_limiter`）**对不上**。

**别直接采信任何一方**，先把两个数算一遍再定方向 —— 照错的那份走会白烧预算。
<!-- auto:begin tried -->
- （以下只是「试过不行」的记录：**每条只否定它自己那种改法**，不构成「瓶颈是什么」的结论）
- `compute.launch_config_wave64` **ineffective**：tile/stage/num_warps 6 组全负，极差 39.7% — knowledge/strategy_memory.json:11
- `compute.register_pressure_control` **ineffective**：BK=32 反而慢 2.2% — knowledge/strategy_memory.json:28
- `latency.persistent_scheduler` **ineffective**：慢 18.6% — knowledge/strategy_memory.json:40
- `latency.split_k_streamk` **failed**：K=1024 太短，三票否决 — knowledge/strategy_memory.json:50
- `memory.fusion_combine` **ineffective**：bf16 atomic 流量相等，RMW 更贵 → 持平也输 — knowledge/strategy_memory.json:62
- `memory.gather_compress` **ineffective**：单 kernel -0.84%，端到端 +3.2% — knowledge/strategy_memory.json:72
- …另有 2 条，见 knowledge/strategy_memory.json
<!-- auto:end tried -->

<!-- auto:begin rounds -->
- 2026-12-02T21:04:00 `impl-b` pub-2048 → **REJECTED_NO_GAIN**，cand 0.1856 ms，+1.0% vs base 0.1837 ms（event_batched）— runs/loop/20261202.jsonl:119
- 2026-12-03T02:50:31 `impl-c` pub-2048 → **REJECTED_NO_GAIN**，cand 0.3004 ms，+63.7% vs base 0.1835 ms（event_batched）— runs/loop/20261203.jsonl:15
- 2026-12-03T05:12:16 `impl-d` pub-2048 → **ACCEPTED_NUMERICS_PENDING_E2E**，cand 0.1772 ms，-4.9% vs base 0.1864 ms（event_batched）— runs/loop/20261203.jsonl:19
<!-- auto:end rounds -->

## 怎么改（**人工维护**）

**先跑通再谈快**：`loop.py -C . run <tag> --iters 50`；报数带五元组，`iters < 50` 引擎直接拒收
（`SKILL.md:36`）。一次只动一个方向，expect 必须能判真假。

**已经死了，别再试**（负知识，详见 tried 区）：扫 tile/stage/num_warps、BK=32（−2.2%）、
persistent kernel、split-K、combine 融进 gemm2、A 侧 gather 压缩 ⇒ **继续调 Triton tile
参数是死路**（`task.md:39`）。注意 BK=32 只说明**那一条改法**没用，别把它读成"某个资源就一定是瓶颈"。

**该往哪走**：`roofline.json` 的 `not_accounted` 里 `issue_stall` / `lds_conflict` 还没进模型，
别把它们当 0；`ceiling.upgrade_path` 是**方向估计、明确未实测**，不能当结论。

**口径**：`defaults.bench_args` 用 `event_batched`（`candidates.yaml:14-15`，与 opbench/harness 同协议）；
`best_known.json` 的 0.1824 是旧口径 `event_isolated`，**两者不可混比**（`strategy_memory.json:95`）。
跨轮比较必须带 `sclk_mhz`（`SKILL.md:26` 实测见过 600/1200 MHz）。
