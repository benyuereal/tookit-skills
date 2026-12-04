# 算子优化标准工作流（SOP）

> **状态**：标准（v1，2026-12-03）
> **适用**：`toolkit-skills` 驱动的算子优化任务（MoE / GEMM / Attention / 归一化等）
> **依据**：外部方法论参考（GPU/Ascend 优化架构）+ 本项目 7 轮真 Claude 实测数据
> **一句话**：**先定位、再换库、后改码；每一步都留证据，没证据的数不进结论。**

![算子优化标准工作流 · 我们的实现版（14 步 · 配色取自参考图）](../assets/WORKFLOW.png)

> 配色规范与每步归类见 [`WORKFLOW.md`](WORKFLOW.md)；
> 实现状态（绿/黄/红）见 [../assets/workflow-status-2026-12-04.webp](../assets/workflow-status-2026-12-04.webp)。

> 图例：**绿**=已有且真臂验证 ｜ **黄**=有机制但未接线／需手动 ｜ **红**=缺失。
> 图：`docs/assets/WORKFLOW.png`（矢量交互版 `docs/arch-html/index.html`）。

**目录**

- [0. 三条铁律](#0-三条铁律)
- [1. 八步闭环总图](#1-八步闭环总图)
- [2. 每步规格](#2-每步规格)
- [3. 常见误区（照抄外部参考 + 本项目实测）](#3-常见误区照抄外部参考--本项目实测)
- [4. 我们的实现状态（差距表）](#4-我们的实现状态差距表)
- [5. 快速检查清单（每次优化过一遍）](#5-快速检查清单每次优化过一遍)
- [6. 与外部参考的对应](#6-与外部参考的对应)

---

## 0. 三条铁律

| # | 铁律 | 为什么（实测教训） |
|---|---|---|
| 1 | **先定位，后优化**。没跑 profiler / 没算 roofline 就不许动手改代码 | 2026-12-03 实测：agent 跳过定位直接扫 tile 参数，踩了任务文档已标注的死路 |
| 2 | **先换库，后改码**。有成熟库能覆盖的形状，不许手写 | 换库是 P0、成本最低、收益最大；手写 tile 调优是 P2 |
| 3 | **没证据的数不进结论**。交付必须由引擎生成，且必须超越 `must_beat` | 实测：不加进度判据时，agent 会「跑一遍基线、交基线自己的数」交差，0/10 有进展 |

---

## 1. 八步闭环总图

```
            ┌──────────────────────────────────────────────┐
            │                                              │
  ①基线测量 ──▶ ②Profiling ──▶ ③Roofline定位 ──▶ ④生成候选  │
            │                                              │
            └──────────────── ⑧回边迭代 ◀── ⑦归因 ◀── ⑥验证收益 ◀── ⑤实现
```

**闭环的条件**：⑥ 没过 ⇒ 必须回到 ③ 或 ④，**不许收工**。

---

## 2. 每步规格

### ① 基线测量（Baseline）

| 项 | 内容 |
|---|---|
| **目的** | 拿到"当前最强"的可复核分母 |
| **输入** | 卡目录 `<card>`（含 `candidates.yaml` / `baselines/impl.py`） |
| **动作** | `loop.py -C <card> run <tag> --deliver results/bench_std.json --report report.md` |
| **输出** | `<card>/runs/loop/*.jsonl`（账本）、`<card>/runs/receipts/*.json`（收据）、`results/bench_std.json` |
| **判据** | ①账本有本轮记录 ②收据 ≥1 张 ③`caliber` 五元组齐全（sha256/impl_sha256/sclk/contention/variant）|
| **工具** | `engine/loop.py run`、`scripts/measure_mode.py`（口径真源）|
| **证据** | `report.md` 里的数字必须能指到 `runs/receipts/` |

> ⚠️ 口径不可混比：`event_isolated` 与 `event_batched` 数字差 2–4×，判据见 `scripts/measure_mode.py`。

---

### ② Profiling（必做，不许跳过）

| 项 | 内容 |
|---|---|
| **目的** | 拿到硬件计数器，知道"哪里慢、慢多少" |
| **输入** | 基线实现 + 目标形状 |
| **动作** | `hipprof --pmc --pmc-type 3 <kernel>` → 落到 `<card>/runs/pmc/<ts>.json` |
| **输出** | `<card>/runs/pmc/<ts>.json`（含 `lds` / `arch_vgpr` / `scr` / `SQ_INSTS_LDS` / `GRBM_COUNT` / `TCC_*`）|
| **判据** | ①`kernels` 非空 ②关键列（VGPR/LDS/HBM/L2）有值 ③与实现的 kernel 名对得上 |
| **工具** | `hipprof --pmc --pmc-type 3`（**唯一真 profiler**；xprof/xcompute/xcu 本机不可用）|
| **证据** | PMC 原始 CSV 保留在 `<card>/runs/pmc/<ts>-raw/` |

> 本机 `rocprof` 在 `/opt/rtk/rocprofiler/bin/`（不在 PATH）。

---

### ③ Roofline 定位（决定优化方向）

| 项 | 内容 |
|---|---|
| **目的** | 判断是 **memory-bound / compute-bound / latency-bound**，三种方向完全不同 |
| **输入** | ②的 PMC + 形状 + 硬件峰值 |
| **动作** | 算算术强度 `AI = FLOPs / Bytes`，对比 `AI_拐点 = 峰值算力 / 峰值带宽` |
| **输出** | `<card>/roofline.json`：`binding` / `bound` / `ai` / `bytes` / `flops` / `gap` |
| **判据** | ①`binding` ∈ {memory, compute, latency, occupancy} ②`ai` 和 `bytes` 有值 ③`gap` 说明离峰值差多少 |
| **工具** | `scripts/roofline.py` / `op-roofline` 卡 |
| **证据** | `binding_evidence` 字段写明"为什么判成这个" |

**方向映射**：

| 受限类型 | 优化方向 | 典型收益 |
|---|---|---|
| memory-bound | **减少访问量**（融合 / 降精度 / 复用）| 30–50% |
| compute-bound | 提升计算效率（Tensor Core / 精度）| 2–3× |
| latency-bound | 增加并行度（split-K / 多流）| 中 |
| **occupancy** | **降每线程资源（VGPR/LDS）→ 抬驻留** | 视瓶颈 |

---

### ④ 生成候选（按优先级阶梯）

**优化优先级阶梯（必须按序，不许跳级）**：

| 优先级 | 手法 | 成本 | 判据（什么情况下选它）|
|---|---|---|---|
| **P0** | **Roofline 定位** | 最低 | **永远先做** |
| **P0** | **换库**（hipBLASLt / CUTLASS / lightop / aiter）| **最低** | 形状被成熟库覆盖 |
| P1 | 算子融合 | 中 | 相邻算子有冗余读写 |
| P2 | Tiling / 双缓冲 / 流水 | 中高 | 已确认 tile 是瓶颈 |
| P3 | Tensor Core / warp 专门化 | 高 | 计算受限且已用满带宽 |

| 项 | 内容 |
|---|---|
| **目的** | 按 ③ 的受限类型 + ②的 PMC 读数，从 31 个方法里挑出**有序**候选 |
| **动作** | `scripts/method_options.py --roofline <card>/roofline.json --metrics '<PMC映射JSON>' --card <card>` |
| **输出** | 带 `★`（trigger 命中）和 `P<优先级>` 的方法列表 |
| **判据** | ①至少 1 个 `★` ②选中的方法有 `trigger_metric` 支撑 ③不在 `known_refuted` 里 |
| **工具** | `scripts/method_options.py` |
| **证据** | 输出里的 `trigger ... : <读数>` 行 |

> ⚠️ **必须带 `--metrics`**，否则所有 trigger 都是"未采到"，排序无效。

---

### ⑤ 实现

| 项 | 内容 |
|---|---|
| **目的** | 按 ④ 选出的方向改代码 |
| **输入** | 候选方向 + 当前实现 |
| **动作** | 在 `<card>` 里写实现（Triton / HIP / 调用厂商库），**保持语义不变** |
| **输出** | 实现文件 + 注册变体（`_common.py::VARIANTS` + `candidates.yaml` 条目） |
| **判据** | ①`candidates.yaml` 条目字段齐全（`means`/`predict_effect`/`expected_bottleneck`/`change_scope`）②`done_when` 可证伪 |
| **工具** | `scripts/check_means.py`、`scripts/check_expect.py` |
| **证据** | `change_scope` 写明改了几处、分别是什么 |

---

### ⑥ 验证收益（**这一步决定有没有进展**）

| 项 | 内容 |
|---|---|
| **目的** | 证明"真的变快了"，且数字可信 |
| **动作** | `loop.py run <tag> --deliver results/bench_std.json --report report.md` |
| **输出** | 账本记录 + `bench_std.json` + `report.md` |
| **判据** | ①**`must_beat` 全部 shape 严格低于阈值** ②精度 `cos ≥ 0.99` ③口径一致 ④有收据 |
| **工具** | `loop.py run`（harness 的 `enforce_progress` / `enforce_accuracy`）|
| **证据** | `meta.progress.detail` 逐 shape 对比 |

**没过的处置**：

```
status = no_progress  ⇒ 不许收工，回 ③ 或 ④
status = invalid:*    ⇒ 交付物本身有问题，回 ⑤
status = ok           ⇒ 进 ⑦
```

---

### ⑦ 归因（收益来自哪一步）

| 项 | 内容 |
|---|---|
| **目的** | 说清"是哪个改动带来的收益"，避免把噪声当成果 |
| **动作** | `loop.py -C <card> ablate --champion <tag>` |
| **输出** | 消融表（每个改动单独测）|
| **判据** | ①每个改动有独立测量 ②收益 > 噪声（3×MAD / 配对门）|
| **工具** | `scripts/ablate.py`、`loop.py paired`（4 轮 AB/BA 配对）|
| **证据** | `runs/ablate/` |

---

### ⑧ 回边迭代

| 项 | 内容 |
|---|---|
| **触发** | ⑥ 未过，或 ⑦ 发现收益来自噪声 |
| **动作** | 带新证据回 ③（重新定位）或 ④（换方法）|
| **禁止** | 不改方向就重复跑（那是赌运气，不是优化）|

---

## 3. 常见误区（照抄外部参考 + 本项目实测）

| 误区 | 事实 |
|---|---|
| block 越大越好 | 受 LDS/VGPR 限制，太大反而降驻留 |
| occupancy 越高越好 | 带宽受限时加并发只会让更多线程一起等 DRAM |
| memory-bound 就要开大 block | 先看是不是真的 memory-bound（`AI` 算了吗）|
| 计算受限就用 Tensor Core | Triton 在 SM≥8 时 Tensor Core 自动生效，要确认是不是真没用上 |
| Triton 比 CUDA 快 | Triton 是"更快的写法"，**手写 CUDA/HIP 普遍更强** |
| 单 kernel 快了 = 整层快了 | 必须看端到端（小 kernel 快但多一次 launch 可能更慢）|
| **跑一遍基线 = 有交付** | **那是 0 进展**（实测 10/10 都这么干过）|

---

## 4. 我们的实现状态（差距表）

![算子优化标准工作流 · 我们的实现版（2026-12-04 状态审计）](../assets/workflow-status-2026-12-04.webp)

> 上图：**14 节点逐节点着色**（绿 = 已有且真臂验证 / 黄 = 有机制但未接线或需手动 / 红 = 缺失）。
> 原图 `docs/assets/workflow-status-2026-12-04.webp`（业主提供，sha256 `ec9d06be…`）。
>
> 数据来源：2026-12-03 真臂（`moe-layer-l1-opt-nofeed`，budget=900s）+ 逐节点代码审计。
> **核心结论：不缺节点，缺"接电"** —— 13 个注册工具 0 次调用、`loop.py next` 0 次。

| # | 步 | 机制 | 数据 | 接线 | 真臂实测 | 断点性质 |
|---|---|---|---|---|---|---|
| 01 | 环境体检 | `card_doctor`（14 项）| ✅ | ❌ 不在入口、不查 hipprof | 0 次 | 有工具无入口 |
| 02 | 基线+正确性 | `loop.py run` | ✅ | ⚠️ **先计时后校验**（顺序反）| ✅ 4 次 | 顺序要倒过来 |
| 03 | PMC Profiling | `hipprof --pmc` | ✅ 卡里有旧数据 | ❌ **不在 13 工具、不在 status 工具组** | **本轮 0 次采集** | 有工具无入口 |
| 04 | 瓶颈归因 | `roofline.json`（`gaps` 三轴有！）| ⚠️ **叙述错**：写 LDS 64KB，同文件 PMC 说 VGPR | ⚠️ 不刷新、单 shape、无 AI | ✅ 读了但被误导 | **产物有、结论错** |
| 05 | 方法选择 | `method_options`（31）| ⚠️ 无换库档；11/31 trigger 是 `A|B|C` 联合串**永不命中**；死路表读不存在的文件 | ❌ | 0 次 | 工具半坏 |
| 06 | 分支生成 K | `forge_step`+`kernel_scaffold`+`inspect_so`（零件在）| ✅ | ❌ **无编排** | 0 次；agent 自写 `/tmp/sweep.py` | 缺编排 |
| 07 | 分支选优 | ❌ | — | — | 自写 sweep **口径错**（event_isolated 式）→ "12 组全平"假象 | 缺机制+口径错 |
| 08 | 实现+注册 | agent 写 impl | ✅ | ⚠️ 摩擦大（纪律字段/路径坑）| ✅ | 通但摩擦 |
| 09 | 验证收益 | `must_beat` + acc + 3×MAD | ✅ | ✅ | ✅ 判定可信 | **通** |
| 10 | 归因+SASS | `ablate`+`isa_probe`+`inspect_so` | ✅ | ❌ 未接闭环；`candidates.yaml methods=0` → ablate 不可执行 | 0 次 | 有工具没接 |
| 11 | 策略记忆 | ❌ 完全没有（`refuted_methods.json` 不存在）| — | — | 0 次 | **完全空白** |
| 12 | 迭代上限 | budget + `FLOOR_STOP` | ✅ | ⚠️ 无"轮数"概念 | 预算耗尽 | 弱 |
| 13 | 选最优+state | `best_known` + `base.json` + `baseline_history` | ⚠️ **三源冲突** | ❌ 冠军变体不可执行 | 纠结 | 状态不可执行 |
| 14 | 结构化输出 | `runs/` `receipts/` `bench_std` `report.md` | ✅ | ⚠️ **report.md 可 stale**（本轮 0.5687 vs bench_std 0.1779）| — | 交付不一致 |

### 4.1 三个必须知道的"被误导"现场（本轮实测）

**① roofline 自相矛盾，agent 照错的叙述做，烧掉 1/4 预算**

同一份 `roofline.json` 里：
- 叙述（`layer_why`）：*"128×128×BK64×2stage 的 LDS 64KB 把驻留卡在 1"*
- 同文件 PMC（`pmc_crosscheck`）：`lds_bytes_pmc=32768`、`residency_by_lds=2`、**`likely_limiter="vgpr"`**

agent 照叙述压 tile → 实测 **慢 63.7% / 87.8%**（0.3004 / 0.5687 ms）。

**真因**：VGPR `80 × 512 = 40960 > 32768`，必然只驻留 1 CTA。**LDS 是 32KB，本来够 2 个。**

**② 冠军状态不可执行 → agent 重造轮子**

| 源 | 值 |
|---|---|
| `baselines/base.json` | **impl-b 0.1755**（但 `impl-b` **不在 `_common.VARIANTS`**，源码未持久化）|
| `knowledge/best_known.json` | impl-a 0.1824（**event_isolated 旧口径**）|
| 任务 `must_beat` | 0.1824 / 0.2880 |

引擎据此推 `ablate --champion impl-b` —— **一个跑不了的冠军**。agent 只能从 impl-a 重写。
最终 pub-4096 = 0.2906（差 0.9%），而 **impl-b 的 0.28848 只差 0.17%**。

**③ status 首屏两处"下一步"打架**

同一屏同时出现：
```
下一步    ablate —— 冠军 'impl-b' 已定 …
下一步：
  [1] baseline-ref / [1] impl-a / [5] lightop-persist
可用工具（当前状态：有候选待跑 …）
```
原因：`runnable` 没排除"已跑过的变体"，且 `_stage` 被 `if runnable` 覆盖。
agent 读完这一屏就放弃引擎循环，自己手搓。

### 4.2 四个断点的修法（按依赖排序）

| 顺序 | 断点 | 修法 | 工作量 |
|---|---|---|---|
| **A** | status 自相矛盾 + roofline 不自洽 + 无路线分流门 | ①`runnable` 排除已跑变体、删重复的"下一步"、`_stage` 只由 `plan_next` 反查 ②`roofline_state` 加自洽门（`min(residency_by_lds, residency_by_vgpr)` 与叙述一致，否则 `blocked_by`）③`status` 显示 `binding=… limiter=… gaps=…` ④补路线分流门（achieved/achievable<0.90 且 gap>1.2 时必须有 `route-eval` 候选） | 1 天 |
| **B** | Strategy Memory 空白 + 冠军不可执行 | ①建 `knowledge/strategy_memory.json` + `refuted_methods.json`（schema 见下）②`run`/`branch` 判定后自动 append ③`method_options` 读它 → `blocked_by` ④`persist` 把冠军源码复制进卡并注册变体 ⑤`nextstep` 在 ablate 前校验变体可运行 | 1–2 天 |
| **C** | K-Branch 无编排 | 新增 `loop.py branch --space`：复用 `forge_step`（含 `inspect_so` 体检 private/VGPR/launch_bounds），**选优复用 `loop.py run` 同口径**（不另写计时器），输出 `runs/branch/` | 2–4 天（依赖 B）|

**Strategy Memory 条目 schema**：
```json
{"scope": "card|global", "binding": "...", "backend": "triton|hip|...",
 "method_id": "...", "params": {...},
 "verdict": "effective|ineffective|failed",
 "evidence": "runs/loop|runs/branch 记录路径", "ts": "..."}
```

**为什么 A 必须先做**：本轮 agent 读到的第一屏就是矛盾的，后面所有行为都是在这个矛盾上滚雪球。

### 4.3 2026-12-04 变化（上图之后已修掉的部分）

> 上图是 2026-12-03 的快照。以下是之后落地的改动，**上图里标黄/标红的项有变化**。
> 每条都有提交号，可 `git show <sha>` 复核。

| 上图节点/项 | 上图状态 | 现在 | 提交 |
|---|---|---|---|
| **P0 换库**（阶梯里「缺：31 方法里没有这一格」）| 🔴 缺 | ✅ **有候选生成 + 脚手架 + 强制门**：`gen_p0_candidates` 产 4-9 条/卡；`scaffold_p0_variant.py` 生成可编译骨架；`run` 强制核对层与语言 | `a850bb0` `a346bfd` |
| **P 层阶梯**（P0→P4 递进）| 🔴 无调度 | ✅ **level 调度器**：`LEVEL_ORDER` + 同层 2 次 NO_GAIN 强制提层 + 跳级说明；五层模拟实测 P0→P1→P2→P3→P4 全通 | `a850bb0` `28b4c10` |
| **晋升机制**（不许一直在 P0）| 🔴 建议式 | ✅ **强制**：7 条硬标准（E1 无进展 / E2 流水线 / E3 排布 / E4 形态到顶 / E5 SASS 未验证 / E6 归因不成立 / E7 分支未优选）+ 3 道硬门（层/语言/跳级） | `a346bfd` `399a7c6` |
| **换语言**（HIP/CUDA）| 🔴 无配方 | ✅ 结构性天花板 → 强制 HIP；配方见 `op-hip-compile/references/build-recipes.md`（含 hbird-gemm 的 aicc + mllvm 调优 flag）；**普通 elementwise 豁免** | `a346bfd` |
| 04 瓶颈归因（`roofline` 叙述与 PMC 矛盾）| 🟡 产物有结论错 | ✅ 已按 PMC 实测修正（真因 VGPR=80，不是 LDS）：`layer_why` / `ceiling.upgrade_path` 改写，原叙述存 `upgrade_path_before_fix` | `4e18af8` |
| 09 验证收益 | ✅ 通 | ✅ 通（另有 A1 端到端转正通道：`run --e2e`，PENDING_E2E 能转正/否决）| `35654e6` |
| 13 选最优/state | 🟡 三源冲突 | ⚠️ 部分：冠军可执行性与三源冲突仍待做 | — |
| 11 策略记忆 | 🔴 空白 | 🔴 仍空白 | — |
| 06/07 分支编排 | 🔴 缺编排 | 🟡 生成侧有 `gen_level_candidates`（按层出题），**K-Branch 选优编排仍缺** | `28b4c10` |

**新增的一个实测结论（上图没有）**：真臂跑 `moe-layer-l1-opt`（72 turns / 1867s），
引擎给 **10 次 P0 指令**，Claude 一次没做，自己造 `impl_i..impl_p` 在 P2 调参拿
`pub-2048 0.1824→0.1752（-3.9%）` / `pub-4096 +0.35%（噪声内）` 收工，判 `inconclusive`。
⇒ **P 层只靠「建议」无效，必须硬门**（这正是 4.3 里强制晋升机制的由来）。
证据：`updates/handoff/REAL-ARM-P-LEVEL-2026-12-04.md`。

**晋升机制的完整规范**（7 条硬标准 / 3 道强制门 / 换语言配方）：
[`docs/ladder/ESCALATION.md`](../ladder/ESCALATION.md)。**这张图里「P0 换库」那一格已经补上了**，
并且从「建议」变成了硬门 —— 靠提示词说服不了 agent，只能靠 `run` 拒绝。

---

## 5. 快速检查清单（每次优化过一遍）

```
□ ① 基线跑了吗？有收据吗？口径对吗？
□ ② profiler 跑了吗？PMC 文件在哪？
□ ③ roofline 定了吗？binding 是什么？AI 是多少？
□ ④ method_options 带 --metrics 跑了吗？★ 命中了哪些？
□ ⑤ 候选条目字段齐吗？change_scope 写了几处？
□ ⑥ must_beat 过了吗？精度过了吗？
□ ⑦ 收益归因了吗？是噪声吗？
□ ⑧ 没过 → 回 ③ / ④，别重复跑
```

**每一步都必须留证据路径**（文件 + 行号/字段），否则这一步等于没做。

---

## 6. 与外部参考的对应

| 外部参考（GPU/Ascend）| 本 SOP | 差异 |
|---|---|---|
| Roofline 必做（AI=FLOPs/Bytes）| ③ | 我们缺 `ai` 字段，待补 |
| 优化闭环 8 步 | 本 SOP 8 步 | 一致 |
| P0 换库 | ④ 优先级表 | **我们方法库里没有这一档**，待补 |
| Tiling 三件套 | ④ P2 | 一致（但本卡 tile 调优是死路）|
| 验证收益 = 端到端 | ⑥ `must_beat` | 一致（2026-12-03 刚加）|
| 常见误区 | 第 3 节 | 照抄 + 本项目实测补充 |

---

**版本**：v1.1 / 2026-12-03（补入真臂对照、三个被误导现场、A/B/C 修法）
**下次更新**：补完四个断点后升 v2，并把「差距表」的第 3 列全部改成 ✅。
