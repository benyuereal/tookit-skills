# 算子优化标准工作流（SOP）

> **状态**：标准（v1，2026-12-03）
> **适用**：`toolkit-skills` 驱动的算子优化任务（MoE / GEMM / Attention / 归一化等）
> **依据**：外部方法论参考（GPU/Ascend 优化架构）+ 本项目 7 轮真 Claude 实测数据
> **一句话**：**先定位、再换库、后改码；每一步都留证据，没证据的数不进结论。**

![算子优化标准工作流 · 我们的实现版（14 步 · 配色取自参考图）](../assets/WORKFLOW.png)

> 14 步主链、分工铁律与配色规范见 [`WORKFLOW.md`](WORKFLOW.md)（本文只讲**每一步怎么做好**）。
> 实现状态（绿/黄/红）是 2026-12-04 的快照，见
> [`../../updates/handoff/IMPL-STATUS-2026-12-04.md`](../../updates/handoff/IMPL-STATUS-2026-12-04.md)。

**目录**

- [0. 三条铁律](#0-三条铁律)
- [1. 八步闭环总图](#1-八步闭环总图)
- [2. 每步规格](#2-每步规格)
- [3. 常见误区（照抄外部参考 + 本项目实测）](#3-常见误区照抄外部参考--本项目实测)
- [4. 实现状态与断点（快照已移出）](#4-实现状态与断点快照已移出)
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
| **工具** | `engine/loop.py run`、`scripts/tools/measure_mode.py`（口径真源）|
| **证据** | `report.md` 里的数字必须能指到 `runs/receipts/` |

> ⚠️ 口径不可混比：`event_isolated` 与 `event_batched` 数字差 2–4×，判据见 `scripts/tools/measure_mode.py`。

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
| **动作** | `scripts/tools/method_options.py --roofline <card>/roofline.json --metrics '<PMC映射JSON>' --card <card>` |
| **输出** | 带 `★`（trigger 命中）和 `P<优先级>` 的方法列表 |
| **判据** | ①至少 1 个 `★` ②选中的方法有 `trigger_metric` 支撑 ③不在 `known_refuted` 里 |
| **工具** | `scripts/tools/method_options.py` |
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
| **工具** | `scripts/tools/check_means.py`、`scripts/tools/check_expect.py` |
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
| **工具** | `scripts/tools/ablate.py`、`loop.py paired`（4 轮 AB/BA 配对）|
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

## 4. 实现状态与断点（快照已移出）

> 14 节点逐节点着色（绿 = 已有且真臂验证 / 黄 = 有机制但未接线 / 红 = 缺失）与四个断点的修法，
> 是**带日期的实测快照**，已移到
> [`updates/handoff/IMPL-STATUS-2026-12-04.md`](../../updates/handoff/IMPL-STATUS-2026-12-04.md)。
> 状态图：[`../assets/workflow-status-2026-12-04.webp`](../assets/workflow-status-2026-12-04.webp)。
>
> 为什么移走：一次性报告不进 `docs/`——这里只留结论与指针，标准不随某一天的实测漂移。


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
**下次更新**：补完四个断点后升 v2，并把 [`IMPL-STATUS-2026-12-04.md`](../../updates/handoff/IMPL-STATUS-2026-12-04.md) 的差距表第 3 列全部改成 ✅。
