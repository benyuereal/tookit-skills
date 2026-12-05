# 传统优化手段阶梯（P0–P3）—— 可执行决策矩阵

> 业主 2026-12-04 口径：
> 「下面是传统的 P1 到 P4 的优化手段，你也形成文档，这样我们优化手段阶梯就覆盖到了
>   P1 到 P4。你用代码实现好。」
> 「**打满（85%+）即停**的铁律」；「海光卡 P2 已近死路，Agent 应快速穿越此阶段」
> 「带宽利用率在 M 不同阶段也不同：M=1 要求 ≥95%，M≥160 在 ≥70% 左右」
>
> **代码**：`Plugins/ops/engine/opt_matrix.py`
> **M 分档数据**：`Plugins/ops/skills/auto-iteration/references/ceiling-by-m.yaml`
> **测试**：`Plugins/ops/tests/test_opt_matrix.py`

**目录**

- [0. 三份文件的覆盖关系（这是「手段阶梯覆盖 P0–P4」的全貌）](#0-三份文件的覆盖关系这是手段阶梯覆盖-p0p4的全貌)
- [1. 🟦 P0：宏观决策与降维打击（不写或写最少代码）](#1--p0宏观决策与降维打击不写或写最少代码)
- [2. 🟩 P1：数据流与融合级（主攻 Memory Bound）](#2--p1数据流与融合级主攻-memory-bound)
- [3. 🟨 P2：访存与并行度微调（主攻 Latency Bound）](#3--p2访存与并行度微调主攻-latency-bound)
- [4. 🟥 P3：指令与架构级榨取（主攻 Compute Bound）](#4--p3指令与架构级榨取主攻-compute-bound)
- [5. ⚠️ 带宽上限**按 M 分档**（不是常数）](#5--带宽上限按-m-分档不是常数)
- [6. Agent 的纯传统自动化流程（落地版）](#6-agent-的纯传统自动化流程落地版)
- [7. 与 `escalation` / `nextstep` 的接线](#7-与-escalation--nextstep-的接线)

---

## 0. 三份文件的覆盖关系（这是「手段阶梯覆盖 P0–P4」的全貌）

| 层 | 手段性质 | 在哪个文件 |
|---|---|---|
| **P0** | 宏观决策（换库/编译/精度），不写或少写代码 | 本文档 §1 |
| **P1** | 数据流与融合（主攻 Memory Bound）| 本文档 §2 |
| **P2** | 访存与并行度微调（主攻 Latency Bound）| 本文档 §3 |
| **P3** | 指令与架构级榨取（主攻 Compute Bound）| 本文档 §4 |
| **P4** | 创新性算法（数据加载重叠/等价变换/减少中间落地）| `docs/p4-algorithms.md` |

**分工**：

| 模块 | 管什么 |
|---|---|
| `opt_matrix.py` | 每层**具体做什么**、**什么时候必须停**（止损铁律）|
| `escalation.py` | **什么时候该晋级**（同层无进展 / 结构天花板 / 跳级）|
| `p4-algorithmic.yaml` | P4 的算法模式目录 |

---

## 1. 🟦 P0：宏观决策与降维打击（不写或写最少代码）

> 核心目标：利用现有资源，解决 80% 的通用问题。

| 具体方案 | 核心机制 / Agent 执行动作 | 适用瓶颈画像 | ⚠️ 止损与跳过条件（强制）|
|---|---|---|---|
| **更换/调用成熟库** | 直接调用 rocBLAS / rocDNN / CUTLASS / 厂商优化算子 | 任何通用算子（GEMM、Conv、基础 Norm）| 库性能达 Roofline 理论值 **≥90%** → 直接结束任务 |
| **Roofline Gap 深度分解** | 分解是 L1/L2 cache 容量、HBM 带宽、还是 ALU/TC 算力受限 | 所有未达标算子 | HBM 带宽实测 > **按 M 分档阈值** 或 TC 算力 > **75%** → 宣告触顶 |
| **编译器选项调优** | `-O3`、`--use_fast_math`、`-march` 类架构指令集 | 未开启最高优化的初始代码 | 开启后提升 < **5%** → 关闭并跳过 |
| **精度降级** | FP32 → BF16/FP16/FP8（保留 fp32 累加）| Compute Bound 且业务精度容忍 | 精度损失超出业务阈值（contract 容差 / 压力档退化）|

## 2. 🟩 P1：数据流与融合级（主攻 Memory Bound）

> 核心目标：减少传统 Kernel 的物化与启动开销。

| 具体方案 | 核心机制 / Agent 执行动作 | 适用瓶颈画像 | ⚠️ 止损与跳过条件（强制）|
|---|---|---|---|
| **基础算子融合** | 连续 element-wise（`Add+ReLU`）、reduce（`Softmax`）融进一个 kernel | 连续访存受限算子、中间张量较大 | 中间张量已无需落盘，HBM 读写达理论最低值 |
| **消除中间张量写回** | 避免 kernel 外分配临时显存，全程寄存器/LDS 流转 | 存在大量临时变量的计算流 | 显存分配与读写开销无法再压缩 |
| **消除 Launch 开销** | 合并连续小 kernel，或用 CUDA Graph 类技术降启动延迟 | 微小算子过多导致的 structure bound | 单 kernel 耗时已远大于 launch 耗时 |

## 3. 🟨 P2：访存与并行度微调（主攻 Latency Bound）

> ⚠️ **本卡（海光 DCU）P2 已近死路：Agent 应快速穿越此阶段，不要在 LDS 切块上过度死磕。**

| 具体方案 | 核心机制 / Agent 执行动作 | 适用瓶颈画像 | ⚠️ 止损与跳过条件（强制）|
|---|---|---|---|
| **访存合并与对齐** | 修复 uncoalesced access，确保 wavefront(64 threads) 读连续内存 | HBM 带宽远低于 Roofline、cache 命中率低 | HBM 带宽利用率达 **M 分档阈值** 以上 |
| **消除 Bank Conflict** | Padding / memory swizzling 解决 LDS 读写冲突 | LDS 读写严重拖慢整体执行 | 冲突为 0，或 LDS 带宽打满（>90%）|
| **Tiling / 双缓冲** | LDS 切块 + prefetch 掩盖访存延迟 | 计算密集且需高度数据复用 | **海光卡易触顶**：tile size 调整后波动极小 → 立即停止搜索（代码里 `hygon` 时默认跳过本项）|
| **调整 Occupancy** | 调 block/thread 尺寸，或 `__launch_bounds__` 限制寄存器提高并发 | 延迟未被掩盖、SM 空闲 | 延迟已完全掩盖，occupancy 满足隐藏延迟最低要求 |

## 4. 🟥 P3：指令与架构级榨取（主攻 Compute Bound）

> 核心目标：压榨 DCU (CDNA) 硬件单元，需要深入 HIP/底层代码。

| 具体方案 | 核心机制 / Agent 执行动作 | 适用瓶颈画像 | ⚠️ 止损与跳过条件（强制）|
|---|---|---|---|
| **使用矩阵计算单元** | 强制生成调用 **MFMA** / WMMA 指令的代码 | 稠密矩阵乘（GEMM），算力未跑满 | Tensor Core (MFMA) 算力利用率 > **75%** |
| **Warp 级原语通信** | `__shfl_sync` 替代 shared memory 做线程间小数据交换 | 频繁线程间小数据交互、LDS 压力大 | 指令发射率满载、无 stall |
| **向量化与指令级微操** | `float4`/`half2` 向量化；`#pragma unroll`；inline PTX/HIP 汇编 | 指令依赖等待、流水线气泡多 | 流水线 stall < **5%**，或 ALU 利用率 > **80%** |
| **软件流水线** | 手动重排指令顺序，实现 load/compute/store 指令级重叠 | 计算逻辑复杂、编译器自动调度失效 | 流水线已满，硬件调度器榨不出更多 |

---

## 5. ⚠️ 带宽上限**按 M 分档**（不是常数）

业主 2026-12-04：

> 「一般情况下带宽利用率在 M 不同阶段也不同，比如说 **M=1 要求 ≥95%**，
>  **M≥160 在 ≥70% 左右**，这样一个梯度。」

| M | 带宽利用率触顶阈值 | 理由 |
|---|---|---|
| **1** | **95%** | decode 极小 M：几乎没有计算可掩盖访存，吃满带宽才算到位 |
| 8 | 90% | 仍是小 M 区间 |
| 32 | 85% | 中段：开始有一点计算可重叠 |
| **160** | **70%** | 大 M 起点：计算/带宽互抢，70% 已接近该 shape 可达上限 |
| ≥8192 | 70% | prefill 大 M：计算主导，上限不再随 M 上升 |

- 档与档之间**线性插值**（`bw_ceiling_for_m()`）
- **M 解析不出来 → 用最保守（最高，95%）阈值**，不许用最宽松的放行
- 算力上限目前统一 **75%**（将来要分档照上面加，不在这里拍更高常数）
- 数据在 `references/ceiling-by-m.yaml`（可改，不用改代码）

---

## 6. Agent 的纯传统自动化流程（落地版）

对应 `opt_matrix.traditional_plan()`：

```python
def traditional_optimize(card):
    # 0. 物理极限检查（打满即停）—— 带宽阈值按 M 分档
    if at_physical_ceiling(roofline, m=parse_m(...)):
        return "已达传统物理极限，停止调优"

    # 1. P0 宏观过滤
    if 库性能 >= 0.90 * 理论极限:
        return "直接调用库"

    # 2. P1 数据流修复（memory bound 先做融合）
    if bound == "memory":
        try_fusion()
        if bw_util > bw_ceiling_for_m(m): return "融合后带宽打满，结束"

    # 3. P2 访存微调（海光特化）
    if bound in ("latency", "memory"):
        if is_hygon():
            code = fix_coalesced_and_bank_conflict()   # 跳过 tiling 搜索
        else:
            code = generate_tiling_double_buffer()
        if bw_util > bw_ceiling_for_m(m): return "访存修好，带宽打满，结束"

    # 4. P3 计算压榨
    if bound == "compute":
        code = generate_tensor_core_inline_asm()
        if compute_util > 0.75: return "算力榨干，结束"

    return "传统手段已穷尽"
```

**铁律**：打满即停；海光 P2 快速穿越；触顶后**不再晋级 P 层**（`ceiling_blocks_escalation()` 为 True → 收尾：交付/沉淀/stop）。

---

## 7. 与 `escalation` / `nextstep` 的接线

| 接口 | 作用 |
|---|---|
| `at_physical_ceiling(roofline, m)` | 触顶判定（带宽按 M 分档 + 算力 75%）|
| `recommend_stage(card)` | 按 bound 推荐该做哪层 + 该做哪些动作 + 该跳过哪些 |
| `traditional_plan(card)` | 完整决策（含 m / bw_ceiling / skipped / unknown）|
| `ceiling_blocks_escalation(card)` | **触顶 → 不该再晋级 P 层**（应 stop/sediment）|
| `bw_ceiling_for_m(m)` | M 分档阈值（给报告/门禁用）|

**判据纪律**（写进代码注释，也写进 `ceiling-by-m.yaml`）：

1. 利用率算不出来 → 标 `unknown`，不许假装达标或未达标
2. M 解析不出来 → 用最保守（最高）阈值
3. 触顶 = **停止调优**，不是继续逼 agent 晋级
4. 海光 DCU 上 P2 的 tiling 搜索默认跳过（`hygon_warning`）

---

## 8. 「打满即停」怎么落到**收工判定**上（2026-12-05）

本文件的铁律是「**打满即停**」，但 2026-12-05 之前，引擎的收工判据只问
「12 类产物链齐没齐」，**从没问过「打满了没有」** —— 于是真卡
`op-moe-layer-l1` 第 7 轮以「跑赢基线 11.95%」收工，而 roofline 上
`achieved_tf / achievable_tf` 只有 **41.9%**。

现在「打满」这件事有**双向**落地（同一份阈值，两处消费）：

| 方向 | 判据 | 结论 |
|---|---|---|
| 打满 → **允许停** | `at_physical_ceiling(roofline, m)`（带宽按 M 分档 + 算力 75%）| `stop`，文案「已到物理极限」|
| 没打满 → **不许停** | `perf_targets.gate(card)` → `verdict == "short"` | `implement`（继续换结构压），文案给出**差多少 pt** |

目标推导、四种收工结论、以及**误判边界**见
[`PERF-TARGETS.md`](PERF-TARGETS.md)（代码 `engine/perf_targets.py`，
测试 `tests/test_perf_targets.py`）。

一句话：**「打满即停」只有配上「没打满不许停」才成立** —— 只写前一半，
停的条件永远由 agent 自己决定，而它总会在最便宜的地方停。
