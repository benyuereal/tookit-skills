---
name: perf-roofline
description: "算子性能的预测与读数单一知识域。预测侧（roofline）：物理常数→推导规则→算子模型，先算出上界与绑定约束再写代码，测量只给模型打分；读数侧（PMC）：硬件计数器采回来怎么选行/求和/识别不存在的计数器，三级证据（贴顶/比值/描述）决定能不能下结论。含唯一分母口径、口径陷阱、判停语义（at_floor vs 物理到顶、证据不足只能补证据）。触发场景：要给某算子定优化方向、判断某设计编译前就该否掉、估算可达上界、解释实测为什么和预期差很远、拿 PMC 读数判「卡在算力/内存/指令发射」、决定某个数字能不能写「到顶」。不适用：改代码/跑候选队列走 auto-iteration；契约字段与门禁判定走 auto-iteration 的 contract/gate 索引；单纯计时 A/B 走 opbench 口径。"
version: 1.0.0
author: DCU Toolkit Contributors
license: MIT
kind: knowledge
---

# 预测与读数：roofline 模型 + PMC 证据（perf-roofline）

> **P3.5 Phase A 聚合域**：合并 `op-roofline`（预测侧）与 `op-profiling`（读数侧）——本来就是一条对账链的两端。**旧目录仍在原位、未删除**；工具/模型/常数仍按原路径读（§八）。
> 本域解决 `auto-iteration` 解决不了的两件事：「**想不出来**」与「**把数读错**」——**先算（预测上界 + 绑定约束）→ 再采（PMC 原值）→ 对账（残差大就回去修模型，不是换变体再试）**。

## 一、三条判据（比任何公式都重要）

1. **写不出预测，说明还没理解它为什么慢** —— 回去补模型层，不是直接写代码。本项目 27 条实现级判死里，**至少 6 条编译前就能算掉**（merge/kv4/g2s/bm64/thr128/bi64）。
2. **一个数只能有一个分母。** 报「达峰 87%」必须同时给峰值来源（标称 vs 实测）与日期：换分母能把「到顶了」变成「还有 1.8×」（标称 1100 vs 实测 1724 GB/s；同一份数据 38.9µs 与 77.9µs 两个天花板并存 = D1 的直接成因）。
3. **规则要能被证伪。** 每条写成「若 X 则 Y」并附一个会推翻它的观测；不能证伪的不是规则，是描述。

## 二、预测侧（原 `op-roofline`）

三层流水，每层产物必须带来源：`constants.yaml`（物理常数，实测标定 + provenance/status）→ `rules/`（可计算、带反例、带校准点）→ `models/<op>.py`（shape + 设计 → 预测耗时 + 绑定约束）→ 实测（只做一件事：给模型打分；残差 = 模型健康度）。

**绑定约束**是输出核心：不是「预测 0.69 ms」，而是「预测 0.69 ms，绑定 = X，另一侧还有 N× 富余」——只有后者能告诉你下一刀切哪。

| 规则（细则见 [rules.md](../op-roofline/references/rules.md)） | 判据 |
|---|---|
| R1 寄存器活集合 | 声明量 ≥ 每线程上限（768-VGPR 模式 256）⇒ 保证溢出，编译前即可否掉 |
| R2 双 GEMM 布局正交 | 收缩维正交 ⇒ 一个 fragment 无法同时满足两侧 8-连续 ⇒ 必有一侧付标量 LDS |
| R3 在途缓冲需要切换对象 | 每 CU 只驻 1 CTA 时，预取/深流水只加寄存器压力，不隐藏延迟 |
| R4 访问粒度决定有效带宽 | 16B 接近流式峰值，4B 远低于此；有效带宽 = f(每线程连续字节数) |
| R5 小工作量不是效率上限 | 总字节小到跑不进稳态时，GB/s 反映占用率与平底，不能当效率上限 |
| R6 LDS 预算 | 单 CTA shared 需求 > 64KB×85% ⇒「减块省开销」预测作废（buffer 挤进 VGPR/scratch，双崩） |
| R7 更快通路先查编译期前置条件 | 例：MLS 要求 `kPack=1`，bf16 gather 必须 kpack=2 ⇒ 换写法也没用 |

**binding 判定表**（以 `models/grouped_gemm.py` 为准；结构性判据，不许凭感觉）：

| binding | 判据 |
|---|---|
| `compute` | measured ≤ compute_floor × 1.3（分母 = **同形状实测可达**，不是标称峰值） |
| `occupancy` | 真实 launch grid 够（CTAs ≥ CU）且 resident < 2 CTA/CU ⇒ 每 CU 只 1 CTA 在飞 |
| `grid_quantization` | 真实 launch CTAs < CU ⇒ 机器填不满（**block 维 CTA 数不算 launch CTAs**） |
| `padding` | block 级真浪费 > 10%（排在 occupancy 之后：1 CTA/CU 影响约 2× 更大） |
| `gather` | **只能**由「连续 A vs 间接 A」对照实测给出；实测只差 0.84% 时它就不是主因 |
| `unknown` | 分母缺失 / 缺实测 / 其它都不成立 ⇒ `withheld_bound: true`，消费方只许补证据 |

工具：`derive.py`（出预测与绑定）、`op-roofline/tools/hipbudget.py`（R1 可执行版，作用域感知）、`op-roofline/tools/probe_peak.py` / `scripts/probe_pattern.py`（常数与访问模式 ceiling）。**天花板只有一个权威点：`op-roofline/derive.py`**；别处写的达成率必须引用它。

## 三、读数侧（原 `op-profiling`）

**硬规矩：判瓶颈没采过 PMC，不许下结论。** 唯一封装（探测→真采→解析→证据落盘）：

```bash
python3 -I scripts/pmc_tools.py probe                      # 本机有什么工具（不烧卡）
python3 -I scripts/pmc_tools.py collect --card <卡> --device <idle>   # 证据落 <卡>/runs/pmc/
python3 -I scripts/pmc.py <csv> --json                     # 唯一权威解析器：只打印原值
```

**证据三件套**：工具真名（本机只有 `hipprof`；`xprof/xcompute/xcu` 不存在，以 probe 输出为准）、`source_csv`、被采源码的 `profiled_source_sha256`；采集期间耗时**不能**当性能结论。

**三级证据，地位不同、不能混用**：

| 类别 | 例子 | 能否当结论 |
|---|---|---|
| 贴顶类 | `NEAR-BANDWIDTH-CEILING` / `NEAR-COMPUTE-CEILING` / `MMA-ISSUE-SATURATED` | 能，但**四分母齐全**（FLOPs / DRAM 字节 / 实测峰值 / CU 数）且天花板引自 `derive.py`，缺一项即 `withheld_bound` |
| 比值类 | `非MFMA VALU/MFMA`、`LDS/MFMA` | 能区分变体，不能说明绝对上限（须同 FLOPs / 每 MMA FLOPs / CU 口径） |
| 描述类 | `CTA/CU=1`、`issue_util<25%`、L2 命中率≥80% | **不能**；多个 kernel 会同时命中。实测 flash_mla 与 tilelang bm32 驻留 CTA 都是 2、issue_util 都 <10%，却差 2.18×；区分项是比值类（0.73 vs 3.11 / 0.53 vs 1.67） |

**瓶颈类型 → 允许的动作**（输入必须是上面三级证据，描述类不能单独作输入）：

| 瓶颈（判据） | 允许 | 不允许 |
|---|---|---|
| 算力饱和（`mfma_issue_pct ≥ 75%`，分母齐全） | `reduce_flops`（更宽 MMA / 减 FLOPs / 换算法） | 继续扫 tile/stages；分母不全写「到顶」 |
| 内存饱和（MBU 高 **且** DRAM 字节与对手相当 **且** TA 停顿/池敏感性同向） | `reduce_bytes` / 提复用 | 换分母；拿 L1 命中率当证据（该计数器不存在） |
| 片上搬运饱和（比值类显著高于对手） | `reduce_instructions` / `restructure` | 当内存饱和去减 DRAM 字节；把 bank 冲突当优化目标 |
| 并发受限（CTA/CU=1 **叠加** R1/R6 预算才成立） | `increase_concurrency`（先算预算） | 直接把「占用率受限」写成结论 |
| 算力与带宽都个位数 % | 每 tile 工作量太小 / CTA 太多 ⇒ persistent CTA | 继续调 tile 形状 |
| 证据不足 | **只能** `gather_evidence` | 任何 `reduce_*`/`restructure`/`increase_*` 动作 |

**口径陷阱（每条都真实读错过一次，细则见 [counters.md](../op-profiling/references/counters.md)）**：

| # | 陷阱 | 正确口径 |
|---|---|---|
| 1 | 首次 launch 的 GRBM 虚高 ~40%（1.83M vs 稳态 1.29M）；自动选主 kernel 会把 torch/rocprim 噪声当主 kernel | 取单次 launch 中 GRBM **最小**的行（`--row steady`）；先排 `_ZN2at`/`_ZN7rocprim` 前缀再取单次最大 |
| 2 | CU 数不是常数（旧文档的 69 是过期口径） | 当场探测或显式传；探测不到写 `unknown(<原因>)`（P1-D 已单源到 `Plugins/ops/engine/constants.py`） |
| 3 | `TA_*` 是按 CU 编号跨 8 个 SE 的实例 | `Σ TA_*[n] / (CU × GRBM)`；`max/GRBM` 会得出 352% 的荒谬值 |
| 4 | 指令占比 ≠ 可省时间（删一条占 7.5% 的 LDS 拷贝反而慢 1.1%，它其实是 prefetch） | 用消融实测，不用占比推算 |
| 5 | `SQ_INSTS_VALU` 含 MFMA；无 L1 命中率计数器；`TA_FLAT_READ_WAVEFRONTS` 只统计 flat | `非MFMA = SQ_INSTS_VALU − FLOPs/8192`（别用 MACs/4096，差 1.23×）；L1 只有 busy/data-stall；volume 用 `SQ_INSTS_VMEM_RD/WR` |

## 四、判停语义（什么时候可以说「到顶 / 别再优化了」）

- **贴顶声明**：只认贴顶类证据 + 四分母齐全 + 峰值同 SoC 实测 + 天花板引用 `derive.py`；缺任一项 ⇒ `withheld_bound`，报告只许写「证据不足」。
- **两个阈值别混**：卡的 `contract.yaml:at_floor_threshold`（默认 **0.85**）是**生命周期状态**（状态机走到哪一档）；「物理到顶」收工声明要过 `OP-GATE-001` 二级门（**实测/地板 ≤ 1.5× ≈67%**）且**叠加一级门**（无合法减量）。两者用途不同、**不得互相替代**。
- **stop ≠ 没提升**：stop 是「贴地板」，不是「本轮没超过历史最好」；历史最好值属于卡的 `op-moe-layer-l1/knowledge/best_known.json`（知识，非本轮证据），不能当 `calib` 参与 claim/轮次统计。
- **残差 > 30%**：先回去找漏掉的物理约束（常数/规则/模型哪层错），不要用调参把残差压小。

## 五、验收 / 判定（自检清单）

1. 预测先于代码？绑定约束写出来了（compute/memory/occupancy/grid/padding/unknown 之一）？每个数字带**分母**（来源 + 日期 + 口径），换过分母的数并列记录（不取平均、不挑好看的）？
2. PMC 引用给全「工具真名 + source_csv + profiled_source_sha256」三件套？没有「描述类事实 → 优化动作」的跳步？证据不足时只写 `gather_evidence`？
3. 「到顶」同时满足贴顶类 + 四分母 + 权威天花板，且没混用 85% 与 ≤1.5× 两个阈值？

## 六、不适用（何时不用本域）

- 要改代码、跑候选、记账、收口交付 → `auto-iteration`（本域只给预测与判据）；
- 契约字段/容差/门禁判定 → `auto-iteration` 的 contract/gate 索引；
- CUDA→HIP 移植与编译选项 → `hip-kernel`；
- PMC/trace 的**采集工具本身**怎么跑 → `Plugins/dcu-perf/skills/dcu-hipprof/SKILL.md`。

## 七、索引（旧文件原位；Phase C 前不删）

| 内容 | 旧位置（当前权威） |
|---|---|
| 预测侧全文、规则细节与校准点 | [op-roofline/SKILL.md](../op-roofline/SKILL.md)、[rules.md](../op-roofline/references/rules.md)、[pipeline.md](../op-roofline/references/pipeline.md)（流水线四问） |
| 读数侧全文、归因方法、口径细节 | [op-profiling/SKILL.md](../op-profiling/SKILL.md)、[counters.md](../op-profiling/references/counters.md)、[attribution.md](../op-profiling/references/attribution.md) |
| 唯一权威解析器 / 采集入口；天花板权威 / 常数 / 模型 | `scripts/pmc.py`、`scripts/pmc_tools.py`、`scripts/pmc_probe.py`；`op-roofline/derive.py`、`op-roofline/constants.yaml`、`op-roofline/models/*.py` |
| 知识卡（物理常数与相对倍数） | [op-roofline cards](../op-roofline/references/cards.md)、[op-profiling cards](../op-profiling/references/cards.md) |
