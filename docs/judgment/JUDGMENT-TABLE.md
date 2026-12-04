# 判定表（状态 → action）· 目标契约 v1

> 用途：这是**设计意图**，不是当前代码的镜像。
> `nextstep.plan_next` 必须按这张表的**顺序**判定；`check_reachability.py` 的用例挂到行号上。
> 与代码不一致时，以本表为准改代码；本表要改，先改这里再改代码。

**目录**

- [判定顺序（从上往下，命中即返回，后续不再评估）](#判定顺序从上往下命中即返回后续不再评估)
- [三条判定原则（写进代码注释）](#三条判定原则写进代码注释)
- [与现有实现的差异（DSH 填）](#与现有实现的差异dsh-填)
- [候选统计口径（B1 · 2026-12-04）](#候选统计口径b1--2026-12-04)
- [一个概念只允许一个判据（必须收敛）](#一个概念只允许一个判据必须收敛)

---

## 判定顺序（从上往下，命中即返回，后续不再评估）

| # | 状态条件 | action | 依据 | 备注 |
|---|---|---|---|---|
| 0 | 地板 `remaining < 0.10` | `stop` | 收敛判据 | 与 knowledge 无关，只看地板 |
| 1 | 卡骨架缺（6 件套任一） | `card` | FLOW ① 建卡 | 缺题面时 cmd 为空 + need |
| 2 | roofline 缺 / `binding` 不可用 / 自洽门 mismatch | `analyze` | FLOW ① 分析先行 | 自相矛盾必须拦住，不许往下 |
| 3 | 预算临界（剩 <180s）**且**有冠军 | `deliver` → `sediment` → `stop` | A 条件 | 先交付再沉淀；缺一就返回缺的那个 |
| 4 | 预算临界 **且**无冠军，但有记录 | `sediment` → `stop` | A 条件 | 没冠军也要把已跑的成果落盘 |
| 5 | 队列空 + **无记录无交付** | `direction` | 未开始 | 新卡该出题，不是收尾 |
| 6 | 队列空 + 有记录 + `knowledge` 空 | `sediment` | C 条件 | 跑过但没沉淀 |
| 7 | 队列空 + 有记录 + `knowledge` 有 | `stop` | C 条件 | 该收工 |
| 8 | 有候选 + **全部**预检失败 + 至少一条可修 | `fix` | 先修不跳 | 可修 = 有命令或 `_fix_steps` |
| 9 | 有候选 + 有可跑 + 变体未实现 | `implement` | FLOW ③ 造实现 | 只能 agent 写码 |
| 10 | 有候选 + 有可跑 + 变体已实现 | `ab_test` | FLOW ④ 跑实验 | 唯一跑 bench 的入口 |
| 11 | 有冠军 + 缺归因（measurable_n == 0） | `ablate` | FLOW ⑥ 归因 | 不许把"没做归因"当"做完了" |
| 12 | 有冠军 + 缺 ISA 证据 | `isa` | 证据链 | 优化是否真进指令 |
| 13 | 有冠军 + 需配对复测 | `paired` | 同口径 | 只在证据不足时 |
| 14 | 有冠军 + 缺 claim | `claim` | FLOW ⑦ 审计 | 五项 |
| 15 | claim 过 + 未晋升 | `promote` | FLOW ⑧ 演进 | **新增硬门**（见 A2） |
| 16 | 有冠军 + 缺交付物 | `deliver` | FLOW ⑩ 交付 | bench_std + report 并列 |

---

## 三条判定原则（写进代码注释）

**① 前置校验先于主路径**
卡骨架、roofline 可信度、预算临界、收尾条件——全部排在 `implement/ab_test` 之前。
理由：这些不满足时，跑出来的数是废的。

**② 收尾要三分支，不能只看一个信号**

```
队列空 + 无冠军：
  无记录/无交付  → direction
  有记录、knowledge 空 → sediment
  有记录、knowledge 有 → stop
```

只看"knowledge 空"会让新卡去沉淀空文件（这是 direction 回归的成因）。

**③ 异常路径不许静默跳过**

坏候选被 `premise_hard_problems` 剔除后，不能直接当"队列空"去出题。
要么 `fix`（可修），要么 `stop`（不可修）——必须有一个显式出口。

---

## 与现有实现的差异（DSH 填）

| # | 表要求 | 当前实现 | 差异 |
|---|---|---|---|
| 3 | 预算临界收尾 | `_queue_empty` 在前 + `or True` | ❌ A 条件未生效 |
| 5-7 | 三分支 | 只看 knowledge 空 | ⚠️ 已修 direction，需复核 |
| 8 | 全坏 + 可修 → fix | `premise_hard_problems` 先剔 | ⚠️ 两套判据需合一 |
| 15 | promote 硬门 | 无 | ❌ 未实现 |

---

## 候选统计口径（B1 · 2026-12-04）

> 这条判据**不是** plan_next 的状态→action，而是「哪些候选计入优化统计」。
> 单列在这里，是因为它决定 80% baseline 那个数字的分母。

| 类别 | 判据（机器可读） | 计入「优化候选」 |
|---|---|---|
| 校准/基线 | `purpose: calibration` 或 `direction: baseline` 或 `action_class: baseline` | **否**（必须显式写 `counts_as_optimization: false`）|
| 优化候选 | 以上三条都不成立 | **是**（必须 `source: method_options` + `trigger_metric` + `trigger_reading.status: measured`）|

**三条不可放宽的理由**

1. `trigger_reading.status: uncollected` 不等于「指标为 0」。
   `method_options._trigger_hit` 对未采到的指标返回 `False` 并注明
   「不是命中，只是不知道」；把它折成 0 就是以推断代替记录（硬约束 1）。
2. 建卡阶段**没有 PMC**（还没跑过任何 kernel），所以 bootstrap 只能产
   calibration；它必须显式标 `counts_as_optimization: false`，
   否则统计分母会把「只取基线」算成「有方向但没优化」。
3. 方法 id（`method_registry.json` 的 31 条）与方向 id（`surfaces.yaml` 的 17 条）
   之间**没有映射表**（全仓 grep 方法 id 在两张 surfaces 表命中 0）。
   在补上映射之前，「候选来自 method_options」无法落到 `candidates.yaml` 的
   `direction` 字段上 —— 这是 B1 的结构性阻塞，不是 bootstrap 的疏漏。

实现：`scripts/op_bootstrap.py::optimization_candidate_problems`（唯一判据）。

---

## 一个概念只允许一个判据（必须收敛）

| 概念 | 现在有几套 | 收敛到 |
|---|---|---|
| 候选"能不能跑" | `premise_hard_problems` + `preflight` | 一个 `candidate_blockers(card, c)`，返回 `{hard: [...], soft: [...]}` |
| 阶段（stage/phase） | `ctx.derive_phase` + `loop.py:3001` 三行推导 | 只保留 `derive_phase`，loop 读它的结果 |
| 基准（base） | `base.json.ms` + `knowledge.best_known` | `task_baseline` 与 `current_champion` 两个字段分开 |
| 工具描述 | `CLAUDE.md` 表 + `status` 工具行 + MCP docstring | MCP docstring 为源，其余两处渲染自它 |

---

*本表由 WB 起草，DSH 按"与现有实现的差异"逐行校对并填列后再动手。*
