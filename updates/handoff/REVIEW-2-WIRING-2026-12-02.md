# REVIEW-2 · 盘点后的真实诊断：我们不是缺工具，是缺接线

> 2026-12-02。读完 opt 全文 + hygon SKILL.md 全文后，我做了一次完整盘点。
> **结论推翻了我之前的判断：我列的"缺口"里有一大半是错的——工具早就有，只是没接进入口。**

---

## 0. 最重要的发现

| 工具 | 存在吗 | `loop.py` 引用次数 | `next`/`status` 提到吗 |
|---|---|---|---|
| `measure_mode.py`（测量模式单一真源）| ✅ | **37 次** | — |
| `check_means.py`（手工候选必须先写清算理）| ✅ | **0 次** | ❌ |
| `check_expect.py`（候选 expect 必须是数值）| ✅ | **0 次** | ❌ |
| `check_diagnosis.py`（诊断必须带「假设→判定」四字段）| ✅ | **0 次** | ❌ |
| `design_space.py`（枚举配置并预测哪个好）| ✅ | **0 次** | ❌ |
| `check_closed_loop.py`（闭环四查）| ✅ | **0 次** | ❌ |
| `scripts/ablate.py` + `engine/ablate.py`（消融归因）| ✅ | 部分 | ❌ |
| `scripts/explore.py` + `signals.py` + `propose.py`（从信号出题）| ✅ | ✅ | ✅ |

**→ 引擎有 24 个 engine 模块 + 20+ 个 scripts，但 agent 的入口（`status`/`next`）只暴露了很小一部分。**

### 这解释了两件事

1. **C 臂为什么跑完 `status` 就走了**：它看到的是「共记录 0 条 / 待做 7」，**看不到**
   「你该先用 `check_means` 写清算理、用 `design_space` 枚举配置、用 `ablate` 做归因」。
2. **opt 为什么手写 7 个脚本**：它根本不知道这些检查器存在。

**这才是"引擎参与度 0"的真正根因——不是能力不足，是能力不可见。**

---

## 1. 由此修正的三件事

### 1.1 T-C 的 scope 大幅缩小

我原来让 `selfdev-c` 从零建 4 个模块。实际盘点：

| 原计划 | 实际 | 修正 |
|---|---|---|
| 建 `engine/ablate.py` | **已存在**（11665 B，11-28，含 preflight/prompt/tags/build_spec/run_ablation）| **不要重建**，只补 3 条纪律 |
| 建 explore | **已有 `scripts/explore.py` + `signals.py` + `propose.py`** | 不重建，**另建 `branches.py`** 做 K 分支 |
| 建 paired | **真缺**（grep 只在 smoke_e2e 出现）| 保留 |
| 建 isa-check | 部分有（`isa_probe.py` + `isa-census.md`）| 先盘点再决定，可能只需补 dccobjdump 路径 |
| candidates 的 methods 段 | **schema 已支持**（`load_methods` 读 `candidates.yaml` 的 `methods:`）| 只是没有卡用，**补数据不是补代码** |

**真缺的只有两个：`branches.py`（K 分支）+ `paired.py`（4 轮 ABBA）。**

### 1.2 最该做的不是"建工具"，是"接线"

新增一个 T-F 任务（优先级最高，比 T-C 还高）：

> **把已有工具接进 `next` / `status` / `run` 的输出。**
>
> 1. `status` 增加「可用工具」段：列出当前场景该用的检查器 + 一条可复制命令
> 2. `run` 前置校验接入 `check_means`（手工候选必须写清算理）/ `check_expect`（expect 必须数值化）
> 3. `next` 的 why 里带上"为什么不用某个工具"（如：无候选 → 用 `design_space` 枚举）
> 4. `check_diagnosis` 接进 `claim`（诊断四字段不齐 → claim 不给 PASS）

**验收**：`status` 的输出里，一个从没见过这套引擎的 agent 能直接看到
「先用什么 → 再用什么 → 为什么」。

### 1.3 我的"缺口清单"降级

| 我之前说的缺口 | 实际 |
|---|---|
| "lack ablate" | ❌ 错，已有 |
| "lack methods schema" | ❌ 错，`load_methods` 早支持 |
| "lack cost_account" | ⚠️ 半错——`check_means.py` 已有"手工候选必须先写清算理"，只是没接进 `run` |
| "lack expect 校验" | ❌ 错，`check_expect.py` 已有"expect 必须是数值" |
| "lack analysis 五段式" | ⚠️ 半错——`check_diagnosis.py` 已有"假设→判定四字段" |
| "lack explore" | ❌ 错，`scripts/explore.py` 已有（但语义是"出题"不是"试实现"）|
| "lack 4 轮 paired" | ✅ 对，真缺 |
| "lack branch explore" | ✅ 对，真缺 |
| "lap layer 字段" | ✅ 对，真缺 |
| "lack registry" | ✅ 对，真缺 |

---

## 2. 仍然成立的真实缺口（按优先级）

| P | 缺口 | 为什么真缺 |
|---|---|---|
| **P0** | **工具不可见**（`next`/`status` 不暴露）| 这是 C 臂/opt 绕开引擎的直接原因 |
| **P0** | tile「全平」被当成硬结论 | 会导致跳过结构改造（我写错的）|
| **P0** | `explore` 无 tune/structure 两模式 | 做不了 grid 重排 |
| **P0** | 无 `diagnose` 决策门 | 分析层的 `layer` 算了没人用 |
| P1 | 无 4 轮 ABBA paired | 测准能力弱于 hygon |
| P1 | 无 K 分支 branch explore | agent 一次只能试一个实现 |
| P1 | 无 `layer` / `ceiling` 字段 | 无法量化"为什么只能跑 89.7 TF" |
| P1 | 无 implementations registry | 不知道去哪学 |
| P1 | 四种起点角色不分 | oracle 可能被 best 替换 |
| P2 | 五元组缺 compiler/lib_commit/wave_width | 复现性 |
| P2 | 无三状态（unconfirmed/not_improved/unverified）| 结论粒度粗 |

---

## 3. 对执行计划的影响

### T-C 缩减
- **只建 2 个新模块**：`branches.py`、`paired.py`
- **不碰** `engine/ablate.py` / `scripts/ablate.py` / `scripts/explore.py`
- 补 `explore --mode tune|structure` 在 branch 层实现（不动 `scripts/explore.py`）
- 加 `diagnose` 决策门

### 新增 T-F（优先于 T-C）
**接线**：`status` 暴露工具清单、`run` 前置校验接 `check_means`/`check_expect`、
`claim` 接 `check_diagnosis`。

### T-A / T-B 不变（仍然真缺）

---

## 4. 一句话

> **我们花了半天设计"要建什么"，最后一盘点发现最该做的是"把已有的接上"。**
>
> 引擎的模块数量不缺（24 个 engine 模块 + 20+ scripts），
> 缺的是**一条从 `status` 出发、能走完全程的路**。

这条也解释了 ROADMAP 的 `CLOSED` 为什么一直是 0：
不是没能力，是 **agent 看不见能力在哪**。
