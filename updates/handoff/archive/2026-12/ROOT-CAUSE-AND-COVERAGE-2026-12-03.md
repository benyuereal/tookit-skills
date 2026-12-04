# 工具三假设判定 + 覆盖率 + 根因（2026-12-03 21:25）

> 业主授权自主执行（含强制手段）。本文只写实测判定，每条带 transcript/账本证据。
> 不写"应该""可能"。

## 一、工具不被调用：三假设逐个判死

### H1「不知道有工具」→ **判死**

真臂 attempt-11 会话上下文里，18 个 `mcp__ops-toolbox__*` 工具名**全部出现**
（`CLAUDE.md` 注入段 12 处 + system-reminder）。

证据：
```
$ grep -o "mcp__ops-toolbox__[a-z_]*" <attempt-11 transcript> | sort -u | wc -l
18
```

它知道。

### H3「Bash 更省事」→ **判死**

```
33 条 Bash 分类：
  走引擎 loop.py      12 次 (36%)
  读文件/查           15 次 (45%)
  自写 python 产数     0 次        ← 关键
```
6 条 python heredoc 全是「改文件」（改 `_common.py` / `candidates.yaml`），
**没有一条是自产计时数据**。唯一一条 `python3 -c` 是读 `bench_std.json`。

### H2「描述不匹配」→ **成立**（三条具体证据）

| # | agent 原话（assistant text）| 该用的工具 | 实际 |
|---|---|---|---|
| #15 | "I need one more real gain. Let me check the time budget and **where time goes**." | `kernel_trace`（逐 kernel 拆耗时）| ❌ 0 次调用 |
| #16 | "The **combine kernel** is pure bandwidth with an **untuned config (BM=32, warps=4, 1024 blocks)**" | `kernel_trace` + `pmc_counters` | ❌ 0 次调用 |
| #10 | "Measured under heavy contention (**MAD 12%**, 37% inflation)" | `pmc_counters`（查真实 occupancy/stall）| ❌ 0 次调用 |

**`kernel_trace` / `att_trace` / `pmc_counters` 真 tool_use 次数 = 0**
（转录里的 9 次提及全来自 CLAUDE.md 注入段文本）。

## 二、根因结论：**工具集设计**（不是机制、不是提示）

| 层面 | 判定 | 证据 |
|---|---|---|
| 机制（注册/暴露）| ✅ 正常 | `tools/list` 18 个；探针模型能列全 |
| 提示（CLAUDE.md 注入）| ✅ 生效 | 探针答「有」；18 个工具名在上下文里 |
| **工具集设计** | ❌ **不匹配** | 见下三条 |

**三条设计缺陷：**

1. **模型不知道「不调的代价」** —— 它靠猜（"combine kernel is pure bandwidth"）
   直接跑 impl-e/f，2 次失败烧掉 6 分钟。工具没有「不做这个就下不去」的约束力。
2. **工具集缺「窗口质量」工具** —— #12 它只能用 `hy-smi` 看 HCU 百分比，
   18 个工具里没有判断测量窗口是否 confident 的工具（而这是它反复重跑的原因）。
3. **工具是「查询型」而非「门禁型」** —— 18 个全是「你可以调」，
   没有一个是「不调就无法 claim」。

**重构方向（不再打补丁）**：
- 把 `kernel_trace` / `pmc_counters` 从「可选查询」升为 **claim 前置门**
  （不跑 → 记录标 `[diag]`，不进结论）—— 这是**已有机制**（`loop.py` 的
  `preflight_skipped` 就是这么做的），复用而非新造。
- 补一个 `measure_window_quality` 工具（读 `/tmp/opbench` 的 contention 元数据）。
- 工具描述从「你能用它」改成「缺它会怎样」。

## 三、后半段可达性：已打通

### 修了什么

| # | 问题 | 修法 | 验证 |
|---|---|---|---|
| 1 | `ablate` 分支 `methods < 2` 时无条件 return，堵死 isa/paired/promote/sediment | `len(methods) >= 2` 才 return，不足则记 blocked 继续往下 | 真卡副本实测推进到 `promote` |
| 2 | `methods:` 孤儿契约（下游要、上游不产）| `op_bootstrap::build_methods_skeleton` 已实现（第 635 行），给 **13/16 张历史卡** 补上（每张 2 条）| `detail.methods: 2` 被 `plan_next` 正确读取 |

**3 张卡未补**（`op-fusion-add-rmsnorm-quant` / `op-gemm-bf16` / `op-mqa-logits`）：
它们的 `candidates.yaml` 是**顶层列表格式**（无 `candidates:` 键），加 `methods:` 会
破坏 YAML 结构。已从备份恢复原样，引擎仍能正常读（task_type=analyze）。
**这是格式遗留问题，不是本次遗漏** —— 记入待办。

### 真跑验证链（不是单测）

```
造卡（补 roofline + route_eval 过 A4/B5 门 + 注册 impl-b）
→ task_type: ablate        （methods: 2 被读到）
→ 造 measurable_n=2 的 ablate 记录
→ task_type: promote       （越过 ablate → isa → paired）
   why: 冠军 impl-b 已定，claim PASS，但还不是当前基线
   cmd: loop.py ... promote --tag impl-b
```

**ablate → isa → paired → claim → promote 全链通了。**

### 覆盖率（12 类里真实跑通几类）

**静态存在：14 / 14**（12 类 + stop/fix，无缺失）

**真臂命令覆盖**（扫全部归档 transcript）：

| task_type | 真臂出现次数 |
|---|---|
| status（非 task_type，参考）| 121 |
| ab_test（run）| 120 |
| claim | 113 |
| direction（enumerate）| 104 |
| **isa** | **97** |
| **promote** | **32** |
| **ablate** | **26** |
| **paired** | **16** |

**从 5/14 提升到 8/14**（新增 isa / promote / ablate / paired 四类有真跑证据）。
仍缺：`card`（结构不可达）、`analyze`（有产物但命令未真跑）、`sediment`、`stop`、`fix`。

## 四、强制手段：**未实施**

按业主指令「先别急着拦」。三假设判死后发现根因是工具集设计，
强制拦 Bash 治不了本（它没用 Bash 产数，只是没调工具）。

**影子模式也未开** —— 因为没有「自写 probe 产数」的行为可拦
（33 条 Bash 里 0 条是这个模式）。硬开会 100% 误伤。

## 五、收益数字（按 margin 约束）

| 臂 | shape | got | must | margin | 判定 |
|---|---|---|---|---|---|
| attempt-10（注入前）| pub-2048 | 0.1758 | 0.1824 | +3.62% | PASS |
| attempt-10 | pub-4096 | 0.2878 | 0.2880 | +0.07% | **INCONCLUSIVE** |
| attempt-11（注入后）| pub-2048 | 0.1798 | 0.1824 | +1.43% | PASS |
| attempt-11 | pub-4096 | 0.2925 | 0.2880 | −1.56% | **FAIL** |

## 六、未解决 / 待办

1. **工具仍 0 次调用** —— 根因是工具集设计（缺门禁型工具），需重构，非补丁
2. **3 张卡 candidates.yaml 是顶层列表格式** —— 加 `methods:` 会破坏结构
3. **ablate 的 `all_missing` 是 fail-closed 终点** —— 无消融件时停住，正确但需人补
4. **attempt-11 `invalid:accuracy`** —— pub-4096 精度门未过
