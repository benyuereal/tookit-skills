# ARCHITECTURE-SUMMARY · 我们的项目架构 vs 三层分离方案

> 2026-12-02。业主给了一份《算子优化 Skill + 测试验证方案》，核心是
> **三层分离（Skill 聪明地做 / 脚本可信地做 / Hook 必须做）+ L0-L3 测试分层**。
> 本文把我们的架构逐层对上去，说清哪里已经有、哪里缺、本轮补了什么。

---

## 0. 一句话对照

| 方案的层 | 我们对应什么 | 状态 |
|---|---|---|
| **Skill（聪明地做）** | 168 个 `SKILL.md` + `op-optimize` 六步循环 + `CLAUDE.md` | ⚠️ **写了但从没被加载过**（根因：`Skill` 工具没注册）|
| **脚本（可信地做）** | `engine/loop.py`（4400 行，六道门）+ 70 个 `scripts/` | ✅ **全项目最扎实的一层** |
| **Hook（必须做）** | — | ❌ **完全没有**（本轮新建）|
| **L0 测试** | 176 个 pytest | ✅ 有，但没分层、缺"必须能红"的负例 |
| **L1 Hook 单测** | — | ❌ 新做 |
| **L2 装配验证** | — | ❌ 新做 |
| **L3 Eval** | 三臂跑批（A/C/D）| ✅ 有，是**付费层** |

---

## 1. 第一层：Skill —— 我们写了 168 个，但一个都没被加载过

### 设计方案的要点
- `description` 是唯一预加载内容，必须写用户**口语化触发短语**
- 正文用**编号步骤 + 具名产物链**（Step 1→8，每步输出是下一步输入）

### 我们的对应
- `Plugins/ops/skills/op-optimize/SKILL.md`：六步循环（定口径 → 复现基线 → 定位瓶颈 → 列候选 → 单实验 → 记账）
- 168 个 SKILL.md（每张卡一个 + 每个 op-* skill 一个）
- `CLAUDE.md`：唯一入口 + 三条硬规矩 + 判定表

### ⚠️ 致命问题：**从来没被加载过**

| 证据 | 值 |
|---|---|
| `ALLOWED_TOOLS` | `Bash, Read, Write, Edit, Glob, Grep, TodoWrite` |
| 里面有 `Skill` 吗 | **没有** |
| `CLAUDE.md:55` 教它用什么 | 「用 `Skill` 工具加载 skill，参数格式 `ops:<名字>`」|
| 8 个 C 臂会话工具调用 | Bash **131/101/72/70/46/43/19/12** |
| **`Skill` 调用次数** | **0 / 约 550** |
| 系统提示列出 skill 吗 | **没有** |

**→ 我们在教 agent 用一个它没有的工具。**

**推论（重要）**：历史上所有 C 臂数据，测的都是「挂着插件但用不上插件的 C 臂」，
等价于 **A 臂（裸 CC）+ 一份 6 KB 提示词**。

**本轮已修**：`ALLOWED_TOOLS` 加 `Skill`（`5c7a8a8`）。

---

## 2. 第二层：脚本 —— 我们的强项，比方案更厚

### 设计方案只有 4 个脚本
| 方案脚本 | 职责 |
|---|---|
| `measure_peak.py` | 实测硬件峰值 |
| `verify.py` | 正确性对拍，失败非零退出 |
| `benchmark.py` | warmup + median/MAD + 配对裁决 |
| `gate_check.py` | 供 Hook 调用的前置检查 |

### 我们的对应（远超 4 个）

| 方案职责 | 我们的实现 | 强化程度 |
|---|---|---|
| `measure_peak` | `probe_stream.py`（带宽四档）、`probe_pattern.py`、`op-roofline/constants.yaml`（带实测来源）| 更细（读写比分档）|
| `verify` | `bench/acc_probe.py` + `scripts/opverify.py` + `judge.py`（fail-closed）+ 五元组 `caliber` | 更强（判据单一实现）|
| `benchmark` | `bench/ab.py`（同进程 A/B）+ `judge.py`（3×MAD）+ `engine/paired.py`（四轮 ABBA）| 更强 |
| `gate_check` | **`engine/loop.py` 的六道门** + `guard.py` + 本轮新增的 `hooks/gate_check.py` | 更强（六道 vs 一道）|

**我们第二层不但有，还多出一整套**：账本（`runs/loop/*.jsonl`）、五元组（`caliber.py`）、
地板（`floor.py`）、归因（`ablate.py`）、ISA（`isa_probe.py`）。

### 但有一个结构差异

方案里脚本**直接产出 JSON**（`peak.json`/`baseline.json`/`benchmark_n.json`）。
我们的脚本产出**账本记录**（`runs/loop/*.jsonl`），再由 `write_bench_std` 落交付物。

- 方案的做法更简单直白
- 我们的做法多了一层账本，好处是**可追溯**（每条记录带五元组），坏处是**链更长**

**结论：这一层不用改，我们的更强。** 需要补的是**给每个脚本统一 `--json` 输出契约**（部分已有）。

---

## 3. 第三层：Hook —— 我们完全没有（本轮新建）

### 设计方案的做法
`PreToolUse` hook 拦 `benchmark.py`，前置检查不通过则 exit 2。

### 我们原来
`settings.local.json` 只有 `{"enabledPlugins": {...}}`，**没有任何 hook**。

后果：`loop.py` 的六道门只在 **loop.py 内部**生效。agent 完全可以：
- 直接 `python3 bench/ab.py` 绕过全部六道门
- 不做 roofline 就直接写实现跑数

**（这正是 opt 子 agent 做的事：手写 7 个脚本、引擎参与度 0。）**

### 本轮新建 `Plugins/ops/hooks/gate_check.py`

守两条：

| 规矩 | 拦什么 | 为什么 |
|---|---|---|
| 1 | 直接调 `bench/ab.py` / `acc_probe.py` | 测量、判定、记账必须由引擎做；直接跑的数没有五元组、不可 claim |
| 2 | 优化类实验前没做 roofline | 分析必须在前；`direction=baseline` 豁免（首轮无实测数）|

协议：stdin 收 Claude Code 事件 JSON，**exit 0 放行 / exit 2 阻断**。

**冒烟验证**（已通）：
```
直接跑 bench/ab.py     → exit 2 ✓
loop.py run baseline-ref → exit 0 ✓（豁免）
空事件                 → exit 0 ✓
stage_files(tmpdir) 生成 settings，hooks 段正确、路径存在 ✓
```

---

## 4. 测试分层：方案的四层 vs 我们

### 设计方案

| 层 | 测什么 | 调模型 | 成本 |
|---|---|---|---|
| **L0** | 脚本输入输出与退出码 | 否 | 免费毫秒级 |
| **L1** | Hook 对给定事件阻断/放行 | 否 | 免费毫秒级 |
| **L2** | Hook 是否装配进插件并触发；产物链顺序 | 否（scripted mock）| 免费无 API key |
| **L3** | 真实 Claude 是否按 Skill 走完流程 | 是 | 付费 |

**核心口诀**：「**如果这个问题不需要 Claude 开口就能回答，就不要让 Claude 开口。**」

### 我们的现状

| 层 | 状态 | 缺口 |
|---|---|---|
| L0 | ✅ 176 个 pytest | 没分层；**缺"已知错误 fixture 必须被拒"的负例** |
| L1 | ❌ | 原来没 hook 所以没有 |
| L2 | ❌ | 没有装配验证 |
| L3 | ✅ 三臂跑批 | 是付费层，等价 |

**本轮新增**（两个子 agent 在做）：
- `hooks/test_gate_check.py`（L0）
- `hooks/test_hook_protocol.py`（L1）
- `hooks/test_hook_assembly.py`（L2）
- `tests/test_workflow_chain.py`（**流程测试**：产物链顺序）
- `docs/judgment/TESTING.md`（四层说明 + CI 顺序）

---

## 5. 我们比方案多出来的东西（方案没提但很值钱）

| 我们有的 | 方案没有 | 价值 |
|---|---|---|
| **账本 `runs/loop/*.jsonl`** | 只有零散 JSON | 可追溯、append-only、可 claim |
| **五元组 `caliber`** | 无 | 决定"两个数能不能比" |
| **知识/证据分离** `knowledge/` vs `runs/` | 无 | 跨轮复用但不污染证据 |
| **污染门 4 道** | 无 | 三臂公平性 |
| **迭代下限门** | 无 | 防"少迭代当更快" |
| **`ablate` 归因** | 提了但没实现细节 | 知道哪个改动真有用 |
| **`floor.py` 地板** | 提了 roofline 但无实现 | "还能优化多少"只有一个数 |

**→ 我们的第二层（脚本/引擎）比方案成熟得多。缺的是第一层（Skill 可用性）和第三层（Hook）。**

---

## 6. 本轮已落地 / 待落地

### ✅ 已落地（今天）

| 项 | 提交 | 验证 |
|---|---|---|
| `Skill` 加进 `ALLOWED_TOOLS` | `5c7a8a8` | 源码确认 |
| `hooks/gate_check.py` | `4792e4e` | 三种事件冒烟通 |
| `settings.local.json` 挂 PreToolUse | `5c7a8a8` | `stage_files` 生成验证 |
| 架构图 `docs/architecture/ARCHITECTURE.md`（490 行）| `af8bd67` | — |
| 流程图 `docs/architecture/FLOW.md`（4 张）| `fd11966` | — |
| coordinator 设计 `docs/architecture/ARCH-COORDINATOR.md` | `4f32c56` | — |
| agent 驱动分析 `ANALYSIS-AGENT-DRIVER` | `5d65a0c` | — |

### 🟡 进行中（两个子 agent）

- L0/L1/L2 测试 + `docs/judgment/TESTING.md`
- 流程测试 `test_workflow_chain.py`

### ⏸ 待定（需拍板）

| 项 | 为什么等 |
|---|---|
| **三臂重跑**（验证 Skill 真能用）| 改实验条件，必须三臂一起 |
| `loop.py do`（彻底收口）| 等 12 类 task_type 扩完 |
| `nextstep.py` 扩 12 类 | 设计已定（`ARCH-COORDINATOR.md`），未实施 |

---

## 7. 下一步的关键验证（这是本轮真正的验收）

**不是"优化了多少"，而是**：

> 加上 `Skill` 之后，C 臂会不会**真的加载 skill**？
> Hook 挂上之后，C 臂会不会**真的被拦住**（不绕过 loop.py 跑 bench）？

验证方法：
1. **单臂验证**（1 次跑，20 分钟）：C 臂 + `Skill` + hook → 看 transcript 里有没有 `Skill` 调用
2. 如果 Skill 调用了 → 三臂重跑（改实验条件后必须一起跑）
3. 如果还是 0 次 → 说明插件加载有别的问题（`--plugin-dir` 与 marketplace enable 的配合），继续查

**这一步不做，后面所有优化效果的对比都没有意义**——因为 C 臂可能从来没用过 skills。
