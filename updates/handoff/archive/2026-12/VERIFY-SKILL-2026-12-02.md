# VERIFY-SKILL · Skill 为什么没被调用：三层原因与修复验证

> 2026-12-02。业主问「是不是 CLAUDE.md 都写的有问题，导致没有进入引擎」。
> **是，但不止一层。** 三层原因逐层排查，每层都有实验证据。

---

## 0. 结论（一句话）

| 层 | 原因 | 是否关键约束 | 证据 |
|---|---|---|---|
| 1 | `ALLOWED_TOOLS` 没有 `Skill` | ❌ 不是（加了没用）| 加了之后仍 0 次 |
| 2 | **4 个 `SKILL.md` 的 `name` ≠ 目录名 → 被静默丢弃**（含本题的卡）| 🟡 必要（否则无可加载的 skill）| 列表 21→31 |
| 3 | **`CLAUDE.md` 把「赶紧出数」列为第一优先级，且明说「引擎不规定步骤」** | ✅ **关键约束** | 改完第 1 秒就加载 skill |

**→ 前两层是"没有可加载的"，第三层是"不想加载"。修第三层才真正生效。**

---

## 1. 第 1 层：`ALLOWED_TOOLS` 没有 Skill（不是关键约束）

### 我最初的判断
`launch.py:67` 的 `ALLOWED_TOOLS = (Bash, Read, Write, Edit, Glob, Grep, TodoWrite)`，
而 `CLAUDE.md:55` 教 agent「用 `Skill` 工具加载 skill」。

历史 8 个 C 臂会话 ~550 次工具调用，`Skill` = 0。

### 我判断错了
加上 `"Skill"` 之后，**仍然 0 次**。

### 为什么判错
`Skill` 不在 `--allowedTools` 里**并不妨碍它可用** —— skill 列表是通过
system-reminder 每轮注入的，与 `--allowedTools` 无关。实测确认系统提示里有：

> 「The following skills are available for use with the Skill tool: …」
> Skill 工具 schema 也在：`{"skill": {"description": "The name of a skill from the available-skills list"}}`

**→ 这一层改了也无害，但它不是瓶颈。**

---

## 2. 第 2 层：`name` ≠ 目录名 → skill 被静默丢弃（必要但不够）

### 发现方法
把臂里的 25 个 `op-*` 目录与 agent 实际收到的 skill 列表逐条比对：

| | 数量 | 在 agent 的列表里 |
|---|---|---|
| `name` == 目录名 | 21 | **全部 21 个都在** |
| `name` != 目录名 | 4 | **全部 4 个都不在** |

**完美相关。**

被静默丢弃的 4 个：

| 目录 | declared name |
|---|---|
| `op-moe-layer-l1` | `moe-layer-l1` ← **本题的卡** |
| `op-gated-add` | `gated-add` |
| `op-silu-mul` | `silu-mul` |
| `op-moe-gating-curated` | `op-moe-gating-softmax-topk` |

**Claude Code 不报错、不警告，只是不出现。**

根因来源：`op_bootstrap.py` 生成 `name` 时去掉了 `op-` 前缀，
所以**所有 bootstrap 生成的卡都有这个病**。

### 修复
1. 4 个 `SKILL.md` 的 `name` 改成与目录名一致
2. 新建 `scripts/check_skill_names.py`（进 CI 防回归，排除仓库根的包级 SKILL.md）

### 验证
重跑后 skill 列表 **21 → 31**，`ops:op-moe-layer-l1` 已出现 ✓

**但仍然 0 次调用。** → 说明还有第三层。

---

## 3. 第 3 层：CLAUDE.md 写反了（关键约束）

### 实验设计
Skill 已可用（31 个含本卡）、Hook 已挂、白名单已含 Skill。
跑 C 臂 budget 900s，只观察一件事：**它会不会加载 skill**。

### 结果
43 次工具调用：`Bash 38 / Read 5`，**`Skill` = 0**。

**但 agent 确实进了引擎** —— 它跑了 `loop.py run impl-a`，
靠 `cat` 读源码理解流程（读了 `selfdev precheck`、`cost_account`、`measure_mode`）。

### 6 处设计缺陷（原文对照）

| # | 原文 | 问题 |
|---|---|---|
| 1 | `## 第一优先级：显式时间盒内产出 results/bench_std.json`<br>`你只有一次机会。` | **把"赶紧出数"放在最前**，agent 不会花 30 秒加载 skill |
| 2 | `用 Skill 工具加载 skill，参数格式 ops:<名字>。` | 只有一句，**没说是哪个 skill、没说为什么、没说这是第一步** |
| 3 | `允许（也只允许这些）：看 op-atlas/INDEX.md` | 暗示用 Bash 读文件就够了 |
| 4 | `怎么迭代你自己决定 —— 建基准、读源码、换实现都行，引擎不规定步骤` | **明确鼓励绕过 skill** |
| 5 | `卡住了就问引擎（它只是参考，不是命令）` | 引擎被降格为"参考" |
| 6 | 全文 | 没有产物链概念 |

### 核心矛盾

> 设计文档说：Skill 是**按需查阅的专家操作手册，先加载**。
> 我们的 CLAUDE.md 说：**「怎么迭代你自己决定」「引擎不规定步骤」**。
>
> **两句话直接冲突。**

### 修复

CLAUDE.md 重写（5490 → 2570 字符，短 53%）：

| 新内容 | 作用 |
|---|---|
| **第 0 步（必做）：`Skill(skill="ops:op-optimize")`** + 指名卡的 skill | 把加载放在第一位 |
| 一句"为什么必须"：不加载要花 10 分钟 cat 源码，还漏六道门 | 给理由 |
| **「引擎是唯一的测量入口（不是参考）」** + Hook 硬阻断说明 | 引擎升格为权威 |
| **产物链图**：roofline → candidates → impl → runs/loop → claim → base → knowledge | 每步输出是下一步输入 |
| 三种记账方式（引擎跑 / record / advance）| 给行动路径 |
| 删掉「怎么迭代你自己决定」「引擎不规定步骤」「它只是参考」 | 消除矛盾 |

### 验证（决定性）

| | 修改前 | 修改后 |
|---|---|---|
| 工具调用总数 | 43（跑到 7 分钟）| 22（只跑了 90 秒）|
| **`Skill` 调用** | **0** | **2** |
| 调用时刻 | — | **第 1 秒** |
| 调了哪些 | — | `ops:op-optimize`（09:38:22）<br>`ops:op-moe-layer-l1`（09:38:26）|

**→ 这就是答案：改一行 CLAUDE.md，比再写 10 个 skill 有用。**

---

## 4. 三层原因的关系

```
ALLOWED_TOOLS 缺 Skill   → 改了没用（Skill 本来可通过 system-reminder 注入）
        ↓
skill name 不匹配        → 4 个被静默丢弃，含本题的卡（必要修复）
        ↓
CLAUDE.md 写反了         → agent 有 skill 也不想加载（关键约束）
```

**只有三层全修，Skill 才会被真正调用。**

---

## 5. 遗留观察

加载 skill 之后，agent 仍然花了不少调用在 `cat` 读引擎源码上
（11 次 `loop.py` 相关，其中多次是 `sed -n` / `grep -n` 读实现）。

**下一步可以做的**：
- `SKILL.md` 里明确写「不要读 `loop.py` 源码，用 `loop.py status`/`next` 拿命令」
- 或者把引擎的关键行为做成 `loop.py explain <子命令>`，让 agent 查文档而不是读源码

---

## 6. 本轮提交

| 提交 | 内容 |
|---|---|
| `5c7a8a8`（opbench）| ALLOWED_TOOLS 加 Skill + 挂 PreToolUse hook |
| `eee1256`（opbench）| **CLAUDE.md 重写：第 0 步加载 skill** |
| `4792e4e` | `hooks/gate_check.py` |
| `59cd968` | 4 个 SKILL.md name 修复 + `check_skill_names.py` |
| `dd2d7fa` | L0/L1/L2 分层测试 100 用例 + `docs/judgment/TESTING.md` |
| `3eb4ec3` | `docs/architecture/SKILL-DESIGN.md` |
