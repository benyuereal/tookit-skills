# ANALYSIS · agent 驱动与工具注册：我们缺的是哪一层

> 2026-12-02。回答业主：「pydantic-ai 那样的 agent 驱动我们现在具备吗？
> 在 Claude 里是不是就不需要它了？」

---

## 0. 结论先行

| 问题 | 回答 |
|---|---|
| 需要再做一个 agent 驱动吗 | **不需要**。Claude Code 本身就是那个驱动 |
| 那我们还缺什么 | **工具注册层**。而且不是"没做"，是**做了但把开关关了** |
| "带 prompt 转发给子 agent"需要吗 | **不需要**，因为我们只有一个 agent |
| 最严重的问题 | **168 个 skill，历史 550 次工具调用里 0 次用到 `Skill`** |

---

## 1. pydantic-ai 那个驱动做了四件事，逐件对到 Claude Code

你之前用 pydantic-ai 做的 agent，核心是四个能力：

| # | pydantic-ai 的职责 | 在 Claude Code 里谁做 | 我们有吗 |
|---|---|---|---|
| ① | **模型 / 端点配置**（base_url、api_key、model） | harness 注入 `ANTHROPIC_BASE_URL` / `ANTHROPIC_AUTH_TOKEN` | ✅ 有（今天还修了 env 权限 bug）|
| ② | **多轮工具调用循环**（调模型 → 选工具 → 执行 → 观察 → 再调） | **Claude Code 本身** | ✅ **它就是那个驱动** |
| ③ | **工具注册 + schema**（让模型知道有哪些工具、参数是什么） | **`Skill` 工具 + 插件机制** | ❌ **被关掉了** |
| ④ | **任务路由 / 转发到子 agent** | `nextstep.py` / `toolbox.py` | 🟡 在建 |

**② 不需要再造**——再造一个 pydantic-ai 包在外面，等于给 Claude Code 又套一层 agent loop，纯重复。

**③ 我们完全没有，而且有硬证据。**

---

## 2. 硬证据：168 个 skill，0 次调用

### 事实链

| 项 | 值 | 出处 |
|---|---|---|
| 插件里 `SKILL.md` 数量 | **168** | `find Plugins -name SKILL.md` |
| harness 的工具白名单 | `Bash, Read, Write, Edit, Glob, Grep, TodoWrite` | `launch.py:67` |
| **白名单里有 `Skill` 吗** | **没有** | 同上 |
| CLAUDE.md 教它用什么 | 「用 `Skill` 工具加载 skill，参数格式 `ops:<名字>`」| `arms/c.py:55` |
| 8 个 C 臂会话的工具调用分布 | Bash 131 / 101 / 72 / 70 / 46 / 43 / 19 / 12 | 归档 transcript 逐个统计 |
| **其中 `Skill` 调用次数** | **0 / 约 550** | 同上 |
| 系统提示里列出 skill 吗 | **没有**（首条长消息 2825 字符，不含 skill/ops: 字样）| transcript |

### 这意味着什么

> **我们在教 agent 用一个它没有的工具。**
>
> 168 个 SKILL.md、70 个脚本、20+ 检查器，全部只能通过 `Bash` 裸调，
> 而且 agent 根本不知道它们存在（`Bash` 是泛化工具，没有 schema 告诉它有什么可调）。

### 更严重的一个推论

**历史上所有 C 臂数据，测的都是「挂着插件但用不上插件的 C 臂」。**

等价于：A 臂（裸 CC）+ 一份 6 KB 的 CLAUDE.md 提示词。

这也解释了为什么：
- C 臂从来没加载过任何 skill（0 次）
- C 臂只能靠 `find /` 全盘搜、靠读 `loop.py` 源码 10 分钟
- `coordinate.py` 作者在 11-28 观察到「agent 自己当了协调者」——**因为它没有别的选择，工具层是空的**

---

## 3. 「带 prompt 转发给指定 agent」需要吗

**不需要。** 原因：

| pydantic-ai 模式 | 我们的形态 |
|---|---|
| 主 agent 持有模型配置，构造 prompt 转发给子 agent | **只有一个 agent，没有转发对象** |
| 子 agent 各自注册工具集 | 工具在同一个进程里（插件）|
| 主 agent 汇总子 agent 结果 | 直接读命令输出 |

**只有在"拆多阶段 agent"时才需要转发**（分析 agent / 实现 agent / 验证 agent）。
Claude Code 支持 `--agents` 注册 subagent，**但当前不建议用**：
每个 subagent 要重新加载上下文，40 分钟预算扛不住（今天实测：模型往返占 70% 墙钟）。

---

## 4. 我们真正差的，按层排

### L1 工具可见层（最致命）

**根因**：`ALLOWED_TOOLS` 没有 `Skill`。

**修法**：`launch.py:67` 加 `"Skill"`（1 行）。

**代价**：这**改变实验条件**。三臂共用同一个白名单（`launch.py:66` 注释：
「三臂共用的工具白名单。改它等于改实验条件，三臂必须同步」）。
打开后 C 和 D 都获得 skill 能力（A 没有插件，不受影响），**三臂必须一起重跑**。

### L2 工具契约层（次致命）

就算 `Skill` 开了，`SKILL.md` 是**散文**——没有参数 schema、没有返回值契约。
pydantic-ai 的工具是带 schema 的函数；我们的脚本是 CLI。

**修法**：
- `toolbox.py`（已有，12 条）扩成完整工具表：`id / what / when / cmd / params / returns`
- 每个脚本的 `--json` 输出**固定 schema**（现在有的有有的没有）

### L3 路由层（在建）

`nextstep.py` 扩 12 类 + 每类声明上下游产物（见 `ARCH-COORDINATOR.md`）。

### L4 执行层（已有）

`loop.py run` 的六道门 + bench + judge + 账本。**这层是全项目最扎实的。**

---

## 5. 一个必须澄清的对比

| | pydantic-ai 模式 | 我们现在的 Claude Code 模式 |
|---|---|---|
| 谁持有模型配置 | 你自己的 agent 代码 | harness（已解决）|
| 谁跑工具循环 | pydantic-ai 框架 | Claude Code（已解决）|
| **工具怎么注册** | **`@tool` 装饰器，带 schema** | **`Skill` 工具 + 插件（被关掉了）** |
| 工具怎么被选中 | 模型看 schema 选 | 模型看 SKILL.md 描述选 + 我们给 `nextstep` 指路 |
| 结果怎么返回 | Pydantic model（结构化）| CLI 文本（部分有 `--json`）|

**→ 差别不在"有没有驱动"，在"工具是不是一等公民"。**

我们的工具是**"Bash 里碰巧能跑的命令"**，不是"注册过的工具"。

---

## 6. 建议

| 优先级 | 动作 | 改动量 | 影响 |
|---|---|---|---|
| **P0** | `ALLOWED_TOOLS` 加 `Skill` | 1 行 | **改实验条件，三臂重跑** |
| **P0** | 打开后先做一次单臂验证：C 臂能否真的加载 skill | 1 次跑 | 验证这条路通不通 |
| P1 | `toolbox.py` 扩成完整工具表（含 params/returns）| 半天 | 让 agent 知道怎么调 |
| P1 | 关键脚本统一 `--json` schema | 1 天 | 结构化返回 |
| P2 | `nextstep.py` 扩 12 类 + 上下游 | 1 天 | 路由 |

**P0 必须先做单臂验证再谈三臂**：因为如果 `Skill` 加了还是不生效（可能 `--plugin-dir`
和 marketplace 的 enable 方式有问题），那三臂重跑就白跑。

---

## 7. 一句话

> **我们不需要再造一个 agent 驱动 —— Claude Code 就是。
> 缺的是「工具是一等公民」这一层：168 个 SKILL.md 写好了，
> 但唯一能让 agent 看见它们的开关（`Skill` 工具）没打开。
>
> 这不是"入口太多"，是「门有 168 扇，但钥匙没发」。**
