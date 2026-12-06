# P5-E Executor 统一执行器契约（2026-12-06）

> **轨**：P5-E（纯新增、不接运行时）
> **状态**：`Plugins/ops/pipeline/executor.py` + `Plugins/ops/tests/test_executor.py`（纯新增）
> **配套设计**：`docs/design/2026-12-06-pipeline-blackboard-design.md`（v2，§0.2/§3.3/§6）
> **上游接口**：P5-A `pipeline.task_registry.TaskSpec`（分支 `wip/p5-task-model` @80321b4）、
> P5-C `pipeline.render.render_task_card(bb, task_spec)`（分支 `wip/p5-prompts` @a23474d）
> **边界**：不改 loop / nextstep / persist / hooks / prompts / pipeline 既有文件；
> 不 import 任何未合入 main 的分支模块；不接 CLI、不执行真实动作。

---

## 0. 一句话

Executor 是「完美执行」的最后一环：它把 `TaskSpec` 的动作契约翻译成
**一份可审计的 `ExecutionPlan`**（校验 → 渲染/prompt → 派发方式 → 下游判据），
再在产物回来后用 `record_result` 判定 downstream 是否齐全 —— **它自己不执行任何东西**。

```
TaskSpec ──plan_execution(bb, spec)──► ExecutionPlan{kind, prompt, command, tool,
                                                     expected_downstream, blocked, notes}
                                              │
                       调用方执行（agent 读 prompt / MCP client 调 tool / 跑 command）
                                              ▼
                     artifacts ──record_result(plan, artifacts)──► ExecutionResult{ok, missing}
```

---

## 1. 界面（公开 API）

```python
from pipeline.executor import (
    ExecutionPlan, ExecutionResult, Executor, GateProblem, PlannedTool,
    plan_execution, record_result, resolve_executor_mode, evidence_of,
    KIND_AGENT, KIND_MCP, KIND_AUTO, EXECUTION_KINDS,
    DEFAULT_EXECUTOR_BY_TASK, ARGS_TEMPLATES,
)

plan   = plan_execution(bb, task_spec, renderer=None, tasks=None, tools=None)  # 纯函数
result = record_result(plan, artifacts)                                       # 纯函数

runner = Executor(renderer=render_task_card)   # 注入项的可复用门面
plan   = runner.plan(bb, task_spec)
result = runner.record(plan, artifacts)
```

### 1.1 入参注入（便于测试与接线）

| 参数 | 类型 | 作用 | 不给时 |
|---|---|---|---|
| `bb` | `Blackboard` / fake / Mapping | 只读 `evidence`（`upstream ⊆ evidence` 校验） | `None` = 空证据 |
| `task_spec` | `TaskSpec`（鸭子类型）/ task_type 字符串 | 动作契约；字符串时用 `tasks=` 查 | —（必填） |
| `renderer` | `render_task_card(bb, task_spec) -> str` | agent 的 prompt 来源 | 退回 `instrument + command` 文本 |
| `tasks` | Mapping / 序列 / 带 `spec_for` 的注册表 | 由 task_type 查 `TaskSpec` | 只接受 `TaskSpec` 对象 |
| `tools` | Mapping / `ToolSpec` 序列 | 解析 MCP 的 `mcp_name` | `mcp_name=""` + note 提示未解析 |

`bb` 的 `evidence` 接受三种形态（都在测试里锁住）：真实 `Blackboard.evidence`
（`dict[ArtifactKind, ArtifactRef]`）、`{"evidence": {...}}` 的 `to_dict()` 快照、
直接证据表（测试便利，已文档化）。**只判「在不在」，不判新鲜度**（freshness/sha/ttl 归 gate）。

### 1.2 `ExecutionPlan` 字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `kind` | `"agent" / "mcp" / "auto"` | 派发方式（= P5-A `Executor` 枚举值） |
| `task_type` / `phase` | `str` | 规范名 / 展示标签（来自 `TaskSpec`） |
| `gate` / `hook_gates` | `str` / `tuple[str, ...]` | 出口门 id / 真 hook 门名（只携带，不调用） |
| `prompt` | `str` | **仅 agent**：renderer 渲染的任务卡，或 instrument+command 回退文本 |
| `command` | `str` | **auto** = 要执行的命令模板；**agent** = 命令提示；**mcp 恒为空** |
| `tool` | `PlannedTool \| None` | **仅 mcp**：`tool`(id) / `mcp_name` / `args` 模板 / `collects` / `required` |
| `expected_downstream` | `tuple[str, ...]` | 完成判据（`TaskSpec.downstream` 的 kind 值） |
| `blocked` | `tuple[GateProblem, ...]` | 入口校验 / 派发契约问题；**非空 = 不可执行** |
| `notes` | `tuple[str, ...]` | 审计备注（prompt 来源、inferred、未渲染占位、不执行声明…） |
| `retryable` | `bool` | 来自 `TaskSpec.retryable` |
| `executable` | `property bool` | `not blocked`（唯一可派发判据） |

`to_json()` 输出固定字段的 JSON 快照（含 `policy_id = "P5-E/executor-v0"`、
`blocked[*].rule_id/how_to_satisfy/retry_hint`、`tool.args`），可直接 `json.dumps`。

### 1.3 `ExecutionResult` 字段

`kind / ok / produced / missing / unexpected / blocked / notes` + `to_json()`。

- `ok = (plan.blocked 为空) and (missing 为空)` —— **blocked 计划永远不 ok**；
- `missing`：`expected_downstream` 里缺的（按声明顺序）；
- `unexpected`：多出来的产物（只提示，**不判失败**，不惩罚额外证据）；
- 空 `path` 的 `ArtifactRef` 不算产出（`None/False/""/{}/空容器/空 path` 一律视为未产出）。

---

## 2. 三种模式边界

| | `agent` | `mcp` | `auto` |
|---|---|---|---|
| **谁执行** | agent（LLM） | 调用方 / MCP client | 引擎 / 调用方子进程 |
| **输入** | `instrument` + `command`（+ 可选 `prompt_addendum`） | `tools: tuple[ToolBinding]` | `command` 模板 |
| **plan 填** | `prompt`（renderer 优先，否则回退）+ `command` + `notes=requires_agent_execution` | `tool{id,mcp_name,args}` + `notes=mcp_call_not_made` | `command` + `notes=subprocess_plan_only` |
| **不做什么** | 不替 agent 改文件/跑命令 | **不 import MCP client、不调用工具** | **不 import subprocess、不起子进程** |
| **失败 blocked rule_id** | `executor.agent.no_prompt` | `executor.mcp.no_tool` | `executor.auto.no_command` |
| **`spec.command` 去向** | 进 `command` 与 prompt | 只进 notes（`spec_command(仅说明，不执行)`） | 进 `command` |
| **典型 task（P5-A）** | direction / implement | isa / sediment | card/analyze/ab_test/ablate/paired/claim/promote/deliver |

设计取舍：

1. **mcp 的 `command` 必须为空**：P5-A 里 `isa.command = "MCP \`isa_probe(...)\`"` 是给人读的
   调用说明，若塞进 `plan.command`，调用方可能把它当子进程命令执行 → 这里只放
   `plan.tool`，原文降级为 note。
2. **auto 只给模板不执行**：`<card>/<tag>` 等占位原样保留并在 notes 列
   `unfilled_placeholders=...`；渲染与执行归引擎（不把占位当已渲染）。
3. **agent 的 prompt 来源分层**：`renderer` 注入 → P5-C 任务卡；未注入 → 用
   `instrument` 五段（objective/steps/acceptance/prohibited/output_contract）+
   `command` 拼降级文本；两者都没有 → blocked（空 prompt 不许派给 agent）。
   executor **从不读** `prompts/tasks/<task>.md`，只把 `prompt_addendum` 路径写进 notes。

### 2.1 默认派发方式（仅旧/fake TaskSpec 缺 `executor` 字段时）

与 P5-A 12 个 `task.py` 的 `Executor` 声明逐条一致（`wip/p5-task-model` @80321b4 实测）：

| kind | task |
|---|---|
| `agent` | direction, implement |
| `mcp` | isa, sediment |
| `auto` | card, analyze, ab_test, ablate, paired, claim, promote, deliver |

未知 task_type 再按「有 command → auto；有 tools → mcp；否则 agent」兜底，并在
`notes` 标 `executor_inferred=...`；显式 `executor` 非法（如 `"shell"`）→
抛 `ExecutorError`，**绝不静默退回默认派发**。

---

## 3. 与 renderer / task_registry / gate 的关系

### 3.1 与 P5-C `render.py`（渲染器）

- `render_task_card(bb, task_spec) -> str` 是 executor 的**可选注入项**（不 import、
  不硬依赖：未合入 main 时传 `None` 即可测）；
- executor 只调一次并校验返回 `str`；renderer 抛异常/返回非 str → `ExecutorError`；
- `render_prompt(...)`（global+state+instrument+任务卡）是「整轮 prompt」，
  由调用方（loop/prompt 层）负责；executor 的 `plan.prompt` 只是 **task 级**输入。

### 3.2 与 P5-A `task_registry.TaskSpec`（契约）

executor 按**鸭子类型**读字段（不 import 未合入分支，避免依赖倒挂）：

```
task_type / phase / purpose / upstream / downstream / tools / gate /
hook_gates / command / executor / fallback / retryable / instrument / prompt_addendum
```

- `executor` 接受 P5-A 的 `Executor` 枚举（str Enum）或裸字符串；
- `upstream/downstream/tools.collects` 接受 `contracts.ArtifactKind` 或裸字符串；
- `tools[*]` 可带 `mcp_name` / `args_template`（扩展；P5-A `ToolBinding` 没有这两字段时
  executor 按 `ARGS_TEMPLATES` 给模板，`mcp_name` 靠注入 `tools=` 解析；
  `isa_probe` / `distill_knowledge` 恰好都是 task 的**第一条 required binding**，
  所以「取第一条 required」在真实 12 个 task 上够用）。

### 3.3 与 gate / hook 的关系

| 谁 | 管什么 | executor 的边界 |
|---|---|---|
| executor `blocked` | **入口**：`upstream ⊆ bb.evidence`（存在性） | 不判新鲜度、不判 sha、不判 gate 阈值 |
| P5-B `decision.next_task` | 选 task + 给 `Decision.blocked`（状态级） | executor 不选 task（只翻译给定 task） |
| 真 gate / hook（`ops_gate`） | 出口谓词：五元组/精度/ISA/污染… | executor **不调用**任何 gate；`gate/hook_gates` 只透传 |
| `record_result` | **下游**：downstream 是否齐全 | 不写盘；写账本/收据仍归 loop/persist |

`blocked` 的 `GateProblem` 简化版字段对齐 P5-B `decision.GateProblem`
（`rule_id/severity/message/threshold/current/how_to_satisfy/retryable`），
executor 额外带 `retry_hint`（增量字段，合入后可无损收窄）。

### 3.4 与 `tools/registry.py`

`ToolSpec.collects` 是 artifact 的单一真源；executor 的 upstream 缺失提示直接引用该口径
（"工具取 tools/registry.py 里 collects=<kind> 的 ToolSpec"），**不手抄第二份工具表**。
`ARGS_TEMPLATES` 只放「args 形状模板」，不放工具清单/能力声明。

---

## 4. 不变量（测试逐条锁）

1. **纯函数**：调用前后 `bb` / `task_spec` / `artifacts` 不变（deepcopy 对比）；
2. **无 I/O**：不读文件、不写盘、不 print（动态 monkeypatch `open/print/Path.*`/`subprocess`/
   `os.system` 全部置爆照跑；源码 AST 静态护栏：不 import `os/sys/subprocess/pathlib/io/...`）；
3. **不执行**：不 import MCP client、不 import subprocess、不调用真实工具；
4. **不猜**：未知 executor / 非法 artifact kind / 非法 renderer 返回 → `ExecutorError`；
5. **不绕门**：`blocked` 非空 → `executable=False`，`record_result` 永不 ok；
6. **确定性**：同一 `(bb, task_spec, 注入项)` 两次调用 `to_json()` 相等；
7. **无依赖倒挂**：只 import 标准库纯模块 + `pipeline.contracts`（main 已有），
   不 import `task_registry` / `decision` / `render`（未合入分支）。

---

## 5. 测试

```bash
# 容器内（base main 41ca65b；纯新增文件，无环境依赖）
cd /workspace/p5e
python3 -m pytest Plugins/ops/tests/test_executor.py -q
```

覆盖：缺 upstream（单/多/值为 None）→ blocked；三种 plan 字段；renderer 注入/失败；
mcp tool 解析（注入 registry / 未注入 / 无绑定）；auto 占位提示；12 个 task 默认派发
方式与 P5-A 对齐；task_type 字符串 + `tasks=` 查表；`to_json` 往返；downstream
齐全/缺失/多出/空 path；纯函数与无 I/O；源码 AST 静态护栏；`Executor` 门面。

---

## 6. 已知未做（下一轨/合入时）

1. **真正执行 dispatch**：把 `ExecutionPlan` 交给 loop/nextstep 的实际执行路径
   （agent prompt 注入、MCP client 调用、`subprocess` 命令渲染执行）——本轨只有契约；
2. **prompt 组装**：`render_prompt`（global + states + instrument + 任务卡）仍归 P5-C/调用方；
3. **gate 谓词**：`executable` 只代表入口/派发契约通过，不代表 gate 会放行；
4. **freshness**：upstream 存在但不新鲜（sha/ttl）目前不 blocked —— 与 P4-C 的
   `GateProblem` 接线时补；
5. **command 渲染**：`<card>/<tag>/<shape>` 占位只提示不渲染（渲染归引擎）；
6. **合入顺序建议**：P5-A（task_registry）→ P5-B（decision）→ P5-C（render）→ 本轨；
   合入后把本地 `GateProblem` 换成 `decision.GateProblem` + `retry_hint` 包装，
   并在 `Executor.__init__` 默认 `renderer=pipeline.render.render_task_card`。
