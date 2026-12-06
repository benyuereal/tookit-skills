# P5-F 组合层：`pipeline/compose.py`（signature → decision → execution → prompt）

> **轨**：P5-F（纯新增、**不接运行时**；影子流水线）
> **分支**：`wip/p5-compose`（base `wip/p5-task-model @80321b4`，合入 P5-B/C/E 三个分支）
> **代码**：`Plugins/ops/pipeline/compose.py`、验收 `Plugins/ops/tests/test_compose.py`
> **上游**：P5-A `pipeline/task_registry.py`、P5-B `pipeline/decision.py`、
> P5-C `pipeline/render.py`、P5-E `pipeline/executor.py`
> **配套设计**：`docs/design/2026-12-06-pipeline-blackboard-design.md`（v2）、
> `P5-TASK-MODEL.md` / `P5-DECISION-TABLE.md` / `P5-PROMPT-SYSTEM.md` / `P5-EXECUTOR.md`
> **状态**：P5-F 完成（2026-12-06）；容器 `qwen38-yuebin-dflash2` 内
> `python3 -m pytest Plugins/ops/tests/test_compose.py -q` → **34 passed**。

---

## 0. TL;DR

1. **一条纯函数影子流水线**：`Blackboard → signature → next_task → plan_execution →
   render_prompt → ComposeResult`；`ComposeResult.to_json()` 一次给齐
   signature/decision/execution/prompt 摘要/blocked。**不执行、不写盘、不 print。**
2. **12 TaskSpec 全链路**：12 类 task 各自构造 signature → 路由命中 → `ExecutionPlan.kind`
   与 P5-A `TaskSpec.executor` 同源（auto 8 / agent 2 / mcp 2）→ prompt **54–59 行**
   （预算 ≤100）；mcp 有 tool、auto 有 command、agent 有任务级 prompt。
3. **四个分支合入零 git 冲突**（P5-B/C/E 都是在 41ca65b/80321b4 上的纯新增），但存在
   **三处跨分支语义缝**，全部在组合层补齐/记录（§4）。
4. **降级不抛**：缺 prompt 模板、renderer 抛错/返回空串、注册表坏、任务卡渲染失败
   → 返回 `ComposeResult`（prompt 置空 + notes；agent 类追加 `compose.prompt.missing`）。
5. **真实卡对账 5 match / 1 explained**（3 卡 × 2 维 = 6 条；task-76 门槛 ≥4/≤2）。

---

## 1. 数据流

```
                         ┌──────────────────────────────────────────────┐
                         │ pipeline/blackboard.Blackboard（P0-D）        │
                         └──────────────────┬───────────────────────────┘
                                            │
             decision.signature(bb) ────────┤ 11 布尔（StateSignature）
                                            ▼
             decision.next_task(bb) ──► Decision{task, blocked[], reasons, command, retry_hint}
                                            │
                    ┌───────────────────────┴───────────────────────┐
                    │ Decision.task 是最小契约（无 tools/instrument）│
                    │ → 按 task_type 解析 P5-A TaskSpec（唯一映射点）│
                    └───────────────────────┬───────────────────────┘
                                            ▼
   _DecisionBlackboard（只读视图，next_action=Decision） ──► executor.plan_execution(bb, spec)
                                            │                        │
                                            │                        ▼
                                            │            ExecutionPlan{kind,prompt,command,tool,
                                            │                            blocked[],notes}
                                            ▼
                               render.render_prompt(bb, spec) ──► prompt（≤100 行）
                                            │
                                            ▼
                   ComposeResult{signature, decision, execution, task_spec,
                                 prompt, prompt_key, prompt_source, render_error,
                                 notes[], problems[]}
                                            │
                                            ▼
                                ComposeResult.to_json()（可落盘/对账）
```

**层职责边界**（compose 不重算任何一层）：

| 层 | 唯一真源 | 组合层只做 |
|---|---|---|
| 状态 | `decision.signature` | 原样透传（不二次解释 11 布尔） |
| 路由 | `decision.next_task` | 原样保留 decision/blocked；不重排优先级 |
| 执行 | `executor.plan_execution` | 注入 P5-A `TaskSpec`（不能拿 `Decision.task` 顶替） |
| 渲染 | `render.render_prompt` | 用只读视图把 `Decision.blocked` 接进任务卡 |
| prompt 判定 | `task_registry.prompt_key` | 不复制优先级表（render 已委托） |

---

## 2. 接口

### 2.1 `plan_next(bb) -> ComposeResult`

```python
from pipeline.compose import plan_next

result = plan_next(bb)                              # 最小用法
result = plan_next(bb, renderer=my_renderer)        # 注入整轮 prompt 渲染器
result = plan_next(bb, tasks=TR.TASKS, tools=TOOLS, stop_policy=decide)
```

| 参数 | 类型 | 缺省 | 作用 |
|---|---|---|---|
| `bb` | `Blackboard`（**必须**） | — | 唯一合法输入；非 Blackboard 由 `decision.signature` 抛 `TypeError` |
| `tasks` | Mapping/序列/带 `spec_for` 的注册表 | 惰性 `task_registry.TASKS` | 12 条 task 契约；注册表坏 → 退 `decision.DEFAULT_TASKS` + note |
| `renderer` | `renderer(bb, task_spec) -> str` | `render.render_prompt` | 整轮 prompt（可离线替身/降级演练） |
| `card_renderer` | `renderer(bb, task_spec) -> str` | `render.render_task_card` | P5-E agent 任务级 prompt；失败退 instrument 回退 |
| `tools` | Mapping/序列 | `None` | 只给 P5-E 解析 MCP `mcp_name`，不调用工具 |
| `stop_policy` | `stop_policy(bb) -> Mapping` | `None` | 原样透传 P5-B（停判单源） |

### 2.2 `ComposeResult`

| 字段 | 类型 | 含义 |
|---|---|---|
| `signature` | `decision.StateSignature` | 11 布尔状态投影 |
| `decision` | `decision.Decision` | task / blocked(GateProblem) / reasons / command / retry_hint |
| `execution` | `executor.ExecutionPlan` | kind / prompt / command / tool / expected_downstream / blocked / notes |
| `task_spec` | P5-A `TaskSpec` | 执行/渲染用的权威契约（解析不到时为 `Decision.task` 兜底） |
| `prompt` | `str` | 整轮 prompt（降级时为空串） |
| `prompt_key` | `str` | `stop/blocked/has_champion/has_candidate/no_candidate` |
| `prompt_source` | `str` | `pipeline.render.render_prompt` / `injected` / `""` |
| `render_error` | `str` | 渲染降级异常摘要（成功为空） |
| `notes` | `tuple[str, ...]` | 审计备注（注册表降级/契约差异/降级原因） |
| `problems` | `tuple[ComposeProblem, ...]` | 组合层自己发现的阻塞（目前只有 agent 缺 prompt） |

便捷视图：`task_type / kind / executable / blocked（带 source 的 dict 元组）/
blocked_rule_ids / prompt_lines / to_json()`。

### 2.3 `to_json()` schema（示例）

```json
{
  "policy_id": "P5-F/compose-v0",
  "signature": {"has_spec": true, "...": "11 个布尔"},
  "decision": {"task_type": "implement", "blocked": [], "reasons": ["..."], "command": "..."},
  "execution": {"kind": "agent", "prompt": "...", "command": "...", "blocked": [], "notes": ["..."]},
  "task_spec": {"task_type": "implement", "phase": "implement", "executor": "agent",
                "gate": "s4_implement_gate", "upstream": ["route_decision", "plan"],
                "downstream": ["impl_code", "build", "isa_sidecar"], "has_instrument": true},
  "prompt": {"key": "has_candidate", "source": "pipeline.render.render_prompt",
             "available": true, "lines": 56, "chars": 2267, "sha256": "..."},
  "blocked": [{"source": "decision", "rule_id": "...", "how_to_satisfy": "..."}],
  "executable": true,
  "notes": ["shadow_only: ..."],
  "render_error": ""
}
```

- `prompt` 只给**摘要**（正文留在 `ComposeResult.prompt`，避免 to_json 变重）；
- `blocked` 是三层汇总（`source ∈ decision/execution/compose`），**不合并各层类型**
  （P5-B 与 P5-E 的 GateProblem 字段略有差异，合并会丢信息）。

---

## 3. 12 TaskSpec 全链路（容器实测）

| task | decision | `ExecutionPlan.kind` | prompt 行数 | prompt_key | dec.blocked | exec.blocked |
|---|---|---|---|---|---|---|
| card | card | auto | 59 | blocked | 1 | 1 |
| analyze | analyze | auto | 56 | no_candidate | 0 | 0 |
| direction | direction | agent | 56 | no_candidate | 0 | 0 |
| implement | implement | agent | 56 | has_candidate | 0 | 0 |
| isa | isa | mcp | 55 | has_candidate | 0 | 0 |
| ab_test | ab_test | auto | 56 | has_candidate | 0 | 0 |
| ablate | ablate | auto | 55 | has_champion | 0 | 0 |
| paired | paired | auto | 55 | no_candidate | 0 | 0 |
| claim | claim | auto | 55 | no_candidate | 0 | 0 |
| promote | promote | auto | 54 | has_champion | 0 | 0 |
| deliver | deliver | auto | 54 | has_champion | 0 | 0 |
| sediment | sediment | mcp | 54 | has_champion | 0 | 0 |

- kind 由 P5-A `TaskSpec.executor` 决定（auto 8 / agent 2 / mcp 2），测试逐条与
  `task_registry.TASKS[...].executor.value` 交叉断言（防第二套真源）。
- **card 的 1 条 blocked 是已知契约差异**（§4.3），不是组合层制造的假阻塞；
  其余 11 类在构造状态下 `decision.blocked == execution.blocked == ()` 且 `executable=True`。
- mcp 的 `ExecutionPlan.command` 恒为空（P5-E 约定：mcp 的 command 是给人读的调用
  说明，不能当子进程命令），工具 `isa_probe` / `distill_knowledge` 由 `plan.tool` 承载。

---

## 4. 合入记录（merge 与跨分支缝）

### 4.1 git merge（独立 clone `/workspace/p5f`）

| 顺序 | 来源 | commit | 结果 |
|---|---|---|---|
| base | `wip/p5-task-model` | `80321b4` | clone base（12 TaskSpec + loader + prompts/tasks） |
| 1 | `origin/wip/p5-decision` | `6143ad5` | **clean merge**（`cdeeb75`；只加 decision.py/test/docs） |
| 2 | `origin/wip/p5-prompts` | `a23474d` | **clean merge**（基于 80321b4，文件不重叠） |
| 3 | `wip/p5-executor` | `ec5f841` | **clean merge**（`33c33d1`；只加 executor.py/test/docs） |

- **零 git 冲突**：四条分支的写集两两不相交（task_registry / decision / render /
  executor 各自新增文件），合并全部 `ort` 自动完成。
- `wip/p5-executor` 合入时**尚未 push 到 origin**（origin 上只有 B/C/A 三条）；从
  `/workspace/tookit-skills` 的本地分支 `wip/p5-executor @ec5f841` fetch 后合入，
  commit 未改写；本分支 push 后该 commit 随历史进入 origin。
- 除 git 冲突外，实际存在**三处跨分支语义缝**（下面的 S1–S3），这是「小冲突」的
  真实形态：字段/类型/契约不匹配，但 git 不会报冲突。

### 4.2 S1：`Decision.task`（最小契约）≠ 执行/渲染要的 `TaskSpec`

- P5-B `Decision.task` 是 12 类最小契约：`task_type/phase/purpose/upstream/downstream/
  requires/command/retry_hint/retryable`，**没有** `tools/instrument/executor/gate/
  hook_gates/fallback`。
- P5-E `plan_execution` 与 P5-C `render_prompt` 都按 P5-A `TaskSpec` 取字段；若把
  `Decision.task` 直接传下去：agent 类丢任务卡 prompt、mcp 类（isa/sediment）会因
  无 `tools` 被判 `executor.mcp.no_tool`、auto 类的 `gate/hook_gates` 丢失。
- **组合层解法**：`_resolve_spec(decision, tasks)` 按 `task_type` 从注册表解析
  `TaskSpec`（唯一映射点）；解析不到才退 `Decision.task` 并在 notes 记
  `task_spec_fallback`（不静默）。测试断言 12/12 都命中注册表对象（`is` 同一实例）。

### 4.3 S2：P5-C 要 `next_action.blocked/retry_hint`，`contracts.Action` 没有这两个字段

- P5-C `render_task_card` 从 `bb.next_action.blocked` 取 GateProblem 渲染
  `rule_id/threshold/current/how_to_satisfy`；`_render_retry_hint` 优先读
  `bb.next_action.retry_hint`。
- 但 P2-A 的 `contracts.Action`（引擎既有 next_action）字段是
  `kind/reason/stage/tool/command/payload/task_type/requires_artifact` —— **没有**
  `blocked` / `retry_hint`。P5-C 自己的测试用 `SimpleNamespace` 假黑板绕开了这一点；
  真实 Blackboard 上 `next_action` 为空或 Action 对象时，决策层的 GateProblem 渲染不出来。
- **组合层解法**：`_DecisionBlackboard`（`Mapping` 只读视图）把 `next_action` 覆盖为
  `_DecisionActionView`（`kind/task_type/blocked/retry_hint/reasons/command` 取自本轮
  `Decision`），其余字段透传给原黑板；**构造新对象、不改入参**。这样任务卡与
  `prompt_key`（blocked 状态）都按本轮 Decision 渲染。测试断言：视图
  `next_action.blocked is/== decision.blocked`、原黑板 `next_action is None` 未被写。

### 4.4 S3：P5-A `card.upstream=(SPEC,)` 与设计附录 A（`—`）不一致

- 设计附录 A：card 的 upstream 是「—（task.md/reference）」；P5-A `tasks/card/task.py`
  写的是 `upstream=(C.ArtifactKind.SPEC,)`。
- 后果：**无卡状态**（`has_spec=false`）路由到 card 时，P5-B 会产出
  `upstream.has_spec` 缺口、P5-E 会产出 `executor.upstream.missing.spec` —— 而 card
  的语义恰恰是「把缺的卡面建出来」，本应在无卡时执行。
- **组合层处置**：不静默修复（不改 P5-A 契约、不篡改 blocked），只在 notes 记
  `upstream_overlap=card:spec`；测试把这条差异**显式锁定**（card 的 blocked 三层都
  带 rule_id，其余 11 类无阻塞）。**建议 P5-A 轨把 card.upstream 置空**（与设计附录 A
  对齐）后，组合层的 card 用例即可转为 unblocked。
- 附带发现：claim（verdict 进出）、deliver（bench 进出）也存在同 artifact 双挂，
  但语义是「审计/交付」自洽，只记 note 不判缺陷。

### 4.5 S4（记录，不合并）：两套 GateProblem

| 层 | 字段 | rule_id 命名 |
|---|---|---|
| P5-B decision | rule_id/severity/message/threshold/current/how_to_satisfy/retryable | `state.*` / `upstream.<谓词>` |
| P5-E executor | 同上 + `retry_hint` | `executor.upstream.missing.<kind>` / `executor.<mode>.*` |
| P5-F compose | 同上（无 retry_hint） | `compose.prompt.missing` |

`ComposeResult.blocked` 汇总时保留 `source` 标注（decision/execution/compose），
**不做类型收敛**；接运行时（P5-G）时再由调用方决定统一映射。

### 4.6 import / 命名约定

- `executor.Executor` 是**执行器门面**，`task_registry.Executor` 是**派发方式枚举** →
  compose 内不 import 门面，只用 `plan_execution` 函数级 API（避免命名混淆）。
- `render` 与 `task_registry` 在 compose 里**惰性 import**（模块级 import 会在 import
  期读 `prompts/`，注册表坏时会把 compose import 搞挂）；AST 测试锁死。
- 单向依赖：compose → {decision, executor, render, task_registry}；反向零引用
  （P5-A/B/C/E 都不知道 compose 存在）。

---

## 5. blocked 与降级策略

### 5.1 blocked（三层，不做「谁覆盖谁」）

| 来源 | 何时非空 | 组合层展示 |
|---|---|---|
| `decision.blocked` | 状态被显式判 blocked / 状态自相矛盾 / 路由出的 task 缺 upstream | `result.decision.blocked`；`to_json()["blocked"][source=decision]`；经视图进任务卡 |
| `execution.blocked` | 入口证据缺失（`upstream ⊆ bb.evidence`）/ 派发契约不完整（agent 空 prompt、mcp 无 tool、auto 无 command） | `result.execution.blocked`；同上报 |
| `compose.problems` | 整轮 prompt 为空且 `kind=agent` ⇒ `compose.prompt.missing` | `result.problems`；`executable=False` |

`result.executable = not result.blocked`（任一层有阻塞即不可派发）。
**blocked 时 command 语义**：`decision.command` 空（P5-B 约定）；`execution.command`
仍填模板（P5-E 只给计划、判 blocked），调用方不得执行 blocked 计划。

### 5.2 降级（**不抛**）

| 场景 | 行为 | 测试 |
|---|---|---|
| prompt 模板缺文件（global/states/tasks） | `prompt=""`、`render_error="prompt_file_missing: ..."`、notes 记 `prompt_unavailable`；auto/mcp 不追加阻塞；agent 追加 `compose.prompt.missing` | `test_missing_prompt_files_degrade_for_auto_task` / `..._agent_task...` |
| 注入 renderer 抛任意异常 | 同上（异常摘要进 `render_error`） | 同上 |
| renderer 返回空串 | `prompt=""`；agent → 阻塞项；auto → 仅 note | `test_empty_renderer_output_degrades_without_raising` |
| renderer 返回非 str | `prompt=""`、`render_error="renderer_returned_<type>_not_str"` | `test_renderer_returning_non_str_degrades` |
| 任务卡渲染器抛错 | P5-E 退 `instrument+command` 回退文本，`notes` 记 `card_renderer_fallback` | `test_card_renderer_failure_falls_back_to_instrument` |
| P5-A 注册表坏 | 路由退 `decision.DEFAULT_TASKS`、执行/渲染退 `Decision.task`，notes 记两条 | `test_task_registry_unavailable_falls_back_to_decision_task` |
| instrument 未注入 | note `instrument_missing`（render 第 3 层降级为指针） | 注册表降级用例覆盖 |

**唯一允许抛的**：`bb` 不是 Blackboard（`decision.signature` 抛 `TypeError`，编程错误
不吞）、以及 `execution` 连退路都建不出来（`ExecutorError` 原样抛，说明契约本身非法）。

---

## 6. 与 `nextstep.plan_next` 对账（真实卡，3 卡 × 2 维 = 6 条）

方法：`shadow.build_blackboard(card)` → `compose.plan_next`；同卡
`nextstep.plan_next(card)`。比较 `task_type` 与 `blocked` 两维（`@pytest.mark.slow`，
plan_next 单卡 2–6s）：

| # | 卡 | 维度 | compose | nextstep | 判定 |
|---|---|---|---|---|---|
| 1 | op-moe-layer-l1 | task_type | implement | implement | **match** |
| 2 | op-flash-mla | task_type | implement | implement | **match** |
| 3 | op-silu-mul | task_type | implement | fix | **explained**（fix 是 nextstep 的预检可修异常分支，v2 12 类 TaskSpec 无 fix；该问题由 GateProblem 表达） |
| 4 | op-moe-layer-l1 | blocked | [] | [] | **match** |
| 5 | op-flash-mla | blocked | [] | [] | **match** |
| 6 | op-silu-mul | blocked | [] | [] | **match** |

**结论：5 match / 1 explained**（门槛 ≥4 match / ≤2 explained；explained 逐条写明原因）。
对账是**锁定式**的：卡数据若被其他轨改动导致 `plan_next` 变化，测试会以「plan 变了」
明确失败（不允许静默 diff）。

---

## 6.1 FIX4 更新（2026-12-06，wip/review-fixes）

> 上一节是 P5-F 的历史验收（干净 clone）。FIX4 按 R1 P0-5/R1 P1-1/P1-9 之后：

1. 真实卡对账改为**固定 fixture**（`tests/fixtures/live_cards/`）：clean 保持
   5 match / 1 explained；live（有 runs）blocked 维 3/3 match —— 三卡
   `ComposeResult.blocked` 全空（旧行为：decision `state.records_without_impl` +
   execution `executor.upstream.missing.*` 三套并存）。
2. `ComposeResult.blocked` 每行 = **五字段 + source**（`contracts.GateProblem` 唯一
   形状）；execution 的 upstream rule_id 与 decision 相同（不再有
   `executor.upstream.missing.<kind>` 第二套名字），`plan_execution` 由组合层注入
   `signature` 以便与决策同源。
3. 12 条 command 统一由 `pipeline.command.render_command` 渲染（card=绝对路径），
   与 decision/render 逐字节一致；`test_command_contract.py` 用真实 argparse 校验。
4. `ComposeProblem` 改为 `contracts.GateProblem` 子类（多 source 字段）。

详见 `docs/design/REVIEW-FIXES.md`。

---

## 7. 测试与验收

```sh
ssh root@10.20.100.15
docker exec -i qwen38-yuebin-dflash2 sh -c \
  'cd /workspace/p5f && python3 -m pytest Plugins/ops/tests/test_compose.py -q'
# 34 passed in ~19s（其中 4 条 slow：真实卡对账）

# 合入分支相关全量（P5-A/B/C/E + 既有 pipeline 契约 + 本轨）
python3 -m pytest Plugins/ops/tests/test_task_registry.py \
  Plugins/ops/tests/test_render_task_card.py Plugins/ops/tests/test_decision_table.py \
  Plugins/ops/tests/test_executor.py Plugins/ops/tests/test_pipeline_contracts.py \
  Plugins/ops/tests/test_compose.py -q
# 367 passed in ~30s
```

34 条 = 12 TaskSpec 全链路（12 参数化）+ kind 契约交叉 1 + prompt 四段结构 1 +
blocked 三段一致 1 + stop 走 deliver 1 + 纯函数/确定性 1 + 非 Blackboard 拒绝 1 +
AST 影子护栏 1 + 行数预算同源 1 + 降级 6 + 跨分支接线 4 + to_json 1 + frozen 1 +
真实卡对账 4（3 参数化 + 1 聚合）。

纯函数/无副作用双重锁：
- 运行期：`bb.to_dict()` 前后一字节不变、两次 `to_json()` 相等、capsys 空、
  `builtins.print` 换成炸弹照跑；
- 静态：AST 检查 compose.py 不 import `engine/os/subprocess/shutil/socket/io/pathlib`、
  不调 `print/open/exec/eval/compile/__import__`、不调写盘类方法、
  模块级不 import `task_registry/render`（必须惰性）。

---

## 8. 接入顺序（影子 → 默认，本轨只到「影子」）

建议 P5-G 按下面顺序接（每步都能单独回滚）：

1. **影子**：`loop.py next --json` 追加 `compose` 影子键（`compose.plan_next(bb).to_json()`），
   默认只落日志、不改 `next` 输出；用 char 快照/全量测试确认 0 行为变化。
2. **对账**：真实卡上跑 `next` + 影子 compose，比对 task_type/blocked/cmd；差异必须
   逐条 explained（silu 的 fix 已知）。同时接 `pipeline.render` 的 prompt 影子渲染，
   对 `stage_prompt` 的输出做 diff。
3. **默认**：`OPS_P5_COMPOSE=1` 时 `next` 的 `task_type/blocked` 直接取 `decision.next_task`
   （先只读不执行），`brief/status` 用 Blackboard 视图；失败回退旧路。
4. **执行接线**：执行器把 `ExecutionPlan` 交给现有 dispatch（agent prompt / MCP client /
   subprocess CLI），此时才需要处理 S3（card upstream）、S4（GateProblem 收敛）与
   stop 语义（见 §9.1）。

验收红线：接运行时前 `test_characterization.py` 25 条 char 快照必须 0 diff；
`test_compose.py` 34 条必须全绿。

---

## 9. 已知限制（诚实清单）

1. **stop 与执行层上游校验的语义差**：P5-B 判停后直接 `deliver` 并**跳过 upstream
   校验**（收尾不允许被证据缺口卡死）；P5-E 不知道 stop，仍按 `TaskSpec.upstream`
   校验 → 若账本证据不齐，`execution.blocked` 会非空（组合层如实汇总，不掩盖）。
   接运行时时应把 `StopState` 传执行层，或对 stop 收尾豁免 upstream（P5-E 边界，
   本轨不修）。
2. **card upstream 契约差异**（§4.4）：无卡状态 card 会带一层 upstream 缺口；
   组合层只记录，等 P5-A 修正。
3. **prompt 渲染非零成本**：每次 `plan_next` 读 global/state 两个 md（render 已裁行数）；
   shadow 模式高频调用时可加缓存（本轨不做，避免掩盖模板变更）。
4. **不做执行/落盘/CLI**：`ComposeResult` 只是数据；谁执行、写哪里归 P5-G/P6。
5. **不判新鲜度**：execution 只判 evidence「在不在」；sha/ttl/freshness 仍归 gate。
6. **`_DecisionBlackboard` 只覆盖 next_action**：若未来 render 读别的 Decision 字段，
   需要同步扩展视图（当前 render 只读 blocked/retry_hint/kind）。
7. **`MAX_PROMPT_LINES` 是同源常量**：compose 侧保留字面量 100 供 to_json/测试使用，
   与 `render.MAX_PROMPT_LINES` 相等由测试锁（不 import render 到模块级）。

---

## 10. 文件清单

```
Plugins/ops/pipeline/compose.py        # 组合层（新增；含 _DecisionBlackboard 只读视图）
Plugins/ops/tests/test_compose.py      # 34 条验收（新增）
docs/design/P5-COMPOSE.md              # 本文件（新增）
```

不改动：`loop.py / nextstep.py / persist / hooks / prompts / tasks / engine/**`；
P5-A/B/C/E 的文件在 merge 中**逐字节保留**（本轨零修改）。
