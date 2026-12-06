# V2 运行时接线方案（shadow → next → prompt → 默认）

> 轨：V2-WIRE（task-97）｜分支：`wip/v2-wire-plan`｜性质：**纯文档，不改代码**
> 编写基线：`a181bab`（2026-12-06 12:1x 抓取；含 P4-A/B/C、P5-A/B/C/E/F、P5-D、FIX1/FIX3；
> DELSTAGE/FIX4/FIX5 在途）。**main 上 v2 模块存在但运行时零消费**（`loop_views` 内 `OPS_V2/compose` 引用实测=0）。
> 依据：`docs/design/P5-COMPOSE.md` §8、`docs/design/2026-12-06-pipeline-blackboard-design.md`（v2.1）§11、
> `docs/design/DESIGN-REVIEW-v2.md`（R1）、`docs/design/HARNESS-COMPAT-v2.md`（R2）。

## 0. TL;DR

1. 接线分四步：**W0 前置 → W1 next shadow → W2 prompt → W3 executor 只告警 → W4 默认开启**；W1 在 attempt-66 之后开始。
2. 开关三件套：`OPS_V2=shadow|next|prompt`（默认 `shadow`）、`OPS_TASKS=0|1`（默认 `0`）、`OPS_EXECUTOR=plan|apply`（默认 `plan`）。
3. 非法 env 一律降级到安全默认并 stderr 告警，禁止影响 `next`/`run` 的 rc。
4. 每阶段独立 commit + 独立回滚；char 快照有意变化逐条登记（W1 4 条 `next_json`、W4 3 条 `status_plain`）。
5. **不接**：executor 真正执行（auto 子进程 / MCP dispatch）、`stop_policy` 单源替换、harness 生成 CLAUDE.md 的改造（W2b 仅灰度注入 1 行 env）。

## 1. 接线范围

### 1.1 接（按阶段）

| # | v2 模块（main 已有） | 运行时接线点 | 阶段 | 开关 | 行为变化 |
|---|---|---|---|---|---|
| 1 | `pipeline/compose.plan_next`（compose.py:460） | `engine/loop_views.py::cmd_next`（:529，JSON 发射 :535）→ `next --json` 附加 `v2` 块 | W1 | `OPS_V2=shadow` | 仅新增键，旧字段逐字节不变 |
| 2 | `pipeline/render.render_prompt`（render.py:459）/ `render_task_card`（:316） | `engine/stage_prompt.render_stage_block`（:248）→ `status` 的 stage 块；`hooks/ops_session_start.py::_msg`（:37）→ SessionStart 上下文（任务卡段） | W2 | `OPS_V2=prompt` | 灰度；旧模板为 fallback |
| 3 | `pipeline/executor.plan_execution`（executor.py:828） | `engine/loop_run_gates.py::precheck`（:63）末尾 → run 前 upstream/gate 校验（只告警）；`record_result`（:959）事后比对 downstream（只记） | W3 | `OPS_EXECUTOR=plan` | 仅 stderr WARN，不改 rc/门序/账本 |
| 4 | `pipeline/task_registry.TASKS`（:770）/ `spec_for`（:776） | W2b 任务卡、W3 executor 的 TaskSpec 真源；W4 起工具清单 | W2/W3/W4 | `OPS_TASKS=0|1` | 0=旧工具清单，1=TaskSpec 真源 |
| 5 | `pipeline/decision.next_task`（decision.py:939） | 同 #1；W2 起 `OPS_V2=next` 时 `action/task_type/blocked/cmd` 以 decision 为权威（旧值存 `legacy`） | W2 | `OPS_V2=next` | 灰度；diff 对账继续 |

### 1.2 暂不接（明确边界）

- **executor 自动执行**：auto 模式的 `plan.command` 子进程执行、mcp 模式的 client 调用（executor 只产 `ExecutionPlan`）——留 W5/P6。
- **`record_result` 当门**：W3 只做「run 完成后比对 downstream、记差异」，不判失败、不进 claim/bench_std。
- **`prompts/tasks/*.md` 正文注入**：仍由 agent 按需读，不占上下文预算；W2b 只注入 `render_task_card`（≤40 行）。
- **`stop_policy` 单源替换**：4 处旧判停（escalation/perf_targets/ops_stop/harness budget）保留影子对账（P1-A），接线留 W5。
- **harness CLAUDE.md 生成改造**：仍由 harness 写静态模板；W2b 只加 `OPBENCH_TARGET_CARD` 注入（跨仓 1 行）。
- **DELSTAGE 范围**：`pipeline/gates.py` / 删 stage 影子归 task-95，本方案只依赖其结果。

## 2. 开关设计

解析集中在新文件 `Plugins/ops/pipeline/wire.py`（纯函数 + 5s 缓存；唯一实现，禁止各处直读 `os.environ`）：

```python
V2_ENV, TASKS_ENV, EXEC_ENV = "OPS_V2", "OPS_TASKS", "OPS_EXECUTOR"
def v2_mode() -> str:        # shadow | next | prompt（默认 shadow；缺失/非法 → shadow + warn）
def tasks_enabled() -> bool: # False（默认）| True
def executor_mode() -> str:  # plan（默认）| apply
```

| 开关 | 取值 | 默认 | 灰度行为 | 回滚 | 非法值 |
|---|---|---|---|---|---|
| `OPS_V2` | `shadow`/`next`/`prompt` | `shadow`（W1 起） | W2 先在内部卡跑 `next`/`prompt`；真臂灰度只在 attempt-67 用 `prompt` | `OPS_V2=shadow`；W1 无更低档位时 revert W1 commit | → `shadow` + stderr `[v2] invalid OPS_V2=...` |
| `OPS_TASKS` | `0`/`1` | `0`（W1–W3） | W1/W2 的 compose 内部强制 `tasks=TR.TASKS`（不受本开关影响）；W4 才翻默认 `1` | `OPS_TASKS=0` | 非 0/1 → `0` + warn |
| `OPS_EXECUTOR` | `plan`/`apply` | `plan`（W3 起；W1/W2 未接线=不校验） | W3 只 `plan`；`apply` 需 0 误拦 ≥2 次 attempt + FIX4 producer 闭合后单独 commit | revert W3/W4 commit；W3 前空值=未接线 | → `plan` + warn |

**fail-safe**：任一解析异常 ⇒ 回退「接线前行为」（shadow / 0 / 不校验）；env 只允许改变 v2 分支，不允许改变旧路径结果。

**回滚总则**：每阶段独立 commit（各 1–3 个），回滚 = revert 该阶段 commit 或设 env 回旧值；灰度期打 tag `v2-wire-w1`/`w2`/`w3`。

## 3. 分阶段

### W0 前置（不属于接线，但 W1 的硬前提）

- **合入在途分支**：FIX4 `wip/review-fixes`（task-93：producer 闭合 / blocked 五字段 / 命令占位符 / purpose 承接）、FIX5 `wip/fix5-order`（task-96：purpose_policy 顺序依赖 + char 规则）、DELSTAGE `wip/delstage`（task-95：`pipeline/gates.py`、删 stage 影子）。
- **char 重生成**：main `642958c` 明确「char snapshots 待最终重生成」；在最终 main 工作树 `OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q`，逐条 review（P4-B brief +6 行、P4-C blocked 五字段均为有意变更），快照单独 commit。
- **全量基线**：`pytest -q --continue-on-collection-errors`；干净 main 基线 = INT-1 终验 **8F/1985P/9S**（环境红：缺未跟踪 `runs/`、钩子装配源路径、`._*`），后续阶段只认「相对该基线 0 新红」。
- **attempt-66**：main 完成后起跑（**不接线**：不设三开关，`next --json` 无 `v2` 键）；产出 `design_metrics` 七项基线 + 三卡离线对账快照（`test_compose` 干净 fixture：5 match / 1 explained；运行态差异单列，R1 P0-5）。
- 回滚：未合即回滚；保留 `wip/integration-v2`。

### W1：`next --json` 附加 `v2` 块（shadow，默认开启）

- **行为**：`cmd_next` 在 `json.dumps(plan)` 前执行 `plan["v2"] = v2_shadow.build(a.card, plan)`；旧字段逐字节不变；v2 块只读，失败降级 `{"available": false, "error": "..."}`（绝不抛、不改 rc）。
- **`v2` 块 schema**（≤20 行 / ≤2KB，**不嵌 prompt 正文**）：
  `available`、`mode`、`signature`（11 布尔）、`decision{task_type,blocked[{rule_id,how_to_satisfy}]}`、`execution{kind,executable,gate,blocked[rule_id]}`、`prompt{key,available,lines,chars,sha256}`、`diff{task_type,blocked,explained[],unexplained[]}`、`notes[]`、`render_ms`。
- **diff 对账**：`task_type`（旧 `plan.action`/`task_type` → `v2_task_of_action` 映射表 → `decision.task_type`）与 `blocked`（旧 `blocked_by` vs 新 `rule_id` 集）；分 `match|explained|unexplained`；`unexplained` 非空 ⇒ stderr `WARN [v2] next diff unexplained=...`。已知 explained：silu 运行态 `stop`、v2 无 fix 类（R1 P1-5）。
- **文件**：新增 `pipeline/wire.py`（开关/缓存）、`engine/v2_shadow.py`（`build(card, plan=None)`：`shadow.build_blackboard`（shadow.py:1531）→`compose.plan_next`→摘要+diff；惰性 import，异常降级）；改 `engine/loop_views.py`（:529）；新增 `tests/test_v2_wire_shadow.py`。
- **char 29**：`fixtures/char_snapshots/{history_moe,op-moe-layer-l1,op-flash-mla,op-silu-mul}__next_json.txt` **4 条有意附加 `v2` 键**；其余 21 条逐字节不变（测试剔除 `v2` 后与原快照比对，锁「只增不改」）。
- **测试**：新测试 ≥10 条（schema / 旧键不变 / 降级不抛 / 非法 env / 缓存 / 三卡 diff 5+1 锁定 / 无写盘）；char 29（4 条 regen + 21 条不变）；全量 0 新红。
- **指标**：单卡 `next` 墙钟 ≤ +20%（5s 缓存后）、`render_ms` 落 v2 块、`unexplained` 计数。
- **回滚**：revert W1 commit（W1 是默认影子块、无更低档位；`OPS_V2=shadow` 仍带键，不能靠 env 关）。

### W2：`render_prompt` 接 stage_prompt / CLAUDE 上下文

- **行为 A（`OPS_V2=next`，灰度）**：`next` 的 `action/task_type/cmd/blocked_by` 由 decision+execution 权威给出，旧值存 `legacy`；仅 `OPS_V2=next|prompt` 生效；diff 日志继续写。
- **行为 B（`OPS_V2=prompt`）**：`status` 的 stage 块改由 `render.render_prompt(bb, spec)` 渲染（替换 v1 `prompts/stages/*` 手拼）；fallback 链：缺文件 / 空串 / 异常 / >`MAX_PROMPT_LINES`(100) 裁剪后仍 >60 行 ⇒ 回旧 `stage_prompt.render_stage_block`，stderr `[v2.prompt.fallback]` 计数。
- **行为 C（CLAUDE 上下文，W2b）**：`ops_session_start._msg`（:37）在 `OPS_V2=prompt` 且 target card 可解析时追加 `render_task_card`（≤40 行）+ `prompt_key` 一行；解析顺序：`OPBENCH_TARGET_CARD` env（需 harness 跨仓 1 行）→ cwd `tasks/*/task.md` 正则（`<卡>` 占位失败）→ 不注入（保持现状）。
- **`OPS_TASKS`**：`0`=prompt 用 v2、工具清单仍走 `tools/registry.py`（W2 默认）；`1`=任务卡/工具清单取 `TaskSpec.tools`（W4 默认）。
- **文件**：`loop_views.py`（next 权威化 + legacy）、`stage_prompt.py`、`pipeline/wire.py`、`hooks/ops_session_start.py`、`instrument/prompts/session_start.md`（同步硬规则，不内联动态段）、`pipeline/render.py`（仅暴露 fallback 所需常量/helper，不改渲染语义）、`tests/test_v2_prompt_wire.py`；跨仓 `toolkit-opbench/harness/launch.py`（`OPBENCH_TARGET_CARD`，单列）。
- **测试**：复用 P5-C 73 条（5 状态×12 task、≤100 行、禁止词、幂等）；新增 fallback 6 场景（缺文件/超长/异常/空串/非 str/文件被删）；`test_compose` 34 + `test_render_task_card` 73 不回退；char 29：默认 shadow ⇒ **0 diff**（灰度差异用单元 golden，不进 char）；全量 0 新红。
- **指标**：`v2.prompt.fallback` 次数=0、prompt lines/chars 分布、`next` 墙钟。
- **回滚**：`OPS_V2=shadow`（1 行 env 回 v1 渲染）、`OPS_TASKS=0`、revert W2 commit。

### W3：run 前 `executor.plan_execution` 校验（只告警，收集误拦）

- **行为**：`precheck` 旧门判定完成后（不改门序/短路），映射 `plan.action`→TaskSpec → `executor.plan_execution(bb, spec)`；`plan.blocked` 非空 ⇒ stderr 一行 `WARN [v2.executor] rule_id=... how_to_satisfy=... retry_hint=...`，**不并入拒绝、不改 rc/exit/账本**。`OPS_EXECUTOR=plan` 默认；`apply`（W4 候选）：blocked 时复用旧门拒绝文案并带 rule_id，**不新增拦截判据**。
- **记录（不判失败）**：run 完成后 `record_result(plan, artifacts)` 与 downstream 比对，差异只记 `[v2.executor.downstream]`。
- **误拦收集**：`scripts/design_metrics.py` 增 `v2_executor` 段（warn 次数 / 按 rule_id / 误拦=warn 但旧路径正常产出 claimable）；`scripts/analyze_transcript.py` 识别 `[v2.executor]` 行。
- **文件**：`loop_run_gates.py`（:63）、`v2_shadow.py`（复用缓存）、`pipeline/wire.py`（`OPS_EXECUTOR`）、`scripts/design_metrics.py`、`scripts/analyze_transcript.py`、`tests/test_v2_executor_warn.py`。
- **测试**：warn 不拦（同输入 rc/记录/门序不变）、blocked 分类与 rule_id、12 task 映射表、executor 异常降级不抛、char 29 **0 diff**（run 路径不入 char）、全量 0 新红。
- **指标**：warn 数 >0（链路活）、误拦 0、`rule_id` 覆盖率。
- **回滚**：revert W3 commit（`plan` 本身零拦截）；W3 后如需临时停用，`OPS_EXECUTOR` 空值视为未接线。

### W4：默认开启（按 attempt-66/67 指标）

- **默认翻转（单 commit，可整体 revert）**：`wire.py` 默认 `OPS_V2=prompt`、`OPS_TASKS=1`；`OPS_EXECUTOR` 保持 `plan`；`apply` 单独 gate（0 误拦 ≥2 attempts + FIX4 producer 闭合 + P1-9 双 upstream 语义统一后）。
- **进入条件**（`scripts/design_metrics.py::ACCEPTANCE_THRESHOLDS`，基线 attempt-65→以 attempt-66 复算）：①`engine_read_ratio` ↓≥30%（≤0.1236）；②`archaeology_thoughts.total_hits` ↓≥50%；③`time_to_first_run_s` 恶化 ≤20%；④`rule_id_coverage` ≥0.90；⑤`claimable_all=true`；⑥`records≥1`；⑦`run_calls≥1`。另加接线门：shadow `unexplained=0`、`v2.prompt.fallback=0`、executor 误拦=0、`next` 墙钟 ≤+20%。
- **char**：`status_plain` 3 条 +（next 权威化若影响旧字段）`next_json` 4 条一次性 regen（最终 main 工作树；逐条归因「v2 prompt/next 有意变更」）；全量 0 新红。
- **验证**：attempt-67（灰度：`OPS_V2=prompt`/`OPS_TASKS=1`/`OPS_EXECUTOR=plan`）对比 attempt-66；全 PASS ⇒ 合 W4；任一 FAIL ⇒ 先定位（`tool_usage_by_task`/`blocked_resolution`）再决定回滚。
- **回滚**：env 三开关回旧值（`OPS_V2=shadow OPS_TASKS=0 OPS_EXECUTOR=plan`）+ revert W4 commit；灰度期 tag `v2-wire-w3`。

## 4. 阶段汇总表

| 阶段 | 开关（灰度值） | 主要文件 | 测试门 | char 29 | 回滚 |
|---|---|---|---|---|---|
| W0 | 无（不接线） | FIX4/FIX5/DELSTAGE、char 快照、`updates/handoff` | 全量 0 新红；char 29 绿（regen 后） | 全量 regen + 逐条 review | 不合并 |
| W1 | `OPS_V2=shadow`（默认） | `pipeline/wire.py`、`engine/v2_shadow.py`、`loop_views.py`、`test_v2_wire_shadow.py`、4 快照 | 新测试 ≥10；旧键不变；全量 0 新红 | 4 条 `next_json` 有意变更 | revert W1 |
| W2 | `OPS_V2=next\|prompt`、`OPS_TASKS=0` | `loop_views.py`、`stage_prompt.py`、`hooks/ops_session_start.py`、`instrument/prompts/session_start.md`、`render.py`(helper)、`test_v2_prompt_wire.py`、跨仓 `harness/launch.py` | P5-C 73 + compose 34 + render 73 + fallback 6；全量 0 新红 | 默认 shadow ⇒ 0 diff | `OPS_V2=shadow` |
| W3 | `OPS_EXECUTOR=plan` | `loop_run_gates.py`、`v2_shadow.py`、`wire.py`、`scripts/design_metrics.py`、`scripts/analyze_transcript.py`、`test_v2_executor_warn.py` | warn 不拦 / 映射表 / 降级；全量 0 新红 | 0 diff | revert W3 |
| W4 | 默认 `prompt`/`1`/`plan` | `wire.py`（默认值）、char 快照 | 全量 0 新红；attempt-67 七项 + 3 接线门 | 3 `status_plain` +（若影响）4 `next_json` regen | env 回旧值 + revert W4 |

## 5. 风险与对策

| 风险 | 证据（R1/R2/实测） | 对策 |
|---|---|---|
| **双真源**：nextstep 与 decision 不一致 | R1 P0-1/2/3/6、P1-5：`DEFAULT_TASKS` 与真实 `TaskSpec` 漂移 5/12；`Decision.task` 丢 executor/tools/gate；真实三卡恒 blocked；silu 运行态 plan=stop | W0 先落 FIX4（producer 闭合/blocked 五字段/命令占位符）；W1 diff 门槛 `unexplained=0`；compose/decision **强制传 `tasks=TR.TASKS`**；双源期止于 W3，W3 后删 `DEFAULT_TASKS` 过渡表；每阶段可 flag/revert 回退 |
| **prompt 长度 / 上下文膨胀** | P5-C 预算 100 行、实测 54–58 行；v1 stage 块 ≤60 行；SessionStart 上下文不宜过长 | v2 正文不进 `next --json`（只给 lines/chars/sha256）；W2 fallback 链（缺文件/空/超长/异常→旧模板）；5×12 全量行数测试；SessionStart 只加 ≤40 行任务卡；测 `next` 墙钟 |
| **executor 误拦** | R1 P1-9 双重 upstream 语义（decision vs executor 两套 rule_id）；P0-3 三卡恒 blocked | W3 只 warn + 计数；`apply` 门槛 = 0 误拦 ≥2 attempts + producer 闭合 + P1-9 收敛；executor upstream 判定改为消费 `decision.blocked`（W3 前修） |
| **char / 输出耦合** | 4 条 `next_json` + 3 条 `status_plain` 会变；main `642958c` 仍待最终 regen | 每阶段列「有意 diff 清单」；最终 main 工作树统一 regen（禁止在灰分支生成快照）；旧键逐字节不变测试；harness 只读已知键（R2 ✅） |
| **性能 / 预算** | `next` 被 agent 高频调用；compose 需建 Blackboard + 读 global/states md | `wire.py` 5s 缓存（key: card mtime + ledger mtime）；`next` 墙钟门 ≤+20%；超限则 v2 块降级为仅 status 渲染 / 关闭入口 |
| **harness 兼容** | R2：16 项 14✅/2⚠（`_loop_evidence` 时区、CLAUDE.md 死路径、target-card）；FIX2 已修 P0/P1 | W0 先合 FIX2；每阶段跑 `pytest tests -q`（基线 424 passed）+ 重跑 R2 矩阵；W2b 需 `OPBENCH_TARGET_CARD`（跨仓 1 行）；attempt 前跑 `attempt-66-runbook` §1 前置 |
| **DELSTAGE 依赖** | `pipeline/gates.py` 未合 main（实测 MISS）；W2 fallback 需 v1 stage 模板 | W2 只在 DELSTAGE 合入后开始；`engine/stage_prompt.py` 保留为兼容层，`prompts/stages/*` 归档推迟到 W4 后；W1 glue 不 import stage_registry/scheduler |

## 6. 与 attempt-66 的关系

```
W0 合并（FIX4/FIX5/DELSTAGE）+ char 重生成 + 全量绿
  → attempt-66（不接线：无三开关，next --json 无 v2 键）
       产出 design_metrics 七项基线 + 三卡离线 diff 快照（5 match / 1 explained）
  → W1（shadow）→ W2（灰度 next/prompt）→ W3（灰度 plan）
  → attempt-67（灰度：OPS_V2=prompt / OPS_TASKS=1 / OPS_EXECUTOR=plan）
  → W4 默认开启（attempt-66 基线 vs attempt-67 指标）
```

- **硬约束**：attempt-66 期间不改运行时（W1 未合），它只作 W4 的**基线**；W1 在 attempt-66 报告归档（`attempt-66-subagent.md`）后开始。
- attempt-66 被环境阻塞 / INCOMPLETE（GPU 抢占、校准轮无代码写）⇒ W1 不受阻；W4 改用 attempt-64/65 基线并在报告注明（`design_metrics --compare baseline attempt-65`）。
- attempt-66 的 5 match / 1 explained 只在**干净 fixture** 成立（R1 P0-5：运行态会红）；W1 对账门槛用干净 fixture，运行态差异单列 explained 清单。

## 7. 不做 / 未决

- 不做：全自动 executor 执行（W5/P6）、`stop_policy` 单源替换（W5）、`brief.py`/status 全量切 Blackboard（P1-B 影子已完成，接线 W5）、卡内证据落盘层（P0-3 ArtifactRef 生产者）。
- 未决：`OPS_EXECUTOR=apply` 是否需要 `off` 语义（当前 `plan` 零拦截，回滚靠 revert）；W2b 是否值得注入整轮 prompt（当前只注入任务卡段，避免 SessionStart 重复）。

## 附录 A：每阶段验收命令

```sh
# char 29（W0/W4 需 regen）
OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q
python3 -m pytest Plugins/ops/tests/test_characterization.py -q            # 29 passed
# 接线专项（W1/W2/W3）
python3 -m pytest Plugins/ops/tests/test_v2_wire_shadow.py \
  Plugins/ops/tests/test_v2_prompt_wire.py Plugins/ops/tests/test_v2_executor_warn.py -q
# P5 全链路回归
python3 -m pytest Plugins/ops/tests/test_compose.py Plugins/ops/tests/test_task_registry.py \
  Plugins/ops/tests/test_render_task_card.py Plugins/ops/tests/test_decision_table.py \
  Plugins/ops/tests/test_executor.py -q
# 全量（相对 clean-main 8 红基线 0 新红）
python3 -m pytest -q --continue-on-collection-errors
# 指标（W4）
python3 -I scripts/design_metrics.py --attempt attempt-67 --compare baseline attempt-66 --json /tmp/m.json
# harness（跨仓）
cd /workspace/toolkit-opbench && python3 -m pytest tests -q
```

## 附录 B：变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-06 | 初稿：基于 main `a181bab`（P5 已合、DELSTAGE/FIX4/FIX5 在途） |
