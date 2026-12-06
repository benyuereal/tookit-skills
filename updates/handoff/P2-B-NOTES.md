# P2-B 交接：StageSpec 注册表 + scheduler 影子（不接 loop）

- 日期：2026-12-06
- 交付：`Plugins/ops/pipeline/stage_registry.py`（新，7 StageSpec）、
  `Plugins/ops/pipeline/scheduler.py`（新，`next_stage` / `shadow_decision`）、
  `Plugins/ops/tests/test_stage_registry.py`（17 项）、
  `Plugins/ops/tests/test_scheduler_shadow.py`（22 项）
- 状态：**影子，不接入任何运行时路径**。`loop.py` / `nextstep.py` / `persist` /
  `hooks` 一行未改；真实流转仍由 loop/nextstep 决定。
- 与 P2-A 的关系（已联合验证）：P1-B 的硬缺口 `stage_spec_source` 由本文件
  补齐 —— P2-A（commit 6df9c14，字段签名已冻结）的 `shadow._stage_spec()`
  会自动发现 `pipeline/stage_registry.py`：两卡实测 `Blackboard.stage_spec`
  已非空（`stage_spec_source = Plugins/ops/pipeline/stage_registry.py`，
  0 告警），`shadow_compare().ok=True`（unexplained=0）。
  P2-A 的实际接口：`BY_ID: dict[StageId, StageSpec]`、`SPECS: tuple`、`by_id()`、
  `get_spec()` 别名；`contracts/blackboard` 不 import 本注册表（只在 shadow 延迟 import）。

---

## 1. 7 个 StageSpec（唯一注册表）

声明顺序 = `contracts.STAGE_ORDER`；`SPECS` 是 tuple，`BY_ID` / `get_spec()` /
`by_id()` 按 id 取。每条字段：`id / purpose / requires / tools / produces /
gate / fallback / prompt_template`（全部 JSON 可往返，gate 只存 id）。

| stage | 职责 | 入口 requires | 出口 produces | 出口 gate | fallback（唯一契约） | prompt 模板 |
|---|---|---|---|---|---|---|
| S0 intake | 接手卡 + 首条可 claim 基线 | spec | spec, baseline_receipt | `s0_intake_gate` | retry 1, **stop**（卡面契约错误无法继续） | `prompts/stages/no_candidate.md` |
| S1 profile | 冻结画像（三数 + 归因证据） | baseline_receipt | roofline_snapshot, pmc | `s1_profile_gate` | **goto S0**（口径矛盾回卡面） | `no_candidate.md` |
| S2 route | 按 binding 出候选 | roofline_snapshot | route_decision | `s2_route_gate` | retry 2 | `no_candidate.md` |
| S3 select_plan | 选候选 + 可证伪计划 | roofline_snapshot | design, plan | `s3_select_plan_gate` | retry 1 | `has_candidate.md` |
| S4 implement | 实现/变体 + ISA 对账 | roofline_snapshot | impl_code, build, isa_sidecar | `s4_implement_gate` | **goto S2 + mark_refuted**（实现失败重路由） | `has_candidate.md` |
| S5 verify | 复测口径 + 性能达标 + 证据链 | baseline_receipt, roofline_snapshot | receipts, verdict | `s5_verify_gate` | retry 1（未达标走 **back_edge→S4**，见 §3） | `has_champion.md` |
| S6 sediment | 蒸馏 knowledge / 封死方向 | receipts | knowledge_update, sediment | `s6_sediment_gate` | 0（终点） | `has_champion.md` |

### 工具 id：全部由 `tools/registry.py` 派生（不手写清单）

- `STAGE_TOOL_ALIASES`：S0 intake / S1 profile / S2 route / S3 **select+plan** /
  S4 implement / S5 verify / S6 sediment —— 覆盖 registry 的 8 个流水线别名。
- `tools_for_stage()` = `tools/registry.py::stage_tools(alias)` 去重合并；
  `StageSpec.tools` 逐字等于该派生结果。测试双查：源码里**不许出现带引号的
  工具 id 字面量**；AST 断言 7 条 `StageSpec(tools=tools_for_stage(...))`。
- 当前派生（tools/registry.py 20 条）：S0=3、S1=5、S2=3、S3=3、S4=2、
  S5=10、S6=2。

### gate：影子谓词 + 真门映射

`GATES[gate_id]` 是**纯谓词**（只读 Blackboard，返回 `GateResult(ok, reasons,
back_edge)`；不读环境、不拦命令/写文件）。`HOOK_GATE_HINTS` 把 7 个影子 gate
指到 `hooks/ops_gate.py` 的真实门函数（测试断言这些函数存在且 callable）：

| 影子 gate | 真门（hooks/ops_gate.py） |
|---|---|
| s0_intake_gate | `_fake_card_gate`, `_read_loop_gate` |
| s1_profile_gate | `_perf_evidence_gate`, `_evidence_gate` |
| s2_route_gate | `_derive_gate`, `_library_swap_gate` |
| s3_select_plan_gate | `_derive_gate`, `_masked_stderr_gate` |
| s4_implement_gate | `_tool_gate`, `_perf_evidence_gate` |
| s5_verify_gate | `_t2_gate`, `_t4_report_gate`, `_evidence_gate` |
| s6_sediment_gate | `_sediment_gate` |

### prompt 模板

复用仓库现有 5 份状态模板（`Plugins/ops/prompts/stages/`），7 stage 按语义映射
（no_candidate / has_candidate / has_champion）。**没有**新造 7 份 per-stage
模板：那会和 `engine/stage_prompt.py` 形成第二套真源；拆 per-stage 放在
stage_prompt 接入 scheduler 时一次做（见 §5 残留）。

---

## 2. scheduler 接口

```python
from pipeline import scheduler as SCH

dec = SCH.next_stage(bb)        # 纯函数：Blackboard -> StageDecision
rep = SCH.shadow_decision(bb, card)  # 影子报告（dict，JSON 可往返）
```

`StageDecision`（`to_dict()` JSON 可往返）：
`stage / next_stage / task_type / kind / should_advance / blocked / reasons /
action(contracts.Action) / gate / fallback`。

`kind`：`advance`（出口门过→后继）/ `stay`（原地用工具继续）/ `fallback`
（执行 StageSpec.fallback：S4→S2、S1→S0）/ `back_edge`（S5 性能未达标→S4）/
`finish`（停判/终态）/ `blocked`（缺入口产物 / 黑板非法 / 停判 blocked）。

`shadow_decision(bb, card)` 报告键：`policy, shadow, card, stage, next_stage,
task_type, kind, should_advance, blocked, reasons, action, gate, fallback,
mapping, compare`。`card` 可以是卡名（str/Path，只用文件名）或
`{"name": ..., "plan": nextstep.plan_next() 的结果}`；**不读卡、不跑 plan_next
（2–6s 且会 print）**，plan 由 loop.py 算好注入。

`compare` = 与 `nextstep.plan_next` 的逐项对账：`stage / task_type /
action.kind / cmd / n_pending / blocked`，每项 `match` 或 `explained`（非 match
必须有 `explain`）。`mapping` = implement / ab_test / claim 三类 task_type 的
双向映射表（registry 的 task_type→stage 与 scheduler 的 stage→task_type 对账，
3/3 自洽）。

决策优先级（写死并测）：**停判 > 失败回退（S4/S1）> 缺入口产物 blocked >
出口门 > 原地继续**。

---

## 3. 影子输出（本次实测，两张真实卡）

构建：`bb = shadow.build_blackboard(card, plan=plan_next(card))`（P2-A 影子已
自动带上 StageSpec）。两卡 `stage=s5_verify`，性能目标未达标：

| 卡 | achieved/achievable | 目标 | 决策 | next_stage | action |
|---|---|---|---|---|---|
| op-moe-layer-l1 | 89.67/213.90 = **41.9%**（已触当前 grid 天花板 89.67/90） | 70% | `back_edge` | **s4_implement** | `fallback`（payload source=gate.back_edge） |
| op-flash-mla | 38.13/119.68 = **31.9%**（分母 rank-3 旧 schema） | 70% | `back_edge` | **s4_implement** | `fallback` |

（Blackboard 侧候选数：moe 66 条 / flash 65 条；其中 todo+doing = 34 / 9，
与 plan_next 的 `n_pending` 20 / 1 之差见下表 n_pending 行。）

理由（报告原样）：
- moe：`性能目标未达标：achieved/achievable=41.9% < 70%；已触当前配置天花板
  （89.67/90.00 TF）→ 只能改 grid/实现 ⇒ 回 S4 继续实现新候选`
- flash：`性能目标未达标：achieved/achievable=31.9% < 70% ⇒ 回 S4 继续实现新候选`

### 与 `nextstep.plan_next` 的 diff 结论（两卡同构，`compare.ok=True`）

| diff 项 | plan_next | scheduler | 结论 |
|---|---|---|---|
| **stage** | `implement` → s4_implement | s4_implement | **一致（4/6 match）** |
| task_type | `implement` | `implement` | 一致 |
| action.kind | `implement` | `fallback` | explained：plan.action 是 nextstep 的 task_type 动作名（`ACTION_KIND_BY_TASK` → `implement`）；scheduler 的 kind 是**控制动作**（回边=fallback；advance/stay 时按 task_type 映射 ActionKind） |
| cmd | 空 | 空 | 一致（implement 是手写代码，无引擎命令） |
| **n_pending** | moe 20 / flash 1 | moe 34 / flash 9 | explained：plan_next 已按方向预算/已走完层过滤；Blackboard 候选池未过滤（P2 接入用 plan 注入过滤结果） |
| blocked | False | False | 一致 |

**映射表**（task 要求的 implement/ab_test/claim）3/3 自洽：
`implement→s4_implement`、`ab_test→s5_verify`、`claim→s6_sediment`（registry 的
`TASK_STAGE` 反查与 scheduler 的 `STAGE_TO_TASK_TYPE` 双向一致；S3/S4 共用
`implement` 是已知多对一）。

结论：**影子与旧规划在「下一步做什么 stage」上 100% 一致（2/2 卡）**；差异只在
「动作名/候选过滤口径」两处，均有解释，属于 P2 接线时用 plan 注入收敛的已知项。

---

## 4. 接入 loop 的接口与顺序（P3 施工单）

前提：P1-B/P2-A 已把 `shadow.build_blackboard(card, plan=...)` 做成只读构建器；
本轨不接运行时。按「先只读影子 → 再渲染 → 再动作建议 → 最后门/回退生效」推进，
每步都能用开关回滚：

1. **只读构建**（默认开）：`loop.py status/next` 在 `OPS_BB=1` 时构建
   `bb = shadow.build_blackboard(card, plan=plan_next(card))`，**不改变任何输出**。
2. **双渲染对账**（P1-B 已有）：brief/status/stage 三视图用 `Blackboard.render`
   + `stage_spec=registry.get_spec(bb.stage)` 渲染，与旧输出 diff；行数上限
   `≤60` 由 render 的 clip 保证。`OPS_SCHED=0` 回旧路。
3. **scheduler 影子**：`rep = SCH.shadow_decision(bb, {"name": card, "plan": plan})`
   写 `runs/scheduler/<ts>.json` 并只打印一行摘要；**不执行 action、不改账本**。
   对账指标：`compare.ok`、`stage match`、`n_pending` 差异。
4. **动作建议接管**（`OPS_SCHED=1`，diff 收敛后）：`loop.py next` 的「下一步」
   优先用 `rep["action"]`（fallback/back_edge 时明确告诉 agent 回哪个 stage），
   仍保留 `plan_next` 的 `cmd` 作兜底；`should_advance/blocked` 进 status。
5. **stage prompt 换注册表**：`engine/stage_prompt.py` 改用
   `registry.get_spec(bb.stage)` 的 `requires/produces/gate/prompt_template`；
   7 stage 的 per-stage 模板在这一步一次性拆分（接渲染前不要提前造第二套）。 
6. **真门对账**：用 `HOOK_GATE_HINTS` 把影子 gate 与 `hooks/ops_gate.py` 真门
   并列跑：先只记录 `gate.ok` vs 真门 verdict 的 diff（影子），一致后由
   scheduler 的 gate 结果决定 stage 出口；`_ACTION_NEEDS_COMMAND` 类动作仍由
   引擎生成 command，scheduler 只给 stage/工具提示。
7. **fallback 生效**：S4 失败（最近 trial=REJECTED）→ 写 refuted + 回 S2；
   S1 口径矛盾（有实测但 roofline/分母 unknown）→ 回 S0；S5 未达标 →
   `back_edge` S4。生效前先用 `OPS_SCHED` 影子跑满一轮验证不误伤。

回滚：任何一步设 `OPS_SCHED=0`（或删掉调用点）即回旧路；本轨交付的两个文件
不被旧路径 import，删掉也不影响运行时。

---

## 5. 残留 / 未做（P2-B 明确不做）

1. **per-stage prompt 模板**：现复用了 5 份状态模板（7→5 语义映射）；拆成 7 份
   per-stage 模板放到 §4 第 5 步与 stage_prompt 一起做，避免两套真源。
2. **S3 的 task_type**：`STAGE_TO_TASK_TYPE[S3]=implement` 是已知多对一
   （nextstep 12 类没有 select/plan task_type）；`task_type_mapping()` 只对
   implement/ab_test/claim 三类做硬对账。
3. **budget / ledger 摘要**：P0-D Blackboard 没有 budget 字段（P2-A 已补
   BudgetState/LedgerSummary，本轨未消费）；预算类停判仍只认 `bb.stop` 注入。
4. **gate 不执行**：影子 gate 只判「出口证据是否齐」，不做真门那样拦命令；
   真门对账是 §4 第 6 步。
5. **ActionKind 动作**：scheduler 用 `contracts.ACTION_KIND_BY_TASK` 映射
   （P2-A 补的枚举）；需要 command 的 kind（run/measure/record）影子一律不选，
   用 analyze + 首个工具 id 承载 —— 等 loop 接管命令生成后再换。
6. **S0 fallback.stop**：契约写了「卡面契约错误即停」，但 scheduler 对非法
   Blackboard 走统一的 blocked fail-closed 路径（原因里带前几条校验问题），
   没有单独再走 stop；接线时以 blocked 为准。

## 6. 测试与验证命令

```sh
cd /workspace/tookit-skills
python3 -m pytest Plugins/ops/tests/test_stage_registry.py -q   # 17 passed
python3 -m pytest Plugins/ops/tests/test_scheduler_shadow.py -q # 22 passed
# 回归（P2-A 合入后的管线 8 文件，HEAD 6df9c14 + 本轨工作树）
python3 -m pytest Plugins/ops/tests/test_stage_registry.py \
    Plugins/ops/tests/test_scheduler_shadow.py \
    Plugins/ops/tests/test_blackboard_fields.py \
    Plugins/ops/tests/test_blackboard_shadow.py \
    Plugins/ops/tests/test_blackboard_render.py \
    Plugins/ops/tests/test_pipeline_contracts.py \
    Plugins/ops/tests/test_stop_policy.py \
    Plugins/ops/tests/test_tool_registry.py -q                # 229 passed
```

最终验证时间 2026-12-06 04:0x（P2-A commit 6df9c14 之后）。

测试锁定：7 stage 完整性 / 工具 id 全部派生 / gate 可调用且对得上真门 /
prompt 模板存在 / stage 渲染 ≤60 行 / JSON 往返 / fallback 契约 /
S4 失败→S2 / S1 口径矛盾→S0 / S5 未达标 back_edge / 缺入口 blocked /
非法黑板 fail-closed / 停判 finish / 纯函数（不改卡、不改 bb、不 print）/
与 plan_next 的 6 项 diff 全部有解释 / implement·ab_test·claim 映射 3/3。
