# P2-A：Blackboard 字段补全 + 枚举单源

日期：2026-12-06　轨：P2-A（task-43）　基线：tookit-skills HEAD ea324b7
交付：`Plugins/ops/pipeline/{contracts,blackboard,shadow}.py`、
`Plugins/ops/tests/test_blackboard_fields.py`、本文件。
边界：**仍不接运行时** —— loop / nextstep / brief / status / hooks 零改动，无 `OPS_BB` 开关。

## 一句话

把 P1-B 列的 **12 项缺口逐项补成字段/枚举**（10 项 closed、3 项 interface 等 P2 接线），
两张真实卡重跑 `shadow_compare()`：**unexplained=0**，`match` 从 10/12 升到 **18/16**，
4 个「枚举/字段缺口」diff 转 match；三视图仍在行数上限内（moe 48/12/43，flash 49/12/43）。

## 12 项缺口 → 字段 → 消费方（P1-B-NOTES 的清单）

| # | 缺口 id | P2-A 字段/枚举 | 填充来源（shadow） | 消费方 / 用途 |
|---|---|---|---|---|
| 1 | `binding_enum` | `contracts.Binding` / `BINDINGS`（10 值单源）+ `normalize_binding()` | `perf_targets.roofline_view().binding_raw` | brief/status 的「瓶颈」行；P2-B scheduler 的 route 判据 |
| 2 | `denominator_legacy` | `DENOMINATOR_POLICIES` 增 `legacy_roofline`（`contracts.LEGACY_ROOFLINE`） | rank-3 → legacy_roofline（质量不提升） | 渲染「分母=」；ADR-001 一致性断言 |
| 3 | `next_action` | `Action` + `ActionKind`（19 值）+ `Action.task_type` / `Action.requires_artifact` | `plan=` 注入（`build_blackboard`/`shadow_compare` 参数） | brief/status「下一步/命令/参数」；P2-B scheduler 入口判定 |
| 4 | `stop_policy` | `StopState.directive` / `directives` / `target_level` / `target_language` | `stop_decision=` 注入（P1-A `decide()` 输出，无损） | brief/status「停止判据/判据动作」；预算-停止单源 |
| 5 | `action_kinds` | `ActionKind` 19 值 + `contracts.ACTION_KIND_BY_TASK` 唯一映射表 + `action_kind_for_task()` | `plan.task_type`（无 task_type 的旧 plan 走兼容路径） | 12 类 task_type 全可映射，不再丢 `next_action` |
| 6 | `ledger_total` | `LedgerSummary`（total/rounds/accepted/rejected/inconclusive/other/last_ts/path） | `runs/loop/*.jsonl`（与 `loop.py::round_stats` 同去重键） | brief/status/stage「账本 N 条 / M 轮」 |
| 7 | `round_best` | `LedgerSummary.round_best_ms` | 全账本 `ACCEPTED*` 最小值（排除 `ACCEPTED_VS_TASK_BASELINE`） | 「本轮最好」不再受 history 5 条窗口截断 |
| 8 | `refutes` | `CandidateState.refutes:int=0` | `candidates[]`/`directions[]` 的 `refutes` + refuted 段 | 「已封方向」带计数；scheduler 方向预算 |
| 9 | `stage_spec_source` | `Blackboard.stage_spec` + `stage_spec_source` | 延迟 import `pipeline/stage_registry.py`（P2-B，见下） | stage 视图入口/出口/门/模板 |
| 10 | `budget` | `BudgetState`（budget_s/remain_s/remain_ratio/source/deadline_ts） | `OPBENCH_DEADLINE_TS` → `OPBENCH_BUDGET_S`+账本 ts → None | brief/stage「预算」行（<180s 带告警文案） |
| 11 | `evidence_freshness` | `FreshnessState`（kind/stale/why/record/n_records），`Blackboard.freshness` | `engine/perf_evidence.py::pmc_status/isa_status/trace_status`（单一真源） | brief/stage「新鲜度 pmc✓ isa✗（过期：…）」 |
| 12 | `variant_runnability` | `BestKnown.runnable: bool\|None` | AST 读 `_common.py::VARIANTS` + 候选 variant/id 映射 | 冠军行「⚠️ 当前不可运行」；P2 run 前置 |
| + | `candidate_level` | `CandidateState.level` 默认 `"unknown"`；`CANDIDATE_LEVEL_VALUES` | 缺 level 的候选/方向承载为 unknown（不再丢） | 候选数不再比旧 brief 少；`candidates.ids/count` 转 match |

## 枚举决策（每条都有 CI 锁，AST 读源码，不在运行期 import engine）

1. **binding 取并集做单源**：`BINDINGS = 10 值`（compute/memory/latency/**occupancy**/
   grid_quantization/padding/gather/**mixed**/**dispatch**/unknown）。不是「翻译两套」——
   翻译会掩盖新值。`tests/test_blackboard_fields.py::TestEnumSingleSource` 用 AST 读
   `perf_targets.BINDING_VALUES` 断言 `⊆ BINDINGS`；`normalize_binding()` 只归一
   历史别名（`launch→dispatch`、`memory_bound/bandwidth→memory`、`none/""`→unknown），
   认不出的 → unknown（fail-closed，幂等）。
2. **`legacy_roofline` 独立成档**：rank-3（旧 schema `roofline.achievable_tf`）以前被
   承载成 `dense_reference`（抬高 quality）。现在 `DENOMINATOR_BY_RANK[3] = legacy_roofline`，
   质量不提升；`DENOMINATOR_POLICIES` 5 档。
3. **ActionKind 只加不改**：8 旧值 + `card/explore/implement/ablate/isa/paired/claim/
   promote/deliver/sediment/fix` = **19 值**；`ACTION_KIND_BY_TASK` 覆盖 nextstep
   `TASK_TYPES`（12 类）+ `ACTION_ALIAS`（ab_test→run 等）+ 异常分支 stop/blocked。
   带 `task_type` 的 plan 走唯一映射表；**没有 task_type 的旧 plan 保持 P1-B 兼容路径**
   （run/measure/stop/blocked，其余仍 `next_action=None` + 告警，不硬塞）。
4. **ArtifactKind 补齐 tools/registry**：+att/stack/bench/ablation/diagnosis/closed_loop/status
   （P2-B StageSpec 的 requires/produces 需要表达这些工具产物）；`none` 不是 artifact。
5. **stage 别名单源**：`contracts.STAGE_NAMES` / `STAGE_NAME_TO_ID`（8 名 → 7 StageId，
   select/plan 都归 S3）+ `stage_id_from_name()`；与 `tools/registry.STAGES` 用 AST 锁一致。

## 序列化 / 兼容

- `Blackboard.SCHEMA_VERSION` 仍是 **1**：只**加可选字段**（全部带默认值），
  P0-D 时代 JSON（无 ledger/budget/freshness/stage_spec）可读，读出新字段默认值；
  未知字段仍拒绝（`expect_keys` fail-closed 不变）。
- 新字段 `to_dict/from_dict` 对称；真实卡上 `Blackboard.from_dict(json.loads(...)) == bb` 有测试。
- 旧渲染快照（`test_blackboard_render.py` 的 brief/status/stage 逐字快照）**未变**：
  新行全部「有数据才渲染」（空账本/无预算/无新鲜度时输出与 P1-B 完全一致）。

## 对账重跑（2026-12-06，headless 容器 /workspace/tookit-skills）

| 卡 | ok | match | explained | unexplained | brief/status/stage 行数 | diff_zero |
|---|---|---|---|---|---|---|
| op-moe-layer-l1 | ✅ | **18**（P1-B 10） | 5（P1-B 8） | **0** | 48/12/43（上限 60/40/60） | False（如实） |
| op-flash-mla | ✅ | **16**（P1-B 12） | 5（P1-B 6） | **0** | 49/12/43 | False（如实） |

转 match 的 4 个键（P1-B 缺口直接证据）：
`roofline.binding_view`、`roofline.stored.binding`（occupancy 现在合法）、
`candidates.ids`、`candidates.count`（level=unknown 不再丢候选）。
仍 explained 的（每条都有 explain，全部是**真实口径差异**，不是 bug）：
`roofline.stored.achieved_tf`（ADR-001 旧值 54.73）、`best.knowledge.*` /
`best.ms` / `best.base_json.ms` / `brief.best_ms`（三源最小值 vs 旧单源）、
`ledger.round_best`（旧窗口 vs 全账本）、`stage.best_ms`、`stage.ledger_n`（370 行 vs 369 有 tag 记录）。
`_MUST_MATCH` 组（roofline 五数 + `candidates.refutes_total`）**全 match**。

## P2-B 接线接口约定（与 p2b 已对齐，2026-12-06）

1. **StageSpec 注册表**（已交付，shadow 自动生效；contracts/blackboard **不 import** 它，避免循环）：
   ```python
   # Plugins/ops/pipeline/stage_registry.py
   BY_ID: dict[StageId, StageSpec]          # 主查询表
   SPECS: tuple[StageSpec, ...]             # 顺序 = S0–S6（**tuple 不是 dict**）
   by_id(stage_id) / get_spec(stage_id) -> StageSpec | None   # 两种别名都认
   ```
   `shadow._stage_spec()` 探测顺序 `get_spec → by_id → spec_for → get → BY_ID → SPECS`，
   失败一律 fail-open（`stage_spec=None` + 告警）；`Blackboard.validate()` 会拒绝
   `stage_spec.id != stage`（换 stage 必须同步换 spec）。
2. **plan 注入**：`shadow.build_blackboard(card, plan=...)` / `shadow_compare(card, plan=...)`；
   新 plan 必须带 `task_type`（12 类），可选 `cmd`、`requires`/`requires_artifact`
   （artifact kind 列表 → `Action.requires_artifact`）、`tool`、`stage`。
3. **停判注入**：`stop_decision=stop_policy.decide(...)`；与 plan 同时给时**停判以
   stop_decision 为准**（单源），plan 只提供 next_action；`shadow.stop_from_decision()`
   无损保留 `directive/directives/target`（P1-A 的 `to_blackboard_stop()` 会丢，影子不用它）。
   停判与动作冲突时 `_reconcile()` 以停判为准并告警（stop=true ⇒ finish/blocked）。
4. **字段签名已冻结**（p2b 已确认按此适配）：`Action{kind,reason,stage,tool,command,payload,
   task_type,requires_artifact}`、`StopState{...directive,directives,target_level,target_language}`、
   `CandidateState{...refutes}`、`BestKnown{...runnable}`、
   `Blackboard{...ledger,budget,freshness,stage_spec,stage_spec_source}`。
5. **scheduler/loop 接线的顺序建议**：
   ① `bb = build_blackboard(card, plan=plan_next(card), stop_decision=decide(...))`
   ② `status` 的下一步/停止/预算行改读 `bb.next_action` / `bb.stop` / `bb.budget`（先双渲染 diff）
   ③ `brief.py` 的账本/新鲜度/可运行性行改读 `bb.ledger` / `bb.freshness` / `bb.best.runnable`
   ④ 全部稳定后 `OPS_BB=1` 切默认、`OPS_BB=0` 回滚。

## 明确未做（硬边界）

- 不接 loop/nextstep/brief/status/hooks，不加 `OPS_BB` 开关（属 P2 收敛阶段）。
- 不判停、不判阶段、不执行工具：`stop`/`next_action`/`stage_spec` 只由调用方注入或从
  P2-B 注册表读；预算/新鲜度只**读**环境与 `perf_evidence` 判据。
- 不改 `P2-B/C/D` 文件（`stage_registry.py`/`scheduler.py` 归 p2b；contracts 不 import 它们）。

## 测试 / 复现

```sh
cd /workspace/tookit-skills
python3 -m pytest Plugins/ops/tests/test_blackboard_fields.py -q          # 28 passed
python3 -m pytest \
  Plugins/ops/tests/test_blackboard_fields.py \
  Plugins/ops/tests/test_blackboard_shadow.py \
  Plugins/ops/tests/test_pipeline_contracts.py \
  Plugins/ops/tests/test_blackboard_render.py \
  Plugins/ops/tests/test_stop_policy.py \
  Plugins/ops/tests/test_stage_registry.py \
  Plugins/ops/tests/test_scheduler_shadow.py -q                          # 219 passed
```

手工对账：

```python
import sys; sys.path.insert(0, "Plugins/ops")
from pathlib import Path
from pipeline import shadow
card = Path("Plugins/ops/skills/op-moe-layer-l1")
rep = shadow.shadow_compare(card)
print(rep["counts"], rep["fields"]["ledger"], rep["fields"]["freshness"])
```

## 已知风险 / 诚实清单

1. **卡是活文档**：`shadow_compare` 的 explained 条数会随数据变化；测试断言的是
   「unexplained=0 + 关键键必须 match + gap 状态」，不写死条数/ms。
2. **预算字段依赖注入**：测试环境没有 `OPBENCH_DEADLINE_TS`，`budget=None`（与旧 status
   的「—」一致）；真臂里由 harness 环境变量提供，渲染含「先落交付物」提示。
3. **候选池变大**：`refuted/stalled` 段的判死记录也承载进 `Blackboard.candidates`
   （status=refuted/stalled，可被 scheduler 过滤），所以 moe 66 条/flash 65 条；
   `candidates.ids/count` 用「旧 candidates 段交集」对账，不影响一致性。
4. **新鲜度 diff 不进 must-match**：判据是活文件 mtime/指纹，构建与对账之间证据被并发
   改写会差一档，故写成 explained（附原因），不制造抖动误报。
5. **P2-A 与 P2-B 并行**：`stage_spec` 自动探测依赖 p2b 的 `stage_registry.py`；未交付时
   fail-open 渲染「—」（P0-D 行为），不影响本轨其它字段与测试。
