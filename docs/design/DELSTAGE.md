# DELSTAGE：删除 stage 影子代码 + gates 模块迁移

> 日期：2026-12-06 · 执行：DELSTAGE 轨 · 分支 **`wip/delstage`**（基于 `origin/wip/integration-v2 @89858ff`，**不推 main**）
> 目标：v2 设计已废弃 stage 契约层（StageId/StageSpec/scheduler/stage machine），把仍被消费的
> 「gate id → 纯谓词」**只搬不改**迁到 `pipeline/gates.py`，其余 stage 影子代码删除；运行时零改动。

## 0. 结论速览

| 指标 | 结果 |
|---|---|
| 删除文件 | **3 个**：`pipeline/scheduler.py`(654)、`tests/test_stage_registry.py`(405)、`tests/test_scheduler_shadow.py`(405) |
| 新增文件 | **2 个**：`pipeline/gates.py`(316)、`tests/test_gates.py`(275) |
| stage_registry | 739 行 → **55 行兼容 shim**（只 re-export gates；stage 机 API 删除 684 行） |
| 净删行数 | **代码净删 ≈1445 行**（tracked +179/−2215，新增代码 gates/test_gates +591；含本文档后总变更 +948/−2215 = 净 −1267）目标 ≥1.2k ✅ |
| 迁移门 | GateResult / GATES / 7 谓词 / HOOK_GATE_HINTS / evaluate_gate / achieved_ratio_target **原样迁入** `pipeline/gates.py` |
| 运行时引用 | engine/hooks/tools/scripts 对 stage_registry / scheduler / StageSpec **0 引用**（删除安全） |
| 测试 | 全量 `pytest -q --continue-on-collection-errors`：**before 9 failed/1984 passed/9 skipped** → **after 6 failed/1960 passed/9 skipped**（剩余 6 红 = clean-main 既有环境红，**0 新红**）；char **29/29** |

## 1. 盘点（盘点命令与分类）

盘点命令（在 `wip/integration-v2 @89858ff` 工作树上）：

```bash
git grep -n "stage_registry\|scheduler\|StageId\|StageSpec\|STAGE_TO_TASK_TYPE\|HOOK_GATE_HINTS\|next_stage\|shadow_decision"
```

| 符号 | 定义处 | runtime（engine/hooks/tools/scripts） | tests | docs | 处置 |
|---|---|---|---|---|---|
| `stage_registry` | `pipeline/stage_registry.py` 739 行 | **0** | 3 文件（test_stage_registry / test_scheduler_shadow / test_task_registry） | 6+ 设计/handoff | gate 部分迁 `gates.py`；stage 机删除；文件留 shim |
| `scheduler` / `pipeline.scheduler` | `pipeline/scheduler.py` 654 行 | **0** | test_scheduler_shadow（405 行） | 设计文档 | **删除**（含测试） |
| `StageId` | `pipeline/contracts.py:270` | 0（直接 import） | 7 文件（Blackboard/契约测试当 **shape** 用） | 设计文档 | **保留**（shape，见 §5） |
| `StageSpec` | `pipeline/contracts.py:693` | 0 | 5 文件（fixture/JSON 往返测试） | 设计文档 | **保留**（shape，见 §5） |
| `STAGE_TO_TASK_TYPE` | `stage_registry.py:152` | 0 | 0（仅 stage 机自检/调度器） | 0 | **删除**（随 stage 机） |
| `HOOK_GATE_HINTS` | `stage_registry.py:436` | 0 | test_stage_registry / test_task_registry | P5 设计 doc | **迁 `gates.py:296`** |
| `next_stage` | `scheduler.py` | 0 | test_scheduler_shadow | 设计文档 | **删除** |
| `shadow_decision` | `scheduler.py` | 0 | test_scheduler_shadow | 设计文档 | **删除** |
| `GateResult` / `GATES` / `evaluate_gate` | `stage_registry.py:185-456` | 0 | test_stage_registry / test_task_registry | 设计文档 | **迁 `gates.py`** |

**关键结论**：`Plugins/ops/engine`、`hooks`、`tools`、`scripts` 对 stage 机（stage_registry /
scheduler / StageSpec 实例）**零引用** —— 所以删除只影响 `pipeline/` 与其测试，不改任何运行时行为。

> 注：`tools/registry.py` 的 `STAGES` / `TASK_STAGE` / `stage_tools()` **不是** stage 机残留：
> runtime `engine/plan/actions.py:171-198` 用 `TASK_STAGE` 生成「本步该用哪些工具」提示，
> root `tests/test_tool_registry.py` 也锁它；本轮不动（也不在写域）。

## 2. 迁移映射（`stage_registry.py` → `pipeline/gates.py`，只搬不改）

| 原位置（stage_registry.py） | 新位置（gates.py） | 内容 |
|---|---|---|
| L185-209 | L45-70 | `GateResult`（ok/reasons/back_edge/validate） |
| L212-235 | L72-95 | `_have()` / `_ratio()` |
| L238-258 | L98-118 | `_TARGET_CACHE` / `achieved_ratio_target()`（仍从 stop_policy 读，不复制阈值） |
| L261-274 | L121-135 | `s0_intake_gate` |
| L277-306 | L137-167 | `s1_profile_gate` |
| L309-320 | L169-181 | `s2_route_gate` |
| L323-340 | L183-201 | `s3_select_plan_gate` |
| L343-362 | L203-223 | `s4_implement_gate` |
| L365-403 | L225-264 | `s5_verify_gate`（未达标 back_edge=S4） |
| L406-420 | L266-282 | `s6_sediment_gate` |
| L423-432 | L284-294 | `GATES`（7 个 id → 谓词） |
| L434-444 | L296-305 | `HOOK_GATE_HINTS`（gate → hooks/ops_gate.py 真门名） |
| L447-456 | L307-316 | `evaluate_gate`（未注册显式报错，不静默放行） |

**行为等价性**：谓词函数体逐行搬移，唯一改动是模块头/import（`from .blackboard import CardSpec`）
与删除 stage 机 API。测试 `test_gates.py` 重新锁住同一批场景（S0–S6 + 真门映射 + 阈值单一来源）。

## 3. 删除清单

| 文件 | 行数 | 处置 | 理由 |
|---|---|---|---|
| `Plugins/ops/pipeline/scheduler.py` | 654 | **删除** | `next_stage`/`shadow_decision` 是 stage 机影子；无任何 runtime/测试外引用 |
| `Plugins/ops/pipeline/stage_registry.py` | 739 | **替换为 55 行兼容 shim** | stage 机（SPECS/BY_ID/STAGE_TO_TASK_TYPE/工具别名/prompt 映射）删除；只剩 gate re-export |
| `Plugins/ops/tests/test_stage_registry.py` | 405 | **删除** | 6 类断言中 stage 机部分随实现删除；gate 部分重写为 `test_gates.py` |
| `Plugins/ops/tests/test_scheduler_shadow.py` | 405 | **删除** | 被测对象 `pipeline/scheduler.py` 已删 |
| **合计删除** | **2203** | | |

新增/改写：

| 文件 | 行数 | 内容 |
|---|---|---|
| `Plugins/ops/pipeline/gates.py` | 316 | 门判定层唯一入口（§2） |
| `Plugins/ops/tests/test_gates.py` | 275 | 7 谓词场景 + HOOK_GATE_HINTS 真门存在性 + 阈值单一来源 + stage 机不许复活 |
| `Plugins/ops/pipeline/stage_registry.py`（改） | 55 | 兼容 shim：`GATES`/`HOOK_GATE_HINTS`/`GateResult`/`evaluate_gate`/7 谓词 re-export |
| `Plugins/ops/pipeline/task_registry.py`（改） | 897→930 | 新增 `_gate_binding_problems()`：loader + `validate()` 从 `pipeline.gates` 取 gate/hook 单一来源（fail-closed） |
| `Plugins/ops/pipeline/__init__.py`（改） | 25→27 | docstring/`__all__` 加 `gates` |
| `Plugins/ops/tests/test_task_registry.py`（改） | 796→816 | 改 import `pipeline.gates`；工具表直接按路径加载 `tools/registry.py`；runtime 清单去掉已删 scheduler |
| `Plugins/ops/tests/test_blackboard_fields.py`（改） | 1 行 | fixture 里的 `stage_spec_source` 不再指向已删的 stage_registry |
| `Plugins/ops/tests/test_code_map.py`（改） | 112→129 | 地图覆盖 `pipeline/`；锁「已删 stage 机文件不在图上」 |
| `scripts/gen_code_map.py`（改） | 343→368 | 新增 ⑩ pipeline 组（9 个模块）+ 收集 pipeline/*.py |
| `docs/CODE_MAP.md`（重生成） | 268→283 | 164→**173** 个文件（+9 pipeline 模块；scheduler/stage_registry 本来不在图上） |

## 4. 同步修改点

1. **task_registry 校验从 gates 取**：`_gate_binding_problems()` 校验两条单一来源 ——
   `spec.gate in gates.GATES`（且可调用）与 `spec.hook_gates == gates.HOOK_GATE_HINTS[gate]`；
   在 loader（import 期 fail-closed）与 `validate()` 两处都执行。
2. **pipeline/__init__**：`gates` 加入包导出（`from pipeline import gates` 可用）。
3. **tests**：`test_task_registry` / `test_blackboard_fields` 的引用改到 gates/去 stage 机化；
   `test_gates` 接管门覆盖；`test_code_map` 扩展到 pipeline 层。
4. **CODE_MAP/gen_code_map**：pipeline 层纳入地图（此前完全没被覆盖），gates.py 可见、
   删除的 stage 机文件不得出现。
5. **未改**：`engine/loop.py`、`engine/nextstep.py`、`engine/persist.py`、`hooks/ops_gate.py`
   一行未动；`docs/` 历史设计文档不改写（见 §5）。

## 5. 未删 / 未改原因（诚实清单）

| 对象 | 为什么留着 | 下一轮怎么处理 |
|---|---|---|
| `contracts.StageId` / `StageSpec` / `Fallback` / `STAGE_ORDER` | 它们是**形状层**不是 stage 机：`Blackboard.stage`（现为展示字段）、`stage_spec`/`stage_spec_source` 字段、JSON schema 仍在用；删除要连带改 Blackboard schema、render stage 视图与 5 个测试（P3 拆分范围） | P3 清理：Blackboard 去掉 stage_spec 后一起删 |
| `blackboard.stage` / `stage_spec` / `stage_spec_source` 字段 | 同上（P2-A 契约，测试锁 JSON 往返）；删字段是 schema 变更，需要单独迁移 | P3 |
| `pipeline/stage_registry.py` 55 行 shim | 任务要求保留一版 re-export，给仍在旧路径取门的调用方/外部脚本续命；**不提供任何 stage 机 API**（`SPECS`/`BY_ID`/`STAGE_TO_TASK_TYPE` 访问即 AttributeError） | 下一轮确认无外部 import 后删除（本 shim 头已注明） |
| `pipeline/shadow.py` 的 `_stage_spec()` 可选探测 | 它是**可选依赖**：找不到 StageSpec 注册表时降级 `stage_spec=None`（P0-D 行为，渲染 `—`），不崩不编；shadow 本身是 P1-B 只读影子，不在本任务删除清单 | 随 StageSpec 形状清理一起删探测分支 |
| `engine/stage_prompt.py` | 是**现行运行时**的 stage 模板渲染（loop status 用），不在 `pipeline/` stage 机范围；改它属于运行时改动，本任务明确禁止 | 不在本任务 |
| `tools/registry.py` 的 `STAGES`/`TASK_STAGE`/`stage_tools` | 非死代码：`engine/plan/actions.py` 运行时消费 `TASK_STAGE` 生成工具提示；root 测试锁它 | 不动 |
| 历史设计/handoff 文档（`docs/design/P2-ACCEPTANCE.md`、`P5-*.md`、`2026-12-06-pipeline-blackboard-design.md`、`updates/handoff/P2-B-NOTES.md` 等） | 历史记录不改写（否则无法追溯当时设计）；其中「scheduler/stage_registry」是当时事实 | 以本文为准；P3 文档归档时统一标注 |

## 6. 测试与验收（实际数字）

### 6.1 全量（容器 `qwen38-yuebin-dflash2`，`python3 -m pytest -q --continue-on-collection-errors`）

| 时点 | 结果 | 说明 |
|---|---|---|
| before（`89858ff` 干净工作树） | **9 failed, 1984 passed, 9 skipped**（798.74s） | 6 个 clean-main 既有环境红 + 3 个 stage 机自身红（scheduler×2 + stage_registry×1） |
| after（本分支改动后） | **6 failed, 1960 passed, 9 skipped**（816.39s） | 3 个 stage 机红随文件删除消失；**没有新增红** |

既有 6 红（与 clean main 基线一致，非本任务引入）：

```
test_hook_assembly.py::TestStageContract::test_staged_copy_contains_the_hook_script
test_baseline_ref.py::TestBaselineRef::test_cases_matrix
test_card_index.py::TestReferencePathsExist::test_repo_paths_in_reference_section_exist
test_depth_rules.py::TestDepthRules::test_cases_matrix
test_evidence.py::TestEvidence::test_cases_matrix
test_ingest_check.py::TestSchemaContract::test_cases_matrix
```

### 6.2 char 快照

`pytest -q Plugins/ops/tests/test_characterization.py` → **29 passed**（141.98s；输出逐字节不变；
`loop/nextstep/persist/brief` 运行时未改，char 不该有 diff —— 实测无 diff、无需重生成快照）。

### 6.3 定向测试

```
pytest -q test_gates.py test_task_registry.py test_code_map.py test_blackboard_fields.py \
  test_blackboard_shadow.py test_blackboard_render.py test_pipeline_contracts.py \
  test_decision_table.py test_render_task_card.py test_stop_policy.py
→ 414 passed, 2 skipped
```

## 7. 回滚

本分支只在 `wip/delstage`（不推 main），回滚粒度：

1. **整体回滚**：`git checkout wip/integration-v2`（或 `git revert <merge/commit>`）；运行时从未被改，回滚无副作用。
2. **单独回滚 shim**：`git checkout 89858ff -- Plugins/ops/pipeline/stage_registry.py` 恢复旧注册表，
   同时恢复 `scheduler.py` 与两个测试文件 → 回到 P2-B 影子形态（gates.py 可继续共存，无 import 冲突）。
3. **兼容性**：`pipeline.stage_registry.GATES` 等旧 import 路径由 shim 保持可用一版，
   下游外部脚本不会因本次删除立即 break；shim 头已标 DEPRECATED。

## 8. 复现命令

```bash
# 分支
git clone git@github.com:benyuereal/tookit-skills.git /workspace/delstage
cd /workspace/delstage && git fetch origin wip/integration-v2
git checkout -b wip/delstage FETCH_HEAD

# 盘点
git grep -n "stage_registry\|scheduler\|StageId\|StageSpec\|STAGE_TO_TASK_TYPE\|HOOK_GATE_HINTS\|next_stage\|shadow_decision"

# 全量 + char
python3 -m pytest -q --continue-on-collection-errors
python3 -m pytest -q Plugins/ops/tests/test_characterization.py

# CODE_MAP 重生成（pipeline 层纳入地图）
OPS_REPO_ROOT=$PWD python3 -I scripts/gen_code_map.py
```
