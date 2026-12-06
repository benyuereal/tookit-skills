# FIX8 交接：跨分支测试对账（W1/W2 × FIX4/FIX1）

> 轨：FIX8（task-106）｜分支：`wip/fix8-reconcile`｜base：main `a57da12`（不推 main）
> 环境：容器 `qwen38-yuebin-dflash2`，容器内独立 clone `/workspace/fix8`；不跑 GPU
> 性质：**只改测试**（0 生产代码改动）；FIX4 是权威语义

## 0. TL;DR

- base `a57da12` 上复跑，3 条「跨分支红」实际是 **2 条失败 + 1 条仅在工作树带
  `runs/` 时红**（同一条用例在干净 clone 绿、在活卡工作树红）；三条**全部是
  测试过时 / 夹具不 hermetic，无生产代码回归**。
- 分类：
  1. `test_decision_table::test_tasks_injection_uses_p5a_contracts` —— **夹具
     不 hermetic**：活卡 `runs/` 派生 RECEIPTS + `ledger.total>0` ⇒ 剥掉实现证据后
     `has_records=True` 而 `has_impl=False` ⇒ `state.records_without_impl` 状态矛盾
     ⇒ Decision 被 blocked、command 为空。
  2. `test_v2_next_shadow::test_shadow_next_moe_key_rule_ids` —— **测试过时**：
     W1 分支 base `ea3d60f` 早于 FIX4；旧断言的是 R1 P1-9 点名的
     `executor.upstream.missing.<kind>` 双轨缺陷行为。
  3. `test_stage_prompt_v2::test_prompt_mode_appends_v2_segment` —— **测试过时**：
     W2 分支 base `5190cf6` 早于 FIX4；旧断言 `rule_id=` 依赖 executor 按
     SPEC evidence 存在性的双轨校验（FIX4 把 SPEC 归 external 放行）。
- 处理：更新 3 个测试文件（**未放宽**断言，新增「旧双轨命名不得回流」护栏与
  「真 blocked 三层同一 rule_id」用例）；本组 7 文件 **353 passed / 0 failed**。
- 测试改动 commit：`137a535`；本 notes 提交后分支 HEAD 见 `git log`。

## 1. 权威语义（对账基准）

| 来源 | 内容 |
|---|---|
| FIX4 `730879a` | producer 闭合（`pipeline/producers.py`）+ blocked 五字段单源（`pipeline/rules.RULES`）：decision/executor 的 upstream 判据与 rule_id **统一**成 `upstream.<谓词>`；SPEC 登记 `EXTERNAL_INPUTS`（upstream 放行）；真实三卡不再恒 blocked。R1 P0-1/P1-9 见 `docs/design/REVIEW-FIXES.md`。 |
| FIX1 合并 `e0a397b` | `TaskSpec.external_inputs`、`Action.blocked`、`Decision.to_action()` 与 FIX4 五字段收敛并存；card 采用 `upstream=()+external_inputs`。 |
| FIX4 冻结夹具 `tests/fixtures/live_cards/` | 真实卡的 Blackboard 快照 + `expected`：`clean__op-moe-layer-l1` → `compose_task=implement / compose_kind=agent / compose_executable=true / blocked=[]`；`live__op-moe-layer-l1` → `compose_task=deliver`（带 runs 的真卡路由会漂）。**这是本次判定的权威输入。** |

关键映射（FIX4）：`implement.upstream=(ROUTE_DECISION, PLAN)` 两个 ArtifactKind 都折算
谓词 `has_pending_candidates`（`producers.ARTIFACT_PREDICATE`）⇒ moe clean 态有
todo 候选 = 无缺口、可执行；缺口时 rule_id 只有 `upstream.has_pending_candidates`
一个名字。

## 2. 逐条对账

### ① `test_decision_table.py::test_tasks_injection_uses_p5a_contracts`

- base 干净 clone：**pass**（所以父任务书里的红未在干净树复现）。
- 在 `/workspace/tookit-skills`（工作树带真臂 `runs/`，moe 卡 ledger 379 条）实测
  **红**，失败点：
  ```
  assert decision.command.startswith("bash kernels/build.sh")   # command == ''
  blocked: 'state.records_without_impl'
  ```
- 根因：`_fixture()` 用真卡**现算** Blackboard（不是冻结夹具）；测试剥掉
  IMPL_CODE/BUILD/ISA_SIDECAR 后 `has_impl=False`，但活卡 `runs/` 仍派生
  `RECEIPTS` 证据且 `ledger.total>0` ⇒ `has_records=True` ⇒ 命中
  `INCONSISTENCY_CHECKS` 的 `state.records_without_impl` ⇒ Decision 被 blocked
  （blocked 时 command 必空）⇒ 断言红。干净 clone 没有 runs ⇒ 绿，**夹具不 hermetic**。
- 判定：**测试过时/环境依赖**（非代码回归；FIX4 的「有账本⇒has_records」是权威语义）。
- 改动：剥实现证据的同时清空运行态 —— `ledger=BB.LedgerSummary()`、`history=[]`、
  证据里再剔除 `RECEIPTS/VERDICT`；其余断言（implement 注入、自定义 command、
  duck-typed TaskSpec、非法注册表抛错）原样保留，**未放宽**。
- 保真：仍测「TaskSpec 注入生效 + 命令单源渲染」，只是输入变成卡面静态状态。

### ② `test_v2_next_shadow.py::test_shadow_next_moe_key_rule_ids`

- 改前红：`assert block["execution"]["executable"] is False`（实际 `True`），
  且期望 `execution.blocked` 含 `executor.upstream.missing.route_decision` / `.plan`。
- 跨分支缝证据：`git merge-base --is-ancestor 730879a 747240a` = **no**（W1 分支
  作者时的 base `ea3d60f` 不含 FIX4）；合入 main 时该用例未对账。
- FIX4 后真实语义：moe clean 态 `decision=implement / execution=agent /
  executable=true / blocked=[]`（FIX4 夹具 `expected.compose_executable=true` 同）；
  旧的双轨 rule_id 正是 R1 P1-9 判定的缺陷（`docs/design/DESIGN-REVIEW-v2.md`）。
  另：带 runs 的真卡会派生 IMPL_CODE ⇒ 路由漂到 `deliver`（`live__` 夹具
  `expected.compose_task=deliver`），所以旧断言连 `implement` 都不 hermetic。
- 判定：**测试过时**（旧断言锁的是被 FIX4 删掉的缺陷行为），不是代码回归。
- 改动（拆成两条，断言更严）：
  - `test_shadow_next_moe_task_contract_under_fix4`：消费 FIX4 冻结夹具
    `clean__op-moe-layer-l1.json`（先断言其 `expected` 与 FIX4 权威一致），
    再断言 v2 块 `implement/agent/executable=true/三层 blocked=[]`，
    并加护栏「旧 `executor.upstream.missing.*` 不得出现在汇总 blocked」。
  - `test_shadow_next_blocked_rule_ids_are_unified`：冻结 clean 黑板书变体
    （候选全 refuted + ledger total=1）⇒ 真缺口；断言 decision/execution/汇总
    **三层同一个** `upstream.has_pending_candidates`，且无旧双轨命名。

### ③ `test_stage_prompt_v2.py::test_prompt_mode_appends_v2_segment`

- 改前红：`assert "上游" in text and "rule_id=" in text`；实际有「上游：spec ✅」，
  但 `rule_id=` 不存在（末尾只有「被拒先解 rule_id，不要换方向」的「rule_id，」）。
- 根因：W2 分支 `56c18bd` base `5190cf6` 同样早于 FIX4。合成卡（只有
  candidates.yaml/shapes.yaml）在 FIX4 下 `has_spec=True`（SPEC 是 external，
  上游放行）、`has_roofline=False` ⇒ 路由 analyze、无 upstream 缺口 ⇒ render 不再
  输出缺口行。旧断言里的 `rule_id=` 来自 FIX4 前的 executor 双轨校验
  （SPEC 不在 evidence ⇒ `executor.upstream.missing.spec`），属被 FIX4 修掉的缺陷。
- 判定：**测试过时**；不是 render 丢语义（真 blocked 时 render 仍逐条渲染缺口）。
- 改动（不放松）：
  - 默认态断言改为 FIX4 渲染形状 `"上游：" in text`（instrument / 工具 / gate /
    命令断言全部保留）；
  - 新增 `test_prompt_mode_blocked_upstream_shows_rule_id`：注入 FIX4 冻结夹具的
    blocked 变体 → 断言 `上游：` + `rule_id=upstream.has_pending_candidates` +
    无 `executor.upstream.missing.`。文件头「v2 段含缺口 rule_id」的契约继续被锁，
    只是从「默认态」移到「真 blocked 态」。
- 说明：两处注入都 monkeypatch `pipeline.shadow.build_blackboard`（与同文件既有
  `test_empty_prompt_degrades` / `test_overlong_v2_segment_is_trimmed` 同一写法），
  不新增运行时接线。

## 3. 验证

### 本组 7 文件（要求全绿）

```sh
cd /workspace/fix8
python -m pytest \
  Plugins/ops/tests/test_decision_table.py Plugins/ops/tests/test_v2_next_shadow.py \
  Plugins/ops/tests/test_stage_prompt_v2.py Plugins/ops/tests/test_compose.py \
  Plugins/ops/tests/test_executor.py Plugins/ops/tests/test_task_registry.py \
  Plugins/ops/tests/test_render_task_card.py -q
```

- 改前：`349 passed, 2 failed`（③、②）；① 在干净 clone 绿、活卡工作树红（见 §2）。
- 改后：**`353 passed in 2.24s`（0 failed）**。
- 活卡状态复核：把 `/workspace/tookit-skills/.../op-moe-layer-l1`（含 `runs/`
  379 条账本与活 candidates）整卡拷入 clone 后再跑同一组 ⇒ **`353 passed`**；
  跑完已 `git checkout/clean` 还原 clone 卡数据（clone 内只有 3 个测试文件 modified）。

### 相关回归（非本组）

```sh
python -m pytest test_blocked_contract_unified test_pipeline_contracts \
  test_decision_executor_bridge test_arm_carryover_decision test_purpose_decision \
  test_task_decision_integration test_p4c_blocked test_design_consistency \
  test_evidence_producers -q
# → 122 passed, 1 xfailed, 1 failed
```

唯一红 `test_p4c_blocked.py::test_status_json_blocked_snapshot`（`status.blocked`
索引顺序 pmc/isa 快照漂移）**是 base 存量环境红**：W1-NOTES §6 已记录「在干净
main `ea3d60f` 上逐字复现、与 W1 无关」；本轨只改 3 个测试文件，不涉及该文件。

## 4. 边界 / 未做

- 未改任何生产代码（engine/pipeline/prompts/卡数据零改动）；v2 块与 prompt 的
  运行时行为完全不变。
- **char 快照未 regen**：`next --json` 的 `v2` 块内容随 FIX4 语义变化
  （executable/blocked 字段值），W1-NOTES §8 已声明 4 条 `next_json` 快照待安静
  窗口统一 `OPS_CHAR_REGEN=1` 重生成；本轨不碰快照（避免与安静窗口/其他轨冲突）。
- 若后续 `tasks/*/task.py` 的 upstream 再改（例如把 PLAN 从 implement upstream
  摘掉），② 的缺口 rule_id 断言会随语义变化而红 —— 这是有意的（锁权威语义）。
