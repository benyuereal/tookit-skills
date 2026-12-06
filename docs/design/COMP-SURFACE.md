# COMP-SURFACE：pipeline + hooks + tools 压缩报告

> 日期：2026-12-06 · 执行：COMP-SURFACE 轨 · 分支 **`wip/comp-surface`**（base main `d41882a`，**不推 main**）
> 目标（业主要求）：删影子/合 delstage/压缩 hooks+tools；W1/W2（`next --json` v2 块、
> `stage_prompt` v2 段）**逐字节不变**（char 快照冻结）。目标线：先 ≤8k，后调整 ≤6.5k。

## 0. 结论速览

| 指标 | before（main `d41882a`） | after（本分支） | 变化 |
|---|---|---|---|
| `pipeline/`（14 文件） | 12,569 | **8,690** | −3,879（−30.9%） |
| `hooks/`（含 3 个 `test_*.py`） | 4,091 | **3,372** | −719（−17.6%） |
| `hooks/` 生产代码（不含 test_*.py） | 2,879 | **2,160** | −719 |
| `tools/` | 800 | **628** | −172（−21.5%） |
| **surface 合计（raw，含 hooks 测试）** | **17,460** | **12,690** | **−4,770（−27.3%）** |
| **surface 生产代码（不含 hooks 测试文件）** | 16,048 | **11,478** | −4,570 |
| 其中：v2 链（W1/W2 必需，见 §5） | 10,824 | **8,064** | −2,760 |

**≤6,500 行不可达**：见 §5 的硬约束算术 —— 只要保 W1/W2 逐字节不变，决策/契约/渲染链
最低约 8.0k 行（本分支已把它从 10.8k 压到 8.06k）；再往下必须删链上模块或靠
COMP-TESTS 删测试 + 删"仅测试消费"的 validation/render 分支。

## 1. 合并 delstage（cherry-pick `f792c0a`，8a9a7e6）

`/workspace/delstage` 分支（wip/delstage @ f792c0a）在 integration-v2 上已完成
"删 stage 机影子 + gates 模块迁移"。本轮把它 **cherry-pick 到 main `d41882a`** 并解决 3 处冲突
（stage_registry 取 theirs；gen_code_map/CODE_MAP 取 main 行 union + 重生成）：

| 删除 | 行数 | 说明 |
|---|---|---|
| `pipeline/scheduler.py` | 654 | stage 机影子（`next_stage`/`shadow_decision`），runtime 0 引用 |
| `pipeline/stage_registry.py` 的 stage 机部分 | 763→27 | 只留 gates re-export shim（DEPRECATED） |
| `tests/test_scheduler_shadow.py` | 405 | 被测模块已删 |
| `tests/test_stage_registry.py` | 405 | 其中 gate 断言改写为 `tests/test_gates.py`（+275） |

| 新增/迁移 | 行数 | 说明 |
|---|---|---|
| `pipeline/gates.py` | 271 | 7 个 gate 纯谓词 + GATES/HOOK_GATE_HINTS/evaluate_gate；**P4-C 的 rule_id/how_to_satisfy**（main 在 stage_registry 上的新语义）一并保留 |
| `pipeline/stage_registry.py`（shim） | 27 | 兼容旧 import 路径，re-export + `_GATE_HOW/_fail/_rule_help` |
| `tests/test_gates.py` | +275 | gate 场景重新锁定（P2-B 原有断言） |

净效果：pipeline −1,073 行；`test_p4c_prompt_rules` 两条 stage 门断言靠 shim 补 `_GATE_HOW/_fail` 恢复绿。

## 2. 删 P1-B 影子（shadow 按 (b) 口径：构建器搬 compose 层，W1/W2 不动）

- **`pipeline/shadow.py` 2,133 → `pipeline/blackboard_build.py` 1,415 + `shadow.py` 13（5 行 shim 超集）**
  - 搬：`build_blackboard` + 卡产物读取/投影（roofline_view / ledger / base / knowledge /
    candidates / evidence / budget / freshness / stop 注入）全部原样；
  - 删：P1-B 对账机械 `shadow_compare` + `_MUST_MATCH`/`_DRIFT_REASON`/`_brief_old`/…363 行；
  - `shadow.py` 只 re-export `build_blackboard / ledger_records / roofline_view / render_*`，
    **engine 侧 `stage_prompt.py`（W2）与 `v2_shadow.py`（W1）的 import 路径零改动**。
- 删 `tests/test_blackboard_shadow.py`（436，P1-B 对账验收，随对账删除）；
  `test_blackboard_fields.py` 删 1 条 `shadow_compare` 用例（-53 行），其余字段断言保留。
- 行为校验：`test_v2_next_shadow`、`test_stage_prompt_v2`、`test_compose`、`test_decision_table`、
  `test_blackboard_fields` **全绿**；char 的 4 个 `*__next_json` 快照不涉及本改动（未 regen）。

## 3. 机械压缩（去 docstring / 行注释 / 连续空行）

对 pipeline 全部 15 文件、hooks 4 个生产文件、tools 2 文件执行 **纯机械压缩**
（AST 定位 docstring；函数体只有 docstring 时替换为 `pass`；不动任何语句/字符串字面量）：

```
pipeline 11,183 -> 8,690   (-2,493, -22.3%)   # 含已搬出的 blackboard_build.py
hooks      2,879 -> 2,160   (-719,  -25.0%)
tools        800 ->   628   (-172,  -21.5%)
合计      14,862 -> 11,438  (-3,424, -23.0%)
```

各文件 before→after 见 commit message。**行为不变**：stripped 后 490 条 pipeline/hooks 定向
测试一次通过（除上面随删除模块走的 2 文件）。

## 4. tools / op-atlas / tasks

- `tools/registry.py`：docstring/注释压缩 792→627（ToolSpec 20 条数据一条未动，
  `tests/test_tool_registry.py` / `test_mcp_tool_owners.py` 绿）。
- `op-atlas`：**整目录保留（2,111 行 .py）**。复核发现"未被 runtime 用"不成立：
  - `scripts/op_bootstrap.py:1127-1151` 在 bootstrap 流程里 subprocess 调 `sync_index.py`；
  - `validate.py` 被 10 个测试文件按路径加载（`test_validator_structure / test_ratio_kind /
    test_baseline_policy / test_baseline_ref / test_depth_rules / test_next_probe /
    test_floor_block / test_peak_constant / test_entry_contract / test_review_apply`）；
  - 数据（cards/bw-ladder.yaml/…）被 `engine/constants.py::BW_LADDER`、`engine/task_split.py`、
    `engine/plan/roofline.py`、`scripts/atlas_query.py` 读。
  已试归档后立即回滚（见 commit 历史）；**未删原因=有 runtime/tests 依赖**，需另行拍板。
- `tasks/` 12 个 `task.py` + README 共 **647 行**，全部保留（P5-A 契约真源）。
- 其它目录预算实际：tasks 647 + op-atlas 2,111 = **2,758 行**，超出"其它 ≤1.5k"；
  若要压，只能把 op-atlas 校验器迁进 `scripts/`（仍是 .py，行数不降）或删测试依赖，属跨轨决策。
- `docs/CODE_MAP.md` + `scripts/gen_code_map.py`：补 `blackboard_build.py`、改 shadow 描述、
  重生成（182 个文件；`test_code_map` 绿）。

## 5. 为什么 ≤6,500 不可达（业主验收口径的硬算术）

`next --json` 的 `v2` 块**默认输出**（`OPS_V2` 未设 = `shadow`），且 4 个 char 快照
（3 卡 + history_moe 的 `next_json`）逐字节冻结它。v2 块 = `build_blackboard` →
`compose.plan_next` → signature/decision/execution/prompt，实际调用链：

| 模块 | 行数（本分支） |
|---|---|
| blackboard_build.py（搬来的构建器） | 1,415 |
| blackboard.py（12 个 dataclass + validate + render） | 1,660 |
| contracts.py（枚举/契约/序列化） | 1,038 |
| decision.py（state signature + 12 task 决策表） | 820 |
| executor.py（ExecutionPlan 契约） | 729 |
| task_registry.py（12 TaskSpec loader + prompt 解析） | 754 |
| compose.py / render.py | 389 / 404 |
| rules.py / producers.py / command.py | 175 / 253 / 116 |
| gates.py + stage_registry.py + shadow.py（W1 直接用） | 271 + 27 + 13 |
| **小计（W1/W2 必需链）** | **8,064** |
| stop_policy.py（未接线影子；gates 读阈值） | 608 |
| pipeline/__init__.py | 8 |
| **pipeline 合计** | **8,690** |

即：**只保留 W1/W2 逐字节不变所必需的代码就已经 8.06k 行**；hooks 生产 2.16k + tools 0.63k
再加进来 ≈ **10.85k**。要到 6.5k 必须做其中之一（都超出"只搬/删不改行为 + 0 NEW"）：
1. 砍 W1/W2（删整条 v2 链 8.1k → pipeline 可到 <1k；但 `next --json`/`stage_prompt` 默认输出变，
   需重生成 char 快照并删 W1/W2 测试）；
2. 删掉"仅测试消费"的防御性 validation/序列化/三视图渲染（blackboard validate+render ≈ 1.4k、
   contracts 序列化 ≈ 0.45k、stop_policy ≈ 0.6k），并同批删对应 pipeline 专测（COMP-TESTS 域）；
3. hooks 14 门按 GATES-LAYERING M1-M4 合并/退役 3 个提示门（`read_loop`/`masked_stderr`/`repeat_run`）
   ≈ −0.3k，但会改门行为，需真臂 A/B（设计文档 §4 要求），不适合本轨静默做。

本轨做到的是 (A) 删影子/合 delstage（-4.8k 总量，其中 -1.1k stage 机、-0.36k 对账、
-2.1k op-atlas 不计入）+ (B) 机械压缩 −3.4k + (C) W1/W2 链压缩到 8.06k；**建议**：若必须到
6.5k，在 COMP-TESTS 合入后按 §5-2 再删一轮（可再 −2.5k 左右，仍到不了 6.5k 的话只能选 §5-1）。

## 6. 验证

a. **受影响测试集（23 个 pipeline 相关文件 + Plugins/ops/hooks 全部）**：
   `736 passed, 1 xfailed`（容器，`OPBENCH_SKILL_ROOT=<repo>`）。
   同一列表在 clean-main 副本上（去掉本分支新增的 test_gates、加上随模块删除的
   test_scheduler_shadow/test_stage_registry）为 761 passed + 4 failed —— 那 4 条是
   clean 副本上本就有（stage_registry/scheduler 影子依赖卡数据的 ENV 红），随模块删除一起消失。
b. **char 快照**：`test_characterization.py` 在本分支 11 failed / 18 passed，clean-main 副本
   11 failed / 18 passed，**失败集合完全相同**（clean clone 没有卡 `runs/` 运行数据 → ENV 红；
   canonical `/workspace/tookit-skills` 上 char 是绿的）。W1 输出等价性另做直接对账 ↓
c. **W1/W2 默认输出逐字节等价**：同一张卡分别在两棵树跑
   `loop.py -C op-moe-layer-l1 next --json`，JSON 全树 diff 只有 `v2.prompt.chars` 2333 vs 2332；
   把两边的 repo 路径归一（`/workspace/csurface` vs `/workspace/cs-base`，路径出现在 prompt 正文里）
   后 **prompt 文本完全相同**（chars 差异 = 目录名长度差发出），`v2` 其余字段（signature/decision/
   execution/prompt.key/lines/blocked/notes）全等。即"搬构建器不动 W1/W2 行为"成立。
d. **全量套件**：见 §7（本机被其它轨 4 个全量 pytest + 真臂占满，两次全量跑到 50% 被挤死；
   第三次已启动，结果见 §7 / 交接说明）。

## 7. 全量套件对账（容器，同一 34M 卡运行数据拷贝到两棵树后对比）

| 套件 | clean-main `d41882a`（独立 clone `/workspace/cs-base`） | 本分支 `wip/comp-surface` |
|---|---|---|
| 全量 `pytest Plugins/ops/tests Plugins/ops/hooks` | **20 failed / 2159 passed / 9 skipped / 2 xfailed**（943.9s） | **17 failed / 2118 passed / 7 skipped / 2 xfailed**（901.9s） |

**失败集对比（按测试 id）**：
- `comm -23 base branch`（base 有、分支没有）= **3 条**，全部来自随模块删除的两个测试文件：
  `test_scheduler_shadow.py`（2）、`test_stage_registry.py`（1）；
- `comm -13 base branch`（分支有、base 没有）= **0 条** → **0 NEW**；
- 其余 17 条两边逐条相同，全是 clean clone 的环境红：11 条 char 快照
  （卡数据/paths 与 canonical 不一致）+ 2 条 `test_p4c_blocked` 快照 + 4 条
  `test_*::Test*::test_cases_matrix`（缺 canonical 运行态数据）。
- 删 3 个测试文件造成的 collected 变化：`test_scheduler_shadow`(405 行)、
  `test_stage_registry`(405 行)、`test_blackboard_shadow`(436 行) 删除，
  新增 `test_gates`(275 行) + 删 `test_blackboard_fields` 1 条用例；
  这些属"专测被删模块"（CLAUDE 指示：可删，最终由 COMP-TESTS 统一压缩）。

证书：W1/W2 行为等价（§6-c）在 **有卡运行数据** 下复测：3 张卡的 `next --json` 输出
归一 repo 路径后逐字段相同（moe 卡仅 `v2.prompt.chars` 差 3 = prompt 正文里 3 处
repo 绝对路径 × 长度差 1char；prompt 正文归一后逐字节相同）。

## 8. 未删清单（需业主确认才能继续）

| 资产 | 行数 | 未删原因 |
|---|---|---|
| `pipeline/stop_policy.py` | 608 | P1-A 停判策略（影子、未接线），但 `gates.achieved_ratio_target` 读其 THRESHOLDS；删需把阈值来源搬进 gates（会动"单源"语义） |
| `pipeline/blackboard.py` 三视图渲染段 | 448 | P0-D 契约的渲染能力，W1/W2 不用但 `test_blackboard_render` 等锁它；删需同批删 test |
| `hooks` 14 门合并（GATES-LAYERING M1–M4） | ~0.3k 可省 | 会改门行为/顺序与逃生口；设计文档要求真臂 A/B，本轨不跑真臂 |
| hooks 3 个 `test_*.py` | 1,212 | COMP-TESTS 轨统一压缩/合并，不越界删（删了会与其 scope 冲突） |
| `pipeline/render.py` / `executor.py` | 404 / 729 | W2 prompt 与 W1 execution 字段必需 |

## 9. 风险与回滚

- 风险 1：机械压缩只动注释/docstring/空行，**语义零改动**；风险主要在 cherry-pick 的
  delstage 语义与 main 新语义（P4-C rule_id）合并处 —— 已用 `test_gates` +
  `test_p4c_prompt_rules` 锁住；`stage_registry` shim 保留 `_fail/_GATE_HOW` 供旧 import。
- 风险 2：`blackboard_build.py` 与 `shadow.py` shim 双路径：W1/W2 只从 `shadow` import，
  行为逐字节不变；后续若删 W1/W2 需同时删两个文件并重生成 char 快照。
- 回滚：单 commit；`git revert` 该分支 commit 即回 main `d41882a`。
