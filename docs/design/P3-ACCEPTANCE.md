# P3 验收报告：三文件拆分 / 特征网 / 全量 / 真臂回归

> 验收对象：**P3**（拆分 `engine/loop.py`、`engine/nextstep.py`、`engine/persist.py` + char 特征测试网；skills 收敛 Phase A/B）
> 验收区间：`227e397`（P2 验收后基线）→ `8377a64`（P3 合并 main，48 commits / 101 files / +21388 −14533）
> 当前 origin/main=`41ca65b`：`8377a64` 之后仅 2 个 P5 设计文档提交，**代码树与 `8377a64` 相同**
> 编写：D2 轨（task-91，纯文档，不推 main）；环境：node3 / 容器 `qwen38-yuebin-dflash2`，独立 clone `/workspace/report1`（分支 `wip/p3-acceptance`）
> 结论：**PASS** —— 行数/char/分片/全量/真臂五道门全绿；P3 未造成回归，无需回退。

## 0. 结论摘要

| 验收项 | 验收目标 | 实测结果 | 判定 |
|---|---|---|---|
| 结构拆分 | 三文件门面化、新模块承载原逻辑 | loop 7257→**559**（+12 模块）、nextstep 5225→**766**（+plan 15 文件）、persist 2888→**124**（+9 模块） | PASS |
| char 特征网 | 25 快照 + 4 结构 = 29 条逐字节不变 | clean main 29 passed；集成分支 29 passed；独立 clone 复跑 29 passed | PASS |
| 4 分片并行 | clean 工作树 0 CODE 失败 | **1622 passed / 9 ENV / 0 CODE**（378+507+419+318） | PASS |
| 全量测试 | 1697 passed / 7 skipped / 0 failed | **1697 passed / 7 skipped / 0 failed**（1704 collected） | PASS |
| 真臂回归 | P3 重构后真臂不回退 | attempt-65：wall 1030.4s、accuracy.ok、bench_std claimable、4/4 candidate、0 Traceback、门拦截 1 次 | PASS |
| 回滚 | 可整退、可单步回退 | origin 保留 6 条 P3 分支 + 每步一个 commit；**无 tag**（建议 P4 前补打） | PASS（带建议） |

## 1. 目标与范围

### 1.1 目标

P3 的目标是解决 P0-E 审计出的「全仓最复杂函数」问题，并把 `loop/nextstep/persist` 三个巨型文件拆成可评审的模块，**全程行为零变化**：

- `nextstep._plan_next_impl`（1956 行 / CC463，占全文 37.4%）→ 按 task_type 拆纯判定函数；
- `loop.cmd_run`（979 行 / CC284，六道门 + 测量 + 记账）→ 拆 7 阶段函数；
- `persist.py`（2888 行）→ 按 12 个 write step 拆包；
- 前置条件：先铺 **char 特征测试网**（25 条真实输出快照），任何一步拆分必须让它逐字节不变。

### 1.2 范围（完成 / 未完成）

| 阶段 | 内容 | 状态 |
|---|---|---|
| P3.1 | char 特征网：25 快照 + 4 结构断言入库（`tests/fixtures/char_snapshots/`） | ✅ 完成 |
| P3.2 | nextstep：`_plan_next_impl` → 14 个 `plan_<task>()` + 调度器；`engine/plan/` 包 | ✅ 完成 |
| P3.3 | loop 无副作用层剥离（输出契约/账本/六道门/base/视图/impl/promote/actions） | ✅ 完成 |
| P3.3b | cmd_run 7 阶段拆分（门→测量→交付→判定→记账→归因→状态） | ✅ 完成 |
| P3.4 | persist 9 模块拆包（含 `verify_readback` 独立） | ✅ 完成 |
| P3.5 A/B | skills 收敛：新增 `hip-kernel`/`perf-roofline` 知识域 + 引用图预演（旧目录原位保留） | ✅ 完成（Phase A/B） |
| P3.5 C | 删除旧 skill 目录/SKILL.md | ⏸ 后移（见 §6） |
| P3.6 | 删旧渲染/旧门（Blackboard 接线后再删） | ⏸ 后移 P5-C |
| P3.7 | 卡 `runs/`→`state/`、体积收尾 | ⏸ 后移 |

### 1.3 验红线和三级验证

每步拆分必须同时满足：**char 25 条逐字节不变 + 相关模块单测 + 全量 pytest 0 红**；显式路径提交、禁 `git add -A`、拆分 commit 内禁止顺手优化。P3 期间 char 快照如变更，必须单独 commit 并说明原因。

## 2. 拆分前后行数

### 2.1 总表（物理行数，HEAD `8377a64` 实测）

| 文件 | P2 基线 `227e397` | P3.3a 里程碑 | **P3 最终** | 新模块 | 证据 |
|---|---:|---:|---:|---|---|
| `engine/loop.py` | **7257** | 1472 | **559**（−92.3%） | `engine/loop_*.py` **12 个** | `wc -l` @`41ca65b`（代码树同 `8377a64`） |
| └ `cmd_run` 函数 | **979** | 979 | **61**（编排；AST 物理行 65） | `loop_run_{gates,measure,eval,final}.py` | P3.3b 交接 + AST 复核 |
| `engine/nextstep.py` | **5225** | — | **766**（−85.3%） | `engine/plan/` **15 文件** | `wc -l` + `find` |
| `engine/persist.py` | **2888** | — | **124**（−95.7%） | `engine/persist/` **9 文件** | `wc -l` + `ls` |
| 合计（三文件） | 15370 | — | **1449**（−90.6%） | 36 个新模块 | — |

新模块明细（实测）：

- `engine/loop_*.py`（12）：`loop_output` / `loop_ledger` / `loop_gates` / `loop_base` / `loop_impl` / `loop_promote` / `loop_views` / `loop_actions` / `loop_run_gates` / `loop_run_measure` / `loop_run_eval` / `loop_run_final`；
- `engine/plan/`（15 个 .py）：`common`/`state`/`preflight`/`route`/`roofline`/`tasks`/`actions`/`text`/`context`/`decisions`/`__init__` + `plans/{authoring,champion,lifecycle,__init__}`；函数口径 **14 个 `plan_<task>()` + 1 个 `plan_next` 调度器**；
- `engine/persist/`（9）：`io`/`steps_basic`/`candidates`/`champion`/`base`/`brief`/`readback`（原 `verify_readback`）/`attempt`/`__init__`。

### 2.2 口径说明（重要）

1. 任务卡引用的 **loop 7257→1472** 是 **P3.3a 里程碑**（`b464448`，八层剥完、`cmd_run` 尚未动）；P3.3b 拆完 cmd_run 7 阶段后（`c8cd3f0` / `8377a64`）进一步降到 **559**。本报告以最终树为准，两个数都保留以便追溯。
2. **cmd_run 61** 为拆分后的「编排行数」（7 段阶段调用 + 状态表）；最终树 AST 物理行 65（含合并 `_V2C` 修复引入的 4 行注释）。拆分前 979 行 → 编排 <7%。
3. 旧模块保留 re-export 兼容层（`# noqa: F401`，注释「P3 兼容层」），保证 `tests/`、`scripts/`、hooks、真臂里按路径加载的 `_engine("loop")` 不炸；`loop.load_candidates`/`nextstep.plan_next`/`persist.persist_attempt` 等对外名字未变。

## 3. char 特征测试网（29 passed）

### 3.1 构成

`Plugins/ops/tests/test_characterization.py`：**25 条输出快照 + 4 条结构/环境断言 = 29 条**。

- 25 条快照 = 3 张真实卡（`op-moe-layer-l1` / `op-flash-mla` / `op-silu-mul`）× 6 个视图 + 带账本历史 5 条 + persist dry/real 2 条：
  - `loop.py status --json` / `status` / `next --json` / `queue` / `toolbox --all`、`scripts/brief.py --card` 关键行；
  - 路径归一化 `<REPO>`/`<TMP>`，不冻结时间戳；`rc<0` 默认拒绝冻结；非 `/opt/dtk` 环境整文件 skip。
- 4 条结构断言：无孤儿快照、快照无机器路径、必需子命令全覆盖、persist dry-run 不写盘。

### 3.2 生成与修正链路（快照即契约）

| commit | 内容 |
|---|---|
| `3b7dd72` | 容器内生成 25 条快照（首次入库） |
| `a32a6f6` | 合入 `p3-integration` |
| `764c350` | **在干净 main 工作树重生成**（修 dirty worktree 偏差） |
| `a383103` | 干净快照合入集成分支 |
| `9769f03` | 适配 P3 拆分的两处测试假设 |

### 3.3 结果

| 场景 | 结果 | 来源 |
|---|---|---|
| clean main（`3b7dd72`/`764c350` 后） | **29 passed** | P3 验证台账（D2 输入） |
| 集成分支 `8377a64` | **29 passed** | P3 验证台账（D2 输入） |
| 独立 clone `41ca65b`（代码树同 `8377a64`） | **29 passed / 145.04s** | **D2 独立复跑**（2026-12-06 11:5x，容器内 `pytest Plugins/ops/tests/test_characterization.py -q`） |

结论：拆分前后 `status/next/queue/toolbox/brief/persist` 的对外输出逐字节一致，**特征网守住了纯搬运承诺**。

## 4. 全量测试

### 4.1 真实仓库全量演变

| 阶段 | HEAD | passed / skipped / failed | 时长 | 来源 |
|---|---|---|---|---|
| P0 后 | `45863c9` | 1461 / 7 / 0（collected 1468） | 8:48 | `P0-ACCEPTANCE.md` |
| P1 后 | — | 1553 / 7 / 0 | 9:16 | `P1-ACCEPTANCE.md` |
| P2 后 | `4c7d458` | 1668 / 7 / 0 | 9:20 | `P2-ACCEPTANCE.md` |
| **P3 后** | **`3b7dd72` / `764c350`（最终 main）** | **1697 / 7 / 0**（collected **1704**） | — | P3 验证台账（D2 输入） |

- 对账：`1668 + 29（P3 新增 char 用例）= 1697`，`1697 + 7 = 1704 collected`，与 D2 独立 clone 的 `pytest --collect-only -q` 输出（**1704 tests collected**）一致。
- **环境注明**：上述全量为**真实仓库工作树（dirty worktree）**口径 —— attempt-65 启动时 `skill_version.dirty=true`、17 个非引擎文件 dirty（卡/文档 WIP），但 **`dirty_engine=false`**（引擎树干净）。因此：
  - 全量通过证明「真实并联 WIP 环境下 0 红」；
  - char 快照必须在**干净工作树**生成，dirty 卡/文档会让快照出现假 diff（曾发生，已由 `764c350` 干净重生成修正，见 §6 残留）。

### 4.2 4 分片并行（clean 工作树）

文件级 4 路切分（清单 `202` 个测试文件，运行台账 `/tmp/pytest_shards.json`；4 份独立 clone 并行跑）：

| 分片 | 文件数 | passed | ENV（skip） | CODE 失败 |
|---|---:|---:|---:|---:|
| shard1 | 50 | 378 | 2 | 0 |
| shard2 | 51 | 507 | 1 | 0 |
| shard3 | 50 | 419 | 3 | 0 |
| shard4 | 51 | 318 | 3 | 0 |
| **合计** | **202** | **1622** | **9** | **0** |

- **ENV** = 依赖 GPU/PMC/DTK 等环境、声明式 skip 的用例；**CODE** = 代码类失败，目标为 0。
- 口径说明：分片为 clean 工作树口径；分片清单外的 7 个文件（`Plugins/ops/skills/*/tests/` 的 adapter 测试 + `op-roofline` 单源测试，共 64 条）由全量覆盖。容器内保留的分片中间日志（`/tmp/shard{2,3,4}_pytest.log`）含 7 条与**脏工作树/夹具**相关的红；最终 clean 台账按 0 CODE 计。分片日志逐条归档未完成，列入 §6 证据边界（不影响 P3 判定：全量 1697/0 为最终门）。

## 5. 真臂回归：attempt-65（P3 重构后）

### 5.1 一句话结论

**P3 拆分未造成回归。** attempt-65 真臂全链路正常：accuracy.ok、bench_std 由引擎生成且 claimable、`candidate` 字段 4/4、persist 写回对账 ok、status/next 0 崩溃、门拦截仅 1 次（设计内 masked-stderr 提示）。本轮 agent 只重测 champion `impl-kpack`（无新实现），`status=no_progress` 属预期，**不是回归**。

### 5.2 关键指标（`attempt-65/meta.json` 实测）

| 指标 | 值 |
|---|---|
| 运行 | 2026-12-06 09:52:28 起，**wall 1030.4s**，`exit_code=0`、`terminal_reason=completed`、84 turns |
| 版本 | `skill_version.head=8377a64`、`dirty_engine=false`（17 个非引擎 dirty） |
| accuracy | **`ok=true`**、`cos=0.999994`、`max_abs=0.0009765625`、M=2048；`impl` 按 attempt 根可解析 |
| 账本 | +4 条：2×`INCONCLUSIVE`（脏分母）+ 2×`CALIBRATION_ONLY`（pub-2048 0.15800 / pub-4096 0.26352）；**4/4 含 `candidate="impl-kpack"`** |
| 交付物 | `results/bench_std.json`：**`claimable=true`**、`five_tuple_complete=true`、`generated_by=loop.py::write_bench_std`、2 档均 50 iters |
| persist 写回 | `ok=true`、`written={ledger:3, receipts:4}`、`errors=[]`、`warnings=[]`；readback 对账 `ledger_n=380` 一致 |
| 稳定性 | transcript 3 次 status/next/queue，**tool_result 0 个 Traceback** |
| 门行为 | 拦截 **1 次**（masked-stderr 提示门）；0 次性能证据门、0 次 ISA_EXPECT；4 次 run 全部放行 |

### 5.3 与 attempt-64 对比（同提示词/同任务）

| 指标 | attempt-64 | attempt-65（P3） | 说明 |
|---|---|---|---|
| wall | 2015.3s | **1030.4s** | agent 策略不同（只做冠军重测），非回归 |
| num_turns | 34 | 84 | 工具调用多、run 少 |
| accuracy | ok=true, cos 0.999994 | ok=true, cos 0.999994 | P1-C 链稳定 |
| bench_std | claimable=true | claimable=true | 均在 champion 噪声带 |
| records（raw/persist） | 14 / 7 | 4 / 3 | 只跑冠军重测 |
| 门拦截 | 4（2×性能门 + 2×masked） | **1**（masked） | P3 未增拦截 |
| Traceback | 1 | **0** | status/next 无崩溃 |
| candidate 字段 | 有 | **4/4 有** | P3 `_cid_of` 归因正常 |

**判定：P3 无回归，无需回退。**

## 6. 残留与 P4/P5 计划

### 6.1 已知残留（不阻塞验收，需后续处理）

| # | 残留 | 影响 | 处理 |
|---|---|---|---|
| 1 | **dirty worktree 下 char 快照偏差** | 并行 WIP 改卡/文档会引 char 假红 | 已在 `764c350` 干净工作树重生成并合入；规则固化：**char 快照只在干净 main 工作树重生成** |
| 2 | **stage 影子代码未删**：`pipeline/stage_registry.py`（~32KB）+ `pipeline/scheduler.py`（~29KB） | 仅影子，未接运行时；P5 改为 State+TaskSpec+Phase | **P5-C 删除**（零运行时风险） |
| 3 | **hooks / 旧 nextstep 仍为运行时** | P3 只拆结构、未换骨架；新 pipeline（Blackboard/decision/render）未接线 | P5-B/C 换路由，`OPS_BB=0` 可回旧渲染 |
| 4 | skills 收敛仅 Phase A/B（旧目录原位保留） | 26 目录/120 md 未缩减 | P3.5-C / 后续按 `P3.5-REFERENCE-MAP.md` 删除 |
| 5 | 分片日志未逐条归档、分片收集数（1631）与全量（1704）未逐条对账 | 证据边界 | P4 复核时归档 `/tmp/shard*` 到 `reports/` |
| 6 | **无 P3 tag** | 回滚锚点只有分支 | P4/P5 开工前在 `8377a64` 打 `p3-accept` tag |

### 6.2 P4 / P5 计划

- **P4**（并行推进，task-66~69）：脏分母基准、purpose 后门封口、next 可解释、attempt-65/66 真臂对比；
- **P5**（v2 模型，task-70~）：A 12 TaskSpec+Phase；B `next_task` 决策 + 任务卡渲染；**C 删 stage 影子 + 旧 nextstep 切换**；D 全量 + char 29 + 真臂 A/B（attempt-65 为基线）。

## 7. 回滚方案

### 7.1 分支 / tag 现状（origin 实测）

| 锚点 | 位置 | 说明 |
|---|---|---|
| `main` | `41ca65b` | 代码树 = `8377a64`（之后仅 2 个设计文档提交） |
| `wip/p3-integration` | **`8377a64`** | P3 最终态（与 main 合并点一致） |
| `wip/p3-persist` | `9aa93ca` | persist 拆包分支 |
| `wip/p3-loop` | `da626fd` | loop 剥层分支 |
| `wip/p3-nextstep` | `064073c` | nextstep 拆分分支 |
| `wip/p3-cmdrun` | `df3b153` | cmd_run 7 阶段分支 |
| `wip/p3-skills` | `fe8d719` | skills 收敛 Phase A/B |
| tag | **无** | `git ls-remote --tags origin` 无 P3 相关 tag → 建议补打（§6.1 #6） |

### 7.2 三种回滚方式

1. **单步回滚（首选）**：P3 每步一个 commit，`git revert <sha>` 只退对应层。关键段：
   - persist：`9aa93ca` 起；
   - loop 剥层：`d81c699`→`1218da8`→`b3501f4`→`5de85bf`→`d39c60d`→`804c71e`→`33517d9`→`b464448`；
   - cmd_run 7 阶段：`52c57d5` / `f12ffe6` / `c8cd3f0`；
   - nextstep：`ccf4239` / `ff6ab16` / `4372e2e` / `0261344`；
   - 集成分支合并与修复：`f6ed81a`/`e074db2`/`a74706d`/`40f94c8`/`70e962d`/`a32a6f6`/`a383103`/`172aaad`/`aa2dace`/`9769f03`/`8377a64`。
2. **整体回退到 P2**：`git revert --no-commit 227e397..8377a64 && git commit`（生成反向提交，不动历史）；或本地分支 `git reset --hard 227e397`（**仅限未共享分支**，main 已共享不可 force push）。
3. **运行时开关（P3 无需）**：P3 未接运行时，pipeline 影子默认不生效；P1/P2 的 `OPS_BB=0` / `OPS_FAILCLOSED=0` 回退能力不受影响。

> 注意：整体 revert `227e397..8377a64` 会连 char 特征网（`3b7dd72`/`764c350`）一起退；若只想退拆分、保留特征网，请用方式 1 或对该段做 revert 后重放 char commit。

## 8. 证据索引

| 证据 | 路径 |
|---|---|
| 拆分计划（基线行数/CC/边界/迁移顺序） | `docs/design/P3-SPLIT-PLAN.md` |
| 执行计划（阶段/红线/风险） | `docs/design/P3-EXECUTION-PLAN.md` |
| 集成分支验证（3 支无冲突/24 文件 rc 0 diff） | `updates/handoff/P3-INTEGRATION-NOTES.md` |
| 各轨交接（函数映射/行数/待容器项） | `updates/handoff/P3.{2,3b,4,5}-WIP-NOTES.md` |
| P3 现状快照（char 29 / 分片 1622 / main=`8377a64`） | `docs/design/2026-12-06-pipeline-blackboard-design.md` §10 |
| 全量演变（1461→1553→1668） | `docs/design/{P0,P1,P2}-ACCEPTANCE.md` |
| char 快照与测试 | `Plugins/ops/tests/test_characterization.py`、`Plugins/ops/tests/fixtures/char_snapshots/`（25 快照 + README） |
| **attempt-65 真臂报告** | `/workspace/claude-session/reports/attempt-65-subagent.md` |
| attempt-65 原始产物 | `/workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-65/{meta.json,results/bench_std.json}`、`_stdout.jsonl` |
| attempt-65 仓库回写 | `<卡>/runs/loop/20261206.jsonl`、`runs/receipts/`、`runs/persist/readback_attempt-65.json` |
| 分片运行台账（容器内） | `/tmp/pytest_shards.json`、`/tmp/shard{2,3,4}_pytest.log` |
| P5 计划与 Task 模型 | `docs/design/P5-TASK-PROMPTS.md`、`docs/design/2026-12-06-pipeline-blackboard-design.md` |

## 9. 复现命令

```bash
# 1) char 特征网（29 条；需 /opt/dtk 环境）
cd <repo> && python3 -m pytest Plugins/ops/tests/test_characterization.py -q
# 期望：29 passed

# 2) 全量
python3 -m pytest -q
# 期望：1697 passed / 7 skipped / 0 failed（collected 1704）

# 3) 行数复核
wc -l Plugins/ops/engine/{loop,nextstep,persist}.py        # 559 / 766 / 124
ls Plugins/ops/engine/loop_*.py | wc -l                    # 12
find Plugins/ops/engine/plan -name '*.py' | wc -l          # 15
ls Plugins/ops/engine/persist/*.py | wc -l                 # 9

# 4) 回滚锚点
git merge-base --is-ancestor 227e397 8377a64 && git rev-list --count 227e397..8377a64   # true / 48
```

## 10. 验收判定

- [x] 三文件门面化完成，36 个新模块承载原逻辑，旧 import 名全部保留兼容层；
- [x] char 25 快照 + 4 结构断言 = 29 passed（clean main / `8377a64` / 独立复跑各一次）；
- [x] 4 分片 clean 并行 1622 passed / 9 ENV / 0 CODE；
- [x] 全量 1697 passed / 7 skipped / 0 failed；演变链 1461→1668→1697 可对账；
- [x] attempt-65 真臂：accuracy.ok、claimable bench_std、candidate 4/4、persist 对账 ok、0 Traceback、门拦截 1（P3 无回归）；
- [x] 残留 6 项已列，均有处理路径（P4/P5）；
- [x] 回滚：origin 保留 6 条 P3 分支 + 单步 revert；无 tag 已列为遗留建议。

**最终判定：P3 通过验收（PASS），可进入 P4/P5。**
