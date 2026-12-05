# P1-A：StopPolicy 单源 + 影子对账（交接笔记）

- 日期：2026-12-06
- 基线：`tookit-skills` HEAD `dfbae18`（任务书写的 `0b3ddb4` 之上只有 P0-F 文档提交）
- 状态：**影子，不接入**（`stop_policy.SHADOW_MODE = True`；没有任何现有调用路径引用本模块）
- 本轨改动：**只新增文件**。未修改 `loop.py` / `nextstep.py` / `perf_targets.py` /
  `hooks/ops_stop.py` / `hooks/ops_gate.py` / harness 任何一行。
- 工作树里 16 个他人的 WIP 文件未触碰；提交走显式路径 `git commit -- <路径>`。

## 1. 交付物

| 文件 | 行数 | 内容 |
|---|---|---|
| `Plugins/ops/pipeline/stop_policy.py` | 792 | 唯一判停策略：`THRESHOLDS` + `THRESHOLD_SOURCES` + `StopState`（输入快照）+ `decide()`（纯函数）+ `to_blackboard_stop()`（映射 P0-D `StopState`）|
| `Plugins/ops/tests/test_stop_policy.py` | 583 | 34 条：阈值出处 / 判据表 21 例 / 输入三形态（StopState·dict·Blackboard）/ 影子对账 2 例 |
| `updates/handoff/P1-A-NOTES.md` | 本文件 | 接入点 + 替换顺序 + 对账结论 |

测试（2026-12-06）：

```
plugins/ops/tests/test_stop_policy.py            34 passed in 4.56s
新测试 + 相关既有测试（pipeline/perf/stop 8 个文件）   172 passed in 14.82s
全量 pytest -q                                   见提交前实测（基线 1468 collected / 0 红）
```

## 2. 阈值出处（值全部 import 时从现有常量读出，不手抄）

`stop_policy.THRESHOLDS` 在 import 时按仓库既有的「按路径加载」方式加载
engine/hooks 模块并读取常量；`THRESHOLD_SOURCES` 记录出处。读不到引擎模块
直接 `ImportError`（宁可炸，不许悄悄漂移成第二套阈值）。

| 键 | 值 | 出处（文件:行 常量）|
|---|---|---|
| `achieved_ratio_target` | 0.70 | `engine/perf_targets.py:98 ACHIEVED_RATIO_TARGET` |
| `bandwidth_util_max` | 0.85 | `engine/opt_matrix.py:57 _DEFAULT_BW_TIERS`（M=32 档；真实判据按 `bw_ceiling_for_m(M)` 分档，本值只做「调用方没给触顶结论」时的静态兜底）|
| `compute_util_max` | 0.75 | `engine/opt_matrix.py:52 _COMPUTE_CEILING` |
| `max_direction_refutes` | 2 | `engine/loop.py:71 MAX_DIRECTION_REFUTES` |
| `budget_wall_s` | 1800 | 跨仓引用：`toolkit-opbench/harness/launch.py:3281 --budget default`（找不到 harness 时退到同名兜底并标 fallback）|
| `stagnation_rounds` | 2 | `engine/escalation.py:134 NOGAIN_STREAK` |
| `tolerance` | 0.005 | `engine/perf_targets.py:93 TOL` |
| `budget_gate_ratio` | 0.50 | `hooks/ops_gate.py:436 BUDGET_GATE_RATIO` |
| `budget_warn_ratio` | 0.60 | `hooks/ops_gate.py:438 BUDGET_WARN_RATIO` |

测试 `test_thresholds_match_existing_constants` 逐条对拍这些常量，第二个测试
`test_budget_wall_s_parity_with_harness_default` 软校验跨仓默认值（harness 不在
本机时 skip）。

## 3. decide() 的输入 / 输出

**输入**（`StopState` / dict / P0-D `Blackboard`，纯函数，不读文件不读环境）：

- 达标/触顶：`achieved_ratio`、`perf_verdict`（`met|short|ceiling|unknown`）、
  `ceiling_hit`、`bw_util`/`compute_util`（仅兜底）
- 方向/路线：`route_level`、`route_axis`、`required_language`、`level`、
  `language`、`languages_tried`、`asm_needed`、`direction_refutes`、
  `alive_candidates`、`all_directions_dead`、`algorithm_tried`
- 预算：`remain_ratio`（或 `remain_s`+`budget_s`）、`records`
- 停滞：`stagnation_rounds`

**输出**：`{"policy", "shadow": true, "stop", "reasons"（P0-D 词表）,
"reason", "action"（`continue|finish`）, "directive", "directives", "target":
{"level","language"}, "detail", "warnings", "thresholds", "state"}`。

**动作映射不是「只 stop」**（业主本轮要求）：`directive` 取值域含
`change_route`（改路线，缺省 P0 兜底换库）/ `change_language`（换语言）/
`change_algorithm`（换算法，P4）/ `next_candidate` / `run_engine_first` /
`deliver` / `sediment` / `wrap_up` / `collect_evidence` / `finish` / `continue`。
P0-D 的 `STOP_ACTIONS` 校验器强制「不停 ⇒ action=continue」，所以细粒度动作
必须放 `directive`，写黑板时只映射 `should_stop/reason/action/detail`。

**优先级（写死并测试）**：
`触顶 > 达标 > 预算耗尽 > 全方向封（换语言→换算法→sediment）> 停滞 > 方向预算用尽 > 继续`；
「预算将尽」不判停（`run_engine_first` / `wrap_up`）。

## 4. 影子对账（真实卡 `op-moe-layer-l1`，只读副本，**不接入**）

夹具：真卡元数据快照（排除 `runs/` 活数据）+ 与真臂一致的
`<attempt>/skill/Plugins/ops/skills/<card>` 目录形态；4 处现有判停全部真调用
（`ops_stop._perf_gate_reason` 只 stub 掉它罗列方向时的 nextstep 加载，判据本体
仍走 `perf_targets.gate`，否则单测多 11s）。

**场景 A：预算 45% + 账本 0 条**（真卡当前状态）

| 现有判停点 | 现有输出 | 新策略 |
|---|---|---|
| perf_targets.evaluate | `short`，achieved_ratio=0.419 | `stop=False` |
| escalation.escalation_report | 未触顶；route=P1/p；required_language=hip | `change_language→hip` |
| ops_stop._perf_gate_reason | **BLOCK**（short 不许收工）| `stop=False` |
| ops_gate._budget_state | remain=0.45 / ledger=0 / budget_gate rc=2（拦长命令）| `run_engine_first` |

新决策：`stop=False, reasons=['budget'], directives=[run_engine_first,
change_language, next_candidate]`。

**diff 结论：0 条冲突 diff。** 4 处旧判停全部「不停」，新策略也不停，且每处
输出都能在 `directives` 找到对应动作；唯一差异是**映射粒度**：L4 预算门是
「拦长命令」不是「收工判据」，新策略把它升级成「先跑引擎拿收据」动作
（`run_engine_first`），不是行为冲突。

**场景 B：预算耗尽**（已知 diff，记录不修）

新策略 `stop=True, reason='budget', directive='deliver'`；而现有 4 处没有
「预算耗尽 ⇒ 收工」这条判据，Stop 钩子还会因 `perf=short` 拦下收工。
⇒ **P2 接线时第一件要协调的事**：预算耗尽（`reason=budget`）时 Stop 钩子必须
放行，否则 agent 被「性能门不许停 + 预算已归零」夹死。

## 5. 接入点清单（4 处）与建议替换顺序

| 顺序 | 现有调用点（文件:函数）| 现状 | 接入方式 | 风险 |
|---|---|---|---|---|
| ① | `hooks/ops_stop.py::_perf_gate_reason`（约 223 行，委托 `perf_targets.gate`）| `short ⇒ BLOCK 不许收工` | 用 `decide().stop` 替换「short 即拦」判断；`directives` 填入拦截文案 | 低：判据单源已在 perf_targets；先只加日志影子对比，P2 再切 |
| ② | `engine/escalation.py::escalation_report`（2032 行；`_route_level` 1383 行、`physical_ceiling`）| 触顶/路线/required_language 各一套 | `required_language/route/ceiling` ↔ `StopState` 字段，`change_language/change_route` 用同一判定 | 中：dynamic 选层有账本依赖，需把 `route_level` 原样传入 |
| ③ | `engine/perf_targets.py::gate`（1600 行）/ `evaluate`（1042 行）及消费方 `nextstep` | `verdict` 与 stop 门两处判 | `perf_verdict`/`achieved_ratio`/`ceiling_hit` 原样传给 `decide()`；不再各自拼 stop 语义 | 低：P0-A 已冻结分母口径，本轨只消费 |
| ④ | `hooks/ops_gate.py::_budget_state/_budget_gate`（约 588/671 行）+ `engine/loop.py::_budget_left_s`（3405 行）| 预算只用于拦长命令/提示，**不参与收工** | 把 `remain_ratio/records` 传进 `decide()`；预算耗尽收工需同时改 Stop 钩子放行（场景 B）| 中：要接受「预算 > 性能 short」的优先级 |

**建议替换顺序：① → ③ → ② → ④**，理由：①/③ 的判据已经单源（perf_targets），
先做影子日志对比即可见效；② 牵涉 dynamic 选层与账本，④ 牵涉 Stop 钩子放行，
必须最后做且要和 Stop 钩子同一提交。

P1-B 接线：`Blackboard.stop = StopState.from_dict(to_blackboard_stop(decide(...)))`。
注意 `StopState.from_blackboard()` 目前只能抽出 roofline/candidates/history
三类信号，**预算/语言/停滞的精确值要调用方补**（Blackboard 现在不带这些字段，
P1-B 要么扩 dataclass，要么用 dict 入参）。

## 6. 已知限制 / 不做什么

- 本轨**不接入任何运行时**，不产生行为变化；`SHADOW_MODE=True` 与输出里的
  `"shadow": true` 是给对账测试和 P2 接入时的显式标记。
- `bandwidth_util_max=0.85` 只是静态兜底上限；**不许**用它对卡判触顶 ——
  精确 M 分档必须由调用方传 `ceiling_hit`（来自 `opt_matrix.at_physical_ceiling`），
  否则会重蹈 P0-A 修掉的「多源重算」。
- `budget_wall_s` 是跨仓引用（harness 默认值），本仓测试只能软校验；
  P2 接入时预算应由 harness 注入的 `OPBENCH_BUDGET_S/OPBENCH_DEADLINE_TS`
  换算后传入，不要用 1800 硬判。
- `from_blackboard` 的 `stagnation_rounds` 用 history 尾部连续 `REJECTED` 近似
  （P0-D `TrialRef` 只有 ACCEPTED/REJECTED/INCONCLUSIVE 三态）；接账本时请直接
  传 `stagnation_rounds`（`escalation.nogain_streak` 的口径）。
- 未做：P2 的 `OPS_STOP_POLICY=0/1` 开关、brief/status 渲染接线（P1-B 负责）、
  真实臂回归（需在 attempt 级跑一轮影子日志对比）。
