# P4-A：脏分母熔断基准改为 base 自身历史 + contended 分类

- 日期：2026-12-06
- 任务：task-66（P4-A 轨，容器分支开发，不推 main）
- 分支：`wip/p4-dirty-base`（容器 main=`41ca65b`）
- 改动文件：`Plugins/ops/engine/loop_run_eval.py`（唯一实现文件）
  + `Plugins/ops/tests/test_dirty_base.py`（新回归测试，13 条）
  + 本文件
- **未改**：`loop.py` / `loop_run_gates.py` / `loop_base.py` / `loop_impl.py` /
  `perf_targets.py` / `persist.py` / `deliverable.py` / plan / prompts / hooks /
  html / 报告模板。

## 1. 根因（attempt-64 暴露的无解死锁）

旧链路：`_decide_variant()` 的「脏分母硬阻断」读 `_base_health()`
（定义在 `loop_impl.py`，P3.3 搬运时未改语义）。它的可信性基准有两条：

1. 任务线 `must_beat`（整轮窗口水位）；
2. **同 shape 全部记录里最快的 `base_ms`** —— 那通常是**冠军当分母**时的数。

弱 base 不可能落在冠军 3% 以内 ⇒ 每轮都判「脏窗口 ⇒ INCONCLUSIVE」；
而「冠军不能当 base（`_champion_remeasure_problem` 防重测）」又让 agent
换不回冠军 ⇒ **无解死锁**，弱 base 永远产不出可 claim 的校准/结论。

attempt-64 thinking 原文（任务卡证据）：

> "circuit breaker compares base measurement to the CHAMPION's best, not the
> base's own best. That's a bug/mismatch"

## 2. 改动（全部在 `loop_run_eval.py`）

新增 P4-A 段（常量 + 纯函数 + 缓存），替换 `_decide_variant()` 里的脏分母块，
并在 `_record_variant()` 里落新证据字段：

| 符号 | 作用 |
|---|---|
| `INCONCLUSIVE_DIRTY` | 新判定：脏采样（窗口被占 / base 自身漂移 / base 噪声过大）|
| `_ensure_dirty_order()` | 在判定本地把新判定插进 `order` 表（`loop.py` 的 `order` 表不动；不插入会 `order.index()` ValueError）|
| `_read_ledger_records()` / `_ledger_roots()` | 多根读账本（`.artifacts/.../runs/loop`、`<card>/runs/loop`、`<cwd>/runs/loop`），与旧 `_base_health` 同策略 |
| `_base_history()` | **该 base 自己**同 variant / 同 shape / 同口径的历史 `base_ms`（近 8 条；排除 `base_health.ok=False` 脏窗口）|
| `_contended_evidence()` | contended 证据汇总：`ab.preflight.idle=False` / `ab.contended=True` / `window.contention=dirty` / 测量前后 HCU 采样 > `caliber.CONTENTION_PCT`(20%) |
| `base_trust()` | 新可信性判定（公开，便于测试/复用）：contended → `contended`；有历史 → 与**自己近期中位数**比，>3% → `base_drift`；无历史 → 同轮 `base_mad/median` >5% → `base_noisy`；都没有才 fail-open |
| `_base_trust_for_run()` | 本轮缓存（同 shape/base_ms/口径只扫一次账本）|
| `_dirty_retry_hint()` | 可执行重测提示（写 `retry_hint`）|

`_record_variant()` 新增落盘字段：

- `base_trust`：新可信性依据（`ok/kind/n/history_ms/median_ms/deviation_pct/…`）；
- `base_health`：**保持旧口径原样**（只作历史诊断，不再作熔断依据；真臂历史可继续回读）；
- 脏采样时：`needs_remeasure=True`、`dirty_kind`、`retry_hint`、`claimable=False`。

> 为什么没改 `perf_targets.py`：脏分母基准不在 perf_targets（那里是 roofline
> 达成率的分母），而在 `loop_impl._base_health` 的调用点；改调用点即可全量生效。

## 3. 新语义（三条硬约束 + 两条放宽）

1. **基准换成该 base 自己的历史**：同 `base_variant` / 同 `shape` / 同
   `measure_mode`，取近 8 条的**中位数**（另记 `history_ms=best` 供审计）；
   无历史才用同轮重复测量方差；都没有 fail-open（不误伤首轮/新 base）。
2. **contended → `INCONCLUSIVE_DIRTY`**：
   - 不消耗方向 refute（`_falsified_of("INCONCLUSIVE_DIRTY") is None`；
     `_bump_direction_refutes()` 只认 `REJECTED_*`）；
   - 不写 best（best 跟踪只认 `ACCEPTED_*`）；
   - 不撤已有 claimable bench_std（本轮脏数对不上旧档 ⇒ 旧档 unmatched 保留；
     脏窗口自己写的数仍按 P1-C 撤下，不给假账）；
   - 安静窗口重测可通过（`retry_hint` 明确写「等 GPU 安静 / 重测 base」）。
3. **校准/复测允许 base 慢于冠军**：新基准只跟 base 自己比，不再被冠军水位卡住；
   弱但稳定的 base 校准产出 `CALIBRATION_ONLY`（P1-C 白名单内可 claim）。
4. 校准轮也不再豁免 contended/自身漂移（数字照样不可信）；脏校准的合计判定
   记为 `INCONCLUSIVE_DIRTY`，不会误报成 `CALIBRATION_ONLY`。
5. `must_beat`（任务线水位）**不再作为硬熔断**：弱 base 合法情况下本来就可能
   慢于任务线（校准/参考实现）；它仍留在旧 `base_health` 字段里供诊断。

## 4. 测试

新文件 `Plugins/ops/tests/test_dirty_base.py`（13 条，容器内跑）：**13 passed**

覆盖矩阵：

| # | 用例 | 断言 |
|---|---|---|
| ① | `test_weak_but_stable_base_is_not_tripped` | 弱 base（历史 0.300，本轮 0.3005）不熔断；并断言**旧基准会误熔断**（0.1895 冠军水位 ⇒ 慢 58%），锁死根因 |
| ① | `test_weak_stable_base_calibration_is_claimable` | 弱稳定 base 校准 → `CALIBRATION_ONLY` 且 `is_claimable_decision=True` |
|  | `test_dirty_calibration_still_reports_worst` | 校准轮 contended → `INCONCLUSIVE_DIRTY`，合计判定不误报校准 |
| ② | `test_base_drift_trips_with_retry_hint` / `test_base_drift_decision_and_record_and_no_refute` | 自身漂移 >3% → 熔断 + why/retry_hint 含「重测」；记录 `needs_remeasure/dirty_kind/claimable=False/falsified=None`；`_bump_direction_refutes()` 返回空且 candidates.yaml 逐字节不变 |
| ③ | `test_contended_hcu_samples_are_inconclusive_dirty` / `test_contended_window_stamp_is_dirty` / `test_contended_decision_not_refute_no_best` | HCU 超阈与 `window.contention=dirty` 都判 contended；不计 refute、不写 best、不可 claim |
| ④ | `test_contended_keeps_existing_claimable_bench_std` | 脏轮不撤上一轮 claimable bench_std（旧档保留、`claimable=true`）|
| ④ | `test_contended_numbers_themselves_are_not_claimable` | 边界：脏窗口自己测的数（能对上本轮记录）仍被撤下（P1-C 不产生假账）|
| ⑤ | `test_no_history_uses_round_repeat_variance` | 无历史：base_mad 小 → 可信；>5% → `base_noisy` 熔断 + 重测提示 |
|  | `test_history_ignores_other_base_and_dirty_windows` | 历史只数该 base + 只数干净窗口（别的 base / 别的 shape / 脏窗口记录都不进）|
|  | `test_dirty_order_extended_before_inconclusive` | `INCONCLUSIVE_DIRTY` 插入判定序且排在 `INCONCLUSIVE` 前（不 ValueError）|

相关既有测试（同一轮容器内跑）：`test_dirty_base.py + test_loop.py +
test_dirty_base_circuit_breaker.py + test_a1_e2e_gate.py + test_direction_refute.py +
test_inconclusive_remeasure.py + test_bench_std_contract.py + test_calibrate.py`
→ **77 passed**。

特征快照：`test_characterization.py`（25+4 条 CLI stdout 逐字节）与
`test_loop_uniqueness.py` / `test_json_contract.py` / `test_workflow_chain.py`
合跑 → **39 passed**（与本改动前一致，对外输出未被改动）。

全量 `python -m pytest -q`：**1699 passed / 9 skipped / 8 failed**
（8 条失败在**未改动的 main=41ca65b** 上同样复现：baseline_ref / card_index /
depth_rules / evidence / ingest_check / scheduler_shadow×2 / stage_registry ——
属 P5 shadow/环境类既有红，与本改动无关；base 对照 9 failed / 47 passed）。
本改动相关面（char / loop / 判定 / 交付 / 方向预算）全绿，0 新增红。

## 5. 回滚

- 分支级：`wip/p4-dirty-base` 不合入即回滚；或 `git revert <本 commit>`。
- 单点回滚：`INCONCLUSIVE_DIRTY` 是新增判定值，**唯一生产者/消费者都在
  `loop_run_eval.py`**；把 `_decide_variant()` 的 `base_trust` 块换回旧
  `_base_health` 阻断块即可（见本 commit diff），账本多出的 `base_trust` 字段
  对旧代码无影响（只读诊断）。
- 数据影响：新判定只影响**以后**的记录；历史账本不重写。

## 6. 剩余风险 / 后续（不阻塞本任务）

1. `plan/actions.py::_remeasure_actions()` 只认 `decision == "INCONCLUSIVE"`，
   `INCONCLUSIVE_DIRTY` 不会生成 next 的 `remeasure` 动作；本轮靠 `retry_hint`
   与判定文案提示。P4-C（next/status 可解释）或 P5 可把 `dirty_kind/retry_hint`
   接进 `next --json` 的 `blocked` 结构。
2. HCU 阈值 20% 与 `caliber.CONTENTION_PCT` 同源；真臂多任务并行时可能持续
   contended（这是**正确**语义：安静窗口才能测），需要编排层配合窗口调度。
3. 老账本（2026-12-05 前）没有 `base_variant` 字段 ⇒ 视为无历史、走同轮方差兜底
   （不误熔断，但也享受不到历史基准）。
4. PMC contended 目前没有直接从 eval 侧读到的通道（PMC 在分析工具侧）：
   现以 HCU/preflight/window.contention 为代理；若后续 ab.py 上报 PMC 争用，
   加到 `_contended_evidence()` 即可。
