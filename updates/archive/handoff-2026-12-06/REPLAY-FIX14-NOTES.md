# REPLAY-FIX14：在新 main 上重做 rule_id + design_metrics 修复（分支 `wip/replay-fix14`）

> 基线：`main` = `1af2b9a`（FIX12 已并入；`loop_views/loop_run_gates/loop_run_eval`
> 等已全部并回 `Plugins/ops/engine/loop.py`，8,231 行）。
> 独立 clone：`/workspace/replay14`；分支 `wip/replay-fix14`（**不推 main**）。
> 参考原分支：`/workspace/fix14` `wip/fix14-ruleid` = `fa760b9`（基于旧 main，
> 改的是独立文件 `loop_run_gates.py`）。

## 0. 一句话

原 FIX14 的 A/B/C 三项**语义等价重建**到合并后的单文件 `loop.py` 上：
16 个 `RULE_*` 常量 + `_reject()`、precheck 区 14 处拒绝文案全部带 `[gate.*]`
（`_reject` 调用点 18 个）、`design_metrics` 的 compare 标签与纯数字 attempt
解析两个 bug 修复，并适配测试路径（`loop_run_gates.py` → `loop.py`）。

## 1. 为什么必须重做（不是 cherry-pick）

| 原分支 | 当前 main |
|---|---|
| `engine/loop_run_gates.py`（461 行）| 已并入 `engine/loop.py`（`precheck` @6279 / `resolve_base` @6515） |
| `refuted_verdicts` 在 gates 文件里照旧打印 | FIX12 重写了裁决块：改成返回 `blocks`，由 precheck 统一打印 |
| `_check_base_role` 的拒绝在 gates 文件 | 在 `loop.py::_check_base_role`（被 `resolve_base` 调用） |
| 14 处拒绝文案 | 15 处（新增 FIX12 的 `_rblocks` 打印点） |

**教训（lead 上次失败的原因）**：正则批量替换把 `%`/括号层级改坏 → `py_compile`
失败。本次逐条 `edit` → **每条后立刻 py_compile**（共 19 次编译，全 OK）。

## 2. A：16 个 RULE_* + `_reject()`（loop.py）

新增位置：`MAX_DIRECTION_REFUTES` 之后（模块级，`_c`/WARN 定义之前不依赖它们）。

```python
RULE_PURPOSE_EXEMPT / RULE_OUT_OF_QUEUE / RULE_BOTTLENECK / RULE_DONE_WHEN /
RULE_ESCALATION / RULE_LANGUAGE / RULE_DIRECTION_BUDGET / RULE_IMPL_REFUTED /
RULE_ACTION_CLASS / RULE_BASE_ROLE / RULE_SELF_COMPARE / RULE_CHAMPION_REMEASURE /
RULE_BENCH_ADAPTER / RULE_SELFDEV / RULE_COST_ACCOUNT / RULE_VARIANT_MAPPING
```

`_reject(rule_id, msg)`：只加 `[rule_id] ` 前缀、**不改原文**、**幂等**
（已带同一前缀不重复加；`rule_id` 空则原样返回）。

### 拒绝文案 → rule_id 对照（含 FIX12 的 `_rblocks`）

| 位置 | rule_id | 备注 |
|---|---|---|
| purpose 豁免 + 交付参数（precheck）| `gate.purpose_exempt` | 与 blocked.py 同名 |
| 已判死重跑 `_rblocks`（`refuted_verdicts` 实现级）| `gate.impl_refuted` | |
| 已判死重跑 `_rblocks`（`refuted_verdicts` **方向级 + change_scope 逐字相同**）| `gate.direction_budget` | 见下面「按 kind 区分」 |
| 不在 candidates 队列 | `gate.out_of_queue` | |
| bottleneck 缺记录 | `gate.bottleneck` | |
| adopted 缺 done_when | `gate.done_when` | |
| 晋升/跳级 P 轴 | `gate.escalation` | |
| 晋升门语言轴 | `gate.language` | 按 `"【语言轴" in _p` 分 |
| 方向预算 | `gate.direction_budget` | 与 blocked.py 同名 |
| 动作类越界 **+** 未声明 action_class | `gate.action_class` | 两分支同一规则 |
| base 角色（`BaseContractError` + `_check_base_role` 的 correctness_only）| `gate.base_role` | 两处同一规则 |
| 自己跟自己比 | `gate.self_compare` | |
| 冠军重测 | `gate.champion_remeasure` | 与 blocked.py 同名 |
| 缺 A/B 适配器 | `gate.bench_adapter` | |
| 自研纪律（fusion/change_scope/字段）| `gate.selfdev` | 按 `"cost_account" in _p` 分 |
| cost_account 判负（问题 + `_sd_refuted`）| `gate.cost_account` | 两分支同一规则 |
| 候选没声明 variant | `gate.variant_mapping` | |

**FIX12 `_rblocks` 按 kind 区分的依据**（这是本轨相对原分支唯一**语义增量**）：
原分支在旧的「一个 block 文案」结构里只看到 1 处 `拒绝重跑`（统一 `impl_refuted`）。
FIX12 之后 `refuted_verdicts` 产出两类 block：

1. `kind == "direction"` 且 change_scope 逐字相同 → 文案是「**方向已证伪**」，
   归 `gate.direction_budget`（方向轴），不归 `gate.impl_refuted`。
   消费方（metrics / status --json / agent）按 rule_id 归类时不该把它算成
   「这个实现判死」——那正是 FIX12 修掉的误判。
2. `kind == impl/claim/未知` → 「实现已判死 / 主张已判死」→ `gate.impl_refuted`。

统计口径：`拒绝跑/拒绝重跑` 文案 **15 处**（precheck 10 + resolve_base 6 中
base_role 有 2 处、含「拒绝重跑」2 处），`_reject(...)` 调用点 **18 个**
（action_class 2、escalation 按轴 2、cost_account 2、base_role 2、direction/impl 各 1）。

### 明确不在本轨范围

- `main()` 里 `_fake_card_dir_problem` 的 `拒绝跑：卡目录不能用任务名`（loop.py:8236）
  不在 precheck/resolve_base 区，且它由 PreToolUse hook 的 `gate.fake_card`
  先行拦截（hook 侧已有 rule_id）；AST 测试只锁 precheck 区 + 其直接裁决函数。
  若将来要绝对齐全再加 `RULE_FAKE_CARD`（会变成 17 个，本轨按 task 口径保持 16）。

## 3. B：`--compare` 标签动态化（scripts/design_metrics.py）

```python
# 修前： scope = "attempt-66-vs-baseline"       # attempt-67 的报告也印 66
# 修后： scope = "%s-vs-%s" % (_label(cand), _label(base))   # attempt-67-vs-attempt-65
```
`_label`：`attempt_number` 是 int → `attempt-N`；否则退回 `attempt` 名；都缺 → `unknown`。

## 4. C：纯数字 attempt 解析 + 失败 WARN

1. `_attempt_dir_names(ref)`：`67` → `["67", "attempt-67"]`；`attempt-67` 原样。
2. `_resolve_attempt_dir(ref, tried=None)`：对每个 base 依次试两个名字，`tried`
   收集全部候选路径（含 `<base>/*/name` 的 glob 命中）。
3. `compute_metrics` 输出新增 `attempt_dir_resolve = {ref, found, tried[:20], warn?}`；
   解析失败且 `tried` 非空时带 `warn="WARN attempt 目录解析失败：..."`。
4. `render_md` 顶部显示 WARN（人读 markdown 也能看到）；`main()` 在 `--quiet`
   下仍写 **stderr**（不污染 JSON）。
5. `--attempt attempt-67` 行为不变；绝对路径/`--attempt-dir` 优先级不变。

## 5. 验收（容器内实测）

### 5.1 关键等价性：`67` == `attempt-67`（真实 attempt-65/67）

```text
$ python3 -I scripts/design_metrics.py --attempt 67 --compare baseline 65 \
        --quiet --json /tmp/n67.json --markdown /tmp/n67.md      # rc=0
$ python3 -I scripts/design_metrics.py --attempt attempt-67 --compare baseline attempt-65 \
        --quiet --json /tmp/t67.json --markdown /tmp/t67.md      # rc=0
$ diff /tmp/n67.md /tmp/t67.md && echo MD_IDENTICAL
MD_IDENTICAL
```

JSON 除 `attempt` / `attempt_dir` / `attempt_dir_resolve`（本就该按 ref 显示）外**全等**。

```text
acceptance_scope = attempt-67-vs-attempt-65        ← B 生效（不再是 attempt-66-vs-baseline）
verdict          = FAIL（2/7 条硬阈值未通过，另有 0 条 N/A）
metrics（7 条）：
  engine_read_ratio                        PASS
  archaeology_thoughts.total_hits          PASS
  time_to_first_run_s                      FAIL   ← 既有真臂数据，非本轨
  blocked_resolution.rule_id_coverage      FAIL   ← attempt-67 历史 transcript，见下
  records_claimable.claimable_all          PASS
  records_claimable.records                PASS
  extras.run_calls                         PASS
candidate.records_claimable: own_records=4, claimable_all=True,
                             bench_std.claimable=True, accuracy.ok=True
```

即 **records=4 / claimable_all=true**；PASS 5/7 与 FAIL 2 条（`time_to_first_run_s`
423.9s、`rule_id_coverage=0.5`）与原分支 `FIX14-NOTES` 完全一致。
`rule_id_coverage=0.5` 是 **attempt-67 历史 transcript** 的数字，本轨只保证之后
的引擎拒绝都带 rule_id（复测需下一轮真臂，本轨不跑真臂）。

### 5.2 解析失败 WARN（`--attempt 9999`）

`attempt_dir_resolve.warn` 带候选路径列表 + `WARN attempt 目录解析失败`，同时
写 stderr 与 markdown。

### 5.3 编译校验

每个文件逐段 `py_compile`：`loop.py` 19 次（每处替换后一次）+ 最终一次、
`design_metrics.py` 6 次 + 最终一次，全部 OK。

### 5.4 测试

```text
$ python3 -m pytest Plugins/ops/tests/test_fix14_engine_rule_id.py \
                     Plugins/ops/tests/test_design_metrics.py -q
14 passed
```
（10 条 rule_id + 4 条 design_metrics；原分支是 40 条，本轨按 COMP-TESTS
压缩后的现状只重建 FIX14 自己的用例，不重建已被删除的 30 条无关用例。）

相关模块（fix12/loop/gates/advance/purpose/code_map）：96 passed, 1 failed —
`test_gates.py::test_gate_s1_scenarios` 在**干净 main clone 上同样红**（已知基线红，
SC1 快照类，非本轨引入；两次运行均复现）。

### 5.5 容器全量（0 NEW）

对照组：干净 `main` clone `/workspace/replay14-base`（`1af2b9a`，**零改动**），
与本分支跑同一条命令：

```text
$ cd <clone> && OPBENCH_SKILL_ROOT=<clone> \
      python3 -m pytest Plugins/ops/tests Plugins/ops/hooks tests -q -p no:cacheprovider
分支  replay14 (7ed3033)  : 1 failed, 433 passed, 1 skipped, 135 deselected  (43.2s)
基线  replay14-base (1af2b9a): 1 failed, 419 passed, 1 skipped, 135 deselected  (44.3s)
失败集合 diff            : SAME_FAILURES（各 1 条，逐条相同）
```

- 唯一红是 `Plugins/ops/tests/test_gates.py::test_gate_s1_scenarios`
  （SC1/快照类，干净 main 上同样红）⇒ **0 NEW**。
- 新增 14 passed = 本轨两个测试文件（10 + 4），与基线差额一致。
- `135 deselected` 是 `pytest.ini` 默认 marker 过滤（env/slow），两组一致。

## 6. 未做 / 边界

- 未把新增 `gate.*` 规则登记进 `engine/plan/blocked.py::RULES`（P4-C 侧，不属
  本轨 write scope）；`_reject` 只加前缀，unknown rule_id 在 hook/blocked 侧已有
  兜底文案（`gate.purpose_exempt/language/champion_remeasure/direction_budget`
  四条本来就在 RULES 里，字面一致）。
- 不跑真臂、不改卡数据、不动 char / p4c blocked 快照。
- `gate.impl_refuted` 的 direction-kind 分支归到 `gate.direction_budget`（见 §2），
  这是相对原分支的**有意偏离**；若上游希望方向级 block 也用 `impl_refuted`，
  只需改 `refuted_verdicts` 里那一处常量。
