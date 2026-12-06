# FIX7 · 冠军 e2e 转正死锁（run_target 门 × next 命令）

- 任务：task-105 · 分支 `wip/fix-run-target-e2e`（base main `5190cf6` → rebase 到 `13b6609`，含 FIX9 的 run tag 解析修复）
- 提交：见 `git log -1`（本文件同 commit）· push 到 origin 分支，**未推 main**
- 时间：2026-12-06 · 执行：fix7
- 范围：只改门/引擎/测试 + 本说明；**未改 attempt / 卡数据 / 未跑 GPU / 未起真臂**

## 1. 现象（attempt-66 实测）

冠军 `impl-kpack` 的判定是 `ACCEPTED_NUMERICS_PENDING_E2E`（微基准数对了、端到端未测）。
`loop.py next` 给出的唯一合法动作是：

```bash
loop.py -C <attempt-66 卡副本> run impl-kpack --report … --deliver … --e2e '<卡 contract.yaml 的 e2e 命令>'
```

但这条命令被 PreToolUse 的 `[gate.run_target]` 拒掉（transcript 12:23:49，两条）：

```
- [gate.run_target] 强制 HIP 通道未完成：`run impl-kpack` 会被语言门拒（卡声明 force_language=hip）…
- [gate.run_target] 重测 champion `impl-kpack` 不产生新结论（换弱 base 也不行）。
```

→ 引擎的指令被门自己拒；冠军永久停在 PENDING_E2E，本轮 0 记录。

## 2. 根因（三层，逐层复现）

复现：把 `attempt-66/skill` 拷到 `/tmp`，用当前 main 的引擎跑 `loop.py next --json`，
拿到命令后检查：

1. **门层（死锁点）**：`scripts/opgate_checks.py::run_target_problems` 不看 `--e2e`，
   把冠军 e2e 转正当普通 `run <tag>` 判：
   - `force_language: hip` → 只允许 `impl-hip-native`，`impl-kpack` 被拒；
   - `tag == baselines/base.json::base` → 「重测冠军不产生新结论」，被拒。
   实测该命令返回 **2 problems**，与 attempt-66 red 完全一致。
2. **引擎层**：即使门放行，`resolve_base` 里同一语义的
   `_champion_remeasure_problem(tag==champion)` 仍会 `拒绝跑`（同一契约的两处实现）。
3. **自比层**：persist 早前把这条 PENDING_E2E 记录写成了基线
   （`baselines/base.json::base == impl-kpack`）。此时 `next` 的命令不带对照 base，
   重跑就是「自己跟自己比」→ `_self_compare_problem` 直接拒；即便放行也只会判
   INCONCLUSIVE（`--e2e` 只从 PENDING_E2E 转正）→ 转正永远不发生。

## 3. 修法（小修，不重构）

| # | 文件 | 改动 |
|---|---|---|
| 1 | `scripts/opgate_checks.py` | `run_target_problems`：先算 champion；命令是 **当前冠军 + 带 `--e2e`** 时直接放行（`_has_e2e_flag` 认 `--e2e`/`--e2e=`）。理由：`--e2e` 是端到端精度/交付校验，不是新的性能 claim。其余 target 判定原样。 |
| 2 | `Plugins/ops/engine/loop_base.py` | `_champion_remeasure_problem(..., e2e=None)`：`e2e` 非空时放行（与 #1 同一语义；不传 = 原行为）。 |
| 3 | `Plugins/ops/engine/loop_run_gates.py` | `resolve_base` 调用处把 `a.e2e` 传下去。 |
| 4 | `Plugins/ops/engine/plan/plans/champion.py` | `plan_deliver("champion_e2e")`：**仅当** `_read_promoted_base(card).base == 冠军 tag` 且冠军记录有 `base_variant != tag` 时，在命令里补 `--base-impl <原对照>` —— 复现原判定（PENDING_E2E）后才能过 e2e 转正；正常卡命令一字不变。 |

边界（刻意保留）：不带 `--e2e` 的重测冠军、非冠军非 HIP 目标、已登记分段 HIP 候选
优先等拦截**全部不变**；`purpose=calibration`/`--force` 语义不变；卡/attempt 数据未动。

## 4. 验证

### 4.1 复现 → 修复对照（容器内，临时卡副本）

```bash
# 用 main（修复前）引擎跑 next 得到的命令形态
run impl-kpack --report … --deliver … --e2e '…'
  → run_target_problems = 2（强制 HIP、重测 champion）      # 与 attempt-66 red 一致

# 修复后，next 生成
run impl-kpack --report … --deliver … --base-impl impl-a --e2e '…'
  → run_target_problems = 0
```

### 4.2 真 hook 子进程验证（PreToolUse 实际调用路径）

`python3 Plugins/ops/hooks/ops_gate.py` + stdin PreToolUse JSON（cwd=attempt-66 卡副本）：

```text
CASE champion e2e（next 生成的合规命令） -> exit 0 | ops-gate ✓ run_bench（bench）契约/身份通过
CASE champion 不带 e2e                  -> exit 2 | ops-gate 拦下了 run_bench（bench）：2 项不过
CASE 非冠军非 HIP + e2e                 -> exit 2 | ops-gate 拦下了 run_bench（bench）：1 项不过
CASE FIX9: run --help 2>&1（tag 不应被解析成 2>&1） -> exit 0 | ops-gate ✓ … 契约/身份通过
```

（最终 rebase 到 `13b6609` 后在同样 4 例上复跑，结果一致。）

### 4.3 引擎全链路（离线，stub bench，不占 GPU）

在 attempt-66 卡副本上把 `bench/ab.py` / `bench/acc_probe.py` 换成**只输出夹具数值的
stub**（不写仓库），执行 next 生成的命令形态：

```bash
loop.py -C <副本卡> run impl-kpack --report … --deliver … \
  --base-impl impl-a --e2e true
```

输出（节选）：

```text
base：impl-a（provenance=agent-override）
impl-kpack  -15.6 ACCEPTED  显著加速 15.6%…；端到端质量门通过（e2e rc=0，0.0s）—— 已转正
impl-kpack  -16.7 ACCEPTED  显著加速 16.7%…；端到端质量门通过（e2e rc=0，0.0s）—— 已转正
合计判定：ACCEPTED
```

对照：同副本**不带** `--base-impl` → `拒绝跑：候选 impl-kpack 就是当前基线…自己跟自己比`。
（晋升/claim 仍受 claim 门约束，与本次修复无关；stub 数不 claim。）

### 4.4 回归测试

新增 `Plugins/ops/tests/test_champion_e2e_promotion.py`（6 条，0.4s）：

1. `next` 给出的冠军 e2e 命令过 `run_target_problems`（死锁回归，pre-fix 上必红）；
2. 冠军 == 当前 base 时命令带 `--base-impl impl-a`（自比逃生口，pre-fix 上必红）；
3. base != 冠军时**不带** `--base-impl`（正常卡命令不变）；
4. 不带 `--e2e` 的重测冠军仍被拒（两条理由都在）；
5. 非冠军 + 非 HIP 目标带 `--e2e` 仍被语言门拒；
6. 引擎 `_champion_remeasure_problem(..., e2e=...)`：e2e 放行、普通重测仍拒。

变异证明（同一测试文件放到 pre-fix 的 `fb518d1` clone 上跑）：

```text
3 failed, 3 passed
FAILED test_next_champion_e2e_cmd_passes_run_target_gate
FAILED test_next_champion_e2e_cmd_carries_original_base
FAILED test_engine_champion_guard_allows_e2e_promotion_only
```

相关既有测试：

```text
pytest test_run_target_guard.py test_champion_remeasure_guard.py \
       test_a1_e2e_gate.py hooks/ -q        → 145 passed
pytest 上述 4 文件 + 新文件 -q              → 30 passed
```

### 4.5 全量（容器，同一命令跑 base 与 fix，逐条比对）

命令：`pytest Plugins/ops/tests Plugins/ops/hooks -q --ignore=<下面 2 个收集错误文件>`

以最终 base `b6f61b7` 为基准，两棵树各跑一遍（并行、同机同窗口）：

| 树 | 结果 |
|---|---|
| base `/tmp/fix7-base2b`（origin/main `b6f61b7`） | **16 failed, 2088 passed, 9 skipped**（15:18） |
| fix `/workspace/fix7`（本分支 rebase 到 `b6f61b7`） | **15 failed, 2095 passed, 9 skipped**（15:25） |

逐条 `comm` 比对：**没有一条「只在 fix 失败」的用例 → 0 新增红**；
fix 还少了 1 条（`test_p4c_blocked::test_status_json_blocked_snapshot`，base 上有、
fix 上通过 —— 该用例与本次改动无关，属顺序/环境波动）；fix 多出的 7 passed =
本次新增 6 条 + 该条。

另在 base `fb518d1` 上做过同样对比：base 18 红 / fix 18 红，失败清单逐条相同
（`diff` 为空）。两轮结论一致：0 新增红。

> 最终 rebase 到 `13b6609`（= `b6f61b7` + FIX9 的 `_loop_run_tag` 修复及其 21 条回归）。
> 该合并只动 `scripts/opgate_checks.py::_loop_run_tag` 与新增测试，与本轨 hunk 分离
> （git rebase 无冲突）。rebase 后复跑：`test_champion_e2e_promotion.py` +
> `test_run_target_guard.py` + `test_run_tag_parse.py` + `test_champion_remeasure_guard.py`
> + `test_a1_e2e_gate.py` + `hooks/` = **172 passed**；真 hook 4 例见下。

⚠ 当前 main 自带两个**先于本分支**的问题（base 树同样复现，不是本分支引入）：

1. 直接按上面的命令跑会因 2 个收集错误中断：
   `test_design_consistency.py` / `test_evidence_producers.py` 的
   `from tools import registry` 被 `scripts/tools` 抢先解析（`scripts/tools/__init__.py`
   与 `Plugins/ops/tools/` 同名包冲突）。全量比对时两边同样 `--ignore` 这两个文件。
2. 全量基线不是 8 红：`fb518d1` 上 18 红、`b6f61b7` 上 16 红（FIX8 对账后少了 2 条）。
   剩余红全是既有问题（characterization 快照 / stage_registry / scheduler_shadow /
   code_map / depth_rules / evidence / ingest_check / purpose_exemption 等），
   与本次改动无关（两棵树逐条同源比对）。

## 5. 残留风险 / 后续

- `--e2e` 的值仍由命令方传入，门没有逐字比对 `contract.yaml::e2e` 声明（既有行为，
  本次不扩；真臂里该命令由 `next` 从卡声明生成）。
- 「base == 冠军」是 persist 把 PENDING_E2E 记录写进基线留下的状态（本分支只给
  转正命令补对照，不改 persist/基线数据 —— 按任务约束不动卡数据）。
- 若冠军记录缺 `base_variant`，自比状态下命令不会补 `--base-impl`，转正仍会在
  `_self_compare_problem` 处被拒（fail-closed，不猜对照）。
- 同文件另有 FIX9 轨在改 `_loop_run_tag`（`run --help 2>&1` 的 tag 解析，attempt-66
  另一条误拦）：两处 hunk 分离（本轨只在 `run_target_problems` + 前置 helper），
  预期可干净合并。
