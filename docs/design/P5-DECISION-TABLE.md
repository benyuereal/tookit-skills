# P5-B：State Signature + 决策表（纯新增，不接运行时）

> **配套**：`docs/design/2026-12-06-pipeline-blackboard-design.md` §4（v2 状态流）、
> `docs/design/P5-TASK-PROMPTS.md`（12 task 的 instrument/command）。
> **代码**：`Plugins/ops/pipeline/decision.py`。
> **验收**：`Plugins/ops/tests/test_decision_table.py`（19 passed，容器内跑）。
> **分支**：`wip/p5-decision`（base `main @41ca65b`，**不推 main**）。
> **状态**：P5-B 完成（2026-12-06）；**未接运行时**（loop/nextstep/persist/hooks/
> prompts/tasks 零改动，纯新增 3 个路径）。

## 0. TL;DR

1. **签名 11 个布尔**：`has_spec/has_baseline/has_roofline/has_pending_candidates/
   has_impl/has_isa/has_records/has_verdict/has_champion/blocked/stopped`。
2. **决策表 13 行**（stop + 12 类 task）；`next_task(bb)` 是唯一路由，
   `signature(bb)` 是唯一投影；全程纯函数（不执行/不写/不 print/不 import engine）。
3. **穷举 252 个合法签名组合**：每个签名**恰好**一个 task、幂等、12 类 task 全覆盖；
   其中 88 条返回 blocked（84 条显式 blocked + 4 条「缺 upstream 必 blocked」）。
4. **真实卡对账 6 条比较**（moe / flash / silu × task_type/blocked 两维）：
   **5 match / 1 explained**（silu：nextstep 给 `fix`，v2 的 12 类 task 没有 fix）。
5. **测试 19 passed**（Python 3.10.12 / pytest 9.1.1 / 容器 `qwen38-yuebin-dflash2`）；
   不跑 GPU、不碰真臂。

---

## 1. State signature（决策表唯一输入）

`signature(Blackboard) -> StateSignature`：只读黑板，不读磁盘、不 print、不改入参。

| 字段 | 判据（`signature()` 怎么算） | 语义 / 备注 |
|---|---|---|
| `has_spec` | `not spec.validate()` 且 `spec.sha256` 非空、`shapes` 非空 | 卡面契约完整且**带指纹**；无指纹的“看起来有卡”不算 |
| `has_baseline` | `BASELINE_RECEIPT ∈ evidence` | base.json 可追溯（不是“卡里有 baselines 说明”） |
| `has_roofline` | `bb.roofline is not None` 或 `ROOFLINE_SNAPSHOT ∈ evidence` | profile 段是否有画像；分母是否为 unknown 不影响“有没有画像” |
| `has_pending_candidates` | 存在 `status ∈ {todo, doing}` 的候选 | 「待做/正在做」；accepted/refuted/stalled/dead 不算 |
| `has_impl` | `IMPL_CODE` 或 `BUILD ∈ evidence` | 实现+构建证据（不是候选里有 variant 名） |
| `has_isa` | `ISA_SIDECAR ∈ evidence`，**或**「没有实现证据」/「候选项都没声明 `isa_expect`」 | 语义是「ISA 对账**已完成或本卡不需要**」：设计 §4.2 第 7 行是条件式（“若实现声明了 ISA 期望”），而 ISA 期望在候选 `isa_expect` 里、不在 11 个布尔里，所以在投影时折算 |
| `has_records` | `ledger.total > 0` 或 `history` 非空或 `RECEIPTS ∈ evidence` | 本轮 `runs/loop` 记录；**knowledge/base 不算本轮记录** |
| `has_verdict` | `ledger.accepted > 0` 或 `VERDICT ∈ evidence` 或 history 有 `ACCEPTED` | 有可 claim 的数字（ACCEPTED*/CALIBRATION_ONLY 口径） |
| `has_champion` | `bb.best is not None` | knowledge/base/账本三源最小值已定 |
| `blocked` | 显式 `stop.action == "blocked"` **或** 6 条硬矛盾之一 | 见 §1.2；用 `bool(GateProblem 列表)` 推出，不猜 |
| `stopped` | `stop.should_stop` 且 `action != "blocked"` | 与 blocked 互斥（同一 StopState 的两个分支） |

### 1.1 三个刻意“已满足或不需要”的语义

- `has_isa`：见上表；避免对没有 `isa_expect` 的候选强插一步 isa。
- `has_pending_candidates` 承担 `ROUTE_DECISION/PLAN/DESIGN` 的**代理谓词**：
  v2 里 PLAN 由 implement 现场产出（设计 §4.2 第 6 行“implement（plan+实现）”），
  不是独立产物；候选已登记 = 路由/计划已存在。
- `PMC/TRACE/ISA`（analyze 产出的**原始**证据）都用 `has_roofline` 代理：
  否则每张卡都被强制所有分析工具全跑过才能前进，与 v2 的“画像即可推进”不符。

### 1.2 blocked：显式 blocked + 6 条硬矛盾

| `rule_id` | 矛盾（前者真、后者假） | `how_to_satisfy`（可执行） |
|---|---|---|
| `state.blocked` | `stop.action == "blocked"` | 先解决 stop_policy 阻塞项，再重跑 next |
| `state.roofline_without_spec` | `has_roofline ∧ ¬has_spec` | 先补卡面契约（task=card），再重新 profile |
| `state.impl_without_spec` | `has_impl ∧ ¬has_spec` | 先补卡面契约（task=card），再重跑实现/构建 |
| `state.records_without_impl` | `has_records ∧ ¬has_impl` | 先实现并登记变体（task=implement），再重跑测量 |
| `state.verdict_without_records` | `has_verdict ∧ ¬has_records` | 先重跑测量落记录（task=ab_test），再 claim |
| `state.champion_without_spec` | `has_champion ∧ ¬has_spec` | 先补卡面契约（task=card），再重新选冠军 |
| `state.baseline_without_spec` | `has_baseline ∧ ¬has_spec` | 先补卡面契约（task=card），再重跑基线 |

只收**硬矛盾**（语义上不可能同时成立）；普通“证据不足”不算矛盾，按决策表继续
往下走，只有路由选出的 task 缺 upstream 时才 blocked（见 §3 不变量 3）。

---

## 2. 决策表（唯一路由，13 行）

`next_task(bb, tasks=..., stop_policy=...) -> Decision`。`_route(sig)` 是刻在代码里的
纯查表；**blocked 不参与路由**（设计 §4.2：blocked 只挂问题、不换 task）。

| # | 条件（signature） | Decision.task | phase | 说明 |
|---|---|---|---|---|
| 0 | `stopped` | `deliver` | sediment | stop 最优先：交付当前最好+报告未达标；**跳过 upstream 校验**（收尾不允许被证据缺口卡死） |
| — | `blocked` | 不换 task | — | 给目标 task 挂 `GateProblem(rule_id/how_to_satisfy/retryable)`；`command=""` |
| 1 | `¬has_spec` | `card` | intake | 先建/补卡面契约与基线 |
| 2 | `¬has_roofline` | `analyze` | profile | 有卡面先做画像 |
| 3 | `¬pending ∧ ¬impl ∧ ¬records` | `direction` | route | 还没开工 ⇒ 先登记方向/候选 |
| 4 | `¬has_impl` | `implement` | implement | 有候选先落实现（plan+代码） |
| 5 | `¬has_isa` | `isa` | implement | 实现声明了 ISA 期望但缺对账证据 |
| 6 | `¬has_records` | `ab_test` | verify | 有实现先用引擎口径测量 |
| 7 | `¬has_verdict` | `ablate`（冠军已定）/ `paired`（冠军未定） | verify | 有记录没裁决：冠军已定先归因，否则先配对复测 |
| 8 | `¬has_champion` | `claim` | sediment | 有裁决没冠军 ⇒ claim 审计五项 |
| 9 | `¬has_baseline` | `promote` | sediment | 冠军已定但 base 未写回 |
| 10 | `has_pending_candidates` | `deliver` | sediment | 冠军+base 就绪且仍有候选 ⇒ 交付当前最好 |
| 11 | 其余 | `sediment` | sediment | 冠军已晋升、候选耗尽 ⇒ 沉淀知识 |

### 2.1 与设计文档 §4.2 的差异（决策记录）

| 设计条文 | 本实现 | 原因 |
|---|---|---|
| 行 5：`has_roofline ∧ ¬has_pending_candidates → direction`，排在 implement 之前 | 加 `∧ ¬has_impl ∧ ¬has_records` | 否则「已实现/已有记录」的状态永远被 direction 截胡，后续 ab_test/claim/promote/deliver 链不可达（穷举会证明 12 类不可全覆盖） |
| 行 9：`ablate/paired` 按噪声与归因需要选 | 冠军已定 → `ablate`；冠军未定 → `paired` | 11 个布尔里没有噪声/方差信号；用「冠军是否已定」做确定性二分，**唯一路由**优先于拟合未知信号 |
| 行 10：`has_verdict ∧ ¬has_champion → claim` | 同左 | 语义不变 |
| 行 11：`has_champion ∧ claim PASS ∧ base 未更新 → promote` | `¬has_baseline → promote` | 「claim PASS」「base 未更新」不是签名字段：claim PASS 用 `has_champion`（冠军已定）代理，base 未更新用 `has_baseline`（BASELINE_RECEIPT 缺失）代理；P4-C 接真实 GateProblem 后可细化 |
| 行 12：`has_champion → deliver → sediment` | 有 pending 候选 → `deliver`；否则 `sediment` | 一行“deliver→sediment”不是唯一路由；用「是否还有 pending 候选」决定“先交付还是先沉淀”，保证唯一与 12 类全覆盖 |
| 设计附录 A 的 implement upstream = `ROUTE_DECISION, PLAN` | 折算成 `has_pending_candidates` | PLAN 由 implement 现场生成（设计 §4.2 行 6），见 §1.1 |
| nextstep 的 `fix` 异常分支 | **不在 12 类 task 里** | v2 TaskSpec 只有 12 类；预检可修问题属于 `GateProblem`（P4-C），由 `Decision.blocked` 表达（对账第 6 条） |

### 2.2 注入接口（为 P5-A / P5-C 预留）

```python
next_task(bb, *, tasks: Mapping[str, Task|TaskSpec|dict] | None = None,
          stop_policy: Callable[[bb], Mapping] | None = None) -> Decision
```

- `tasks`：12 条 task 契约，缺省用本模块 `DEFAULT_TASKS`（附录 A 的
  upstream/downstream/command 模板）。P5-A 的 `pipeline/task_registry.py` 落地后
  从这里注入，`DEFAULT_TASKS` 退化为兜底；缺/多/重名 task 都**显式报错**（不静默）。
  契约至少需要 `task_type/phase/upstream/downstream/command`，`requires` 可选。
- `stop_policy`：P1-A `stop_policy.decide()` 风格的停判函数；给出后**覆盖**
  `Blackboard.stop`（停判单源）。返回 `{"stop","action","reasons"}`；
  `action=blocked` ⇒ Decision.blocked 非空、`command=""`。
- `Decision.task` 是 :class:`Task`（最小契约）；`to_json()` 输出
  `task_type/phase/action_kind/actionable/blocked/reasons/command/retry_hint`，
  可直接落盘（JSON 往返测试锁定）。

---

## 3. 不变量（穷举/定向测试锁定）

合法性约束（穷举前先过滤，与 `_inconsistencies` 同一组硬矛盾；stop/blocked 互斥）：
`roofline⇒spec`、`baseline⇒spec`、`impl⇒roofline`、`records⇒impl`、
`verdict⇒records`、`champion⇒spec`。2^11 = 2048 → **252 个语义合法组合**。

1. **stop 最优先**：任何 `stopped=true` 的合法组合 → `task=deliver`、
   `blocked=()`、`actionable=true`（极端：其余 10 个布尔全 false 也只能 deliver）。
2. **blocked 优先且不换 task**：`blocked=true ∧ ¬stopped` → `Decision.blocked`
   非空、`command=""`、`action_kind="blocked"`，且 `task_type` 与「同签名去掉
   blocked」完全一致（对 84 条组合作双重调用对比）。
3. **缺 upstream 必 blocked**：路由选出的 task，其 `upstream`（附录 A 的
   ArtifactKind，经 §1.1 折算成签名谓词）只要有一项不成立 ⇒ `Decision.blocked`
   非空、`command=""`、每条问题都有 `rule_id`（`upstream.<predicate>`）与
   `how_to_satisfy`。穷举里有 4 个组合命中
   `upstream.has_pending_candidates`（实现已存在但候选已耗尽时 `ab_test` 不可达，
   要求先登记候选）——这是该不变量**真实触发**的证据；其余组合由
   「blocked 为空 ⇒ upstream 全满足」的全量断言兜底。
4. **唯一 + 幂等 + 纯函数**：252 个组合各自连续调用两次，`Decision` 逐字段相等；
   同一签名只映射一个 task；12 类 task 全覆盖；`decision.py` 由 AST 静态检查
   禁止 `import engine/os/subprocess/...`、禁止 `print/open/exec/eval`。

---

## 4. 与 `nextstep.plan_next` 对账（真实卡）

方法：`shadow.build_blackboard(card)` → `signature` → `next_task`；同卡
`nextstep.plan_next(card)` 取 `task_type` / `blocked_by`。比较两维
（task_type + blocked），共 **3 卡 × 2 维 = 6 条**：

| # | 卡 | 维度 | 本决策表 | nextstep.plan_next | 判定 | 说明 |
|---|---|---|---|---|---|---|
| 1 | op-moe-layer-l1 | task_type | `implement` | `implement` | **match** | 有候选、无实现证据 ⇒ implement |
| 2 | op-flash-mla | task_type | `implement` | `implement` | **match** | 同上 |
| 3 | op-silu-mul | task_type | `implement` | `fix` | **explained** | `fix` 是 nextstep 的“预检可修”**异常分支**，v2 的 12 类 TaskSpec 里没有 fix；该问题在 v2 由 `GateProblem` 表达（P4-C 接真实问题后进 `Decision.blocked[]`）。11 个签名布尔里看不到预检细节，所以本决策表按主链给 implement |
| 4 | op-moe-layer-l1 | blocked | `[]` | `[]` | **match** | 两边都无阻塞 |
| 5 | op-flash-mla | blocked | `[]` | `[]` | **match** | 同上 |
| 6 | op-silu-mul | blocked | `[]` | `[]` | **match** | 同上 |

**结论：5 match / 1 explained**（优于 task-76 的“4 match/2 explained 可接受”门槛；
唯一 diff 逐条解释如上）。

三张真实卡的签名当前完全一致（结构性事实，非浮动数字）：

```
has_spec=T has_baseline=F has_roofline=T has_pending_candidates=T
has_impl=F has_isa=T has_records=F has_verdict=F has_champion=T
blocked=F stopped=F                                  → next_task = implement
```

对账测试是**锁定的**：卡数据若被其他轨改动导致 `plan_next` 结果变化，测试会以
“plan 变了”的明确消息失败（不允许静默 diff）。`plan_next` 单卡 2–6s，测试打了
`slow` marker（默认全量仍跑，快速道 `-m "not env and not slow"` 会跳过）。

---

## 4.1 FIX4 更新（2026-12-06，wip/review-fixes）

> 上一节是 task-76 的**历史验收**（干净 clone、无 runs/）。FIX4 按 R1 P0-1/P0-3/P0-5
> 修了「evidence 无生产者 → 三卡恒 blocked」与「真实卡对账依赖未跟踪 runs/」：

1. **签名变化**：有本轮账本产物时，`shadow._evidence` 从 `variants/*.json::impl_path`
   / `results/bench_std.json::impl_verified.path` 派生 `IMPL_CODE`（带 sha256）⇒
   `has_impl=true`，不再触发 `state.records_without_impl`；干净 clone 无账本时不派生
   （保持 implement 路由，与 nextstep 对账不变）。
2. **对账工件化**：真实卡对账改为固定 fixture（`tests/fixtures/live_cards/`，含
   clean/live 两环境），不再读工作树 runs/；测试 `tests/test_reconcile_fixtures.py`：
   - clean：仍 **5 match / 1 explained**（silu fix 分支）；
   - live（真实仓库、有 runs）：blocked 维 3/3 match（P0-3 验收），task_type 维
     moe/silu 2 处差异逐条解释（派生证据判据 vs 本轮 impl 记录；promote vs deliver）。
3. 阻塞契约统一为 P4-C **五字段**（`contracts.GateProblem`）+ `pipeline/rules.RULES`；
   command 占位符统一 `{card}`（详见 `docs/design/REVIEW-FIXES.md` §1.2/§1.3）。

---

## 5. 穷举覆盖统计（252 合法组合）

| task | 命中组合 | 其中 blocked | task | 命中组合 | 其中 blocked |
|---|---|---|---|---|---|
| card | 8 | 4 | isa | 48 | 24 |
| analyze | 32 | 16 | ab_test | 16 | 12 |
| direction | 16 | 8 | ablate | 8 | 4 |
| implement | 16 | 8 | paired | 8 | 4 |
| claim | 8 | 4 | promote | 4 | 2 |
| deliver | 86 | 1 | sediment | 2 | 1 |

- 总计 **252** 条，其中 `stopped` 84 条（全部 → `deliver`），
  `blocked` 88 条（84 条显式 blocked + 4 条 upstream 缺口）；
- 12 类 task **全部可达**（含 ab_test/isa/ablate/paired/claim/promote/deliver/sediment）；
- deliver 的 86 条里：84 条是 stop 收尾、1 条是“冠军+base 就绪且仍有 pending
  候选”的可执行交付、1 条被 blocked。

---

## 6. 验收命令与结果（容器内）

```sh
ssh root@10.20.100.15
docker exec -i qwen38-yuebin-dflash2 sh -c \
  'cd /workspace/p5b && python3 -m pytest Plugins/ops/tests/test_decision_table.py -q'
# 19 passed in 18.9s
```

19 条 = 契约/序列化 4 + 真实卡签名 4（3 张参数化 + 1 条 blocked/一致性）+
决策表穷举 1（252 组合）+ 不变量 3 + 注入（stop_policy/tasks）2 +
nextstep 对账 4（3 张参数化 + 1 条 6 比较聚合）+ AST 纯度护栏 1。

---

## 7. 限制（诚实清单）

1. **不计算 stop**：`stopped/blocked` 只读 `Blackboard.stop` 或调用方注入的
   `stop_policy`；本模块不实现预算/达标/停滞判定。
2. **不判定噪声/refute**：`ablate/paired` 用「冠军是否已定」二分（§2.1），
   真实噪声口径要等 P1-A/P4 的方差证据。
3. **不执行、不落盘**：`command` 是模板（`{card}`/`{task}` 已替换，`<tag>/<shape>`
   等仍由执行器填）；不检查命令是否真的可跑。
4. **预检问题不可见**：nextstep 的 `fix`（预检可修）在 11 个签名布尔里没有位置，
   只能等 P4-C 的 `GateProblem` 注入；当前对账里 silu 的 diff 就是它。
5. **`DEFAULT_TASKS` 是临时真源**：P5-A 的 `TaskSpec`（含 Instrument/tools/gate）
   落地后应从 `tasks=` 注入替换；本模块只认 `task_type/phase/upstream/downstream/
   requires/command/retry_hint` 这几个字段（duck typing，已测）。
6. **未接运行时**：`next_task` 还没被 loop/nextstep 调用；P5-C 用
   `decision.next_task(bb)` 替换 `scheduler.next_stage` 后再做 char/真臂验证。
