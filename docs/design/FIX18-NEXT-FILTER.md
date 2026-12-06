# FIX18：`next` 不再派已判死候选 + `gate.run_target` rule_id 拆分

> 分支：`wip/fix18-next-filter`　·　base：`04686a1d`（main）　·　执行者：fix18
> 证据来源：attempt-69 真臂会话 + 容器内真实卡 `Plugins/ops/skills/op-moe-layer-l1`

## 1. 两个缺陷（attempt-69 实测）

### 1.1 `next` 把已判死的候选当实现动作

```
$ loop.py -C <moe 卡> next
下一步：实现变体（implement）
为什么：**强制 HIP**…本轮点名候选：`impl-hip-gemm1`
```

attempt-69 那次更糟：**唯一动作是 `implement p4-precision-drop`**（expect −200%）。
而该卡 `candidates.yaml:refuted` 里早有一条同 id 的方向级判死：

```yaml
- id: p4-precision-drop
  kind: direction
  direction: precision-drop
  reason: 契约直接排除，不需要跑实验：…fp8-e4m3 rel_err 中位数 2.18% >
          contract rtol 0.02 ⇒ 任何 fp8/int8 变体在本契约下必判 REJECTED_ACCURACY
```

即：**contract 已经把这个方向排除了**（fp8 量化误差越界），`next` 却让 agent
去写这条实现 —— 白烧一次 GPU 轮次，且拿不到任何结论。

根因（可核）：`run` 有 refuted 判死门（FIX12 的 `refuted_verdicts`），
但 `next` 的候选选择**只有一道**过滤：

| 过滤 | 判据 | 能看见 attempt-69 的缺陷吗 |
|---|---|---|
| `_prepare_candidates` → `escalation.sealed_direction_ids` | `directions[].status=exhausted` 或 `refutes>=2` | **不能**。`precision-drop` 是 `status: open / refutes: 1` —— 方向没封 |
| `refuted:` 段判死 | `kind=impl` / 方向级同 change_scope / 方向预算 | `next` **根本没读**这段 |

于是「方向没封、但**这个候选**已被判死」的形态两边都不管。

### 1.2 `gate.run_target` 一个 rule_id 混装两件事

`scripts/opgate_checks.py::run_target_problems` 返回纯文案，`hooks/ops_gate.py`
统一贴 `[gate.run_target]`。但它实际拦的是两类完全不同的动作：

| 实际判据 | 文案 | agent 该做什么 |
|---|---|---|
| 语言门（`force_language: hip`） | 「强制 HIP 通道未完成：`run X` 会被语言门拒」 | **换语言**：写 HIP 产物并声明 `language: hip` |
| 冠军重测 | 「重测 champion `X` 不产生新结论」 | **换候选 / 认证复测**：登记新候选，或 `--recalibrate` |
| 目标选择（有分段 HIP 候选时） | 「卡里已登记分段候选 impl-hip-gemm1」 | **换 tag**：跑分段而非整层 |

三件事共用一个 rule_id ⇒ agent 拿到 `gate.run_target` 不知道解哪条（P4-C 的
「rule_id 可执行」直接失效），report 里的 `rule_id_coverage` 也变成假数。

## 2. 修复

### 2.1 新增 `engine/plan/refuted.py`（判据全部复用 FIX12）

**不新增任何阈值**。判死裁决的单一真源仍是 `engine/loop.py`（FIX12）：

* `refuted_verdicts(refuted, declared, tags, dir_table=…, direction_ids=…)`
  —— 实现级 `kind=impl` + reason / 方向级且 `change_scope` 逐字相同 / 方向预算；
* `direction_refuted_index(refuted, direction_ids)`
  —— `direction → [方向级条目]` 的反查（**refuted 条目的 `id` 是被证伪的候选
  id，不是方向 id** —— FIX12 的核心坑）。

本模块只补 FIX12 没覆盖的一格：**方向级条目点名的那个候选本身不可再派**。

| 形状 | 处置 | 为什么 |
|---|---|---|
| `refuted_verdicts` 给出 block | 判死 | 判据就是 FIX12 的裁定 |
| 方向级条目 `id` == 候选 `id`、reason 非空、**无 change_scope 记录** | 判死（fail-closed） | 无法证明「本次改动与已证伪对象不同」——而 FIX12 放行的前提就是这条证据 |
| 方向级条目 `id` == 候选 `id`、`change_scope` 与条目逐字**不同** | 放行 | FIX12 语义：同方向**新改动**仍可试 |
| 方向级条目 `id` ≠ 候选 `id`（同方向新候选） | 放行 | 正是 FIX12 修掉的 `impl-gate32` 误判，**不许回退** |
| `reason` 为空 | 不判死 | FIX12/attempt-67：不是判据（YAML 落错段） |
| 方向 `exhausted` / `refutes≥MAX` | 判死 | 已由 `sealed_direction_ids` 过滤；这里只补 id 命中的漏网 |

> 为什么用「fail-closed」而不是「放行后让 run 去拒」：`next` 的职责是给一条
> **自己不会拒绝**的指令（本仓反复踩的「next 派必拒指令」死锁）。放行再拒等于
> 把一趟 GPU 轮次和一轮实现成本赔进去。

### 2.2 接线点（4 处）

| 位置 | 改动 |
|---|---|
| `plan/context.py::_prepare_candidates` | 在「已封方向」之后加**第二道**过滤；stderr 打 `[refuted] 跳过已判死的候选：…（FIX12 判据）`；结果落 `ctx.refuted_dead` / `ctx.dead_candidates` |
| `plan/context.py`（ctx 初值） | 新增 `refuted_dead` / `dead_candidates` / `pool_note` 三字段 |
| `plan/plans.py::plan_implement` | `todo` 只从 **`pending`** 取（`proposed` = 拟做，不是待做）；拟做-only 时打 stderr 提示 |
| `plan/plans.py::plan_direction` | 两个「队列空」出口把 `ctx.pool_note` 拼进 `reason` |
| `plan/actions.py::_pending_segment_tag` | 读同一判死集合（原实现直接读原始 candidates ⇒ 会点名已死分段） |

### 2.3 「候选池耗尽」文案（只在真清空时出现）

```
队列空（待做 0 / 拟做 0）且没有可 claim 的冠军 —— 回到方向层重新出题：…
**候选池耗尽（1 条待做/拟做已被 refuted 判死：p4-precision-drop）——
需 op-constrain 重开方向或新登记候选；不要再派这些已死候选**
```

只在「过滤前有候选、过滤后为空」时拼接：没有判死候选的卡输出**逐字节不变**
（FIX15 的首屏行数上限 + 全套 char 快照都靠这条守住）。

### 2.4 `run_target` rule_id 拆分

`scripts/opgate_checks.py` 新增三个常量并改成返回 `(rule_id, 文案)`：

```python
RULE_LANGUAGE = "gate.language"
RULE_RUN_TARGET = "gate.run_target"
RULE_CHAMPION_REMEASURE = "gate.run_target.champion_remeasure"
```

映射：

| 判据 | rule_id | 与其它处同名对齐 |
|---|---|---|
| 语言门（force_language） | `gate.language` | 引擎 `precheck` 的 `RULE_LANGUAGE`、`next --json` 的 `blocked[].rule_id` |
| 重测冠军 | `gate.run_target.champion_remeasure` | 引擎 `gate.champion_remeasure` 同族（hook 多一层「tag 是否冠军」前置） |
| 目标选择（分段 HIP 优先） | `gate.run_target` | 原号收窄，只剩这一件事 |

配套：

* `plan/blocked.py::RULES` 新增 `gate.run_target.champion_remeasure`
  （`threshold` / `how_to_satisfy` / `retry_hint`，含 FIX16 的
  `--recalibrate` 通道），并把 `gate.run_target` 的文案收窄到目标选择；
* `hooks/ops_gate.py::_hook_rule_id`：**已是 `gate.*`/`task.*`/`perf.*` 的
  rule_id 原样返回**（原先会被压成 `gate.run_target`）；`decide()` 里对元组
  逐条透传（老形态纯文案仍退回 `gate.run_target`，向后兼容）；
* FIX16 的 `deadlock.language_exit` 仍走 `gate.language`，未被这条改动影响
  （hook 端到端实测：语言门那条仍打 `[gate.language]`，且 `how_to_satisfy`
  仍是 FIX16 的三选一出路）。

## 3. 验证（容器内，真实卡数据）

### 3.1 行为

真实 moe 卡 `next`（改造后）：

```
$ loop.py -C Plugins/ops/skills/op-moe-layer-l1 next
[refuted] 跳过已判死的候选：p4-precision-drop(候选 p4-precision-drop 已被方向级判死
          （direction=precision-drop…）)（refuted 段已裁定；FIX12 判据，run 也会拒 —— 不要再派它们）
下一步：实现变体（implement）   … 本轮点名候选：`impl-hip-gemm1`
```

`next --json` 的 `detail.tag` 不再是 `p4-precision-drop`；FIX16 的死锁出口
（`gate.language` 三选一）逐字保留。

判死索引（真实卡）：

| 卡 | 判死候选 | 说明 |
|---|---|---|
| `op-moe-layer-l1` | `impl-hip-gemm1-lds`、`p4-precision-drop` | 前者同时是方向级 + 已封方向；后者是本轮目标 |
| `op-silu-mul` | —（空） | 同方向新候选 `vec4-granularity-8192` 等**未被误杀** |
| `op-flash-mla` | —（空） | 无 id 命中的方向级条目 |

> 第二行/第三行是关键回归项：FIX12 修掉的是「同方向新候选被方向级结论误杀」
> （`impl-gate32`）。本次过滤必须只杀**被点名的那个 id**，不许回退 FIX12。

### 3.2 测试

新增 `Plugins/ops/tests/test_fix18_next_filter.py`（14 条）：

* 真实卡判死索引（`p4-precision-drop` 必须进；`impl-fastmath`/`impl-stg3`/
  `impl-bm64`/`impl-w16`/`impl-kpack` 必须不进）；
* 合成形态：方向级条目 id≠本候选 → 放行；reason 空 → 不判死；`kind=impl` → 判死；
* 真实卡 `next` 的 tag/`cmd`/`reason` 都不含 `p4-precision-drop`；
* 队列被判死清空 → `reason` 含「候选池耗尽」+「op-constrain」/「新登记」；
* `proposed`（拟做）不被派成 implement；
* `run_target_problems` 三条判据各带自己的 rule_id；两条 rule_id 可在同一命令
  上同时出现（语言门 + 冠军重测）；`RULES` 里两条的 `how_to_satisfy` 必须不同；
* `_hook_rule_id` 对 rule_id 透传、对老分类码仍映射。

运行结果：

| 套件 | main 基线（`origin/main` worktree） | 本分支 | 结论 |
|---|---|---|---|
| `pytest Plugins/ops/tests Plugins/ops/hooks -q` | 1 failed / 481 passed | 1 failed / 495 passed | **0 NEW**（唯一红 `test_gates.py::test_gate_s1_scenarios` 是既有红） |
| `pytest -q -m "not __never__"`（完整套件） | 6 failed / 618 passed | 6 failed / 632 passed | **0 NEW**（6 条失败逐字相同：5 char 快照 + 同一 gates 用例） |
| `pytest Plugins/ops/tests/test_fix18_next_filter.py -q` | — | **14 passed** | — |

> 5 条 char 快照红是**基线既有**（FIX16/FIX17 合入时快照与夹具漂移，与本次改动
> 无关）：用 `diff` 对比两边的 `E   ` 行（92 行）**逐字相同**。

## 4. 约束遵守

* **不改卡数据**：`Plugins/ops/skills/*/candidates.yaml` 零改动（> 真实卡只读，
  「队列耗尽」用例在 tmp 副本上裁 candidates）；
* **不改门语义**：`run` 的 refuted 判死门（FIX12）、语言门（FIX16 三选一）、
  冠军重测门（`--recalibrate`）判定逻辑一个字节没动 —— 本次只**拆 rule_id**
  并让 `next` 与 `run` 用同一份判据；
* **不跑真臂**：全部在容器内跑单测与 `next`（无 bench）；
* 网络注意：本轨执行期间 SSH 反复超时，故采用「小步 commit + 立即 push」；
  commit `60f79aaa` 已推 `origin/wip/fix18-next-filter`。

## 5. 文件清单

```
Plugins/ops/engine/plan/refuted.py        新增（判死索引，复用 FIX12）
Plugins/ops/engine/plan/context.py        +51  （第二道过滤 + pool_note）
Plugins/ops/engine/plan/plans.py          +29  （implement 只收 pending；direction 拼 pool_note）
Plugins/ops/engine/plan/actions.py        +26  （_pending_segment_tag 走同一判据）
Plugins/ops/engine/plan/blocked.py        +18  （champion_remeasure 的 RULES 条目）
Plugins/ops/hooks/ops_gate.py             +23  （rule_id 透传 / 元组兼容）
scripts/opgate_checks.py                  +47  （返回 (rule_id, 文案)）
Plugins/ops/tests/test_fix18_next_filter.py  新增（14 条）
docs/design/FIX18-NEXT-FILTER.md          本文
```
