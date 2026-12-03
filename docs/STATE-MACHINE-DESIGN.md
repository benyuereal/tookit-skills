# 轻量级状态机设计（v2 · 三个决策已定）

> **问题陈述**：今天挖出 6 个死锁，本质都是「**节点没有出口条件**」。
> 根因：`plan_next` 是**无状态重算** —— 每次从文件重新推断下一步，所以：
> - 同一状态可能判出不同结果（flip-flop）
> - 卡住时没有「当前在第几步」可查
> - 重试次数无处记录 → 无限循环
>
> **解法**：引入**显式状态**（`state.json`）+ **单向前进规则** + **重试上限**。
> 不换框架，纯 Python。

---

## 0. 设计原则

| 原则 | 含义 |
|---|---|
| **状态显式化** | 落盘 `runs/state.json`，人/agent 都能查「现在第几步」|
| **单向前进** | 只能前进或明确回退（带 `reason` + 次数上限），**不许 flip-flop** |
| **节点无权决定下一步** | 节点只返回「做了什么 + 成功/失败」，**路由由状态机表决定** |
| **失败有上限** | 同一步失败 N 次 → `FAILED`，不许无限循环 |
| **硬数据优先** | `PROFILING`/`EVALUATING` 是纯计算/测量节点，不许 LLM 跳过 |
| **LLM 自由** | `ANALYZING`/`GENERATING` 只约束输入和输出格式，不干涉推理 |

---

## 1. 状态定义（7 个）

```python
class Step(StrEnum):
    INIT        = "INIT"          # 卡就绪、基线待测
    BASELINE    = "BASELINE"      # 测当前最强（硬门：必须有 receipts）
    PROFILING   = "PROFILING"     # PMC + roofline（硬门：不许 LLM 跳过）
    ANALYZING   = "ANALYZING"     # LLM 定方向（输入=硬数据，输出=plan）
    GENERATING  = "GENERATING"    # LLM/forge 生成 K 个分支
    EVALUATING  = "EVALUATING"    # 硬评测（run + acc + must_beat）
    ABLATING    = "ABLATING"      # 归因（只对 ACCEPTED 的做）
    FINISHED    = "FINISHED"
    FAILED      = "FAILED"
```

**与现有 12 类 task_type 的映射**（不是替换，是**包一层**）：

| Step | 对应 task_type | 说明 |
|---|---|---|
| `INIT` | `card` | 卡骨架就位 |
| `BASELINE` | `ab_test`（第一次）| 测基线 |
| `PROFILING` | `analyze` | derive + PMC |
| `ANALYZING` | `direction` + `implement`（决策部分）| LLM 定方向 |
| `GENERATING` | `implement`（产出部分）| 写实现/K-branch |
| `EVALUATING` | `ab_test` | run + 判分 |
| `ABLATING` | `ablate`/`isa`/`paired`/`claim`/`promote` | 归因链 |
| `FINISHED` | `deliver`/`sediment` | 交付 + 沉淀 |

**关键**：12 类 task_type **保留不动**（`plan_next` 还返回值），状态机是**外层骨架**，
负责「现在该进哪个 Step」，Step 内部仍用 `plan_next` 给具体 cmd。

---

## 2. 状态文件（`<卡>/runs/state.json`）

```json
{
  "schema": 1,
  "card": "op-moe-layer-l1",
  "step": "EVALUATING",
  "iteration": 2,
  "max_iterations": 5,

  "history": [
    {"step": "INIT",       "at": "2026-12-03T16:00:00", "ok": true},
    {"step": "BASELINE",   "at": "2026-12-03T16:05:00", "ok": true, "best_ms": 0.1824},
    {"step": "PROFILING",  "at": "2026-12-03T16:10:00", "ok": true, "limiter": "vgpr"},
    {"step": "ANALYZING",  "at": "2026-12-03T16:15:00", "ok": true,
     "plan": "降 VGPR：256 线程 + acc 128x64"},
    {"step": "GENERATING", "at": "2026-12-03T16:20:00", "ok": true, "branches": 3},
    {"step": "EVALUATING", "at": "2026-12-03T16:25:00", "ok": false,
     "why": "pub-4096 0.2899 > 0.2880"}
  ],

  "best_ms": {"pub-2048": 0.1772, "pub-4096": 0.2899},
  "must_beat": {"pub-2048": 0.1824, "pub-4096": 0.2880},

  "retry": {
    "ANALYZING": 0,
    "EVALUATING": 1
  },

  "failed_plans": [
    {"plan": "扫 tile 参数", "why": "6 组全负", "at": "2026-12-03T16:25:00"}
  ],

  "blocked": null
}
```

**字段说明**：

| 字段 | 用途 |
|---|---|
| `step` | **当前状态**（唯一真源）|
| `iteration` | 当前是第几轮优化 |
| `history` | 完整流转记录（可审计）|
| `retry` | 每个 Step 失败次数（**防无限循环**）|
| `failed_plans` | 失败方案（喂给 ANALYZING，防重复）|
| `best_ms` / `must_beat` | 判据（从 `bench_std` + `definition.json` 读）|
| `blocked` | 非空 = 卡住，写明缺什么 |

---

## 3. 路由表（**单向前进 + 明确回退**）

```python
ROUTER = {
    Step.INIT:       lambda ctx: Step.BASELINE,
    Step.BASELINE:   lambda ctx: Step.PROFILING,          # 硬门：无 receipts 不许过

    Step.PROFILING:  lambda ctx: Step.ANALYZING,          # 硬门：无 roofline 不许过

    Step.ANALYZING:  lambda ctx: Step.GENERATING,         # 必须产出 plan

    Step.GENERATING: lambda ctx: Step.EVALUATING,         # 必须产出 ≥1 分支

    Step.EVALUATING: _route_evaluating,                    # ★ 唯一的分叉点
    Step.ABLATING:   _route_ablating,
}
```

### `_route_evaluating` —— 核心分叉

```python
def _route_evaluating(ctx) -> Step:
    """评测后的唯一分叉点。**三条路，都有明确条件。**"""
    # ① 达标 → 去归因
    if all(best < must for shape, ...):
        return Step.ABLATING

    # ② 没达标，但还有轮次 → 回 ANALYZING（带失败记录）
    if ctx.iteration < ctx.max_iterations:
        ctx.failed_plans.append({...})       # 记下这次为什么失败
        ctx.retry["ANALYZING"] += 1
        if ctx.retry["ANALYZING"] > 3:        # ★ 防无限循环
            ctx.blocked = "ANALYZING 重试 3 次仍无进展"
            return Step.FAILED
        return Step.ANALYZING

    # ③ 轮次用尽 → FAILED（但保留 best_ms 供交付）
    return Step.FAILED
```

### `_route_ablating` —— 归因链（**不许跳步，但有出口**）

```python
def _route_ablating(ctx) -> Step:
    """归因链：ablate → isa → paired → claim → promote → FINISHED。
    每步**只检查自己的产物**，产物齐了才前进。
    **任何一步 blocked → 记 blocked 但继续（不堵死后续）** ← 这是修复孤儿契约的关键。
    """
    for task in ("ablate", "isa", "paired", "claim", "promote"):
        if not ctx.done_tasks.get(task):
            plan = plan_next(card)
            if plan["task_type"] == task and not plan["blocked_by"]:
                ctx.done_tasks[task] = False     # 待做
                return Step.ABLATING             # 还在这一大步
            elif plan["blocked_by"]:
                # ★ 关键：blocked 不堵死，记下来继续下一个
                ctx.skipped.append({"task": task, "why": plan["blocked_by"]})
                ctx.done_tasks[task] = "skipped"
    return Step.FINISHED
```

**这条修的就是 `ablate` 孤儿契约** —— 以前 `methods` 缺失就 `return` 堵死整条链；
现在**记为 skipped，继续往下**。

---

## 4. 主循环

```python
def run(card, *, max_iterations=5, dry_run=False) -> dict:
    ctx = load_state(card) or new_state(card)

    while ctx.step not in (Step.FINISHED, Step.FAILED):
        # ① 硬门检查（不许 LLM 跳过）
        gate = check_gate(ctx)                  # 每个 Step 有自己的 gate
        if gate:
            ctx.blocked = gate
            log(ctx, "blocked", gate)
            break

        # ② 执行节点（只做事，不决定下一步）
        result = NODES[ctx.step](ctx)

        # ③ 落盘（每步都落，可断点续跑）
        ctx.history.append({"step": ctx.step.value, **result})
        save_state(card, ctx)

        # ④ 路由（由表哥决定，节点无权）
        if result["ok"]:
            ctx.step = ROUTER[ctx.step](ctx)
        else:
            ctx.step = _route_failure(ctx, ctx.step)

    return {"step": ctx.step, "history": ctx.history, "state": ctx}
```

**关键**：**每步都落盘** → 断点可续跑，卡住时能查 `state.json` 看在哪一步。

---

## 5. 每个 Step 的硬门（`check_gate`）

| Step | 硬门（不过就 blocked）| 谁验证 |
|---|---|---|
| `BASELINE` | `runs/receipts/` 有 ≥1 张 | 引擎 |
| `PROFILING` | `roofline.json` 存在 且 `pmc_crosscheck` 有值 | 引擎（**A2 自洽门**）|
| `ANALYZING` | `plan_md` 非空 且 引用了 `binding` | 引擎（正则检查**不泄题**：只查有没有引用字段名）|
| `GENERATING` | `branches` ≥1 且每个能 `py_compile` | 引擎 |
| `EVALUATING` | `bench_std.json` 存在 且 有五元组 且 `acc` 跑过 | 引擎（现有 `enforce_*`）|
| `ABLATING` | 每条 task 的 `blocked_by` 要么空、要么记为 skipped | 引擎 |

**注意**：`ANALYZING` 的 gate **不检查方案对不对**（那是 LLM 的自由），
只检查「有没有引用硬数据」—— **防幻觉的最小约束**。

---

## 6. 与现有代码的关系（**不重写，包一层**）

```
现有：
  loop.py status → plan_next() → 给一条 cmd → agent 自己决定做不做

新增：
  loop.py state  → state_machine.run()
                    ↓
                 每个 Step 内部仍调 plan_next() 拿具体 cmd
                    ↓
                 但「进哪个 Step」由状态机决定，不由 plan_next 决定
```

**新增文件**：`engine/state_machine.py`（约 300 行）
**新增命令**：`loop.py state [--run N] [--json]`
**不动**：`plan_next` 的 12 类判定、`toolbox`、`persist`、hooks

---

## 7. 这个设计解决今天的哪几个问题

| 今天的问题 | 状态机怎么解决 |
|---|---|
| **6 个死锁**（`ablate` 孤儿、`promote` 路径、`claim` 不同源…）| 路由表**显式定义出口**；blocked 记 skipped 不堵链 |
| **flip-flop**（同一状态判出不同结果）| `state.json` 是唯一真源，**不重算** |
| **无限循环**（连跑 4 轮 `task_type` 不变）| `retry` 计数 + 上限 3 |
| **排查困难**（不知道卡在哪一步）| `history` 完整记录 + `blocked` 写明原因 |
| **LLM 跳过 PROFILING** | 硬门：无 `roofline.json` 不许进 ANALYZING |
| **失败方案重复试** | `failed_plans` 喂给 ANALYZING |

---

## 8. 不做的事（避免过度设计）

| 不做 | 为什么 |
|---|---|
| ❌ Pydantic / 图路由框架 | 太重，200 行纯 Python 够用 |
| ❌ 替换 `plan_next` | 12 类判定是好的，只是缺外层骨架 |
| ❌ 用 LLM 决定状态流转 | 那是今天所有问题的根源 |
| ❌ 状态机自己写代码 | LLM 在 ANALYZING/GENERATING 里做 |
| ❌ 持久化到数据库 | JSON 文件够用，且可 git 追溯 |

---

## 9. 三个决策点（**业主已 review 通过 → 已定**）

> 2026-12-03 业主拍板。下面是**最终选择**（不是"我的方案/替代方案"），
> 实现见 `engine/state_machine.py`，用例见 `tests/test_state_machine.py`。

### 决策 1 · `ABLATING` 是「一大步」—— **已定：一大步**

`ABLATING` 是一个 Step，内部按 `ablate → isa → paired → claim → promote` 循环。
**任何一步 blocked → 记 `skipped`，继续下一个**（`done_tasks[task]="skipped"`
+ `skipped[]` 留证）。

为什么是「一大步」：5 个 task 都是「归因/验证」性质，对 agent 是一个心智单元；
拆成 5 个 Step 会让状态数从 9 涨到 13，而**死锁问题不在粒度上**（是"没有出口"）。

代价与补偿：这 5 个 task 不各占一条主循环 `history`，但都进
`state.json` 的 `done_tasks` 与 `skipped`（**可审计**：谁被跳过、为什么被跳过）。

★ 这条修的就是 `ablate` 孤儿契约：以前 `methods` 缺失就 `return` 堵死整条链，
`isa/paired/claim/promote` 全部不可达。现在跳过并继续，**有终止**。

### 决策 2 · `EVALUATING` 不达标 —— **已定：回 `ANALYZING`，但偶数轮强制回 `PROFILING` 一次**

```
不达标 → failed_plans 记一条 + retry["ANALYZING"] += 1
       → retry > 3        ⇒ FAILED
       → iteration % 2 == 0 ⇒ PROFILING（强制重算一次）
       → 否则              ⇒ ANALYZING
```

理由是业主指出的那个风险：profiling 数据没变时重算是浪费；但如果是
**profiling 本身错了**（今天 LDS/VGPR 的矛盾就是这类），一直回 `ANALYZING`
等于让 agent 继续基于错数据分析。所以**每 2 轮强制重算一次**，两者兼顾。

注意 `iteration` 的语义是**已完成轮次数**（从 1 起）：第 1 轮失败仍回
`ANALYZING`，第 2 轮失败才强制回 `PROFILING`。

### 决策 3 · `state.json` 放 `<卡>/runs/state.json` —— **已定**

`runs/` 已 gitignore，且随 attempt 复制。**有状态但不跨臂**：
每个 attempt 是独立快照，从 `INIT` 开始。

要跨臂累积时再改到 `<卡>/knowledge/state.json`（本次不做，避免两份写入口径）。

### 实现补充（2026-12-03 落地时定下的三条不变式）

1. **格式标记**：`state.json` 同时写 `schema` 与 `format: "state_machine/v1"`。
   只认 `schema` 数字不够 —— 同一天里别的状态机草稿也写 `schema: 1` 但字段布局
   不同；认错了会得到一个"看起来跑完了"的假状态。格式不认 → 备份成
   `state.json.foreign-<ts>` 后重来（**不删**）。
2. **原子写**：先写同目录临时文件再 `os.replace`。真臂是被 `SIGKILL` 砍死的，
   半截 JSON 比没有状态更坏。
3. **失败原地重试**：设计 §3 伪代码写 `return ROUTER[step](ctx)`，但失败时照常
   路由等于"把失败当成功推进"（ANALYZING 失败 → 直接去 GENERATING），与 §0
   「失败不许前进」矛盾。实现改为**原地重试**，上限仍由 `retry` 控制。

---

## 9bis. 终止条件：五个出口（**业主 2026-12-03 追加拍板**）

### 问题（实测）

```
wave3:  exit_code=-9 (SIGKILL)  budget=900    ← 被预算杀，report.md 都没生成
1800b:  exit_code=-9 (SIGKILL)  budget=1800   ← 同上
```

**两次都是被砍死，不是自己决定结束。** 引擎原先没有任何"快到点了，先收尾"
的概念 —— 预算加倍反而更差，因为多出来的时间全花在还没结束的探索上。

### 五个出口

| # | 出口 | 判据 | 终态 | 原因串 |
|---|---|---|---|---|
| ① | `max_iterations` | `iteration > max_iterations` | `FAILED` | best_effort（保留 best_ms）|
| ② | `retry_exceeded` | 任一步 `retry > 3` | `FAILED` | best_effort |
| ③ | **`budget_85pct`** | 用掉 **85%** 预算 | `FINISHED` | best_effort（转去交付）|
| ④ | `target_met` | `must_beat` 全 shape 严格通过 | `FINISHED` | 业务终止 |
| ⑤ | `at_floor` | `remaining < 0.10` | `FINISHED` | 业务终止 |

### 为什么 85% 是**硬要求**

留 15% 预算做交付：写 `report.md` / 落 `results/bench_std.json`。
现在真臂 100% 被砍，**交付物根本没时间生成** —— 等于整轮白跑。

### 可审计

- 顶层 `reason`：终止原因（`budget_85pct` / `target_met` / …），供 grep / 交付门读；
- `terminated.reason / .at / .best_effort / .best_ms`：完整审计信息；
- `history[-1].reason`：流转记录里也留一条。

`best_effort=True` 时**已有最好结果写进 `state.json` 的 `best_ms`**，
`blocked` 写明"best_effort 收尾"，交付侧据此知道该交什么。

### 判据复用（不发明阈值）

- `at_floor`：复用 `scripts/advance.py::AT_FLOOR = 0.10`（与 advance 同口径）；
- `target_met`：`must_beat` 来自题面 `tasks/<task>/definition.json`
  （与 harness `enforce_progress` 同源），读不到就**恒不达标**（未知≠达标）；
- 预算：`--budget` 显式给，否则读 harness 注入的 `OPBENCH_DEADLINE_TS`；
  两者都没有就**不做**预算出口（不假装知道剩余时间）。

---

## 9ter. LLM 的参与方式：**每节点冷启动 + 复用现有 backend**（业主追加拍板）

### 只有 2 个节点调 LLM

```
BASELINE   → ❌ 纯 loop.py run
PROFILING  → ❌ 纯 derive.py
EVALUATING → ❌ 纯 loop.py run + 判分
ABLATING   → ❌ 纯 ablate/isa/paired/claim/promote
ANALYZING  → ✅ 调 Claude：定方向（不写代码）
GENERATING → ✅ 调 Claude：写实现
```

### 复用现成机制（**不自己造**）

| 用途 | 复用什么 | 位置 |
|---|---|---|
| 起 agent 子进程 | `ClaudeAgent`（`claude -p`，解析 JSON result） | `backends.py:173` |
| 渲染 prompt | `render_prompt(card, cand, run_root, round_no, fb, refuted)` | `iterate.py:345` |
| prompt 模板 | `instrument/prompts/student.md` | — |

### 冷启动补偿（这条最重要）

`claude -p` 每次是**新进程、无对话历史**。实测真臂 15 分钟里 **67% 时间在侦察**
（读 1410 行）。所以状态机必须把它需要的东西**显式注入**：

```
## 你现在的位置（状态机注入，不要自己推断）
- 第 N 轮 / 共 M 轮
- 当前 Step: ANALYZING
- 上一步结果: {结构化 JSON}
- 已失败方案（不要再试）: [...]
- 当前最强: {...}
- 目标门槛: {...}

先读 `BRIEF.md`（73 行）再动手，不要重读整个卡。
```

配套：`knowledge/brief.md`（73 行，说清"这张卡是什么/试过什么/上轮成果"）
+ `state.json`（约 20 行，说清"你在第几步/上一步为什么失败"）。

**这是状态机最大的价值之一：把"我现在在哪"显式告诉 LLM，不用它自己推断。**

---

## 9quater. CLI 接线（`loop.py state`）

```bash
loop.py -C <卡> state                    # 打印当前状态（人读）
loop.py -C <卡> state --json             # 机器读（单行契约行）
loop.py -C <卡> state --run 3            # 推进最多 3 步
loop.py -C <卡> state --run 3 --dry-run  # 只推进状态，不真跑命令
loop.py -C <卡> state --reset            # 重置到 INIT（先备份，**不删**）
loop.py -C <卡> state --run 3 --agent-cmd "claude -p ..."   # 真 LLM 路径
```

接线点（`engine/loop.py`）：
- `sub.add_parser("state", ...)` —— 参数 `--run/--json/--dry-run/--reset/--budget/--max-iter/--agent-cmd`；
- `handler = {"state": cmd_state, ...}`；
- `_ONE_SHOT_SUBCMDS` 加入 `"state"`（一次性子命令，`do --exec` 可执行）。

`cmd_state` 自己**不含判据**：只做参数解析 → 调 `state_machine.run()` → 打印。
`--dry-run` 的唯一执行闸在 `state_machine._run_cmd`，没有第二条执行路径。

---

## 10. 验收方式

```bash
# 1. 骨架（不跑真命令）—— reviewer 的主要验证手段
loop.py -C <卡> state --run 5 --dry-run --json
# 期望：history 里有 INIT→BASELINE→PROFILING→ANALYZING→GENERATING→EVALUATING，
#       每步记录"本会执行什么 cmd"，且**一条命令都没真跑**

# 2. 硬门
# 造一个无 roofline 的卡 → state --run 3 → 停在 PROFILING 且 blocked 写明缺什么

# 3. 死锁（★ 最重要）
# 造一个 candidates.yaml 无 methods: 的卡 → 跑到 ABLATING
# 期望：ablate 记 skipped（不是堵死），链继续；**有终止**（FINISHED 或 FAILED）

# 4. 断点续跑
state --run 2 → 记 step → 重新 load → state --run 2 → 从第 3 步继续

# 5. 85% 预算收尾
# budget_s 调小（或用时间源打桩）→ 验 reason=budget_85pct 且 best_ms 已落盘

# 6. 真 Claude 跑
loop.py -C <卡> state --run 3
# 期望：agent 每轮只看 state.json 的当前 step，不许跳
```

---

**版本**：v2 / 2026-12-03 18:10 / **三个决策已定 + 五个出口 + LLM 接入方式已定**
