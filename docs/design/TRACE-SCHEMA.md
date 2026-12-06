# TRACE-SCHEMA：结构化迭代轨迹

> 分支：`wip/trace-v1`　·　base：`1f45005`（main）　·　执行者：TRACE-1
> 实现：`Plugins/ops/engine/trace.py`（写入）/ `scripts/trace_report.py`（消费）
> 证据：attempt-70 真臂（190 次 `run` 全被 GPU 窗口门拒 → 旧链路里**一行都看不见**）

## 1. 要解决什么

attempt-66→71 暴露了一个证据形态的缺口。我们有两种记录：

| 记录 | 是什么 | 缺什么 |
|---|---|---|
| `_stdout.jsonl`（transcript） | Claude 的原始会话流 | 一次 100+ 工具调用，**只能人读**；没有引擎判定语义 |
| `runs/loop/*.jsonl`（账本） | 测量结论（ms/判定/口径/收据） | **只有结论**：不知道这一轮是被哪道门拒的、引擎让它做什么、调了哪些工具 |

于是「一轮迭代的完整链路」不可自动回答：

* 起跑时 state signature 是什么（多少候选待做/已判死/路由到哪层）？
* 引擎给了什么决策、为什么（哪个判定器、哪个 phase）？
* agent 调了哪些工具、各自多久、rc 多少、落出了什么产物？
* 被哪道门以什么 `rule_id` 拒、阈值是多少、怎么才能满足？
* 测量怎么判的（base/cand/Δ/decision）、与账本哪条记录对得上？
* 最后落地了什么（晋升/方向回写/交付物）、沉淀了什么？

**trace 只补这一层**：它不替代前两者，也不复制账本判据。

## 2. 事件模型（10 类）

每条事件一行 JSON（append-only）。**公共字段**（10 个，顺序固定）：

| 字段 | 语义 |
|---|---|
| `schema` | 事件 schema 版本（当前 `1`） |
| `ts` | 本地 ISO8601 带毫秒（与账本 `ts` 同一时钟） |
| `seq` | 文件内单调递增（跨进程追加接着涨，见 §6） |
| `pid` | 写进程（同一 attempt 可能多进程：loop / MCP / persist） |
| `kind` | 事件类型（下表 10 类之一） |
| `trace_id` | 一次「trace 会话」的 id（writer 实例级；跨进程不可比） |
| `attempt` | attempt 名（`attempt-70`；来自 `meta.json` 或目录名） |
| `arm` | 臂（`C`；来自 `meta.json.arm`，缺失为空串） |
| `task` | 任务名（`meta.json.task`，缺失为空串） |
| `round_ts` | writer 首次建立时刻（同一进程内所有事件共享，用于把多事件归到一轮） |

**载荷**（每类的必填键 + 常用可选键）：

| # | `kind` | 必填载荷 | 可选载荷（常用） | 什么时候发 |
|---|---|---|---|---|
| 1 | `run_start` | `cmd` | `tags` `measure_mode` `bench_std` `deliver` `force` `diagnostic` `recalibrate` `repeat` `rounds` `base_impl` `e2e` | `cmd_run` 第一条语句之后、**第一道门之前** |
| 2 | `signature` | `state` | `n_steps` `card` | `plan._plan_next_impl` 建完 `_PlanCtx` 之后 |
| 3 | `decision` | `decision` | `action` `why` `cmd` `rule_id` `planner` `phase` `blocked_by` `upstream` `n_required_actions` | 判定链**唯一出口**（第一个非 None 判定器返回时） |
| 4 | `task_plan` | `task_type` | `steps` `n_steps` `cmd` `blocked_by` `has_detail` | `nextstep.plan_next` 门面出口（`required_actions` 挂上之后） |
| 5 | `tool_call` | `tool_id` | `tool_call_id` `args` `rc` `duration_ms` `artifacts` `cwd` `output_head` `error` | MCP server 每次 `_run()` 返回 |
| 6 | `gate_reject` | `rule_id` | `message` `threshold` `how_to_satisfy` `retry_hint` | 引擎 `_reject()` 唯一出口（30+ 条拒绝分支共用） |
| 7 | `measure` | `shape` | `runs`（`base_ms`/`cand_ms`/各变体）`cand_ms` `base_ms` `delta_pct` `tag` `decision` `decision_original` `record_id` `measure_mode` `significant` `base_trust` `needs_remeasure` | ① 测量成功后（无 `decision`，带 `runs`）② 每个变体记账后（有 `decision`+`record_id`） |
| 8 | `persist` | `step` `status` | `tag` `ms` `base_after` `to_card` `direction_refutes` `bench_std` `deliver` `card` | `cmd_run::finalize` 的晋升/方向回写/交付对账之后 |
| 9 | `sediment` | `what` | `status` `wrote` `added` `reason` | `persist_attempt` 每个写回 step（13 步） |
| 10 | `run_end` | `rc` | `worst` `n_records` `decisions` `error` | `cmd_run` 的**每个**出口（含所有 early return） |

> `task_plan` 与 `decision` 的区别：`decision` 是「判定器判了什么」，`task_plan`
> 是「给 agent 的完整任务单」（含 `required_actions`，即本轮必做动作清单）。
> 前者用于分析判定链，后者用于核对「引擎说了 vs agent 做了」。

## 3. 存储

```
<attempt>/
  trace/
    events.jsonl     # append-only，每行一个 JSON；不轮转、不改写
```

* **只 append**：不读-改-写，不用 `runs/`（那是账本的地盘）、不写卡内目录。
* **位置解析**（`trace.resolve_trace_dir`）：`OPS_TRACE_DIR` > `OPS_TRACE_ATTEMPT`
  > 从 cwd 向上找 attempt 根（目录名 `attempt-*`，或含 `meta.json`+`skill/`）。
  真臂 cwd 常在 `<attempt>/skill/Plugins/.../skills/<card>`，也能找到根。
* **找不到就不写**：在仓库根裸跑（单测、`scripts/` 直接跑）不产生 `trace/` ——
  trace 是 attempt 级证据，不该往仓库里漏。
* **`.artifacts` 不是它的位置**：账本在 `.artifacts/<arm>/<card>_<run>/runs/loop/`，
  trace 属于 attempt 本身（一次会话一份），所以在 attempt 根下。

## 4. 关联键

| 键 | 谁产生 | 对什么 | 怎么对齐 |
|---|---|---|---|
| `attempt` | 事件公共字段 | attempt 目录 | `meta.json.attempt` 或目录名 |
| `trace_id` | writer | 一次写入会话 | 同一进程内唯一；跨进程各自一条（用 `attempt`+`ts` 归并） |
| `record_id` | `measure` 事件 | 账本 `runs/loop/*.jsonl` 的一条记录 | **与 `engine/persist.record_key` 逐字同口径**：`ts|tag|impl_sha256`；缺 sha → `ts|tag|cand=<ms>`。由 `test_trace_schema.py::test_record_id_matches_persist_contract` 交叉守 |
| `tool_call_id` | `tool_call` 事件 | transcript 的 `tool_use.id` | `tc-<tool>-p<pid>-<ms>`；transcript 侧按「attempt + tool_id + ts」对齐（transcript 的 id 由 Claude 生成，无法预先知道，所以用复合键） |

**与 transcript 互相定位**：`tool_call` 事件的 `ts` + `tool_id` 可在
`_stdout.jsonl` / `~/.claude/projects/.../*.jsonl` 里筛出对应 `tool_use`；
`gate_reject` 的 `message` 是该轮 stdout 里那行的**原文**，可直接 grep。

## 5. 三个消费者（`scripts/trace_report.py`）

| 消费者 | 命令 | 输出 |
|---|---|---|
| ① 单 attempt 时间线 | `--attempt 70` | 8 段 markdown：run 轮次 / 决策链 / 门拒绝 / 测量判定 / 工具分布 / 落盘沉淀 / 时间线 / 解析告警 |
| ② 多 attempt 聚合 | `--aggregate 64 66 70`、`--aggregate-all` | rule_id 命中率（次数/涉及 attempt/次每 attempt）、工具分布（次数/rc≠0/耗时占比）、耗时分解、决策分布、事件完整度、每 attempt 概况 |
| ③ 反哺流程 | `--json PATH` | 聚合的机器可读形态（字段名是契约，见下），脚本化消费不用解析中文 |

反哺的具体用法：

* **rule_id 命中率** → 哪道门最常拒：拒得太多的门要么阈值错、要么提示没给对
  （`how_to_satisfy` 与事件一起落盘，改提示时能直接对着干）。
* **工具分布 + 耗时占比** → 哪个工具最烧时间：决定 stage 顺序与提示里先讲哪个。
* **事件完整度** → 链路断在哪：缺 `measure` = 测量没到；缺 `persist` = 落地没做；
  `run_start` 多于 `run_end` = 有轮次没收尾（崩溃/超时）。
* **`decision` vs `task_plan`** → 引擎让做什么 vs 任务单长什么样（可核对
  attempt 里 agent 是否照做）。

聚合 json 的稳定字段：`attempts`、`n_attempts`、`kinds`、`gate_reject`、
`tools`、`decisions`、`time_split`、`completeness`（`test_trace_report.py`
里逐字段断言，改名即红）。

## 6. 三条硬约束（实现里怎么写死的）

### 6.1 故障静默降级

所有故障都在 `TraceWriter` 内部吞掉并置 `broken`：

| 故障 | 行为 |
|---|---|
| `OPS_TRACE=0` / pytest 下未显式开 | `enabled=False`，`event()` 立即返回 |
| 找不到 attempt 根 | 静默关（**不新建目录**） |
| 目录建不出来（父路径是文件/只读） | `enabled=False` + `broken` 记原因 |
| 运行中写盘失效 | `broken` 记原因，后续事件继续静默丢 |
| 队列满（4096） | 丢事件 + `dropped++`，**不等待不重试** |
| 后台线程异常 | 线程死掉，`broken` 记录，主流程无感 |

`status()` 把这些状态暴露出来（自检/测试用），**不 print**。

### 6.2 不阻塞主流程

事件进有界队列，后台 daemon 线程批量 append（一次 `flush`+`fsync` 一批）；
`event()` 只做一次 `put_nowait`。`OPS_TRACE_SYNC=1` 可切同步（只给测试/排障）。

### 6.3 不改既有输出

埋点位置**没有一个在 stdout/stderr 上**：全部走 `_tr(...)`，失败即吞。
`test_trace_schema.py::test_cmd_run_output_identical_with_trace_on_off` 用合成卡
跑真实 `cmd_run`，断言 `OPS_TRACE=0` 与 `=1` 的 **stdout + rc 逐字节相同**；
`test_stdout_is_untouched_when_trace_on` 断言埋点本身一个字节都不写。

## 7. 开关

| 环境变量 | 缺省 | 语义 |
|---|---|---|
| `OPS_TRACE` | **on** | `0/false/no/off` 关；`1/true/yes/on` 强制开（pytest 下也开） |
| `OPS_TRACE_DIR` | — | 显式 trace 目录（测试用，优先级最高） |
| `OPS_TRACE_ATTEMPT` | — | 显式 attempt 根（其下建 `trace/`） |
| `OPS_TRACE_SYNC` | off | `1` = 同步写（不启后台线程） |

**pytest 下默认关**：与 `MEMORY_WRITE` 同一约定 —— 测试不许往真实 attempt /
仓库写运行态。显式 `OPS_TRACE=1` 覆盖（新测试就是这么测的）。

## 8. 埋点位置（7 处，最小侵入）

| # | 文件 | 位置 | 事件 | 为什么在这里 |
|---|---|---|---|---|
| 1 | `engine/loop.py` | `cmd_run` 入口（第一道门前） | `run_start` | 被门拒的那一轮也要留痕（attempt-70 的 190 次全在这一步就死了） |
| 2 | `engine/loop.py` | `cmd_run` 所有出口（包装 `_cmd_run_body`） | `run_end` | 20+ 个 early return 收口成一个包装，不用逐处加 |
| 3 | `engine/loop.py` | `_reject()` | `gate_reject` | 30+ 条拒绝分支的唯一出口；`threshold/how_to_satisfy` 从 `plan/blocked.RULES` 单源取 |
| 4 | `engine/loop.py` | `measure()` 成功后 / `_record_variant` 记账后 | `measure` | 两种形态：测到了 vs 判定了 |
| 5 | `engine/loop.py` | `finalize()` 晋升+方向回写之后 | `persist` | 「落地」三件事都在 finalize |
| 6 | `engine/plan/decisions.py` | `_plan_next_impl` 建 ctx 后 / 唯一出口 | `signature` / `decision` | 判定链只有两个点：输入组装完、结果确定 |
| 7 | `engine/nextstep.py` | `plan_next` 门面出口 | `task_plan` | `required_actions` 在这里才挂上 |
| 8 | `engine/persist/attempt.py` | `_run_step` | `sediment` | 13 个写回 step 共用一个包装 |
| 9 | `scripts/mcp_toolbox_server.py` | `_run()` | `tool_call` | 所有 MCP 工具执行的唯一出口 |

> MCP 侧是**独立进程**（Claude 从 attempt 根起它），cwd 就是 attempt 根 →
> `find_attempt_root()` 直接命中。这是 trace 能覆盖「agent 拿了哪些工具」的关键。

## 9. 与既有机制的关系

| 既有机制 | 关系 |
|---|---|
| `scripts/design_metrics.py` | 量的是**设计改动效果**（engine 读占比 / 首次 run 耗时 / 工具分布），输入是 transcript；trace 提供同量纲但**引擎侧**的等价事实。两者可交叉校验（工具分布应对得上） |
| transcript（`_stdout.jsonl`） | 全文在人读层；trace 是**索引**：`tool_call.ts`+`tool_id` 定位到具体 `tool_use` |
| `runs/loop/*.jsonl`（账本） | 权威数字；trace 的 `measure.record_id` 指回它。**账本判据不搬进 trace** |
| `plan/blocked.py::RULES` | trace 的 `gate_reject.threshold/how_to_satisfy` **按需读它**，不复制 |
| `engine/tool_evidence.py` | 工具输出正文（`results/tool_evidence.jsonl`）；trace 只记 `artifacts` 指针 |
| `runs/persist/readback_*.json` | 写回验证证据；trace 的 `sediment` 事件与之同源（都是 `_run_step`） |

## 10. 已知边界

* **不跨进程合并 `trace_id`**：loop / MCP / persist 各是一份 writer，用
  `attempt` + `round_ts` + `ts` 归并。要单 id 需要共享状态文件，成本 > 收益。
* **`tool_call` 只覆盖 MCP 工具**：Claude 的裸 Bash 调用不进 trace（它在
  transcript 里；要收需要 hook，属下一期）。
* **队列满会丢事件**：这是**故意**的（丢比卡主流程好）；`dropped` 可查。
* **`sediment` 只有 attempt 收尾的 `persist_attempt` 才会发**：轮内的
  `loop.py run` 不沉淀，所以单轮时间线里这一段常为空。
