# TRACE-DESIGN：结构化迭代轨迹（结论页）

> 分支 `wip/trace-v1` · base `1f45005` · 执行者 TRACE-1
> 设计全文：[`docs/design/TRACE-SCHEMA.md`](../docs/design/TRACE-SCHEMA.md)
> 实现：`Plugins/ops/engine/trace.py` + `scripts/trace_report.py`

## 一页结论

**问题**：attempt-66→71 的复盘只能人肉读 transcript（一次 100+ 工具调用）。
引擎侧只有「结论」（账本 ms/判定），**过程链路**（签名/决策/工具/被哪道门拒/
怎么判/落了什么）不可自动回答。attempt-70 是最刺眼的例子：190 次 `run` 全被
GPU 窗口门拒 —— 在旧链路里，除了 agent 自己的总结，**一行证据都看不见**。

**做法**：10 类事件、append-only `<attempt>/trace/events.jsonl`、7 处埋点、
一个报告器出「时间线 / 聚合 / 反哺」。三条硬约束写进代码：
**故障静默降级**、**不阻塞主流程**（有界队列 + 后台线程，满则丢）、
**不改既有输出**（逐字节测试守着）。

**结论**：现在一轮迭代的链路可以自动重建，且「哪道门最常拒、哪个工具最烧时间、
链路断在哪一步」三个问题有了可聚合的答案。trace 是**旁路**，关掉后主流程零差异。

## 数字

| 项 | 值 |
|---|---|
| 事件类型 | **10**（`run_start`/`signature`/`decision`/`task_plan`/`tool_call`/`gate_reject`/`measure`/`persist`/`sediment`/`run_end`） |
| 埋点位置 | **7 个文件 9 处事件**（loop.py ×5、plan/decisions.py ×2、nextstep.py ×1、persist/attempt.py ×1、mcp_toolbox_server.py ×1）；文档另有 2 个新 .py 进 CODE_MAP |
| 公共字段 | 10（`schema`/`ts`/`seq`/`pid`/`kind`/`trace_id`/`attempt`/`arm`/`task`/`round_ts`） |
| 关联键 | 4（`attempt` / `trace_id` / `record_id`（与账本同口径） / `tool_call_id`） |
| 开关 | `OPS_TRACE`（默认 on，`=0` 关；pytest 下默认关） |
| 报告能力 | 单 attempt 8 段 markdown + `--json`；多 attempt 聚合 5 表 + `--json` |
| 测试 | `test_trace_schema.py` **20** 条 + `test_trace_report.py` **20** 条（全绿） |
| 行为变更 | **0**（stdout/rc 逐字节测试；套件 0 NEW 失败） |

## 三个消费者怎么用

```sh
# ① 一轮迭代的完整链路（人读）
python3 -I scripts/trace_report.py --attempt 70

# ② 多轮的聚合（哪道门最常拒 / 哪个工具最烧时间 / 链路完整度）
python3 -I scripts/trace_report.py --aggregate 64 66 70 --markdown agg.md

# ③ 反哺流程（脚本化消费，不解析中文）
python3 -I scripts/trace_report.py --aggregate-all --json agg.json
```

聚合 json 的 `gate_reject` / `tools` / `time_split` / `completeness` 是**契约**
（改名即测试红），可直接喂给「改门阈值 / 改 stage 顺序 / 改提示词」的脚本。

## 与 design_metrics / transcript 的关系

| | design_metrics | transcript | **trace（本次）** |
|---|---|---|---|
| 是什么 | 设计改动的效果指标 | Claude 原始会话流 | **引擎侧结构化过程** |
| 粒度 | attempt 级 | 一条消息一条 | 一条事实一条 |
| 谁产 | 事后读 transcript 算 | Claude | 引擎/工具在发生时写 |
| 能回答 | 改提示有没有用 | 它当时在想什么 | 为什么这么判、被哪道门拒、调了什么、结果如何 |
| 不能回答 | 门为什么拒 | 引擎语义（要人读） | **全文**（只有摘要，正文在 transcript） |
| 关系 | 可用 trace 的 `tool_call` 交叉校验工具分布 | 用 `tool_call.ts`+`tool_id` 定位到具体 `tool_use` | 用 `record_id` 指回账本；`threshold/how_to_satisfy` 从 `plan/blocked.py` 单源读 |

三者是**同一件事的三种视角**，不互相替代：账本管「数字可信」，transcript 管
「过程可读」，trace 管「过程**可聚合**」。

## 三条硬约束怎么被守住（不是靠自觉）

| 约束 | 实现 | 测试 |
|---|---|---|
| 故障静默降级 | `TraceWriter` 内所有异常吞掉并置 `broken`；`event()` 永不抛 | `test_unwritable_target_degrades_without_raising` / `test_broken_thread_keeps_event_silent` / `test_event_never_blocks_when_queue_is_full` |
| 不拖慢主流程 | 有界队列（4096）+ daemon 线程批量写；满则丢（`dropped` 可查） | 同上 + `test_event_never_blocks_when_queue_is_full` |
| 不改既有输出 | 埋点全走 `_tr()`，不 print；`_reject()` 返回值逐字符不变 | `test_cmd_run_output_identical_with_trace_on_off`（真 `cmd_run`，stdout+rc 逐字节）/ `test_reject_text_unchanged_with_trace` / `test_stdout_is_untouched_when_trace_on` |
| schema 不漂 | `KINDS` 冻结 10 类；`PAYLOAD_FIELDS` 覆盖全集 | `test_kind_set_is_frozen_and_documented`（还查设计文档逐类写到了）/ `test_engine_kinds_and_report_kinds_agree` |
| trace↔账本对得上 | `record_id` 与 `persist.record_key` **同一口径** | `test_record_id_matches_persist_contract`（两边实现交叉断言） |

## 真臂回放（attempt-70）

trace 是本次新分支才有的，历史 attempt（含 attempt-71，该目录尚不存在——最新是
attempt-70）没有真实 `events.jsonl`。所以回放用**账本 + meta 的可核事实**合成
事件流，验证「渲染路径 + 聚合口径」是对的：

* attempt-70 `meta.json`：`status=no_progress`、`wall_time_s=2255`、
  `num_turns=19`；agent 自述「~190 次 `loop.py run`（本轮 94 + 上轮 ~100）
  全被 GPU 窗口门拒，HCU 50–100% vs 要求 ≤20%×3，末次采样 79.7/90.6/76.6」。
* 账本：`attempt-70` 的 `.artifacts` 下 **0 条** `runs/loop/*.jsonl` 记录
  （与「bench 从未启动 ⇒ 无收据」一致）。

按这些事实合成 190 组 `run_start → gate_reject(gpu.busy) → run_end(rc=2)` 后：

```
$ trace_report.py --trace <replay>/events.jsonl
| 事件数 | 570（run_start×190、gate_reject×190、run_end×190） |
## 3. 门拒绝（rule_id 命中）
| `gpu.busy` | 190 | HCU<20% 连续 3 次 | 等 GPU 空窗再测（hy-smi 看 HCU） | ... |

$ trace_report.py --aggregate 70 --json -
{"gate_reject": {"gpu.busy": {"count": 190, "attempts": 1, "per_attempt": 190.0}},
 "kinds": {"run_start": 190, "gate_reject": 190, "run_end": 190},
 "completeness": {"complete": 1, "total": 1}}
```

即：**「这一轮 0 记录不是 agent 懒，是窗口全脏」从推断变成一条可聚合的计数**，
且 `kinds.measure == 0` 直接指出「测量一次都没到」。这正是反哺流程要的第一个答案。

> 复现方式见 `test_trace_report.py`（同形合成事件）；真实 trace 会在下一次真臂
> （`OPS_TRACE` 默认 on）里自动落到 `<attempt>/trace/events.jsonl`。

## 下一期（未做，按价值排序）

1. **hook 侧 `tool_call`**：现在只覆盖 MCP 工具；Claude 的裸 Bash 调用在
   transcript 里。要收需在 `hooks/ops_gate.py` 的 PreToolUse 写一条（成本低，
   但要处理「hook 拿不到工具耗时」——只能记开始时间，配 PostToolUse）。
2. **跨进程 `trace_id` 合并**：loop / MCP / persist 各一份 writer。共享状态文件
   可解，但会引入写竞争，当前用 `attempt`+`ts` 归并已够。
3. **`trace_report --diff <a> <b>`**：两轮迭代的链路差异（哪些门多拒了、哪个
   工具变慢了），是「改提示/改门有没有用」的直接证据。
