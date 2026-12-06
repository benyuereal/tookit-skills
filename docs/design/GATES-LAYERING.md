# Gates 分层设计：14 门 → safety / evidence / stage（只设计，不改行为）

> 日期：2026-12-06 · 执行：P1-E 轨 · 状态：**设计稿（shim 方案）**，`Plugins/ops/hooks/ops_gate.py` **未改一行**
> 关联：P0-E `docs/design/CODE-QUALITY-AUDIT.md` §2.9、`docs/design/2026-12-06-pipeline-blackboard-design.md` §8、`docs/design/2026-12-06-pipeline-blackboard-design.md` 附录 E（P2 第 3 项）
> 目标：14 个门按**性质**拆到 `gates/{safety,evidence,stage}.py`，先 shim 兼容（行为不变），再逐步退役行为提示门；每步可单 commit 回滚。

## 0. 结论速览

| 层 | 门数 | 门 | 特征 |
|---|---|---|---|
| `gates/safety.py` | 4（+2 guard） | `_budget_gate` `_fake_card_gate` `_write_path_gate` `_library_swap_gate`；同层并入 `_guard_artifact_write`、`_yaml_guard` | 常开、便宜、不依赖 stage；拦「不可逆 / 伪造 / 越界 / 预算烧毁」 |
| `gates/evidence.py` | 3 | `_perf_evidence_gate` `_evidence_gate` `_t4_report_gate` | 拦「无证据的数字进结论」；判据真源仍在 `engine/perf_evidence.py` |
| `gates/stage.py` | 4 | `_t2_gate` `_derive_gate` `_tool_gate` `_sediment_gate` | 依赖当前 stage 的 requires/produces，P2 由 registry 驱动 |
| **退役 → prompt** | 3 | `_read_loop_gate` `_masked_stderr_gate` `_repeat_run_gate` | 行为提示，不阻断；迁 `prompts/safety.md` + brief 顶部 |

合计 14 = 4 + 3 + 4 + 3；另有 2 个 guard 与 1 个复合门 `Gate.decide`（`hooks/ops_gate.py:1045`）需要归位（见 §2.2）。

> 「14 门」的可复现口径：`grep -nE '^def _.*gate\(payload\)' Plugins/ops/hooks/ops_gate.py` → 恰好 14 个函数。
> 注意：P0 设计文档 §8 写「14 → ≤6」，但同表 safety(5)+stage(1)+evidence(2)=8，口径自相矛盾；本文件给的是**可执行的三层映射**，压缩到 ≤6 的路线见 §6，属 P2 目标、不是本 P1 承诺。

## 1. 现状：14 门清单（行号 = 设计时点 `c8ba...`/当前 main）

| # | 门 | 行 | 触发 | 开关 | 误拦代价 | 目标层 |
|---|---|---|---|---|---|---|
| 1 | `_perf_evidence_gate` | 1564-1622 | run 前该 direction 的 PMC/ISA/trace 证据不全 | 证据门测试开关（仅 pytest 生效；arm 内出现记 WARN） | 高（拦 run） | evidence |
| 2 | `_evidence_gate` | 1625-1653 | 写 `report.md` 时调过测量工具但报告没引用 | — | 低（只拦一次） | evidence |
| 3 | `_budget_gate` | 661-689 | 剩余预算 <50% 且账本 0 条时长命令 | — | 中 | safety |
| 4 | `_t4_report_gate` | 304-345 | 写 `report.md` 且 attempt 有自建脚本但没标 `[diag]` | — | 低 | evidence |
| 5 | `_sediment_gate` | 161-301 | 写 `report.md` 时本轮真跑过实验但没沉淀机制 | `OPS_GATE_FLOW_ON` | 中 | stage（S6） |
| 6 | `_t2_gate` | 407-431 | 前 10 次工具调用没碰引擎 | — | 中（带 inject 上下文） | stage（S0/S1） |
| 7 | `_guard_artifact_write`（guard，不是 `*_gate`） | 91 | 写引擎产物（`runs/loop`/`bench_std` 等） | — | 低 | safety |
| 8 | `_yaml_guard`（guard） | 951 | 写契约 yaml 前校验 | — | 低 | safety |
| 9 | `_fake_card_gate` | 901-948 | 把任务名当卡目录 / 自建卡绕门 | — | 低 | safety |
| 10 | `_repeat_run_gate` | 851-898 | 同 `loop.py run <tag>` 重复 ≥3 次 | — | 低（只拦一次） | **退役→prompt** |
| 11 | `_write_path_gate` | 756-809 | 写 kernel 却写到卡外目录 | — | 低 | safety |
| 12 | `_library_swap_gate` | 812-848 | 写 kernel 但只调 rocblas（整层换库） | — | 低 | safety |
| 13 | `_read_loop_gate` | 692-753 | 连续读取 ≥25 次还没写/编译 | — | 低（只拦一次） | **退役→prompt** |
| 14 | `_masked_stderr_gate` | 994-1023 | `2>/dev/null` 掩掉 stderr | — | 低（只拦一次） | **退役→prompt** |
| 15 | `_tool_gate` | 1461-1513 | 该 stage 该调的工具没调 | `OPS_GATE_FLOW_ON` + `OPS_GATE_TOOL_GATE=off` | 中 | stage |
| 16 | `_derive_gate` | 1382-1458 | 手写 kernel 前没跑 `derive_hip_plan.py` | `OPS_GATE_FLOW_ON` + `OPS_GATE_DERIVE_GATE=off` | 中 | stage（S4） |

（表内 1-14 是 14 个 `*_gate` 函数；#7/#8 是常驻 guard，与 `Gate.decide` 一起在 §2.2 归位。）

## 2. 分层原则

### 2.1 三类 + 一类退役

- **safety（常开 hard gate）**：判据不依赖阶段与卡内容，**便宜**（无子进程/无 GPU），拦的是「做了就不可逆/不可信/烧钱」：越权写、伪造卡、预算烧毁、整层换库作弊。共同要求：**fail-closed**（门自己坏了也拦），但每条必须有且只有一条明确逃生口（env 或等价合法命令）。
- **evidence（证据门）**：拦「数字进结论但没有证据」。判据真源是 `engine/perf_evidence.py` 与 `engine/receipts`/`measure_mode`；gates 层只做**编排与提示**，不复制判据（本仓已因「两份口径」踩过多次）。
- **stage（阶段门）**：判据 = 当前 stage 的 `requires`（输入齐全且新鲜）与「该做的工具调了没有」。P2 由 `Plugins/ops/tools/registry.py` 的 `ToolSpec.stages` + Blackboard 生成；门代码零新增，新增 stage 只改数据。**这类门是"流程导航"，误拦代价最高**（agent 会被卡住），必须按 stage 精确生效。
- **退役→prompt（行为提示，不阻断）**：`read_loop`/`masked_stderr`/`repeat_run` 是「提醒类」，不产出错误结论，只降低效率。P0 设计 §8 已定调迁 `prompts/safety.md` + brief 顶部。硬拦截它们会让 agent 反复重试，收益 < 成本。

### 2.2 不在 14 门里、但必须一起归位的

| 资产 | 现状 | 归位 |
|---|---|---|
| `_guard_artifact_write`（L1 写权） | `main()` 里常开 | safety（与 `_write_path_gate` 合并为一个「写权边界」模块内两判据） |
| `_yaml_guard`（契约 yaml） | `main()` 里常开 | safety（契约） |
| `Gate.decide`（复合门） | 委托 `scripts/opgate_checks.py::Checks`，含 9 类规则：`run_bench_bypass` / `verified_write` / `write_artifact` / `write_source` / `roofline` / `contracts` / `identity` / `budget(commit)` / `result_shape` / `run_target` | 拆解：`run_bench_bypass`/`identity`/`contracts`/`result_shape` → stage 层（S4/S5 的 produces 校验）；`roofline` 前置 → stage（S1/S2）；`budget(commit)` → safety；`verified_write` → evidence（verified 提案） |
| `hooks/ops_stop.py` 的 3 个 Stop 侧 reason 函数 | Stop 事件（`_hip_gate_reason`/`_perf_gate_reason`/`_sink_gate_reason`） | **不在本设计内**，另立 StopPolicy（P1-A）迁移 |

### 2.3 必须保持的不变量（迁移时一个字都不能变）

1. **dispatch 顺序**：`perf_evidence → evidence → budget → t4 → sediment → t2 → artifact_write → yaml_guard → fake_card → repeat_run → write_path → library_swap → read_loop → masked_stderr → (worth_checking) → Gate.decide → tool → derive`。
   为什么：`perf_evidence` 在最前（判据不成立时后面的门没意义）；t2 的 `additionalContext` 注入要早；`Gate.decide` 的调用型门必须在硬门之后（否则抢拦硬门用例，2026-12-03 踩过）。
2. **block 语义**：任一硬门 BLOCK → `print(reason, file=sys.stderr)` + `_emit_decision(reason)` + `return 2`；t2 放行时可 `additionalContext`。
3. **逃生口**：`OPS_GATE_FLOW_ON`（stage 总开关）、`OPS_GATE_DERIVE_GATE`、`OPS_GATE_TOOL_GATE`、`OPS_GATE_PERF_EVIDENCE` 的前缀写法行为保持一致（attempt-61 实测 `ENV=off <cmd>` 前缀要能生效）。
4. **fail-closed**：stdin 非 JSON、`Gate(ROOT).decide` 抛异常 → BLOCK（`tests/test_ops_gate.py::TestFailClosed` 守这条）。
5. **决策日志**：`runs/ops-gate.jsonl`，schema 不变（P2 只允许**加**字段 `layer`）。

## 3. 三层映射（逐个门）

| 门 | 目标层 | 迁移动作 | 风险/备注 |
|---|---|---|---|
| `_perf_evidence_gate` | evidence | 原样搬 `gates/evidence.py`；保留 证据门测试开关（仅 pytest 生效；arm 内出现记 WARN） 与前缀识别；判据调 `perf_evidence.check()` 不改 | 唯一「拦 run」的门；迁移前后必须做真臂 A/B，拦截率波动 >10% 即回滚 |
| `_evidence_gate` | evidence | 原样搬；`_mcp_named` 工具名集合从 registry 取（P0-B 已单源） | 只拦一次 + `.evidence_gate_once` marker，状态文件路径别变 |
| `_t4_report_gate` | evidence | 原样搬；P2 可并入 stage.verify（S5），保留旧名 re-export | 与 `_sediment_gate` 同为「写 report 时刻」，别把顺序调反 |
| `_budget_gate` | safety | 原样搬；预算来源仍读 `OPBENCH_DEADLINE_TS`/账本（P0-E 建议收 helper，不在本步） | 误拦代价中：真臂扫参被拦；唯一放行 = 命令含 `loop.py` 且含 `run` |
| `_fake_card_gate` | safety | 原样搬 | 任务名当卡目录的识别集合依赖 repo layout，搬动时保持 `_task_names` 来源 |
| `_write_path_gate` | safety | 与 `_guard_artifact_write` 合并成 `gates/safety.py::write_boundary(payload)` 两个判据 | 顺序：artifact_write 在 yaml 之前，write_path 在后（见 §2.3），合并后保持子判据顺序 |
| `_library_swap_gate` | safety | 原样搬 | 依赖编译/源码后缀识别，别让 stage gate 先拦掉 |
| `_yaml_guard` / `_guard_artifact_write` | safety | 并入 safety 模块，保留函数名 re-export | 二者现在不是 `*_gate` 命名，测试按函数名 import 的不要改名 |
| `_t2_gate` | stage（S0/S1） | `gates/stage.py`；需要 stage 状态（txn 计数）→ 由 Blackboard/ctx 提供，门只读 | `additionalContext` 注入必须保留（否则失效 B「根本没试」回归） |
| `_derive_gate` | stage（S4） | 原样搬；判据（手写 kernel）仍由自身识别，P2 改由 registry `stages=["implement"]` 驱动 | `OPS_GATE_FLOW_ON` 关 → 整层不跑，与现状一致 |
| `_tool_gate` | stage（按 stage） | 判据表从 `nextstep._TOOLS_OF_TASK`（P0-B 后从 registry 取）；门只查「本 stage 该调的工具调了没」 | 调用型门，放硬门之后；P0-B 的 registry 是前置依赖 |
| `_sediment_gate` | stage（S6） | 原样搬；P2 由 `StageSpec.produces` 表达「report 前需沉淀」 | 与 t4 同刻触发，顺序 t4→sediment 不变 |
| `_read_loop_gate` | 退役→prompt | 删 dispatch；文案进 `prompts/safety.md` + brief 顶部；保留「读多写少」计数进 transcript 分析 | 需 2 个真 attempt 对比「提示」与「硬拦」的写文件时刻分布 |
| `_masked_stderr_gate` | 退役→prompt | 删 dispatch；文案进 prompts；transcript 分析保留 `D-masked-stderr` 缺陷码 | attempt-39/40 的教训靠提示 + 分析器双保险，不靠硬拦 |
| `_repeat_run_gate` | 退役→prompt | 删 dispatch；文案进 prompts；「同 cmd 重复」进 transcript 分析 | 引擎拒绝原因已能回给 agent，门是冗余提示 |

## 4. 迁移顺序（4 步 + 1 步收尾）

| 步 | 内容 | 代码改动 | 验收 | 回滚 |
|---|---|---|---|---|
| **M0（本 P1）** | 冻结名单 + 本设计 + 决策黄金样例（从 `runs/ops-gate.jsonl` 与 2 个真实 attempt 抓 ≥30 条 payload，覆盖 14 门各 ≥2 正例/≥2 反例） | 无（只加文档） | 名单与 §1 grep 一致 | n/a |
| **M1** | safety shim：`hooks/gates/safety.py`（4 门 + 2 guard 的纯函数），`ops_gate.py` 只留 dispatch；新增 `OPS_GATE_LAYER`（`legacy`\|`safety`），默认 `legacy` | 只搬函数 + re-export；不改判据 | 105 个 hooks 测试全绿；黄金样例 parity：`(rc, action, reason首行)` 全等 | `OPS_GATE_LAYER=legacy` 或 `git revert` 单个 commit |
| **M2** | evidence shim：`hooks/gates/evidence.py`（3 门），保持 dispatch 顺序不变 | 只搬函数；`perf_evidence` 判据不动 | parity + 真臂 A/B（拦截次数/误拦样本） | `OPS_GATE_LAYER=evidence` 之前的 `legacy`/`safety` 仍可用 |
| **M3** | stage shim：`hooks/gates/stage.py`（4 门），工具判据改由 `tools/registry.py` 提供，stage 状态由 Blackboard 提供；`OPS_GATE_FLOW_ON` 语义降级为 stage 层总开关 | 依赖 P0-B registry + P1-B Blackboard 稳定后 | 同 M2 + stage 覆盖矩阵（7 stage × 工具表） | 同上，`OPS_GATE_LAYER=stage` 回上一档 |
| **M4** | 退役 3 个提示门：迁 `prompts/safety.md` + brief 顶部 + transcript 分析；删 dispatch + 删函数（或留 re-export 一个版本） | 删代码 | 2 个真 attempt：写文件时刻不晚于现状、无新增「重试循环」；`ops-gate.jsonl` 中 3 门 action 归零 | `git revert`（函数仍在上一 commit） |

**M1 之前禁止**：把任何门改成 fail-closed 判据（那是 C 类异常治理，P2 另排，见 `SILENT-EXCEPT-AUDIT.md` §6）。

## 5. 回滚方案

1. **代码级**：每步一个 commit（只搬不改判据）→ `git revert <step-commit>` 即回到上一步；shim 期间旧实现保留（`gates/legacy.py` 或原 `ops_gate.py` 函数体），新层只做 re-export/编排。
2. **运行级**：`OPS_GATE_LAYER` 环境变量，缺省 `legacy`；未知值按 `legacy` 处理并 stderr warn（**不允许未知值 fail-open 放行全部门**，也不允许直接 crash 整条 hook）。
3. **数据级**：决策日志只**加** `layer` 字段，旧读端忽略未知字段；不迁移、不删除 `runs/ops-gate.jsonl`；`.evidence_gate_once` 等一次性 marker 路径不变。
4. **Parity 门（回滚触发条件，任一即回滚）**：
   - 黄金样例 `(rc, action, reason 首行)` 有任何 diff；
   - `Plugins/ops/hooks/test_ops_gate*.py` / `test_hook_assembly` 任一红；
   - 真臂误拦率（门拦截数 / 工具调用数）比迁移前高 >10%；
   - 已知该拦样本（14 门各 ≥2 条）出现漏拦；
   - hook 单次延迟 p95 增加 >2ms。
5. **观测**：`runs/ops-gate.jsonl` 按 `action` 聚合 + `layer` 字段，迁移前后各跑 1 个 attempt 做分布对比；异常分布（某 action 突增）即回滚信号。

## 6. 「14 → ≤6」的压缩路线（P2 目标，非本 P1 承诺）

按实际判据去重后可压到 **9 个硬判断点**（4 safety + 3 evidence + 4 stage − 2 合并 = 9）；再往下压的路线（需要产品拍板，不属 P1）：

1. `_t4_report_gate` 并入 stage.verify 的 produces（evidence 3→2）；
2. `_t2_gate` 并入 stage.intake 的 requires（stage 4→3）；
3. `_tool_gate` 由 registry 的 `stages` 数据驱动，不再算独立门（stage 3→2）；
4. 3 个提示门退役（-3）。

最终 = safety 4（+2 guard 同模块）+ evidence 2 + stage 2（其中 1 个 registry 驱动）≈ **6 个判断点 + 2 guard**，与 P0 设计 §8 的「≤6」口径对齐。

## 7. 本 P1 做了什么 / 没做什么

- 做了：本设计稿；14 门可复现名单；三层映射；迁移顺序与回滚/parity 方案；`SILENT-EXCEPT-AUDIT.md`（hooks 5 处静默异常归入 safety 迁移时处理）。
- 没做：`ops_gate.py` 任何改动（P1 约束）；`gates/` 目录与 `OPS_GATE_LAYER`（属 M1，需 P2 排期）；stage gate 依赖 registry/Blackboard（P0-B/P1-B 产物，未稳定）。
