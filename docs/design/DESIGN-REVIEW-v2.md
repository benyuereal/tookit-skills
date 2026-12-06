# v2 设计实现独立评审（R1）

> **评审对象**：`docs/design/2026-12-06-pipeline-blackboard-design.md`（v2.1）及其 8 个实现分支 + 1 个在途分支。
> **基线**：`main = 41ca65b`（2026-12-06 11:0x）。
> **评审方式**：只读（独立 clone `/workspace/review1`，`git show origin/<branch>:<file>`；不 checkout 各分支、不改代码）。**未跑 GPU / 真臂**；容器内只跑只读 pytest 与接口冒烟。
> **评审人与时间**：R1（独立轨），2026-12-06 11:10–12:00。
> **配套**：实现交接见 `updates/handoff/P4-{A,B,C}-NOTES.md`；本文只做「设计 ↔ 实现」对账，不复述设计。

## 0. 结论：**需修（代码可合，不可接线）**

| 结论项 | 判定 |
|---|---|
| 8 个分支是否可合入 main | **可合**：全部纯新增/影子（P4 三支改 engine/hooks 但均带测试且不影响未接线路径），分支互相合并除 P4-B×P4-C 外无文本冲突；干净合并树上 P5 五模块 **270 passed**。 |
| 合入后是否可直接接线 loop/nextstep | **不可**。存在 8 个 P0（见 §4）：其中「card 自锁」「Decision.task 契约断层」「evidence 无生产者」「command 占位符/CLI 不匹配」「真实卡对账测试在运行态必红」会直接导致接线后**永远 blocked / 命令不可执行 / CI 红**。 |
| P5-F compose | 在途分支已存在（`origin/wip/p5-compose @d88370e`，任务清单未列出），它已桥接 P0-2/P0-3 的部分缝并显式记录了 P0-1/P1-1；但**仍继承 P0-3/P0-5/P0-7/P1-2**，不可据此判定「接线已就绪」。 |
| P4 × P5 语义 | **需协调**：P4-B purpose 豁免在 P5 决策链无输入/无承接（P0-7）；P4-A dirty/claimable 未进签名（P1-2）；P4-C blocked 五字段与 decision 7 字段双轨（P1-1）。 |
| 文档 v2.1 | 结构与实现基本对得上（12 TaskSpec/11 签名/13 行/252 组合均实测复现），但有 §9 用例数、§3.5 ToolSpec.tasks、§3.6 blocked 五字段、§8.3 冲突可叠加等 9 处与实现不符（§8）。 |

一句话：**设计方向成立、代码质量高、纯新增可合；但「接线三件套」（Evidence 生产、Decision→TaskSpec 桥、命令渲染）与「P4 语义承接」没落，现在接线会得到一个恒定 blocked 的影子流水线。**

## 1. 评审方法与实测证据（可复现）

```sh
# 独立 clone（容器内，只读）
rm -rf /workspace/review1 && git clone -q --branch main /workspace/tookit-skills /workspace/review1
cd /workspace/review1 && git fetch origin '+refs/remotes/origin/wip/*:refs/remotes/origin/wip/*'
git ls-remote origin 'refs/heads/wip/*'          # GitHub 侧分支（p5-compose 只在这里）
# 合并树沙箱（不写仓库）：main 全树 + 各分支新增文件覆盖 → /tmp/r1merge
# 跑测试：见附录 A

| 检查 | 方法 | 结果 |
|---|---|---|
| 集中式接口冒烟 | `/tmp/r1merge` 载入 P5-A/B/C/E 五模块 + 真实 TaskSpec，逐项对比 | §3 表 A–J |
| 合并冲突 | `git merge-tree $(git merge-base A B) A B`（P4/P5 两两） | P5 全 clean；P4-B×P4-C **2 冲突** |
| 干净合并树测试 | pytest 5 文件（270 条） | **270 passed** / 20.8s |
| 真实运行态测试 | 把仓库内三张真卡（含未跟踪 `runs/`）覆盖进沙箱再跑 slow 对账 | **decision 2 failed**、**compose 2 failed**（见 P0-5） |
| 真实卡决策冒烟 | `shadow.build_blackboard` + 各层 plan/execute/render | 三卡全部恒 blocked（P0-3） |
| P5-F 在途分支 | fetch GitHub `wip/p5-compose`，export 后跑 test_compose | 34 passed（干净树）；真实卡 slow 2 failed |

## 2. 分支清单与可合性

| 分支 | head | 内容 | 合并 | 可合性结论 |
|---|---|---|---|---|
| `wip/p4-dirty-base` | `3f3464c` | 脏采样 INCONCLUSIVE_DIRTY + base_trust | 与 P4-B/C 无文本冲突 | 可合；需 P1-2 与 P5 口径对齐 |
| `wip/p4-purpose` | `8ed83ec` | purpose 白名单封后门（purpose_policy + 6 处硬拒 + next 守卫） | **与 P4-C 冲突 2 处**（P1-7） | 可合；需先解冲突 + P0-7 承接 |
| `wip/p4-next-explain` | `b9c0798` | blocked 五字段 + 反门禁考古 | 同上 | 可合；需 P1-1 统一 GateProblem |
| `wip/p5-task-model` | `80321b4` | 12 TaskSpec + prompts/tasks + loader（897 行） | 与 P5-C 为祖先、clean | 可合；P0-1/P0-4 需修 |
| `wip/p5-prompts` | `a23474d` | render.py（529 行）+ global/states + 12 task prompt | clean（基于 P5-A） | 可合；P0-4 需修 |
| `wip/p5-decision` | `6143ad5` | decision.py（1114 行）+ 252 组合穷举 | clean | 可合；**P0-2/P0-5/P0-6 需修** |
| `wip/p5-executor` | `ec5f841` | executor.py（1024 行）三模式纯契约 | clean | 可合；P0-2 修完才能消费 |
| `wip/design-v21` | `295eaa3` | 设计文档 v2.1 | 文档 | 可合；§8 文档漂移需修 |
| `wip/p5-compose`（在途，GitHub） | `d88370e` | compose.py（571 行）串起 signature→decision→execution→prompt | 依赖 A/B/C/E 先合 | 在途；见 §6 |

> 备注：`wip/p5-executor`、`wip/p4-purpose` 在 GitHub `origin` 上不可见（仅共享仓库/本地 refs 有），合入前需先 push，避免容器丢失；`wip/p5-task-model|decision|prompts` 在 GitHub 可见（6143ad5/a23474d/80321b4 与任务清单一致）。

## 3. 接口一致性检查（实测，合并树）

### A. 单一真源：12 类 task 名单 ✅
`task_registry.TaskType` / `decision.CANONICAL_TASKS` / `TASK_PHASES` / `DEFAULT_TASKS` / `executor.DEFAULT_EXECUTOR_BY_TASK` / `nextstep.TASK_TYPES` **6 处逐项相同（12/12、顺序一致）**。`TaskSpec.hook_gates` 与 `stage_registry.HOOK_GATE_HINTS` 12/12 相同；`TaskSpec.gate` 的 6 个 sN gate 均存在于 `stage_registry.GATES`；`ToolBinding.collects` 与 `tools/registry.py` 20 个 ToolSpec 的 collects **全部一致**、工具 id 无缺失。

### B. P5-A TaskSpec ↔ P5-B DEFAULT_TASKS：**已漂移（5/12）** ❌
| task | TaskSpec（P5-A 分支） | DEFAULT_TASKS（P5-B） |
|---|---|---|
| card | upstream=spec | upstream=— |
| direction | upstream=roofline_snapshot,pmc | upstream=roofline_snapshot |
| claim | downstream=verdict | downstream=diagnosis |
| promote | upstream=verdict | upstream=verdict,receipts |
| sediment | downstream=closed_loop | downstream=closed_loop,knowledge_update,sediment |

DEFAULT_TASKS 定位是「P5-A 落地后注入替换的临时真源」（decision.py:367-370），但**没有任何测试用真实 `TASKS` 注入 decision**（test_decision_table.py:444-493 只注入 fake duck-type TaskSpec/`_FakeMapping`）。一旦接线忘传 `tasks=`，静默使用旧表（P0-6）。

### C. 252 合法签名：注入真实 TaskSpec 后 **8/252 行为变化** ❌（=P0-1）
- 全部 8 条变化都是同一原因：`¬has_spec ⇒ 路由 card`，而真实 `TaskSpec(card).upstream=('spec',)` ⇒ `card` 被 `upstream.has_spec` 阻塞；DEFAULT_TASKS 的 card upstream 为空才没暴露。
- 12 类 task 在注入后仍全部可达（coverage 12/12），但「无卡状态」下 card 任务**永远不可执行**——这是设计附录 A（card upstream=—）与 §4.2 行 1 的自相矛盾，P5-F 的 `upstream_overlap` 已独立记录同一问题。

### D. Decision.task 契约断层 ❌（=P0-2）
`decision.next_task(...).task` 是 `decision.Task`（9 字段：task_type/phase/purpose/upstream/downstream/requires/command/retry_hint/retryable），**没有** executor/tools/gate/hook_gates/instrument/prompt_addendum/fallback。实测把它直接喂 `executor.plan_execution`：
- `executor_inferred=agent`（丢了显式 executor）、`prompt_source=instrument_fallback`、prompt 197 字符（用完整 TaskSpec 是 625 字符）；
- 对 isa/sediment（mcp）会因 `tools=()` 产出 `executor.mcp.no_tool` 阻塞；gate/hook 丢失。
设计 §2.1 的状态图写的是 `Decision{TaskSpec}`，实现是 `Decision{minimal Task}` —— **图与实现不一致，且没有公开的 resolve 接口**（P5-F compose 已自行补 `_resolve_spec`，但这是组合层的私有缝，接线方不应重复实现）。

### E. executor 三模式与 TaskSpec.executor 对齐 ✅
12 条真实 TaskSpec 的 plan：card/analyze/ab_test/ablate/paired/claim/promote/deliver=auto、direction/implement=agent、isa/sediment=mcp；与 `DEFAULT_EXECUTOR_BY_TASK` 逐条相同；isa/sediment 的 `plan.command=""`（mcp 说明语只进 notes）——与设计 §6.2 一致。

### F. 命令渲染三处不一致 ❌（=P0-4）
P5-A 12 条 command 全用**尖括号**占位（`<card>`×9、`<tag>`×3、`<model>`/`<shape>`/`<task>` 各 1），而：
- `decision._render_command` 只替换 `{card}`/`{task}`（decision.py:889-898）→ 真实 TaskSpec 注入后命令**原样保留 `<card>`**；
- `render._render_command` 替换 `<card>`/`<shape>`/`<tag>`，但 `<card>` 换成**卡名**（`op-moe-layer-l1`），decision 换成**绝对路径**（`/workspace/.../op-moe-layer-l1`）→ 同一任务两处命令不一致；
- `<tag>` 在 render 里被替成 `best.tag=impl-kpack`（写死历史冠军），不是「本轮待测 tag」。
`render.render_prompt` 实测行数 58（上限 100）、任务卡 11 行（上限 40）✅。

### G. 自动任务命令可执行性 ❌（=P0-4）
对 auto 任务逐条核对 CLI（engine/loop.py、scripts/op_bootstrap.py）：
| task | 声明命令 | 实际 CLI | 问题 |
|---|---|---|---|
| card | `op_bootstrap.py -C <card> --from-task` | 无 `-C`（只有 `--adopt/--name/--from-task`） | 参数不存在 |
| claim | `loop.py -C <card> claim` | 非 `--json` 时 `--tag` 必填 | 缺必填参 |
| promote | `loop.py -C <card> promote` | `--tag` required | 缺必填参 |
| paired | `loop.py -C <card> paired` | `--control/--candidate` required | 缺必填参 |
| ablate | `loop.py -C <card> ablate` | `--champion` required | 缺必填参 |
| deliver | `` `loop.py run <tag> --bench-std --report` `` | 无 `python3 -I` 前缀；`--bench-std/--report` 均需 PATH | 不可执行 |
| analyze | `derive.py <model> -C <card> --shape <shape>` | 有 `-C`，但 `<model>` 需模型名 | 占位符未统一 |

global.md 第 5 条要求 agent「命令逐字抄 next 给的」，P0-4 会直接把错误命令教给 agent。

### H. blocked 契约双轨 ❌（=P1-1）
- `decision.GateProblem.to_dict()` 7 字段（rule_id/severity/message/threshold/current/how_to_satisfy/retryable，**无 retry_hint**）；设计 §3.6 与 P4-C 要求对外 **五字段** `rule_id/threshold/current/how_to_satisfy/retry_hint`（engine/plan/blocked.py:38）。
- 252 组合产生的 decision rule_id 只有 3 个（`state.blocked`/`upstream.has_spec`/`upstream.has_pending_candidates`）；P4-C `RULES` 顶层前缀是 `gate/task/perf/ablate/analyze/direction/isa/paired/promote/budget/env/champ/stage`，**交集 0**。合入接线后同一阻塞会有两套 rule_id/字段（P5-F `_problem_dict` 只是原样拼接，见 §6）。

### I. 真实卡决策（运行态）❌（=P0-3）
用容器内真实仓库（三卡分别有 **379 / 24 / 23** 条 `runs/loop` 记录）：
| 卡 | shadow 签名 | decision | nextstep.plan_next |
|---|---|---|---|
| moe | has_records=T, has_impl=F, has_verdict=T, blocked=T | implement + `state.records_without_impl`（command==""） | implement, blocked_by=[] |
| flash | 同上 | 同上 | implement, blocked_by=[] |
| silu | 同上 | 同上 | **stop**, blocked_by=[] |

原因：`shadow._evidence()` 只从磁盘映射 6 类产物（roofline_snapshot/pmc/isa/trace/receipts/baseline_receipt，shadow.py:959-1013）；**IMPL_CODE/BUILD/ISA_SIDECAR/DESIGN/ROUTE_DECISION/PLAN/BENCH/VERDICT/CLOSED_LOOP 全仓没有任何持久化生产者**（grep 仅见枚举/声明）。于是 `has_impl` 在真实卡上恒 False、`has_isa` 因「或无实现」恒 True，`has_records ∧ ¬has_impl` 直接触发 `state.records_without_impl` ⇒ **三卡恒 blocked、route 仍 implement（死锁）**。设计 §11 的接线清单没有「谁来生产这些 evidence」这一步，是 v2 设计最大的待补环节。

### J. 干净树真实卡对账 ✅ / 运行态 ❌（=P0-5）
- 干净合并树（无未跟踪 runs/）：三卡签名退化为 has_records=F/has_impl=F，decision=`implement blocked=[]`，与文档 5 match/1 explained 一致；
- 真实运行态（带 runs/）：decision 慢测试 **2 failed / 2 passed**（silu：decision=implement vs plan=stop；blocked 维 3/3 不一致）；P5-F compose 慢测试 **2 failed / 2 passed**（同因）。
- 即：P5-B §4 / P5-F §6 的 5 match/1 explained 只在**干净工作树**成立；对账测试没有环境守卫，合入带 runs 的仓库/CI 会红（P0-5）。

## 4. 问题清单

> 严重度：P0=接线前必须修（会造成死锁/红测试/错误命令）；P1=合前/接线前应修（契约冲突/语义丢失）；P2=文档一致性。
> 「文件:行」均指对应分支上未合 main 的文件；行号以本次 head 为准。

| # | 严重度 | 问题 | 位置（文件:行） | 证据 / 影响 | 建议 |
|---|---|---|---|---|---|
| P0-1 | 高 | card 任务自锁：TaskSpec.upstream 含 SPEC，而决策表在 ¬has_spec 时选 card | `Plugins/ops/tasks/card/task.py:33-36`；`pipeline/decision.py:569-570`；设计附录A:564-585 vs §4.2:226-240 | 注入真实 TaskSpec 后 8/252 合法签名 card 带 `upstream.has_spec` 阻塞；P5-F 也记录同一差异（P5-COMPOSE §4.4） | 与附录 A 对齐：card.upstream=()（或改决策表语义）；加真实 TaskSpec 注入的穷举断言 |
| P0-2 | 高 | Decision.task 是「最小契约」，丢失 executor/tools/gate/hook_gates/instrument/prompt_addendum/fallback，设计 §2.1 却写 `Decision{TaskSpec}` | `pipeline/decision.py:789-812,1040-1114`；`pipeline/executor.py:828-899` | 直接 `plan_execution(decision.task)`：mode 靠推断、prompt 197 vs 625 字符、mcp 必 `executor.mcp.no_tool`、gate/hook 丢失；只有 P5-F 私有 `_resolve_spec` 在补 | 在 decision 暴露 `spec_for_task(tt)` 或在 next_task 返回完整 TaskSpec；更新设计 §2.1；executor 拒收 minimal Task 时明确报错而不是推断 |
| P0-3 | 高 | evidence 生产缺口：decision 需要的 IMPL_CODE/BUILD/ISA_SIDECAR/DESIGN/ROUTE_DECISION/PLAN/BENCH/VERDICT 无持久化生产者 | `pipeline/shadow.py:959-1013`；`pipeline/decision.py:602-650`；设计 §11:516-536 | 真实三卡 379/24/23 条账本仍 `has_impl=F` ⇒ 恒 `state.records_without_impl`；has_isa 恒 True 使 isa 任务不可达；设计接线清单无 owner | 接线前先定义 ArtifactRef 落盘/回收层（工具产出→`bb.evidence`）并给 owner；或在签名里改为从引擎现有产物（receipts/impl 目录）派生 |
| P0-4 | 高 | command 占位符/路径语义/CLI 三处不匹配，auto 命令多数不可执行 | 12×`tasks/*/task.py` command；`decision.py:889-898`；`render.py:252-283`；`engine/loop.py:305-385,455-470,493-500`；`scripts/op_bootstrap.py:1682-1709` | 见 §3F/3G；global.md 要求「逐字抄」 | 统一占位符语法（建议 `{card}`）与同一渲染函数；card 变量统一为绝对路径；新增「12 条命令 argparse --help 可解析」测试；agent/mcp 命令标注「说明非可执行」 |
| P0-5 | 高 | 真实卡对账测试依赖未跟踪 `runs/`：干净树过、运行态红 | `tests/test_decision_table.py:500-577`；`tests/test_compose.py:625-746`；`docs/design/P5-DECISION-TABLE.md:19-20,153-175`；`docs/design/P5-COMPOSE.md:280-300` | 运行态 decision 2 failed、compose 2 failed（实测）；silu plan=stop 而非文档写的 fix | 固化 fixture（拷贝 runs 或构造 Blackboard JSON）；或加 `ledger.total==0 → skip(reason)` 守卫并把「真实卡对账」降级为 env 测试；文档注明环境前提 |
| P0-6 | 高 | DEFAULT_TASKS 与真实 TaskSpec 双真源已漂移 5/12，且无真实注入测试 | `pipeline/decision.py:367-488`；`tests/test_decision_table.py:444-493` | 见 §3B；接线忘传 `tasks=` 会静默用旧表（P5-F 也只在注册表坏时才 fallback） | 合入后删除/自动生成 DEFAULT_TASKS，或加 `DEFAULT_TASKS == TASKS` 门禁测试；接线代码必须传任务表 |
| P0-7 | 高 | P4-B purpose 豁免在 P5 决策链无输入：Blackboard.CandidateState 无 purpose，next_task 只看 status | `pipeline/blackboard.py:362-379`；`pipeline/decision.py:610-612`；`engine/purpose_policy.py:54-66`；`engine/nextstep.py:530-642` | 真实三卡都有 ablation/calibration pending 候选（moe 1+2、flash 1、silu 2+1）；nextstep 的 `_purpose_exempt_guard` 在 decision 替换后丢失 ⇒ 后门重开 | Blackboard CandidateState 增 `purpose`（schema 版本+1）并在 decision 过滤；过渡期把 P4-B guard 作为 decision 后置守卫保留；加 purpose 不推荐实现/claim/promote 测试 |
| P1-1 | 中高 | blocked JSON 契约双轨：decision 7 字段/自有 rule_id vs P4-C 五字段/RULES 单一目录 | `pipeline/decision.py:245-254,1102-1114`；`engine/plan/blocked.py:38,49`；P5-COMPOSE §4.5 | 交集 0、字段不同；next/status 接线时需再适配一次 | 统一 GateProblem 为 P4-C 五字段超集（retry_hint 必填）并把 decision 的 `state./upstream.` rule_id 并入 RULES 目录；P5-F 的 `_problem_dict` 改为复用 |
| P1-2 | 中高 | P4-A dirty/claimable 语义未进签名；arm 拷贝 `runs/` 使历史记录被当「本轮记录」 | `engine/loop_run_eval.py:85-116,719-725`；`pipeline/decision.py:623-632`；`toolkit-opbench/harness/arms/c.py:330-345` | C 臂自 2026-12-03 起拷贝 runs/（注释在 c.py:330+），而 P5-B 定义 has_records=本轮记录；dirty 记录计入 ledger.total ⇒ 起跑即 `records_without_impl`，或只脏记录时路由到 ablate/paired 而非重测 | 给 LedgerSummary 加 claimable 计数 / 给 Blackboard 加 attempt 水位；签名改为 has_claimable_records；P4-A 的 needs_remeasure/retry_hint 透传进 Decision |
| P1-3 | 中 | 穷举合法性约束与 `_inconsistencies` 不是同一组：test 用 impl⇒roofline，代码用 impl⇒spec | `tests/test_decision_table.py:62-73`；`pipeline/decision.py:653-722` | 注释/文档声称「同一组硬矛盾」但实际不同；impl=T∧roofline=F∧spec=T 在穷举里「合法」且不 blocked | 抽单一 `HARD_CONSTRAINTS` 常量供测试/代码共用；更新 §4.4 不变量 3 |
| P1-4 | 中 | upstream 代理谓词使 route 与 blocked 自相矛盾 | `pipeline/decision.py:504-523,842-886`；`tests/test_decision_table.py:400-411` | 「已实现+候选耗尽」时 route=ab_test，blocked=upstream.has_pending_candidates，how_to_satisfy 说去 direction，但该状态 direction 永不路由 | 去掉 ab_test.upstream 的 PLAN（或映射到 has_impl）；lint：blocked 的 how_to_satisfy 指向的 task 必须与同签名 route 兼容 |
| P1-5 | 中 | nextstep 的 stop/fix 异常分支无 v2 表达：12 类 Table 只有 stopped→deliver（语义不同），fix 只剩 blocked | `engine/plan/decisions.py:48-91`；`engine/plan/common.py:129`；真实 silu plan=stop | 文档只解释 fix（5 match/1 explained），运行态实际 diff 是 stop；stop 与 deliver 行为不同（是否继续收尾动作未定义） | 建立 nextstep task_type/action → P5 task/blocked 的显式映射表（含 stop/fix）；文档同步 |
| P1-6 | 中 | 设计说 ToolSpec.tasks 已替代 stages，实现仍是 stages（两处 ToolSpec 均无 tasks 字段） | `tools/registry.py:175-186`；`pipeline/contracts.py:536-620`；设计 §3.5:164-168、附录B:593 | P5-A ToolBinding 的 task 归属无法被 registry 校验（collects 已一致 ✅） | 要么实现 `ToolSpec.tasks` 并生成校验，要么修设计文档；加双向一致性测试 |
| P1-7 | 中 | P4-B × P4-C 合并冲突 2 处，文档称「不同区域可叠加合」 | `git merge-tree` 实测：`engine/loop_views.py`、`engine/perf_evidence.py`；设计 §8.3:442、§11:518 | merge-tree 输出 2 处 `<<<<<<<`；两分支都改「无环境变量关门的文案」与 blocked 渲染 | 预先解冲突（合并顺序 B→C 后手工取并集文案），或调整文件归属；更新 §8.3/§11 |
| P1-8 | 中 | P5-F compose 未进设计：v2.1 §7 最终结构只有六模块、§9 矩阵/§13 索引无 P5-F，但 GitHub 已有 `wip/p5-compose @d88370e` | 设计 §7:356-388、§9:450-474、§13:549-562 | 评审范围/合并清单与实际分支不一致；接线层（compose）无验收指标 | 设计 v2.2 增加 P5-F 行 + 最终七模块 + 合并顺序（compose 最后）；attempt-66 指标加 compose 输出对账 |
| P1-9 | 中高 | decision 与 executor 双重 upstream 校验语义不同：decision 用代理谓词、executor 用严格 evidence 存在性 | `decision.py:504-523,842-886`；`executor.py:697-720`；compose 实测 | 真实卡 compose 输出：decision.blocked=`state.records_without_impl`，execution.blocked=`executor.upstream.missing.route_decision`+`plan`（同一缺口三套 rule_id），agent 收到互相矛盾的补齐指引 | executor 的 upstream 校验改为消费 decision.blocked（或共享同一 `kind→谓词` 表）；P5-F `blocked` 汇总去重并按来源排序 |
| P2-1 | 低 | 文档漂移 9 处（见 §8） | 设计 v2.1 多处 | 评审时实测：用例数 43→131、36→47；§3.5 tasks；§3.6 五字段；§2.2/§7 P5-C 删除 stage/改 task gate 未做；§8.3 冲突；§9 无 P5-F；TaskSpec loader docstring「六字段」 | 随笔更新 v2.2，并把可测数字（用例数/行数）改为从 pytest/常量生成 |
| P2-2 | 低 | `pipeline.task_registry` import 期即 `TASKS=load_all()` 全量磁盘 I/O + PyYAML；缺目录/依赖时 ImportError | `pipeline/task_registry.py:770,728-746`；`pipeline/render.py:48,52` | 任何模块 import 即触发；arm 副本若裁剪 prompts/tasks（R1 实测完整拷贝没问题，但裁剪部署会炸） | 惰性加载（首次查询时），或导入失败降级为 TaskRegistryError + 可诊断消息；缓存 key 支持显式 root |
| P2-3 | 低 | 「同一个 Blackboard」两种接受度：render/prompt_key 收 Mapping/dict（经 `_as_object`），decision.signature/next_task 只收 Blackboard/StateSignature | `pipeline/render.py:120-142`；`pipeline/decision.py:754-766,939-995` | 组合层/P5-F 用 `_DecisionBlackboard` Mapping 视图才把两边接上；其它调用方易踩 | 统一 Blackboard 投影协议（协议类/显式 adapter），或 render 也接受 Blackboard 子集并写清 |
| P2-4 | 低 | `_stop_policy_overlay` 在 StateSignature 输入分支把 StateSignature 传给 P1-A `decide()`（其入参约定为 Blackboard） | `pipeline/decision.py:906-936,959-965` | 决策表穷举时若注入 stop_policy 会类型不符（当前测试未覆盖该组合） | 注入前把 StateSignature 包成黑文档视图，或在 API 注明 stop_policy 只在 Blackboard 输入时生效 |
| P2-5 | 低 | render.py 模块 docstring 称「全部函数纯函数」但 `render_prompt` 读 global/states 文件 | `pipeline/render.py:33-38,459-512` | 不影响功能；「纯」的措辞与文件 I/O 矛盾 | 改为「确定性（输入同→输出同），只读模板文件」 |

## 5. P4 门禁语义 × P5 决策：冲突清单（评审范围 4）

1. **purpose 豁免（P4-B）无承接**：purpose 是 candidates.yaml 的候选元数据；Blackboard 的 `CandidateState` 没有 purpose 字段，decision 只按 status 判断候选 → 接线后 `next_task` 会推荐 ablation/calibration 候选去 implement/claim/promote，恰好重开 P4-B 封死的后门。三张真卡都含豁免候选（moe 1 ablation + 2 calibration；flash 1；silu 2 + 1）。**P0-7**。
2. **dirty 校准（P4-A）无法表达**：签名只有 has_records/has_verdict 布尔，`INCONCLUSIVE_DIRTY` 记录进 ledger.total（has_records=T），但「不可 claim / 需重测」的口径没有字段；且 C 臂拷贝 `runs/` 后历史记录直接算「本轮」→ 起跑即 `records_without_impl` blocked。**P1-2**。
3. **blocked 解释（P4-C）与 decision 各建一套**：五字段 vs 七字段、RULES 目录 vs decision 内建 rule_id、`next --json blocked[]` 的单一来源承诺被 decision 打破。**P1-1**。
4. **合并实施顺序**：P4-B/C 两个分支在 `loop_views.py`/`perf_evidence.py` 冲突（P1-7）；且 P4-B 的 next 守卫/P4-C 的 blocked 接线点都在 `nextstep.py`，而 P5 接线要替换 nextstep 的 planning —— 换实现时这些语义需迁到 decision/compose 层，目前没有任何测试锁定迁移等价性（测试缺口 T6/T7）。

## 6. P5-F compose 初评（在途，`origin/wip/p5-compose @d88370e`）

**做得好的**：compose.py 明确只做「接线+降级」，用只读视图解决两处跨分支缝（Decision.task→TaskSpec 重查、contracts.Action 无 blocked/retry_hint），用 `upstream_overlap` 显式记录 card 契约差异（正是 P0-1），blocked 按 decision/execution/compose 三层带 source 汇总，渲染失败降级不抛。干净树 test_compose 34 passed；P5 五文件合计 304 passed。

**仍缺**：① 继承 P0-3（真实卡三张全 blocked，`execution.blocked` 再加 `executor.upstream.missing.route_decision/plan`，与 decision 的 `state.records_without_impl` 并存——P1-9 的现场证据）；② 真实卡 slow 对账在运行态 2 failed（P0-5 同因）；③ 不处理 P4-B/P4-A 语义（P0-7/P1-2，超出本轨范围但接线必然要）；④ `_load_tasks` 注册表坏时静默退 DEFAULT_TASKS（只 note 不 fail）→ 与 P0-6 双真源问题叠加；⑤ 设计 v2.1 未登记 P5-F（P1-8）。

## 7. 测试缺口（必须补，≤10 条）

| # | 缺口 | 为什么必须 | 建议落点 |
|---|---|---|---|
| T1 | 真实 `TASKS` 注入 decision 的穷举/契约测试（12 类 × 252 签名，断言与 DEFAULT_TASKS 的 8 处差异有明确预期或已修） | 当前只有 fake 注入（test_decision_table.py:444-493）；P0-1/P0-6 靠人工发现 | `tests/test_task_decision_integration.py` |
| T2 | Decision → executor 端到端契约：`next_task(...).task` 必须能产出正确 mode/prompt/tool（或明确 resolve API），含 isa/sediment mcp 与 agent prompt 长度 | P0-2 断链会让接线方各写一套私缝（compose 已示范） | `tests/test_decision_executor_bridge.py` |
| T3 | 12 条 command 渲染统一 + CLI 可解析：`{card}` 三路径（decision/render/executor）结果一致，且 auto 命令常量过 argparse `--help`（子进程） | P0-4 是「教 agent 错误命令」；当前无任何测试 | `tests/test_command_contract.py` |
| T4 | evidence 生产者矩阵：ArtifactKind 全集 → 谁写/落到哪/如何进 Blackboard；IMPL_CODE/BUILD/VERDICT/BENCH 等缺生产者时 fail | P0-3 是 v2 最大的「设计=实现」缺口，无测试会静默 | `tests/test_evidence_producers.py` |
| T5 | 真实卡对账工件化：固定 Blackboard fixture（含 runs 快照）跑 decision/compose 对账，禁止依赖未跟踪 runs/；对 blocked/task 两维给期望 | P0-5 现在 clean/真实两种结果，CI 必红 | `tests/fixtures/bb_*` + 对账脚本 |
| T6 | P4-B purpose × P5：candidate purpose 能进 Blackboard；ablation/calibration 不会成为 implement/claim/promote 推荐；purpose 不丢失 | P0-7 后门重开；迁移等价性无锁 | `tests/test_purpose_decision.py` |
| T7 | P4-A dirty × P5：只含 INCONCLUSIVE_DIRTY 记录时 next_task 必须要求重测（或签名声明）；claimable=False 不进 has_verdict | P1-2；干净窗口误判会浪费 attempt | `tests/test_dirty_decision.py` |
| T8 | arm 拷贝历史 `runs/` 后：历史上的记录不能被当「本轮」；或签名明确 attempt 水位 | P1-2 + c.py 行为（runs/ 已不排除）；否则起跑即 blocked | `tests/test_arm_carryover_decision.py` |
| T9 | blocked 输出单一契约：decision/compose/next-status 的 blocked 五字段 + rule_id ∈ RULES（P4-C） | P1-1/P1-9；目前 7 字段 0 交集 | `tests/test_blocked_contract_unified.py` |
| T10 | 约束/文档一致性门禁：DEFAULT_TASKS==TASKS、ToolSpec.tasks、用例数/字段数与设计文档一致（可由脚本生成断言） | P0-6/P1-6/P2-1 都是「两份口径」类问题 | `tests/test_design_consistency.py` |

## 8. 文档漂移清单（v2.1 ↔ 实现）

| # | 文档处 | 文档说 | 实际 |
|---|---|---|---|
| D1 | §9:457 | test_task_registry 43 用例 | 131 条（合并树实测） |
| D2 | §6.3:354 | test_executor 36 条用例 | 47 条 |
| D3 | §3.5:164-168、附录B:593 | ToolSpec 已有 `tasks` 字段（替代 stages） | `tools/registry.py:175-186`、`pipeline/contracts.py:536+` 仍是 `stages`，无 tasks |
| D4 | §3.6:170-195 | 对外 blocked[] 五字段 | `decision.GateProblem.to_dict` 7 字段、无 retry_hint |
| D5 | §2.2:83、§7:388 | P5-C 删除 stage_registry/scheduler、gate 从 sN 改 task gate | P5-C 实际只做 render/prompts；删除/改名未做（§9:473 自认未做，前后矛盾） |
| D6 | §8.3:442 | P4-B/C「同文件不同区域可叠加合」 | merge-tree 实测 2 处冲突（loop_views.py、perf_evidence.py） |
| D7 | §3.4:149 vs task_registry.py:12,519 | Instrument 五字段 | loader docstring 写「六字段」（实际 5） |
| D8 | §7:356-388、§9:450-474、§13:549-562 | 最终六模块；矩阵 9 行 | 实际有第 7 个模块 compose.py（`origin/wip/p5-compose`），§9/§13 无 P5-F |
| D9 | P5-DECISION-TABLE.md:19-20,153-175；P5-COMPOSE.md:280-300 | 真实卡 5 match/1 explained（silu 是 fix） | 只在无 runs 的干净树成立；运行态 decision 2 failed、compose 2 failed，且 silu 是 stop 不是 fix |
| D10 | 设计 §12:547 | 「干净 clone 另有 8-10 条环境红（缺未跟踪 runs/）」 | 该句承认环境差异，但对账测试未加守卫，合入运行态仓库即红（与 P0-5 重复提醒） |

## 9. 建议的合入 / 接线顺序

1. **先做 3 个不依赖代码的决策**：① card.upstream 置空还是改决策表（P0-1）；② evidence 生产者归谁（P0-3，设计 §11 缺项）；③ 命令契约以 `{card}`+绝对路径为准（P0-4）。
2. **合分支（可并行）**：P4-A → P4-B → P4-C（先解 2 处冲突，P1-7）→ P5-A → P5-B → P5-C → P5-E → P5-F（`wip/p5-compose` 未在任务清单，需先入清单/设计）。P5 各支 clean merge；P4 冲突预解后 ebenfalls。
3. **接线前硬门**：P0-1/2/3/4/6/7 + P1-1/9 修完，T1–T5 测试落地（真实 `TASKS`、Decision→executor、命令、evidence 矩阵、fixture 对账）。
4. **接线顺序**（与设计 §11 一致，但补 evidence 步）：先 `OPS_BB=1` 影子渲染对账（render 已可独立跑，实测 58 行预算通过）→ 再 nextstep 的 plan 改调 `decision.next_task`（保留 P4-B/C 守卫）→ 再 executor/render 接入 → 最后删 stage 代码。
5. **回滚**：P5 全纯新增，`OPS_BB=0` + 分支级回滚即可；P4 三支同 base，单独回滚安全；attempt-66 前必须拿到「证据生产者 + 真实卡对账」两处通过的信号。

## 附录 A：本次实测命令与关键输出

```sh
# 1) 合并树（main + P5-A/B/C/E，容器 /tmp/r1merge）
python3 -m pytest Plugins/ops/tests/test_task_registry.py Plugins/ops/tests/test_render_task_card.py \
  Plugins/ops/tests/test_decision_table.py Plugins/ops/tests/test_executor.py -q
# → 270 passed in 20.78s
# 收集数：task_registry 131 / render 73 / decision 19 / executor 47
# 2) 覆盖真实卡（含 runs/）后跑 slow 对账
python3 -m pytest Plugins/ops/tests/test_decision_table.py -q -m slow
# → 2 failed, 2 passed, 15 deselected（silu task；blocked 维 0/3）
# 3) 分支两两 merge-tree
# P4-purpose + P4-next-explain → 2 处冲突（engine/loop_views.py、engine/perf_evidence.py）
# P4-dirty-base×purpose、×next-explain、P5 三支两两 → 0 冲突
# 4) 真实卡（/workspace/tookit-skills，runs/loop 379/24/23 条）
# decision: 三卡 implement + blocked=['state.records_without_impl']；nextstep: implement/implement/stop，blocked_by=[]
# shadow evidence kinds: moe 6 / flash 3 / silu 1（无 IMPL_CODE/BUILD/VERDICT/BENCH）
# 5) P5-F 在途（GitHub wip/p5-compose d88370e）
python3 -m pytest Plugins/ops/tests/test_compose.py -q        # → 34 passed
python3 -m pytest ... P5 五文件 -q                            # → 304 passed
# 真实卡覆盖后：test_compose -m slow → 2 failed（同 P0-5）
```

## 附录 B：值得保留的优点（避免「重写」）

- 12 类 TaskSpec 的字段/校验/loader 严格失败模式（一次报全、不部分加载）实现质量高；`TaskType` 顺序与 nextstep 用 AST 锁死。
- decision 的 252 组合穷举、唯一/幂等/纯函数 AST 护栏、stop 最优先不变量是可靠资产；`DEFAULT_TASKS` 的 `{card}` 命令模板是**目前唯一渲染一致的模板**（可作为 P0-4 的基准）。
- render 的 100/40 行预算、禁止词双向锁定、prompt_key 委托单一真源（不复制优先级表）设计正确；实测 58/11 行。
- executor 鸭子类型 + 三模式 + 失败闭环（未知 executor 抛错、空 path 不算产出、record_result 只判 downstream）边界清楚，未 import engine/未起子进程。
- P5-F 的「组合层只接线+显式记录跨分支缝」思路正确，`upstream_overlap`/`source` 标注值得沿用到 P4 语义桥接。
- P4-B purpose_policy 的「判据唯一源、其它模块只 import」纪律与 P4-A「base_trust 不信冠军当基准」的根因分析都正确。

---

*本报告为只读评审产物，未修改任何代码/分支；提交到 `wip/design-review` 分支（不推 main）。*
