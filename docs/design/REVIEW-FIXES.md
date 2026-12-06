# FIX4：R1 评审（DESIGN-REVIEW-v2）修复对账

> **分支**：`wip/review-fixes`（基于 `origin/wip/p5-compose @d88370e`；**不推 main**）
> **范围**：只改 `Plugins/ops/pipeline`、`Plugins/ops/tasks`、`Plugins/ops/tests`、`docs/`；
> **未改** `engine/*`、`hooks/*`、卡数据（`candidates/roofline/runs/knowledge` 一个字节没动）。
> **评审对象**：`origin/wip/design-review @0e50800` 的 `docs/design/DESIGN-REVIEW-v2.md`（R1，8 P0/9 P1 + 10 测试缺口 + 10 文档漂移）。
> **验证环境**：容器 `qwen38-yuebin-dflash2`，`/workspace/fix4`；不跑 GPU/真臂，全部只读测试。

## 0. 一句话结论

R1 的「接线三件套」缺两件（evidence 生产、命令渲染）与 P4-B 承接已补：**真实三卡
不再恒 blocked、card 不再自锁、blocked 统一为五字段、12 条命令与真实 CLI 对齐**；
10 条测试缺口全部落地。**FIX4b 已并入 FIX1（external_inputs / Action.blocked /
Decision.to_action / render 语义），两套语义并存**（见 §10）。**未修**的是需要动 engine/跨分支的项（`Decision.task` 契约
断层、P1-2 attempt 水位、P1-4/5/6/7/8、P2-*），逐条给出原因与后续方案（§3）。

## 1. 修了什么（按 task-93 的 4 组 P0/P1）

### 1.1 P0-1：producer 闭合（R1 P0-1 card 自锁 + P0-3 evidence 无生产者）

**新文件 `Plugins/ops/pipeline/producers.py`**（唯一生产者表）：

- 每个 `ArtifactKind`（24 个）登记 ≥1 个 `Producer`，四类：`tool`（工具 id，与
  `tools/registry.py::SPECS.collects` 双向对账）、`agent`（task 写）、`engine`（脚本
  落盘）、`external`（外部输入）；
- `EXTERNAL_INPUTS = {SPEC}`：SPEC 来自题面 `definition.json/workload.jsonl/task.md`，
  S0 之前就存在 ⇒ `next_task`/`executor` 的 upstream 校验对 SPEC 放行 —— 这就是
  **card 自锁（P0-1）的修法**（不改 task 契约、不改决策表语义）；
- `ARTIFACT_PREDICATE` / `UPSTREAM_HOW` 从 decision 迁到这里（**单一真源**），
  decision 与 executor 共用；`upstream_problem()` 统一产出五字段阻塞。

**`pipeline/shadow.py` 从已有产物派生 evidence（P0-3）**：

- `IMPL_CODE`：`results/bench_std.json::impl_verified.path` 或 `variants/*.json::impl_path`
  → 带 sha256 的 `ArtifactRef`（**只在卡里已有账本产物时派生**：有记录才需要消解
  `state.records_without_impl` 矛盾；干净卡不派生，避免决策表跳过 implement）；
- `BENCH`：`results/bench_std.json`；`ISA_SIDECAR`：`runs/isa/*.ISA`（isa_probe 落盘）。

**效果（实测，容器内）**：

| 环境 | 卡 | 修前 decision | 修后 decision | blocked（decision/compose） |
|---|---|---|---|---|
| 真实仓库（有 runs/） | moe / flash / silu | 三卡恒 `implement` + `state.records_without_impl` | deliver / deliver / promote | **空 / 空**（修前 decision 恒 blocked） |
| 干净 clone | moe / flash / silu | implement | implement / implement / implement | 空 / 空 |

**测试**：`test_task_decision_integration.py::test_card_no_longer_self_locks_with_real_taskspec`
（全 false 签名 card 可执行）、`test_real_tasks_injection_matches_default_on_all_legal_signatures`
（252 签名 × 真实 TASKS 注入 = **0 差异**，R1 §C 的 8/252 行为变化消失）、
`test_evidence_producers.py`（矩阵完整 + live fixture 有 IMPL_CODE、clean 没有）。

### 1.2 P0-2：blocked schema 统一五字段（R1 P1-1 + P1-9）

- `pipeline/contracts.py` 新增**唯一** `GateProblem`：对外五字段
  `rule_id / threshold / current / how_to_satisfy / retry_hint`
  （= P4-C `engine/plan/blocked.py::FIELDS`），`to_dict()` 只输出这五个键；
  `severity/message/retryable` 降为内部审计字段；
- `pipeline/rules.py` 新增规则目录 `RULES`（`upstream.* / state.* / stop.* /
  purpose.* / executor.* / compose.*`，每条都带可执行的 how_to_satisfy/retry_hint）。
  **未登记的 rule_id 直接 `ContractError`**（不许自造，T9 穷举验证 252 签名）；
- `decision.GateProblem` / `executor.GateProblem` 都改为 `contracts.GateProblem` 别名；
  `compose.ComposeProblem` 改为其**子类**（多一个 `source`），汇总行 = 五字段 + source；
- `executor` 的 upstream 校验改为与 decision **同源**（注入 `signature` 时看签名谓词，
  否则 evidence + 外部输入），rule_id 从 `executor.upstream.missing.<kind>` 统一成
  `upstream.<谓词>` ⇒ 同一缺口三层一个名字（P1-9）；`compose.plan_next` 把
  `signature` 注入 `plan_execution`；
- `render._blocked_problems` 只读五字段（含 `retry_hint`），任务卡逐条展示；
  upstream 缺口标记与 decision.blocked 同源（外部输入/签名已满足不再报缺口）。

**测试**：`test_blocked_contract_unified.py`（252 签名穷举 + JSON 键精确 5 字段 +
decision/executor rule_id 相同 + compose 行 = 五字段+source + rule 前缀登记）。

### 1.3 P1-1：命令占位符统一 `{card}` + 12 条命令对真实 CLI 校验（R1 P0-4）

- 新文件 `pipeline/command.py`：**唯一**命令渲染口径
  （占位符语法 `{name}`、card = 绝对路径、运行期变量保留占位、未知占位原样保留）；
  decision / render / executor 三处都调它，结果**逐字节相同**（T3 验证）。
- 12 个 `tasks/*/task.py` 的 command 全部改写（改前 → 改后）：

| task | 改前（R1 报的问题） | 改后 |
|---|---|---|
| card | `op_bootstrap.py -C <card> --from-task <task>`（`-C` 不存在） | `python3 -I scripts/op_bootstrap.py --from-task {card}` |
| analyze | `<model> -C <card> --shape <shape>`（占位符混用） | `derive.py -C {card} --shape {shape}`（-C 可推 model） |
| direction | 「编辑 candidates.yaml 后 … `<card>`」 | `loop.py -C {card} next（先编辑 candidates.yaml 登记方向）` |
| implement | 「写 impl … `loop.py run <tag>`」 | `写 impl 并注册 variant → loop.py -C {card} run {tag}` |
| ab_test | `-C <card> run <tag>` | `-C {card} run {tag}` |
| ablate | 缺 `--champion` | `ablate --champion {tag}` |
| isa | `MCP isa_probe(so_path, kernel)` | 同（mcp 说明，executor 标注「仅说明，不执行」） |
| paired | 缺 `--control/--candidate` | `paired --control {control} --candidate {candidate}` |
| claim | 缺 `--tag` | `claim --tag {tag}` |
| promote | 缺 `--tag` | `promote --tag {tag}` |
| deliver | `loop.py run <tag> --bench-std --report`（无 PATH/python 前缀） | `loop.py -C {card} run {tag} --bench-std {card}/results/bench_std.json --report {card}/report.md` |
| sediment | `MCP distill_knowledge(card=<card>)` | `MCP distill_knowledge(card={card})` |

- `DEFAULT_TASKS` 的 12 条命令同步成同一份（见 1.5）。
- **测试**：`test_command_contract.py`（12 条模板语法；三路径渲染一致；card 绝对路径；
  8 条 auto 命令真的过 `argparse --help` 子进程校验：脚本存在、子命令存在、必填 flag
  在 help 里；agent/mcp 标注「说明非可执行」）。

### 1.4 P1-2：P4-B purpose 承接（R1 P0-7）+ P4-B×C 冲突（R1 P1-7）

- `blackboard.CandidateState` 增 `purpose`（`performance` 缺省 / `ablation` /
  `calibration`；`normal` 归一成 `performance`），`to_dict/from_dict` 往返，旧 JSON
  无该字段按 `performance` 读（只加字段，schema 仍 1）；
- `contracts` 放 purpose 白名单/豁免集（与 `engine/purpose_policy.py @8ed83ec` 同源），
  `shadow._candidates` 解析 candidates.yaml 的 purpose（非法值告警并按 performance 承载）；
- `decision.next_task` 后置守卫：只剩豁免用途候选时，**implement/claim/promote** 被
  `purpose.exempt_candidates` 阻塞（how_to_satisfy 指向「登记正常候选」，别用 purpose 绕门）；
- P4-B×C 冲突：两分支不在 GitHub（P4-B 只在共享仓库 local ref `8ed83ec`），本轨用
  `localrepo` remote 拉下来跑了 `git merge-tree`：**2 处冲突**（`engine/loop_views.py`、
  `engine/perf_evidence.py`），与 R1 实测一致。**不在本轨修**（会动 engine，超出
  task-93 的「不碰 engine」约束），后续方案见 §3 的 P1-7。
- **测试**：`test_purpose_decision.py`（白名单/归一/往返/守卫三 task/不误伤 deliver/
  engine purpose_policy 存在时 AST 常量对账）。

### 1.5 P0-5：真实卡对账工件化（R1 P0-5）+ P0-6 双真源（R1 P0-6）

- **对账 fixture**：`tests/fixtures/live_cards/{clean,live}__{moe,flash,silu}.json`
  （6 份，含 Blackboard 完整快照 + 同一时刻 `nextstep.plan_next` 输出 + FIX4 期望）。
  对账测试不再读工作树里的 `runs/`（干净树/运行态同一结果）。
- **`DEFAULT_TASKS`** 按真实 `tasks/*/task.py` 逐字段对齐（12/12：upstream/downstream/
  command/purpose/phase），`test_design_consistency.py` 做双向门禁（漂移即红）。
- 验证：`test_reconcile_fixtures.py`：blocked 维 3 卡 × 2 环境 **6/6 match**（两边都
  不阻塞）；clean 环境保持 R1 基线 **5 match / 1 explained**（silu 的 fix 分支）；
  live 环境 2 处 task 差异逐条有具体解释（§4 表）。

## 2. R1 问题清单逐条状态

| R1 | 状态 | 说明 |
|---|---|---|
| P0-1 card 自锁 | ✅ 已修 | SPEC 登记为 external input；252 签名注入真实 TASKS 0 差异；T1 |
| P0-2 Decision.task 契约断层 | ⚠️ 不修（记录） | 见 §3.1：改 P5-B 返回类型会破坏既有契约/测试，非 task-93 要求；组合层桥接 + T2 已锁 |
| P0-3 evidence 无生产者 | ✅ 已修 | producers.py 矩阵 + shadow 派生 + T4；三卡不再恒 blocked |
| P0-4 命令占位符/CLI | ✅ 已修 | command.py 单源 + 12 条命令 + T3（真 argparse 校验） |
| P0-5 真实卡对账依赖未跟踪 runs | ✅ 已修 | live_cards fixture + test_reconcile_fixtures（clean/live 双环境） |
| P0-6 DEFAULT_TASKS 双真源 | ✅ 已修 | 逐字段对齐 + T10 门禁 |
| P0-7 P4-B purpose 无承接 | ✅ 已修（pipeline 侧） | CandidateState.purpose + 决策守卫 + T6；engine 侧 P4-B 分支未合入（见 §3.2） |
| P1-1 blocked 契约双轨 | ✅ 已修 | 五字段统一 + rules.RULES + T9 |
| P1-2 P4-A dirty/claimable 未进签名 | ⚠️ 未修（缺口测试锁定） | 需 attempt 水位/claimable 计数（动 engine+签名）；T7/T8 用断言 + xfail 记录 |
| P1-3 约束与 `_inconsistencies` 不同源 | ✅ 已修 | `INCONSISTENCY_CHECKS` 单源；测试 helper 直接引用 |
| P1-4 upstream 代理谓词 route/blocked 矛盾 | ⚠️ 未修 | 改路由表属决策语义变更，需先定「PLAN 谁产」；REVIEW 留给接线前决策 |
| P1-5 stop/fix 无 v2 表达 | ⚠️ 未修 | 需 nextstep task_type→P5 task 映射表（engine 侧）；fixture 已冻结现状 |
| P1-6 ToolSpec.tasks 文档漂移 | ⚠️ 未修（只锁现状） | registry 仍 stages 无 tasks；T10 显式锁「代码事实」，文档语义未改 |
| P1-7 P4-B×C 合并冲突 | ⚠️ 方案已给 | merge-tree 实测 2 处冲突（loop_views.py/perf_evidence.py）；本轨不碰 engine |
| P1-8 设计 v2.1 未登记 P5-F | ⚠️ 未修 | 需改设计文档主结构（P2 级），本轨只在本文记录 |
| P1-9 decision/executor 双重校验语义不同 | ✅ 已修 | executor 注入 signature + 共用 producers 判据/rule_id；T9 |
| P2-1..P2-5 | ⚠️ 未修 | 文档漂移/惰性加载/Blackboard 投影协议等 P2 项；见 §3.3 |
| T1–T10 测试缺口 | ✅ 全部落地 | 10 个新文件，见 §5 |

## 3. 未修项原因与后续方案

### 3.1 P0-2 Decision.task 仍是「最小契约」

- 现状：`Decision.task` 保持 9 字段（不含 executor/tools/gate/hook/instrument），
  设计 §2.1 的 `Decision{TaskSpec}` 图仍未对齐；由组合层 `_resolve_spec` 桥接。
- 不修原因：改 `next_task` 返回完整 TaskSpec 是 P5-B 公开契约变更（影响所有既有
  调用方/测试），且 task-93 的修复清单未包含它；桥接层工作正常并有 T2 锁定。
- 后续：接线时在 decision 暴露 `spec_for_task()`（或 `next_task(..., tasks=...)`
  返回 `(Decision, TaskSpec)`），compose 的 `_resolve_spec` 改为调它，再删私有缝。

### 3.2 P0-7 的 engine 侧

pipeline 侧 purpose 语义已就位；P4-B 分支（`8ed83ec`）的 `purpose_policy.py` 与
nextstep 守卫尚未合入 main/本分支。合入顺序：P4-B → P4-C（先解 2 处冲突）→ 本分支
rebase；合入后 `test_purpose_decision.py` 的 AST 常量对账自动生效（当前 skip）。

### 3.3 其余

- **P1-2（attempt 水位）**：需要 `loop_run_eval.py`/`arms/c.py` 提供「本次会话起点」
  并加进 `StateSignature`（12 个布尔 → 更多字段，252 基线要重算）。T7/T8 已把
  「现状」与「期望」分别写成断言 + xfail，接线后 xpass 会提醒更新。
- **P1-4**：`ab_test.upstream` 的 PLAN 代理谓词与「候选耗尽」互斥；需要先裁决
  「PLAN 由 implement 现场产 vs 独立产物」，属决策表语义变更。
- **P1-5**：stop/fix 是 engine 的异常分支，v2 没有 fix task；需要一张显式映射表。
- **P1-6 / P2-1**：文档漂移。本轨已把 **P5-TASK-MODEL / P5-TASK-PROMPTS /
  v2 设计 §6 的 12 条命令表**更新为修后命令（见 §6），剩余计数类漂移（用例数等）
  未动 —— 建议文档数字改成脚本生成。
- **P1-7**：冲突解法的建议（不硬改）：先 B 后 C 合并，在 `loop_views.py` 取
  「union 文案 + C 的 blocked 五字段渲染」，`perf_evidence.py` 取「B 的 purpose
  硬拒 + C 的 blocked 五字段」，合并后跑 `test_blocked_contract_unified` 与
  P4-B 的 purpose 测试；本轨已把两套规则都收进 `pipeline/rules.RULES`，合并时可
  直接做并集而不是再抄一份。
- **P1-8**：设计 v2.2 需补 P5-F 行与七模块图；文档主结构调整不在本轨。

## 4. 真实卡对账（fixture 冻结值）

| env | card | 我们的 task | nextstep plan | 判定 | 解释 |
|---|---|---|---|---|---|
| clean | moe | implement | implement | match | — |
| clean | flash | implement | implement | match | — |
| clean | silu | implement | fix | explained | v2 无 fix 分支，由 blocked 表达 |
| live | moe | deliver | implement | explained | P5 从持久化产物派生 IMPL_CODE；nextstep 要求本轮 impl 记录（同一事实两套判据；派生证据只用于消解矛盾，不伪造本轮记录） |
| live | flash | deliver | deliver | match | — |
| live | silu | promote | deliver | explained | silu 无 baselines/base.json ⇒ 两边「交付前是否先 promote」口径不同（P2 定单一判据） |

blocked 维：6/6 match（两边都不阻塞）。**P0-3 的验收信号：真实三卡 decision/compose
blocked 都为空。**

## 5. 10 条测试缺口 → 文件映射

| # | R1 缺口 | 文件 | 覆盖 |
|---|---|---|---|
| T1 | 真实 TASKS 注入穷举/契约 | `test_task_decision_integration.py` | 252 签名 × 2 表 0 差异；card 自锁；external input；upstream 生产者闭合 |
| T2 | Decision→executor 端到端 | `test_decision_executor_bridge.py` | 12 类桥接；isa/sediment mcp tool；agent 完整任务卡；最小契约事实记录 |
| T3 | 命令渲染统一 + CLI 可解析 | `test_command_contract.py` | 模板语法/三路径一致/card 绝对路径/8 条 auto 命令真 argparse |
| T4 | evidence 生产者矩阵 | `test_evidence_producers.py` | 24 kind 全覆盖；registry 双向对账；TaskSpec ToolBinding；live/clean 派生 |
| T5 | 真实卡对账工件化 | `test_reconcile_fixtures.py` + `fixtures/live_cards/*` | 6 份 fixture；blocked 6/6 match；clean 5 match/1 explained；live 差异逐条解释 |
| T6 | P4-B purpose × P5 | `test_purpose_decision.py` | 白名单/归一/往返；implement/claim/promote 守卫；不误伤 deliver；engine 常量对账 |
| T7 | P4-A dirty × P5 | `test_dirty_decision.py` | dirty 不进 has_verdict；claim 需 claimable；needs_remeasure xfail 记录 |
| T8 | arm 拷贝历史 runs | `test_arm_carryover_decision.py` | 现状 blocked（大声失败）；期望「历史≠本轮」xfail（P1-2） |
| T9 | blocked 单一契约 | `test_blocked_contract_unified.py` | 252 签名穷举；五字段精确；rule_id 在 RULES；compose 行；前缀登记 |
| T10 | 约束/文档一致性门禁 | `test_design_consistency.py` | DEFAULT_TASKS↔TASKS 逐字段；phase 表；命令方言；registry stages 事实；24 kind 单源；数字基线 |

另有 `_fix4_helpers.py`（合法签名/合成 Blackboard 单源，避免测试再抄一份判据）。

## 6. 文档更新

- 新增本文件。
- `docs/design/P5-TASK-MODEL.md` / `P5-TASK-PROMPTS.md`：12 条 command 表更新为修后命令。
- `docs/design/2026-12-06-pipeline-blackboard-design.md` §6 的 12 task 命令列同步。
- `docs/design/P5-DECISION-TABLE.md` / `P5-COMPOSE.md`：追加「FIX4 更新」段
  （对账改 fixture、blocked 五字段、live/clean 期望）；其余历史验收数字未改（P2-1）。

## 7. 验证命令与结果（容器内）

```sh
cd /workspace/fix4   # 分支 wip/review-fixes
# ① task-93 要求的 5 个文件
python3 -m pytest Plugins/ops/tests/test_compose.py Plugins/ops/tests/test_executor.py \
  Plugins/ops/tests/test_decision_table.py Plugins/ops/tests/test_task_registry.py \
  Plugins/ops/tests/test_render_task_card.py -q
# → 296 passed

# ② 上面 5 个 + 10 个新缺口测试
python3 -m pytest <15 files> -q
# → 355 passed, 1 skipped, 2 xfailed

# ③ 相关 pipeline 测试（contracts/blackboard/scheduler/stage/stop/...）
python3 -m pytest test_pipeline_contracts test_blackboard_fields test_blackboard_render \
  test_blackboard_shadow test_scheduler_shadow test_stage_registry test_stop_policy ... -q
# → 220 passed, 2 skipped, 4 failed
#   4 个失败是**基线已有**的干净 clone 环境红（缺未跟踪 runs/ 的 PMC/ISA 归因证据，
#   R1 §12 已登记）；同命令在 base worktree（d88370e）上复现同样 4 失败，非本轨引入。
```

**不跑 GPU/真臂**；所有 fixture 来自只读快照；未修改任何卡数据。

## 8. 剩余风险 / 接线前 checklist

1. **evidence 生产者归属**：`producers.py` 已定义 tool/agent/engine/external 四类 + landing，
   但「谁在运行时把 ArtifactRef 写进 `bb.evidence`」仍需 engine 侧接线（本轨给 owner/落点，
   shadow 只读派生）；P0-3 的运行时闭环仍是接线第一步。
2. **P1-2**：attempt 水位未进签名 ⇒ arm 拷历史 runs/ 会误判；接线前必须先做，否则
   起跑即 blocked 或误 claim。
3. **P1-4/P1-5**：决策表与 engine nextstep 的语义差异仍需一次业主裁决（PLAN 归属、
   stop/fix 映射）。
4. **P4-B/P4-C 合入顺序**：B→C，先解 loop_views/perf_evidence 2 处冲突；本轨
   purpose/blocked 两边规则都已进 pipeline 单源，合入时做并集。
5. **live fixture 是快照**：卡数据/账本后续变化不会让测试红（正是 P0-5 的目的）；
   它不替代接线后的真臂对账。

## 10. FIX4b（2026-12-06）：并入 FIX1（`wip/p5-compose-fix @a19ef84`）

**背景**：FIX4 基于 `wip/p5-compose @d88370e`，未含 FIX1；合 main 后 render 里 FIX1
的 `_action_is_blocked` / `_command_vars` / `_render_command` / external_inputs 渲染
路径被 FIX4 重写覆盖，而 FIX1 的测试还在（v2 设计要保留的语义）→ 32 红。
本轨把 `origin/wip/p5-compose-fix` merge 进 `wip/review-fixes`，**两套语义都保留**。

### 10.1 冲突与解决方式

| 文件 | 冲突形态 | 解决（FIX1 + FIX4 都保留） |
|---|---|---|
| `pipeline/contracts.py` | 自动合并出**两个 `GateProblem` 类**（FIX1 7 字段 / FIX4 五字段，后者会覆盖前者） | 删 FIX1 重复类，保留 FIX4 五字段 `GateProblem`（`to_dict()` 只输出五字段）；`GATE_SEVERITIES` 公开；FIX1 的 `_gate_problem_tuple`、`Action.blocked` 字段/校验/序列化全部保留；`from_dict` 缺 `rule_id` 报 `ContractError`（满足 FIX1 反例测试） |
| `pipeline/decision.py` | import 段 + GateProblem 注释段 | import 合并（`Action/ActionKind/GateProblem` + FIX4 `command/producers/rules/is_exempt_purpose`）；GateProblem 仍是 contracts 别名（五字段）；FIX1 `Decision.to_action()` 保留；`DEFAULT_TASKS.card.upstream=()` 与 FIX1 TaskSpec 对齐 |
| `pipeline/render.py` | `_blocked_problems` docstring + `_blocked_rule_ids` / `_command_vars` / `_render_command` 删除对 | 保留 FIX4 `_blocked_rule_ids`（五字段投影）+ FIX1 `_action_is_blocked`（旧 `kind=blocked` 无明细形态）；`_command_vars`/`_render_command` 保留函数名但**委托** `pipeline.command`（FIX4 单源不破，FIX1 命令变量渲染语义保留）；external_inputs 行、legacy blocked 行都在 |
| `pipeline/compose.py` | `upstream_overlap` 文案 1 处 | 取并集：FIX1 的 `_DecisionActionView`（包真 `contracts.Action` + `Decision.to_action()`）保留；FIX4 的 `ComposeProblem(C.GateProblem)` 子类、规则目录化 prompt 问题、`signature` 注入保留；overlap 文案合并说明两套修法 |
| `pipeline/task_registry.py` | 自动合并（仅 FIX1 改） | 采用 FIX1：`TaskSpec.external_inputs` 字段 + 校验（upstream 为空必须有 external_inputs）+ to_dict/from_dict/loader 透传 |
| `tasks/card/task.py` | 自动合并（双方都改） | 取并集：FIX1 `upstream=()`+`external_inputs=("task.md","reference")` + FIX4 修后 command |
| `tests/test_compose.py` | card blocked 断言 1 处 | 两套修法合并注释：FIX1（upstream 空+external_inputs）+ FIX4（SPEC 登记 EXTERNAL_INPUTS），断言无阻塞 |
| `tests/test_decision_table.py` / `test_render_task_card.py` | 自动合并（FIX1 新增测试 + FIX4 改旧断言） | 保留双方：FIX1 的 `test_decision_to_action_contract`、`test_task_card_renders_contracts_action_blocked_field`、`test_task_card_kind_blocked_without_details_is_still_shown`、`test_card_task_card_shows_external_inputs...` 全绿 |
| `tests/test_pipeline_contracts.py` / `test_task_registry.py` | 自动合并（仅 FIX1 新增） | 采用 FIX1 新增 5 条用例 |

**冲突数**：git 报 **4 个内容冲突**（compose/decision/render/test_compose）+ **1 个
语义冲突**（contracts 自动合并出重复 `GateProblem` 类，会静默覆盖五字段契约；手工
去重为五字段单类）。其余 FIX1 文件自动合并后人工复核语义。

### 10.2 两套语义并存清单（回归锁）

- **FIX1**：`TaskSpec.external_inputs`（校验/序列化/loader）、`Action.blocked`（契约
  字段 + `to_dict/from_dict/validate`）、`Decision.to_action()`（Decision→Action 唯一
  映射）、render 展示 blocked/external_inputs/旧 `kind=blocked`、命令变量渲染。
- **FIX4**：producer 矩阵（24 kind）+ SPEC external、blocked 五字段 + `rules.RULES`、
  purpose 守卫、`pipeline.command` 单源、DEFAULT_TASKS↔TASKS 对齐、10 条缺口测试。

### 10.3 测试

```sh
# task-101 要求的 5 文件（另加 test_pipeline_contracts 覆盖 FIX1 契约新增）
python3 -m pytest test_compose test_executor test_decision_table test_task_registry \
  test_render_task_card -q                      # 296 passed（FIX1 新增用例后 370 含 pipeline_contracts）
python3 -m pytest <5 要求 + 10 缺口 + pipeline_contracts> -q
# → 429 passed, 1 skipped, 2 xfailed
```

相关 pipeline 18 文件：157 passed / 2 skipped / **4 failed**（`test_stage_registry`
S0/S1、`test_scheduler_shadow` 2 条）—— 与合并前 base 的干净 clone 环境红完全一致
（缺未跟踪 runs/ 的 PMC/ISA 归因证据），非本轮引入。

### 10.4 提交

- merge commit（`git log` 最新）+ push `wip/review-fixes`；**不推 main**。

## 9. 提交

- 分支：`wip/review-fixes`（基于 `origin/wip/p5-compose @d88370e`）
- 提交：见分支 `git log`（显式路径 add；`docs(design): FIX4 R1 修复对账`）
- **不推 main**。
