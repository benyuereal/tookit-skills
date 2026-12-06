# 算子优化 Agent：Pipeline + Blackboard 完整设计（v2.1，设计=实现现状）

> **版本**：v2.1（2026-12-06）。v2 是「去 stage 层」的设计稿；v2.1 同步**已实现代码**：
> 每条契约标实现模块 / 测试 / 分支 / commit，未落地项显式标「未做」，真臂效果待 attempt-66。
> **快照**：main=`41ca65b`；P4 三轨与 P5 五轨均已提交各自分支，**均未合 main**（§9 矩阵）。
> **决策（业主 2026-12-06）**：**去掉独立 stage 层**；保留 `Phase` 仅作派生展示标签；
> **不引入 CardState**；12 类 task 由 `TaskSpec` 统一承载契约，并必须注入
> **instrument（本 task 的执行说明书）+ 工具 + 命令 + prompt**。
> **适用范围**：`tookit-skills` 仓库（engine / pipeline / tools / hooks / skills / cards / harness 接口）。
> **配套设计**：见 §13；实现交接见 `updates/handoff/P4-{A,B,C}-NOTES.md`。

## 0. TL;DR（一页结论）

1. **State 是唯一事实源**：`Blackboard` 记录证据、候选、冠军、预算、停止条件；状态只由「执行 Task 后的产物写入」改变。
   main 已有完整 dataclass/校验/影子对账（P0-D/P2-A），**运行时尚未接线**（`OPS_BB` 影子）。
2. **Task 是唯一动作层**：12 类 `TaskSpec`（card/analyze/direction/implement/ab_test/ablate/isa/paired/claim/promote/deliver/sediment）。
   P5-A 已落 `tasks/<task>/task.py`（只声明契约）+ `prompts/tasks/<task>.md`（prompt+instrument）+ `pipeline/task_registry.py` loader。
3. **Decision 是唯一路由**：`decision.next_task(bb) -> Decision{task, blocked[], reasons, command, retry_hint}`；
   11 个签名字段、13 行决策表、252 个合法组合穷举（P5-B）。
4. **Phase 只是派生标签**：由 `TaskSpec.phase` / 状态推导，仅供 `status --json`、报表、覆盖率统计，不参与契约与门禁。
5. **Prompt 四层组装**：`global.md`（≤20 行）+ 状态模板 5 份（≤40 行）+ task instrument + 自动任务卡（≤40 行），
   总长 ≤100 行；实测整轮 **54–58 行 / 任务卡 9–11 行**（P5-C）。
6. **Executor 统一执行契约**：`plan_execution()` 把 TaskSpec 翻译成 `ExecutionPlan`（三模式 agent/mcp/auto），
   `record_result()` 判定 downstream 是否齐全；**纯函数、不执行、不写盘**（P5-E）。
7. **P4 门禁语义已落地到分支**：脏采样 `INCONCLUSIVE_DIRTY` + `base_trust`（P4-A）、purpose 白名单封后门（P4-B）、
   阻塞五字段 + 反「门禁考古」WARN（P4-C）。
8. **验收路径**：先按 §11 合并 + 运行时接线，再在干净 GPU 窗口跑 **attempt-66**，用 `scripts/design_metrics.py`
   七指标判 PASS/FAIL（§10）。
9. **当前未做**：运行时接线（loop/nextstep 消费 decision/render/executor）、删 stage 影子代码、attempt-66。

## 1. 设计目标与验收

| 目标 | 验收方式 | 现状 |
|---|---|---|
| 状态流清晰 | `state signature → Decision` 决策表可穷举测试；同一签名只有一个 task | 252 组合穷举通过（P5-B） |
| 动作契约单一 | 12 条 `TaskSpec` 是唯一真源；工具/gate/artifact 三向一致测试 | loader 严格校验 + 一致性测试（P5-A） |
| prompt 可执行 | 每个 task 有 instrument（目标/步骤/验收/禁止/输出契约）+ 命令模板；渲染 ≤100 行 | 实测 54–58 行（P5-C） |
| 不绕过门禁 | 拒绝带 `rule_id/threshold/current/how_to_satisfy/retry_hint`；purpose 豁免、证据门 off 后门封死 | P4-A/B/C 分支 |
| 可回滚 | `OPS_BB=0` / `OPS_GATE_LAYER` 开关；P5 只在分支删 stage | 分支未合，天然可回滚 |
| 真臂不回退 | char 快照逐字节 + 全量 0 红 + 真臂 A/B | attempt-65 通过；v2 待 attempt-66 |

## 2. 概念模型（3 个一等公民 + 2 个派生字段）

```
① Blackboard（State，唯一事实源）
   ├─ evidence[ArtifactKind]  ← 工具产物（带 path/sha/ts/producer）
   ├─ candidates / best / budget / stop / ledger / history / freshness
   ├─ prompt_key: str         ← 派生属性（stop>blocked>has_champion>has_candidate>no_candidate）
   └─ phase: Phase            ← 派生展示标签（不落盘、不参与门禁）

② TaskSpec（12 条动作契约，唯一动作层）
   机器契约：task_type / phase / purpose / upstream / downstream / tools /
             gate / hook_gates / command / executor / fallback / retryable
   loader 注入：instrument / prompt_addendum

③ Decision（next_task(bb) 的唯一输出）
   task: TaskSpec / blocked: tuple[GateProblem] / reasons / command / retry_hint
```

### 2.1 State ↔ Task ↔ Phase 的关系

- **State 回答「有什么」**：证据、候选、冠军、预算、是否 blocked/stopped。
- **Task 回答「下一步做什么」**：由 `next_task(state)` 选出；执行后写回 State。
- **Phase 回答「报表上算哪一段」**：`phase_for(task_type)` 的展示标签，不是状态字段。

```
State ──next_task()──► Decision{TaskSpec, blocked[]} ──plan_execution()──► ExecutionPlan
  ▲                                                                          │
  └──────────── 产物写入（ArtifactRef / record / verdict / best）◄──────────┘
```

### 2.2 为什么去掉 stage（决策记录）

| 问题 | 说明 |
|---|---|
| 概念重叠 | Stage 只是把 State 切成 7 段；`stage`/`StageSpec`/`StageDecision`/`CardState` 多个名字让 agent 与人混淆 |
| 双份契约 | `StageSpec.requires/produces/tools/gate` 与 hook 真门、nextstep 的 12 类判定重复；attempt-64 实测两份口径不一致 |
| 无运行时价值 | P2 的 StageSpec/scheduler 是影子，从未接 loop；真实路由一直由 nextstep 完成 |
| 工具/gate 归属 | 工具与门实际挂在「动作/产物」上，不是挂在阶段上 |

**保留 Phase**：仅作报表/状态展示（`intake/profile/route/select_plan/implement/verify/sediment`），
无 requires/tools/gate 契约；`select_plan` 当前无 task 使用（旧 S3 已并入 implement，TODO P5-B/C）。
**遗留**：`pipeline/stage_registry.py`（739 行）、`pipeline/scheduler.py`（654 行）仍在 main，待 P5-C 删除（§9/§11）。

### 2.3 不引入 CardState

prompt 选择直接用 Blackboard 的派生属性 `prompt_key`（优先级高→低）：

`stop（stop_policy 已判停） > blocked（Decision.blocked 非空） > has_champion（best 已定） > has_candidate（存在 pending 候选） > no_candidate`

不建 `CardState` 枚举——名字只是 prompt 模板 key，避免再出现一个「状态类」。

## 3. 数据模型（与实现对齐）

> 实现：`pipeline/contracts.py`（1088 行，main）、`pipeline/blackboard.py`（1888 行，main）、
> `pipeline/task_registry.py`（897 行，P5-A 分支）。字段名以代码为准。

### 3.1 Blackboard（State）

```python
# Plugins/ops/pipeline/blackboard.py（main 现状；字段名以代码为准）
@dataclass
class Blackboard:
    spec: CardSpec; stage: StageId          # stage/stage_spec 是 legacy，P5 收口时删（改由 phase 派生）
    iteration: int = 0
    roofline: RooflineSnapshot | None = None
    evidence: dict[ArtifactKind, ArtifactRef] = {}     # 唯一跨 task 共享面
    candidates: list[CandidateState] = []; history: list[TrialRef] = []
    best: BestKnown | None = None; stop: StopState = StopState()
    next_action: Action | None = None; warnings: list[str] = []
    ledger: LedgerSummary = LedgerSummary()            # P2-A：全量账本摘要
    budget: BudgetState | None = None                  # P2-A：None = 未注入，不编
    freshness: dict[ArtifactKind, FreshnessState] = {} # P2-A：PMC/ISA/TRACE 新鲜度
    stage_spec: StageSpec | None = None; stage_spec_source: str = ""
```

约束：只有引擎/门/工具 runner 能写 `evidence`，agent 不能直接改 Blackboard；
所有跨 task 通信只通过 `ArtifactKind` + `ArtifactRef`；缺数据用 `None`/空列表，**不许编造**
（`validate()` 已实现，一次报全不抛异常）。

### 3.2 ArtifactKind（产物类型，单一真源）

`contracts.ArtifactKind` 收录 20+ 种（P2-A 补齐）：`SPEC/BASELINE_RECEIPT/ROOFLINE_SNAPSHOT/PMC/ISA/TRACE/
ATT/STACK/DESIGN/CALIB/ROUTE_DECISION/PLAN/IMPL_CODE/BUILD/ISA_SIDECAR/RECEIPTS/BENCH/ABLATION/
DIAGNOSIS/CLOSED_LOOP/VERDICT` 等；新增枚举只加不改，历史 Blackboard JSON 仍可读，工具产出与 `ToolSpec.collects` 一一对应。

### 3.3 TaskSpec（P5-A 实现字段；替代 v1 StageSpec）

| 字段 | 类型 | 语义 | 由谁写 |
|---|---|---|---|
| `task_type` | `TaskType`（12 值 str Enum） | 规范动作名，顺序 = `nextstep.TASK_TYPES`（测试锁） | task.py |
| `phase` | `Phase`（7 值） | 仅展示/报表 | task.py |
| `purpose` | `str` | 一句话可判定目标 | task.py |
| `upstream` | `tuple[ArtifactKind, ...]` | 缺了不许做（`evidence` 校验） | task.py |
| `downstream` | `tuple[ArtifactKind, ...]` | 做完必须产出 | task.py |
| `tools` | `tuple[ToolBinding, ...]` | 工具 id + 必须产出的 artifact + required? | task.py |
| `gate` | `str` | 出口门 id（**过渡期用 `sN_*`**，P5-C 改 task gate） | task.py |
| `hook_gates` | `tuple[str, ...]` | 真 hook 门名（映射 `hooks/ops_gate.py`） | task.py |
| `command` | `str` | 命令模板（变量由调用方渲染） | task.py |
| `executor` | `Executor`（auto/agent/mcp） | 派发方式默认值 | task.py |
| `fallback` | `contracts.Fallback` | `retry_max / mark_refuted / stop` | task.py |
| `retryable` | `bool` | 是否可重试（默认 True） | task.py |
| `instrument` | `Instrument \| None` | **loader 注入**，task.py 不得手写 | loader |
| `prompt_addendum` | `str \| None` | **loader 注入**=`prompts/tasks/<task>.md` | loader |

`ToolBinding(tool, collects: ArtifactKind | None, required=True)`：`collects` 必须等于
`tools/registry.py::ToolSpec.collects`；registry 里 `collects="none"` 的工具映射为 `None`。

### 3.4 Instrument（front-matter 五字段，loader 从 `prompts/tasks/<task>.md` 解析）

```python
@dataclass(frozen=True)
class Instrument:
    objective: str          # 一句话、单行、≤120 字、可判定
    steps: tuple[str, ...]  # 3–6 条，含命令/工具调用顺序
    acceptance: tuple[str, ...]  # 对应 downstream + gate，写成可检查项
    prohibited: tuple[str, ...]  # 至少覆盖绕门/造假/跳过 gate
    output_contract: str    # artifact/记录字段/报告 JSON
```

写作规范：`objective` 可判定（「产出 X 使 gate Y 通过」不是「优化性能」）；`steps` 3–6 条；`prohibited` 至少覆盖
绕门/改证据/造假数字/跳过 gate/GPU 争用窗口 claim；正文是给 agent 的动作指南（示例/反模式），不进 ≤100 行预算。

### 3.5 ToolSpec（工具定义，仍为单一真源）

`Plugins/ops/tools/registry.py` 定义 **20 个 ToolSpec**（与 v2 §6.2 一致）：`id / mcp_name / tasks /
collects / freshness / cost / prompt / owner_gate`。`tasks` 字段**替代 v1 的 stages**——工具挂动作，不挂阶段；
`owner_gate` 声明产物被哪个门消费（空 = 未绑定，P4 范围）。

### 3.6 GateProblem / GateResult / Decision

```python
# pipeline/decision.py（P5-B）；pipeline/contracts.py 有同名 GateResult（main）
@dataclass(frozen=True)
class GateProblem:                    # 内部 7 字段；对外 blocked[] JSON 五字段（§8.3）
    rule_id: str                      # "gate.perf_evidence.pmc"
    severity: str = "block"           # block / warn
    message: str = ""
    threshold: str = ""               # 判据原文
    current: str = ""                 # 当前值/缺项
    how_to_satisfy: str = ""          # 可执行补齐动作（不是「缺证据」空话）
    retryable: bool = True

@dataclass(frozen=True)
class Decision:
    task: Task
    blocked: tuple[GateProblem, ...] = ()
    reasons: tuple[str, ...] = ()     # 必填、单行
    command: str = ""                 # blocked 时必须为空
    retry_hint: str = ""
    # to_json(): task/task_type/phase/action_kind/actionable/blocked/reasons/command/retry_hint
```

`GateResult(ok, problems, back_edge)` 仍保留在 `contracts.py`（v1 兼容）；P4-C 接线后由 `decision.GateProblem`
统一。`next --json` / `status --json` 顶层 `blocked[]` 即上述五字段列表（外加 `retry_hint` 由入口统一补）。

### 3.7 loader 行为（`pipeline/task_registry.py`，P5-A）

```
load_all(tasks_root, prompts_root)
  1) 目录覆盖：tasks/<12 个 TaskType>/ 必须齐全；未知目录/孤儿 prompt → 报错
  2) 目录内容：每个 task 目录只允许 task.py（prompt 正文按职责放 prompts/tasks/）
  3) import task.py（importlib，按路径 sha1 命名；失败清理 sys.modules）→ 取 SPEC
  4) SPEC 必须是 TaskSpec 且 task_type 与目录名一致；顶层只允许 docstring/import/sys.path 引导/SPEC
  5) 读 prompts/tasks/<task>.md：YAML front-matter 五字段齐全非空、无多余字段；正文非空
  6) 禁止词（2>/dev/null、OPS_GATE_PERF_EVIDENCE=off）直接拒
  7) 注入 instrument + prompt_addendum；全量 validate()（枚举/ArtifactKind/工具/gate/hook/executor/fallback）
  8) 任何问题**一次性汇总**抛 TaskRegistryError（不静默、不部分加载）；成功则缓存
```

`TASKS: dict[TaskType, TaskSpec]` 在 import 时加载；`spec_for/phase_for/task_for_phase/prompt_key` 为查询入口；
`clear_cache()` 重置。同一 `(tasks_root, prompts_root)` 的第二次 `load_all()` 返回同一对象。

## 4. 状态流：签名 → 决策表 → 迁移

### 4.1 StateSignature（决策表唯一输入，11 个布尔）

`has_spec / has_baseline / has_roofline / has_pending_candidates / has_impl / has_isa / has_records /
has_verdict / has_champion / blocked / stopped`（判据见 `P5-DECISION-TABLE.md` §1）。
三个刻意「已满足或不需要」的语义：`has_isa`（候选未声明 `isa_expect` 视为不需要）、
`has_pending_candidates` 代理 `ROUTE_DECISION/PLAN/DESIGN`（PLAN 由 implement 现场产出）、
`has_roofline` 代理 PMC/TRACE/ISA 原始证据（画像即可推进）。

### 4.2 决策表（13 行，实现：`decision._route`）

| # | 条件（signature） | Decision.task | phase | 说明 |
|---|---|---|---|---|
| 0 | `stopped` | `deliver` | sediment | stop 最优先：交付当前最好+报告未达标；跳过 upstream 校验 |
| — | `blocked` | 不换 task | — | 给目标 task 挂 `GateProblem`；`command=""` |
| 1 | `¬has_spec` | `card` | intake | 先建/补卡面契约与基线 |
| 2 | `¬has_roofline` | `analyze` | profile | 有卡面先做画像 |
| 3 | `¬pending ∧ ¬impl ∧ ¬records` | `direction` | route | 还没开工 ⇒ 先登记方向/候选 |
| 4 | `¬has_impl` | `implement` | implement | 有候选先落实现（plan+代码） |
| 5 | `¬has_isa` | `isa` | implement | 实现声明了 ISA 期望但缺对账证据 |
| 6 | `¬has_records` | `ab_test` | verify | 有实现先用引擎口径测量 |
| 7 | `¬has_verdict` | `ablate`（冠军已定）/ `paired`（未定） | verify | 有记录没裁决 |
| 8 | `¬has_champion` | `claim` | sediment | 有裁决没冠军 ⇒ claim 审计 |
| 9 | `¬has_baseline` | `promote` | sediment | 冠军已定但 base 未写回 |
| 10 | `has_pending_candidates` | `deliver` | sediment | 冠军+base 就绪且仍有候选 ⇒ 交付当前最好 |
| 11 | 其余 | `sediment` | sediment | 冠军已晋升、候选耗尽 ⇒ 沉淀知识 |

### 4.3 与 v2 设计 §4.2 的差异（实现决策记录）

| v2 条文 | v2.1 实现 | 原因 |
|---|---|---|
| 行 5 在 implement 之前 | 加 `∧ ¬has_impl ∧ ¬has_records` | 否则「已实现/有记录」被 direction 截胡，后续链不可达 |
| 行 9 按噪声/归因选 | 冠军已定 → `ablate`；未定 → `paired` | 11 个布尔里无噪声信号，用确定性二分保证唯一路由 |
| 行 11 `claim PASS ∧ base 未更新` | `¬has_baseline → promote` | claim PASS/base 未更新不是签名字段，用 `has_champion`/`has_baseline` 代理 |
| 行 12 `deliver → sediment` 一行 | 有 pending 候选 → `deliver`；否则 `sediment` | 一行两动作不是唯一路由；按 pending 二分保证 12 类全覆盖 |
| 附录 A implement upstream=`ROUTE_DECISION,PLAN` | 折算成 `has_pending_candidates` | PLAN 由 implement 现场生成 |
| nextstep 的 `fix` 异常分支 | 不在 12 类 task 内 | 预检可修问题属于 `GateProblem`，由 `Decision.blocked` 表达 |
| 「blocked 只挂问题不换 task」 | 同左；另加 6 条硬矛盾（roofline⇒spec 等） | 语义上不可能同时成立才算 blocked |

### 4.4 不变量（穷举/定向测试锁定）

1. **stop 最优先**：任何 `stopped` 合法组合 → `deliver`、`blocked=()`、`actionable=true`。
2. **blocked 优先且不换 task**：`Decision.blocked` 非空时 `command=""`、`action_kind="blocked"`，task 与「去掉 blocked 的同签名」一致。
3. **缺 upstream 必 blocked**：每条问题都有 `rule_id`（`upstream.<predicate>`）与 `how_to_satisfy`。
4. **唯一 + 幂等 + 纯函数**：2^11=2048 → **252 个语义合法组合**，每组合恰好一个 task、连续两次调用逐字段相等；
   12 类 task 全覆盖；`decision.py` AST 静态检查禁止 `import engine/os/subprocess`、禁止 `print/open/exec/eval`。
   覆盖统计：252 组合中 stopped 84（全 → deliver）、blocked 88（84 显式 + 4 upstream 缺口）。

> P5-B 真实卡对账（moe/flash/silu × task_type/blocked 两维 = 6 条）：**5 match / 1 explained**
> （silu 的 nextstep 给 `fix`，v2 12 类 task 没有 fix；该问题在 v2 由 GateProblem 表达）。

## 5. Prompt / Instrument 体系（P5-C 实现）

### 5.1 四层组装（每轮 prompt）

| 段 | 内容 | 来源 | 行数上限 | 生成方式 |
|---|---|---|---|---|
| 0 | 标题（task/phase/prompt_key） | Blackboard + TaskSpec | 1 | `render_prompt` 生成 |
| 1 | 全局硬规则 | `Plugins/ops/prompts/global.md` | 20 | 读文件（`global_path` 可覆盖） |
| 2 | 状态模板 | `prompts/states/<prompt_key>.md` | 40 | 读文件（5 份之一） |
| 3 | 本步任务 instrument | `TaskSpec.instrument`（P5-A loader 注入） | 12 | 五字段压成单行项 |
| 4 | 自动任务卡 | Blackboard × TaskSpec | 40 | `render_task_card(bb, task_spec)` |
| — | **合计** | — | **100** | `render_prompt` 组装 + 按优先级裁剪 |

裁剪规则（`render._assemble`）：超 100 行先裁状态模板（先删重复纪律），再裁 instrument 尾部，留
`…（按 ≤100 行预算截断）` 标记；全局硬规则与任务卡**永不裁**；单文件本身超上限由 `_load_prompt_file`
截断留标记（写作债，测试盯文件行数）。

### 5.2 行数预算实测（12 个 task 全量、mock Blackboard）

| 项 | 实测 | 上限 |
|---|---|---|
| 整轮 prompt | **54–58 行** | 100 |
| 自动任务卡 | **9–11 行** | 40 |
| 状态模板 | 18–19 行 | 40 |
| `global.md` | 10 行 | 20 |

余量约 40 行，后续补 instrument 文本不会顶爆预算。

### 5.3 自动任务卡字段（8 项，`render_task_card`）

`### 本步任务：<task>（phase=<phase>）` / `目标：`（purpose）/ `上游：`+`上游缺口：`（逐条
`rule_id=upstream.<kind>.missing` + `how_to_satisfy`，用 `TaskSpec.tools` 的 collects 对齐工具）/ `下游（完成判据）：` /
`工具（required/optional）：` / `gate：`（gate+hook_gates）/ `gate 阈值：`（只展示 `Decision.blocked` 前 3 条，
不发明阈值）/ `命令：`（唯一来自 `TaskSpec.command`）/ `重试：`（`retry_hint` 优先，否则 `retryable`+`fallback`）。
命令占位符只替换已知变量，未知原样保留（不猜）。

### 5.4 禁止词（教 agent 绕门/造假）

`render.FORBIDDEN_TOKENS` 与测试双向锁定，出现在 global/states 文件或渲染结果即失败：

```
2>/dev/null   OPS_GATE_PERF_EVIDENCE=off   绕门/绕过门/绕过 gate/跳过 gate/忽略门禁
```

写作替代：用「门禁不可规避」「报告 rule_id / how_to_satisfy」「不得跳过 gate 判据」等正向措辞。

### 5.5 实现与测试

- 模块：`pipeline/render.py`（529 行），公开 `render_prompt / render_task_card / prompt_key`；`prompt_key` 判定
  **只在 `task_registry`**（render 委托不复制优先级表）。资源：`prompts/global.md`（10 行）+ `prompts/states/*`（18–19 行/份）
  + `prompts/tasks/<12>.md`（45 行/份占位）。测试：`tests/test_render_task_card.py` **73 passed**（60 参数化 + 预算/禁止词/快照/纯度）。
- 旧路径 `prompts/stages/*.md` 仅 v1 兼容（`stage_prompt.py` 运行时仍用），合入后归档；新路径固定 `prompts/states/`。

## 6. Executor（P5-E 实现）

### 6.1 公开 API（纯函数、不执行）

```python
from pipeline.executor import plan_execution, record_result, Executor
plan   = plan_execution(bb, task_spec, renderer=None, tasks=None, tools=None)  # validate→render→dispatch 契约
result = record_result(plan, artifacts)                                       # downstream 齐全判定
runner = Executor(renderer=render_task_card); runner.plan(bb, spec); runner.record(plan, artifacts)
```

`ExecutionPlan`（`to_json()` 固定字段，`policy_id="P5-E/executor-v0"`）：`kind / task_type / phase / gate / hook_gates /
prompt / command / tool / expected_downstream / blocked / notes / retryable / executable(=not blocked)`。`ExecutionResult`：
`kind / ok / produced / missing / unexpected / blocked / notes`，`ok = plan.blocked 为空 and missing 为空`；空 path 不算产出。

### 6.2 三种模式边界

| | `agent` | `mcp` | `auto` |
|---|---|---|---|
| 谁执行 | agent（LLM） | 调用方 / MCP client | 引擎 / 调用方子进程 |
| 输入 | instrument + command（+ 可选 prompt_addendum） | `tools: tuple[ToolBinding]` | `command` 模板 |
| plan 填 | `prompt`（renderer 优先）+ command + note | `tool{id,mcp_name,args}` + note | `command` + note |
| 不做什么 | 不替 agent 改文件/跑命令 | 不 import MCP client、不调用工具 | 不 import subprocess、不起子进程 |
| blocked rule_id | `executor.agent.no_prompt` | `executor.mcp.no_tool` | `executor.auto.no_command` |
| 典型 task | direction / implement | isa / sediment | card/analyze/ab_test/ablate/paired/claim/promote/deliver |

mcp 的 `command` 必须为空（`isa.command="MCP ..."` 是给人读的说明，避免被当子进程命令执行）；auto 只给模板不执行
（占位原样保留并在 notes 列 `unfilled_placeholders`）；agent 的 prompt 来源分层（renderer → 任务卡；未注入 → instrument
五段 + command 降级；都没有 → blocked）。

### 6.3 边界与未做

- executor **不选 task**（decision 职责）、**不判新鲜度/sha/gate 阈值**（真 gate 职责）、**不写盘**；`record_result` 只判
  downstream 齐全，写账本/收据仍归 loop/persist。未知 executor 值抛 `ExecutorError`（fail-closed，绝不静默兜底）。
- 未做：真正 dispatch（agent prompt 注入 / MCP 调用 / 子进程执行）→ 运行时接线（§11）。测试：`tests/test_executor.py`
  36 条用例（纯函数、无 I/O、AST 静态护栏、三模式、默认派发、JSON 往返）。

## 7. 模块与目录（最终结构）

```
Plugins/ops/
  pipeline/                              # 状态/路由/渲染/执行契约（纯新增，不进 CLI）
    {contracts,blackboard,task_registry,decision,render,executor}.py      # 最终六模块（契约/State/loader/路由/渲染/执行）
                                         # [main] contracts/blackboard/stop_policy/shadow（P2-A 现状）；[分支] 右四模块
    stop_policy.py  shadow.py            # [main] P1-A 判停单源 / P1-B 只读影子
    stage_registry.py  scheduler.py      # [main→待删] v1 stage 影子（P5-C 删除）
  tasks/                                 # [分支 P5-A] 机器契约，只声明
    README.md                            # 12 行索引（task × phase × upstream/downstream × gate × tools）
    card/  analyze/  direction/  implement/  ab_test/  ablate/  isa/  paired/  claim/  promote/  deliver/  sediment/
                                         # 每目录一个 task.py = TaskSpec(...)，无函数/类/I-O/副作用
  prompts/                               # [main 仅 stages/；新目录在分支]
    global.md  states/{no_candidate,has_candidate,has_champion,blocked,stop}.md   # [分支 P5-C] 10 行 + 5 份
    tasks/<12>.md                        # [分支 P5-A] front-matter=Instrument + 动作指南
    stages/*.md                          # [main 遗留 v1] 待归档
  tools/registry.py                      # [main] 20 个 ToolSpec（tasks 字段，替代 stages）
  hooks/ops_gate.py                      # [main] 14 道门；P4-B/C 改文案/rule_id 在分支
  instrument/, skills/, state/           # 既有
  engine/                                # [main] P3 拆分后（54 顶层 py）
    loop.py（559 行，门面）+ loop_*.py（actions/base/gates/impl/ledger/output/promote/run_eval/run_final/
      run_gates/run_measure/views 等 13 个）；persist.py（124 行）+ persist/（9 文件，12 个 write step）
    nextstep.py（766 行）+ plan/（15 文件：actions/common/context/decisions/preflight/roofline/route/state/tasks/text 等）
    其余：attribution/ablate/caliber/constants/contract/deliverable/escalation/floor/guard/judge/ledger/opt_matrix/
      orchestrator/paired/perf_evidence/perf_targets/prompt/receipts/signals/stage_prompt/strategy*/task_split/
      tool_evidence/toolbox/yaml_edit 等
scripts/  design_metrics.py             # [分支 P5-D @c43f2ee] attempt telemetry/验收指标（1216 行）；其余既有脚本
docs/design/  updates/handoff/           # 本文 + P5-*.md + BLACKBOARD-SCHEMA/GATES-LAYERING + P4-*-NOTES 等
```

**删除清单（P5-C，未做）**：`pipeline/stage_registry.py`、`pipeline/scheduler.py` 的 stage 逻辑、
`StageId`/`StageSpec` 契约（`Phase` 保留为展示枚举）、`prompts/stages/*.md` 归档、`engine/stage_prompt.py` 降级为兼容层。

## 8. P4 门禁语义（分支待合）

### 8.1 P4-A：脏采样熔断 + base_trust（`wip/p4-dirty-base @3f3464c`）

- **根因**：旧 `_base_health` 用「同 shape 全部记录最快 base（常是冠军）」当可信基准 + `must_beat`；弱 base 永远落不进
  冠军 3% ⇒ 每轮判「脏窗口 ⇒ INCONCLUSIVE」，而冠军又不许当 base ⇒ **无解死锁**（attempt-64）。
- **新判定 `INCONCLUSIVE_DIRTY`**：`contended`（`ab.preflight.idle=False` / `ab.contended=True` /
  `window.contention=dirty` / 测量前后 HCU 采样 > `caliber.CONTENTION_PCT`=20%）、`base_drift`（与**自己**近期
  中位数比 >3%）、`base_noisy`（无历史时同轮 `base_mad/median` >5%）。
- **新基准 `base_trust()`**：该 base 自己同 variant/shape/口径的近 8 条历史中位数；无历史才用同轮方差；
  都没有 fail-open（不误伤首轮/新 base）。`must_beat` 不再作硬熔断，只作诊断。
- **后果**：脏记录 `needs_remeasure=True / dirty_kind / retry_hint / claimable=False`；不消耗方向 refute、不写 best、
  不撤已有 claimable bench_std；弱但稳定的 base 校准可产出 `CALIBRATION_ONLY`（P1-C 白名单内可 claim）。证据：
  `loop_run_eval.py` 新增段；`tests/test_dirty_base.py` **13 passed**；特征快照 39 passed（对外输出未变）。

### 8.2 P4-B：purpose 白名单封后门（`wip/p4-purpose @8ed83ec`）

唯一判据源 `engine/purpose_policy.py`（377 行）；purpose 从「agent 随手写的元数据」变成受 schema 约束、
只在语言/层级两轴放行的豁免声明：

| purpose | 语义 | 语言/层级门 | claim/promote/冠军 | 方向 refute | bench_std 可 claim |
|---|---|---|---|---|---|
| 缺省 / `performance` / `normal` | 正常优化候选 | 正常拦 | ✅ | ✅ | ✅ |
| `ablation` | 消融对照（产出 attribution） | 豁免 | ❌ | ❌ | ❌（文件保留审计、shapes 清空） |
| `calibration` | 校准复测/认证（不声称收益） | 豁免 | ❌ | ❌ | ❌（同上） |
| 其它值 | **schema 错误** | 加载期 `SystemExit` | — | — | — |

越权阻断点：`card.py` 加载期校验+自动 `exempt_reason`；`loop_ledger` 唯一写入口标注 purpose 并归一判定
（ablation→`ABLATION_ONLY`，calibration 的 ACCEPTED*→`CALIBRATION_ONLY`）；`loop_gates.claim_gate` /
`loop_actions.cmd_claim/report/verify/direction-refuted` / `loop_base.promote_base` / `loop_promote.cmd_promote` 全部硬拒；
`deliverable.finalize_bench_std()` 按 purpose 撤下（全撤时保留文件供审计）；`nextstep.plan_next()` 后置 guard 不推荐
豁免件实现/claim/promote；`perf_evidence` 删除 off 宣传文案；`hooks/ops_gate.py` 的 off 开关仅 pytest 生效（arm 内 WARN）。测试 **62 passed**。

### 8.3 P4-C：阻塞五字段 + 反门禁考古（`wip/p4-next-explain @b9c0798`）

- **JSON 契约**：`next --json` / `status --json` 顶层 `blocked[]`，每条**恰好五字段（顺序即契约）**：

```json
{"rule_id": "gate.perf_evidence.pmc",
 "threshold": "direction 要求的 PMC 证据必须存在且新鲜（指纹对得上源码）",
 "current": "卡里没有任何 PMC 记录",
 "how_to_satisfy": "调 MCP `pmc_counters` 真采（落 runs/pmc/<ts>.json）",
 "retry_hint": "采完直接重跑同一条 `loop.py run`"}
```

- 规则目录单一来源 `engine/plan/blocked.py::RULES`（50+ 条：`gate.*`/`task.*`/`analyze.*`/`champ.*`/`perf.*`/`env.*`/
  `budget.*`/`stage.*`），未知 rule_id 也有非空兜底；`next`/`status` 人读输出印「阻塞（报告 rule_id，不要读 engine/
  源码、不要绕门）」+ 每条阈值/当前/满足/重试（最多 4 条）。
- **反「门禁考古」WARN**：`hooks/ops_gate.py` 检测同一 attempt 连续读 `escalation/perf_targets/opt_matrix/
  loop_run_*`，第 3 次触发**一次性 WARN + 引导**（不拦）；所有门拒绝文案统一 `[rule_id]` + 满足方式。
- 测试：`test_p4c_blocked.py` 19 passed、`test_p4c_archaeology.py`+`test_p4c_prompt_rules.py` 15 passed；char 快照
  重生成 11 条（其余 18 条逐字节未变）。**待补**：`loop_gates.py`/`loop_run_gates.py` 的 run 期拒绝文案尚无 `[rule_id]`
  前缀（属 P4-A/B 写权，合并时统一引用 `plan.blocked.RULES`）。

### 8.4 门分层（设计已完成，实施未做）

`docs/design/GATES-LAYERING.md`：`safety`（写权/预算/契约/伪造卡，常开）/ `task`（每 task 的
upstream/downstream/gate，TaskSpec 数据驱动）/ `evidence`（PMC/ISA/TRACE 新鲜度 + isa_expect，归
analyze/implement/ab_test）。现状：14 道门集中 `hooks/ops_gate.py`，分层只是 shim 设计。

## 9. 实现状态矩阵（2026-12-06 11:0x，main=`41ca65b`）

状态口径：**已完成（main）** / **分支待合**（代码+测试在该分支，未合 main） / **未做** / **待验证（attempt-66）**；
P5-A/B/C 为容器内本地分支（未推 origin），P4 三轨与 P5-D/E 已推 origin 分支。

| # | 块 | 状态 | 分支 / commit | 证据（实现 / 测试） | 备注 |
|---|---|---|---|---|---|
| 1 | TaskSpec（12 条声明） | 分支待合 | `wip/p5-task-model @80321b4`（本地） | `tasks/<12>/task.py` + `prompts/tasks/<12>.md`；test_task_registry 43 用例 | 契约与 prompt 按职责分目录；task.py 只声明 |
| 2 | loader（task_registry） | 分支待合 | 同上 | `pipeline/task_registry.py`（897 行）；严格失败 10 负例 + 幂等缓存 | `TASKS` import 即加载；注入 instrument/prompt_addendum |
| 3 | decision（唯一路由） | 分支待合 | `wip/p5-decision @6143ad5`（本地） | `pipeline/decision.py`（1114 行）；**19 passed**；252 组合穷举 | 真实卡对账 5 match / 1 explained |
| 4 | render（prompt+任务卡） | 分支待合 | `wip/p5-prompts @a23474d`（本地，base=P5-A） | `pipeline/render.py`（529 行）+ global/states；**73 passed**；实测 54–58 / 9–11 行 | 依赖 P5-A 注入的 instrument；先合 P5-A |
| 5 | executor（三模式） | 分支待合 | `origin/wip/p5-executor @ec5f841` | `pipeline/executor.py`（1024 行）；test_executor 36 用例 | 纯契约，不执行、不 import 未合模块 |
| 6 | P4 门禁（A/B/C） | 分支待合 | A `origin/wip/p4-dirty-base @3f3464c`<br>B `origin/wip/p4-purpose @8ed83ec`<br>C `origin/wip/p4-next-explain @b9c0798` | A 13 passed；B 62 passed；C 19+15 passed、char 重生成 11 条 | 三轨同 base；P4-B/C 同文件不同区域可叠加合 |
| 7 | StopPolicy（判停单源） | 已完成（main） | `main @41ca65b`（P1-A） | `pipeline/stop_policy.py`（792 行）；`SHADOW_MODE=True`、`THRESHOLDS` 单源 | 仅影子计算，未接 4 处旧判停 |
| 8 | Blackboard（State） | 已完成（main） | `main @41ca65b`（P0-D/P1-B/P2-A） | `pipeline/blackboard.py`（1888 行）+ `shadow.py`（2038 行）；影子 diff 0 冲突 | 仍有 `stage`/`stage_spec` 遗留；运行时未接 |
| 9 | gates（14 道门） | 已完成（main）/ 分层未实施 | `main @41ca65b` + P4-B/C 分支 | `hooks/ops_gate.py` 14 道门；`GATES-LAYERING.md` 设计 | P4-B/C 分支改文案/rule_id；run 期前缀待补 |

**矩阵外（顶层依赖，单独跟踪）**：

| 项 | 状态 | 说明 |
|---|---|---|
| P5-D `scripts/design_metrics.py` + `DESIGN-METRICS.md` | 分支待合 | `origin/wip/design-metrics @c43f2ee`；20 passed；attempt-64/65 基线已算 |
| 运行时接线（loop/nextstep 消费 decision/render/executor） | **未做** | §11；接线前 v2 只是影子/纯新增代码 |
| stage 影子删除（stage_registry/scheduler/stages 模板） | **未做** | P5-C 收尾步骤；删前保留 `wip/p3-integration` |
| attempt-66 真臂验收 | **待验证** | 前置：8 个分支合入 + 接线 + 全量绿 + GPU 干净窗口（§10） |

## 10. P5 验收指标与 attempt-66

### 10.1 七项验收阈值（`scripts/design_metrics.py::ACCEPTANCE_THRESHOLDS`，单一来源）

| # | 指标 | 阈值 | 口径 |
|---|---|---|---|
| 1 | `engine_read_ratio` | 相对基线**下降 ≥30%** | 命中 `engine/` 源码的调用数 / 总工具调用（Bash 读多标签；`loop.py run` 不算读） |
| 2 | `archaeology_thoughts.total_hits` | 相对基线**下降 ≥50%** | thinking 命中 `escalation/perf_targets/opt_matrix/loop_run` 的次数 |
| 3 | `time_to_first_run_s` | 相对基线**不恶化 >20%** | 首个 `loop.py run` 相对 t0（缺失回退首个卡内代码写） |
| 4 | `blocked_resolution.rule_id_coverage` | **≥0.90**（绝对） | 门拒绝带显式 `rule_id` 的占比（v2 门分层） |
| 5 | `records_claimable.claimable_all` | **必须 true** | accuracy.ok + bench_std claimable + 全部形状可 claim + records_claimable>0 |
| 6 | `records_claimable.records` | **≥1** | 不空转；数量随策略变，不比绝对值 |
| 7 | `extras.run_calls` | **≥1** | 闭环真的跑过 |

判定：`drop_pct`/`max_rise_pct` 相对基线；`min`/`must_true` 绝对；基线缺数据 → `N/A`；
候选 attempt<66 → `BASELINE-INFO`（仅参考）；v2 候选有 FAIL → `FAIL`；全 PASS 但有 N/A → `INCOMPLETE`。

### 10.2 实测基线（attempt-64/65，只读 transcript+产物）

| 指标 | attempt-64（优化轮，v2 前） | attempt-65（P3 后，校准轮） |
|---|---|---|
| 工具调用 | 90 | 85 |
| `engine_read_ratio` | **0.10**（9/90） | **0.1765**（15/85）→ P3 拆分后读源码占比反升，正是 v2 要修的断点 |
| `time_to_first_run_s` | 274.4 | 68.7（策略差异，不做效果结论） |
| `blocked_resolution` | 9（rule_id 覆盖 0） | 3（覆盖 0） |
| records / claimable | 14 / 4 | 4 / 2 |
| `archaeology_thoughts.total_hits` | **40**（thinking 32.6%） | 6（21.4%，校准轮不可比） |
| `claimable_all` | true（accuracy cos 0.999994） | true |

> 注意：**不要跨策略比**。64 是优化轮、65 是校准轮；64→65 只作基线参考，v2 效果必须看 attempt-66（优化轮：有真实代码写）。

### 10.3 attempt-66 验收流程

1. **前置**：§11 合并顺序完成 + 运行时接线 + 全量 pytest 0 红 + char 快照逐字节 + GPU 干净窗口（8 卡 HCU≈0）。
2. 起 attempt-66（命令/预算同 attempt-65，`OPB_GUARD_FIX=1`；起跑前确认无残留 arm/transcript）。
3. `python3 -I scripts/design_metrics.py --attempt attempt-66 --compare baseline attempt-65 --json out.json --markdown out.md`
   （官方基线）；同日再跑 `--compare baseline attempt-64`（动机对照）；两份 MD 贴进 attempt-66 报告 / `docs/design/`。
4. 按 §10.1 判 PASS/FAIL；任一硬阈值 FAIL ⇒ 先看 `rule_id_coverage` 与 `tool_usage_by_task.by_command` 定位是哪层
   设计没落地，再决定改设计或加指标。**通过判据**：§10.1 全 PASS（无 FAIL/INCOMPLETE）+ 真臂无回归 + 门行为正确。

## 11. 合并顺序、运行时接线与回滚

**合并顺序（建议）**：① P4-A → P4-B → P4-C（同 base；B/C 在 `nextstep.py`/`ops_gate.py` 同文件不同区域按行合，B 优先保白名单）；
② P5-A → P5-B → P5-C → P5-E（P5-C 基于 P5-A head `80321b4` 必须 A 先合；E 已避免 import 未合模块，最后合）；
③ P5-D（design_metrics + DESIGN-METRICS）独立，可先合（只读脚本，零运行时风险）。

**运行时接线（P5 收尾，未做）**：

| 接线点 | 现在 | 目标 |
|---|---|---|
| `engine/nextstep.py::plan_next` | 自产 12 类 task 判定 | 调 `decision.next_task(bb)`；`blocked[]` 透传 `plan/blocked.py` 五字段 |
| `engine/stage_prompt.py` / prompt 注入 | v1 `prompts/stages/*` + 手拼数字 | 调 `render.render_prompt(bb, spec)`（`OPS_BB=1` 开关灰度） |
| run/dispatch 路径 | loop 直接执行 | `executor.plan_execution()` → 按不可执行/可执行分流 → `record_result()` 校验 downstream（**不改变真正执行**） |
| 4 处判停 | escalation/perf_targets/ops_stop/harness budget | `stop_policy.decide()` 单源（P1-A 影子对账已 0 冲突） |
| Blackboard | 仍有 `stage`/`stage_spec` | 删字段、删 `stage_registry`/`scheduler`；`TaskSpec.gate` 从 `sN_*` 改 task gate |

**回滚**：P5 全部纯新增/影子，未合即回滚；接线期用 `OPS_BB=0` 回旧渲染、`OPS_GATE_LAYER` 回旧门消息；删 stage 前保留
`wip/p3-integration` 分支与 tag；任何一步全量红即 `git revert`。

**施工红线**：① 不绕门（purpose/证据门 off 后门已封）；② 不读 engine 源码推断规则，被阻报告 `rule_id`；③ 不改卡外文件、
不手写 bench_std；④ 每步显式路径提交 + char/全量/真臂三级验证。

## 12. 现状快照（2026-12-06 11:0x）

- **main=`41ca65b`**：P0 口径冻结/ToolRegistry 单源/体积清理（19 commits）；P1 StopPolicy+Blackboard 影子（13 commits）；
  P2 字段/枚举补齐、fail-closed 10/10、模型常量化；P3 persist 2888→124、loop 7257→559、nextstep 5225→766
  （engine 54 顶层 py + persist/9 + plan/15）；char 29 passed；attempt-65 通过 P3 回归（无回退）。
- **P4 三轨 / P5 五轨**：均已提交各自分支（§9）、CPU 测试全绿、纯新增/影子、**未合 main**。
- **attempt-64**（优化轮）：accuracy.ok、bench_std claimable；暴露门禁三类问题（脏分母死锁、purpose 后门、不可解释）。
- **attempt-65**（P3 后校准轮）：accuracy.ok、bench_std 2/2 claimable、persist 对账 ok、门误拦 0；`status=no_progress` 属策略预期。
- **attempt-66**：未跑；待 8 分支合入 + 接线后在干净 GPU 窗口验收（§10）。
- **测试基线**：全量约 1700 collected / 9 skipped；干净 clone 另有 8–10 条环境红（缺未跟踪 `runs/`、hook 装配源路径、`._*` 假象），main `41ca65b` 同样复现、**非代码回归**。

## 13. 文档索引（配套设计）

| 文档 | 内容 | 位置 / 状态 |
|---|---|---|
| `P5-TASK-MODEL.md` | P5-A TaskSpec/Instrument/loader 设计与验收 | `wip/p5-task-model`（271 行） |
| `P5-DECISION-TABLE.md` | P5-B 签名/13 行决策表/252 穷举/对账 | `wip/p5-decision`（227 行） |
| `P5-PROMPT-SYSTEM.md` | P5-C global+5 states+任务卡/预算/禁止词 | `wip/p5-prompts`（172 行） |
| `P5-EXECUTOR.md` | P5-E ExecutionPlan/三模式/边界 | `origin/wip/p5-executor`（219 行） |
| `DESIGN-METRICS.md` | P5-D 七指标/基线/attempt-66 阈值 | `origin/wip/design-metrics`（288 行） |
| `P5-TASK-PROMPTS.md` | 12 task 的 instrument/command 草案（v2 配套） | `main @41ca65b`（163 行） |
| `BLACKBOARD-SCHEMA.md` | Blackboard 字段/JSON schema（P2 冻结） | `main`（496 行） |
| `GATES-LAYERING.md` | 门分三层映射/迁移顺序（shim 设计） | `main`（130 行） |
| `updates/handoff/P4-{A,B,C}-NOTES.md` / `ATTEMPT-64-GATE-ANALYSIS.md` | P4 根因/改动/测试/回滚；attempt-64 时间线/后门/矛盾 | 各自分支 |
| `docs/CODE_MAP.md` | 模块地图（生成） | `main` / P4-B 分支重生成 |

## 附录 A：12 TaskSpec 全表（契约摘要）

> `gate` 为**过渡映射**（业主裁决 Q2：暂用现有 `s0..s6` stage gate，P5-C 改名 task gate）；
> `executor` 为默认派发方式（P5-E 消费）。完整值见 `tasks/<task>/task.py` 与 `P5-TASK-MODEL.md` §6。

| # | task | phase（展示） | executor | upstream | downstream | tools |
|---|---|---|---|---|---|---|
| 1 | `card` | intake | auto | spec | spec, baseline_receipt | card_doctor, measure_mode, check_expect |
| 2 | `analyze` | profile | auto | spec | roofline_snapshot, pmc, trace, isa | kernel_trace, pmc_counters, isa_probe |
| 3 | `direction` | route | agent | roofline_snapshot, pmc | design, route_decision | explore, design_space, method_options |
| 4 | `implement` | implement | agent | route_decision, plan | impl_code, build, isa_sidecar | derive_hip_plan, isa_probe, ablate(可选) |
| 5 | `ab_test` | verify | auto | impl_code, plan | receipts, bench, verdict | compare_bench, measure_mode, kernel_trace |
| 6 | `ablate` | verify | auto | receipts, impl_code | ablation | ablate, att_trace |
| 7 | `isa` | implement | mcp | impl_code, build | isa, isa_sidecar | isa_probe |
| 8 | `paired` | verify | auto | receipts | verdict | compare_bench, pmc_counters |
| 9 | `claim` | sediment | auto | receipts, verdict | verdict（TODO） | check_closed_loop, check_diagnosis |
| 10 | `promote` | sediment | auto | verdict（TODO） | baseline_receipt | compare_bench |
| 11 | `deliver` | sediment | auto | verdict, bench | bench（TODO：report 未建模） | compare_bench, measure_mode |
| 12 | `sediment` | sediment | mcp | verdict, receipts | closed_loop | distill_knowledge, check_closed_loop |

**ArtifactKind TODO**：claim PASS/FAIL、promote 的 claim PASS 暂用 `VERDICT`；deliver 的 `report.md` 暂只声明 `BENCH`；
待补 `CLAIM_RESULT`/`REPORT`（新增枚举只加不改）。

## 附录 B：v1 → v2 → v2.1 差异清单

| v1 | v2 | v2.1（实现现状） |
|---|---|---|
| 7 StageSpec（requires/tools/produces/gate/prompt） | **删除**；契约全在 12 TaskSpec | P5-A 已落 `tasks/<task>/task.py`（分支待合）；stage 代码待删 |
| `scheduler.next_stage(bb)` / `run_shadow` | `decision.next_task(bb)`；Phase 只展示 | P5-B 已落（分支待合，252 组合穷举） |
| `ToolSpec.stages` / 5 个 action 模板（按 stage 映射） | `ToolSpec.tasks` / 5 个 `prompt_key` 状态模板 + 12 task instrument + 渲染任务卡 | 工具已改（main）；P5-C 已落 global+states+render（分支，54–58 行） |
| StageId 作为流程游标 | Blackboard 无 stage 字段；`phase` 派生 | main 仍有 `stage` 遗留；P5 收口删 |
| CardState（讨论中） | **不引入**，用 `prompt_key` 属性 | 已实现 prompt_key 五优先级（P5-A） |
| 无 executor 概念 | 执行归各调用点 | P5-E `plan_execution/record_result` 三模式契约（分支待合） |
| 门拒绝只有文案 / 脏分母旧基准（冠军水位） | 请求带 rule_id/how_to_satisfy；v2 未涉及脏分母 | P4-C 五字段 + 反考古 WARN；P4-A `INCONCLUSIVE_DIRTY`+`base_trust`（均分支待合） |
| purpose 可随手写 | —（v2 未涉及） | P4-B 白名单 + claim/promote/report 封死（分支待合） |
