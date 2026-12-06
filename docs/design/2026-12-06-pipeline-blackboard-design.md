# 算子优化 Agent：Pipeline + Blackboard 完整设计（v2，2026-12-06）

> **版本**：v2（取代 v1 的 Stage 层设计；v1 的 P0–P3 落地证据保留在附录 D）。
> **决策**（业主 2026-12-06）：**去掉独立 stage 层**；保留 `Phase` 仅作派生展示标签；**不引入 CardState**；
> 12 类 task 由 `TaskSpec` 统一承载契约，并必须注入 **instrument（本 task 的执行说明书）+ 工具 + 命令 + prompt**。
> **适用范围**：`tookit-skills` 仓库（engine / pipeline / hooks / skills / cards / harness 接口）。
> **实现状态**：P0–P3 已完成并合 main（HEAD `8377a64`）；P4（门禁语义）与 P5（本 v2 模型）并行推进。

---

## 0. TL;DR（一页结论）

1. **State 是唯一事实源**：`Blackboard` 记录证据、候选、冠军、预算、停止条件；状态只由“执行 Task 后的产物写入”改变。
2. **Task 是唯一动作层**：12 类 `TaskSpec`（card/analyze/direction/implement/ab_test/ablate/isa/paired/claim/promote/deliver/sediment）承载：
   `upstream/downstream(ArtifactKind) + tools + gate + command + instrument + prompt + fallback`。
3. **Decision 是唯一路由**：`next_task(Blackboard) -> Decision{task, blocked[], command}`；没有 stage 游标，也没有独立调度 stage 机。
4. **Phase 只是派生标签**：由 `TaskSpec.phase` / state 推导，用于 `status --json`、报表、P0–P4 覆盖率统计；不参与契约与门禁。
5. **Prompt 三层组装**：全局硬规则 + `prompt_key` 状态模板（5 份）+ Task instrument（12 份动作说明书）+ 自动渲染的任务卡（≤40 行）。
6. **工具/门的绑定**：`ToolSpec.collects(ArtifactKind)` + `ToolSpec.tasks` + `owner_gate`；`TaskSpec.tools` 必须来自 `tools/registry.py`，不得手写第二份。
7. **为什么去掉 stage**：Stage 与 State 概念重叠；StageSpec 的 requires/tools/gate 与真实 hook 门重复且不一致（attempt-64 中 agent 被迫读源码逆向规则），是复杂度来源而不是约束来源。

---

## 1. 设计目标与约束

| 目标 | 验收方式 |
|---|---|
| 状态流清晰 | `state signature → Decision` 决策表可穷举测试；同一签名只有一个 task |
| 动作契约单一 | 12 条 `TaskSpec` 是唯一真源；工具/gate/artifact 三向一致性测试 |
| prompt 可执行 | 每个 task 有 instrument（目标/步骤/验收/禁止/输出契约）+ 命令模板；渲染 ≤100 行 |
| 不绕过门禁 | 所有拒绝带 `rule_id/threshold/how_to_satisfy/retry_hint`；后门（purpose 豁免、证据门 off）封死（P4） |
| 可回滚 | `OPS_BB=0` / `OPS_GATE_LAYER` 开关；P5 删除 stage 前保留旧分支 |
| 真臂不回退 | char 25 条逐字节 + 全量 0 红 + 真臂 A/B（attempt-65/66） |

---

## 2. 最终概念模型（3 个一等公民 + 2 个派生字段）

```
① Blackboard（State，唯一事实源）
   ├─ evidence[ArtifactKind]  ← 工具产物（带 path/sha/ts/producer）
   ├─ candidates / best / budget / stop / ledger / history
   ├─ prompt_key: str         ← 派生属性（stop>blocked>has_champion>has_candidate>no_candidate）
   └─ phase: Phase            ← 派生展示标签（不落盘、不参与门禁）

② TaskSpec（12 条动作契约，唯一动作层）
   task_type / phase / purpose / upstream / downstream / tools /
   gate / hook_gates / command / instrument / prompt / fallback / retryable

③ Decision（next_task(bb) 的唯一输出）
   task: TaskSpec / blocked: tuple[GateProblem] / reasons / command / retry_hint
```

### 2.1 State ↔ Task ↔ Phase 的关系

- **State 回答“有什么”**：证据、候选、冠军、预算、是否 blocked/stopped。
- **Task 回答“下一步做什么”**：由 `next_task(state)` 选出；执行后写回 State。
- **Phase 回答“报表上算哪一段”**：`phase_for(task_type)` 的展示标签，不是状态字段，不参与判断。
- 三者关系图示：

```
State ──next_task()──► Decision{TaskSpec, blocked[]} ──execute()──► State'
  ▲                                                                   │
  └──────────────── 产物写入（ArtifactRef/record/verdict/best）────────┘
```

### 2.2 为什么去掉 stage（决策记录）

| 问题 | 说明 |
|---|---|
| 概念重叠 | Stage 只是把 State 切成 7 段；`stage`/`StageSpec`/`StageDecision`/`StageState`/`CardState` 五个名字让 agent 与人混淆 |
| 双份契约 | `StageSpec.requires/produces/tools/gate` 与 hook 真门、nextstep 的 12 类判定重复；attempt-64 实测两份口径不一致 |
| 无运行时价值 | P2 的 StageSpec/scheduler 是影子、从未接 loop；真实路由一直由 nextstep 完成 |
| 工具/gate 归属 | 工具与门实际挂在“动作/产物”上，不是挂在阶段上；挂 stage 反而要多一层映射 |

**保留 Phase**：仅作为报表/状态展示的派生标签（intake/profile/route/select_plan/implement/verify/sediment），没有 requires/tools/gate 契约。

### 2.3 不引入 CardState

prompt 选择直接用 Blackboard 的派生属性 `prompt_key`，取值：

```
stop（stop_policy 已判停） > blocked（Decision.blocked 非空） > has_champion（best 已定）
> has_candidate（存在 pending 候选） > no_candidate
```

不建 `CardState` 枚举——名字只是 prompt 模板 key，避免再出现一个“状态类”。

---

## 3. 数据模型

### 3.1 Blackboard（State）

```python
@dataclass
class Blackboard:
    spec: CardSpec
    iteration: int
    roofline: RooflineSnapshot | None
    evidence: dict[ArtifactKind, ArtifactRef]      # 工具产物（唯一跨 task 共享面）
    candidates: list[CandidateState]
    history: list[TrialRef]
    best: BestKnown | None
    stop: StopState
    next_action: Decision | None                    # 上次决策（审计用）
    ledger: LedgerSummary
    budget: BudgetState | None
    freshness: dict[ArtifactKind, FreshnessState]
    warnings: list[str]

    # 派生属性（不落盘）
    @property
    def prompt_key(self) -> str: ...                # stop > blocked > has_champion > has_candidate > no_candidate
    @property
    def phase(self) -> Phase: ...                   # 由 last_task/证据推导，仅展示
    def signature(self) -> dict[str, bool]: ...     # 决策表输入
```

约束：
- 只有引擎/门/工具 runner 能写 `evidence`；agent 不能直接改 Blackboard；
- 所有跨 task 通信只通过 `ArtifactKind` + `ArtifactRef`，禁止传文件路径/对象；
- 缺数据用 `None`/空列表，**不许编造**（P2-A 已实现 validate()）。

### 3.2 ArtifactKind（产物类型）

`SPEC/BASELINE_RECEIPT/ROOFLINE_SNAPSHOT/PMC/ISA/TRACE/ATT/STACK/DESIGN/CALIB/ROUTE_DECISION/PLAN/IMPL_CODE/BUILD/ISA_SIDECAR/RECEIPTS/BENCH/ABLATION/DIAGNOSIS/CLOSED_LOOP/VERDICT` 等（P2-A 已补齐 20+ 种）。

### 3.3 TaskSpec（12 条动作契约）+ Instrument

```python
class TaskType(str, Enum):
    CARD="card"; ANALYZE="analyze"; DIRECTION="direction"; IMPLEMENT="implement"
    AB_TEST="ab_test"; ABLATE="ablate"; ISA="isa"; PAIRED="paired"
    CLAIM="claim"; PROMOTE="promote"; DELIVER="deliver"; SEDIMENT="sediment"

class Phase(str, Enum):
    INTAKE="intake"; PROFILE="profile"; ROUTE="route"; SELECT_PLAN="select_plan"
    IMPLEMENT="implement"; VERIFY="verify"; SEDIMENT="sediment"

@dataclass(frozen=True)
class Instrument:
    """当前 task 期间给 agent 的执行说明书（不是状态模板，也不是运行时任务卡）。"""
    objective: str                      # 这个 task 要达成什么（一句话）
    steps: tuple[str, ...]              # 建议步骤（含命令/工具调用顺序）
    acceptance: tuple[str, ...]         # 完成判据（下游产物 + gate 规则）
    prohibited: tuple[str, ...]         # 禁止项（绕门/造假/读 engine 内部/2>/dev/null）
    output_contract: str                # 产出格式（artifact/记录字段/JSON schema）

@dataclass(frozen=True)
class TaskSpec:
    task_type: TaskType
    phase: Phase                        # 仅展示/报表
    purpose: str
    upstream: tuple[ArtifactKind, ...]  # 缺了不许做（state.evidence 校验）
    downstream: tuple[ArtifactKind, ...]# 做完必须产出
    tools: tuple[ToolBinding, ...]      # 工具 id + 必须产出的 artifact + required?
    gate: str                           # 出口门 id（谓词实现独立注册）
    hook_gates: tuple[str, ...]         # 真 hook 门名（映射 ops_gate）
    command: str                        # 命令模板（变量由 state 渲染）
    instrument: Instrument              # ★ 当前 task 的执行说明书
    prompt_addendum: str                # 动作片段路径（prompts/tasks/<task>.md）
    fallback: Fallback
    retryable: bool = True
```

`ToolBinding`：

```python
@dataclass(frozen=True)
class ToolBinding:
    tool: str                           # tools/registry.py 的 ToolSpec.id
    collects: ArtifactKind              # 必须等于 ToolSpec.collects
    required: bool = True               # 本 task 是否必须调用/产物必须新鲜
```

### 3.4 ToolSpec（工具定义，仍为单一真源）

```python
@dataclass(frozen=True)
class ToolSpec:
    id: str; mcp_name: str
    tasks: tuple[TaskType, ...]         # ★ 替代 v1 的 stages（工具挂动作，不挂 stage）
    collects: ArtifactKind
    freshness: Freshness                # 源码 sha + ttl
    cost: str                           # cheap/mid/expensive
    prompt: str                         # 一句话“干什么/何时用”
    owner_gate: str                     # 产物被哪个门消费（空 = 未绑定，P4 要补）
```

### 3.5 GateResult / GateProblem

```python
@dataclass(frozen=True)
class GateResult:
    ok: bool
    problems: tuple[GateProblem, ...]
    back_edge: TaskType | None = None   # 结构性失败时建议回退的 task（不再用 stage）

@dataclass(frozen=True)
class GateProblem:
    rule_id: str                        # e.g. "perf_evidence.freshness.pmc"
    severity: str                       # block / warn
    message: str
    threshold: str = ""                 # "base ≤ 3% of its own best"
    current: str = ""                   # "3.82%"
    how_to_satisfy: str = ""            # "等 GPU 空闲后重跑 `loop.py run <tag>`"
    retryable: bool = True
```

### 3.6 Decision

```python
@dataclass(frozen=True)
class Decision:
    task: TaskSpec
    blocked: tuple[GateProblem, ...]
    reasons: tuple[str, ...]
    command: str
    retry_hint: str = ""
    def to_json(self) -> dict: ...
```

---

## 4. 状态流：签名 → 决策表 → 迁移

### 4.1 State signature（决策表输入）

```python
signature = {
  "has_spec": bool,          # CardSpec 完整
  "has_baseline": bool,      # BASELINE_RECEIPT
  "has_roofline": bool,      # ROOFLINE_SNAPSHOT
  "has_pending_candidates": bool,
  "has_impl": bool,          # IMPL_CODE/BUILD
  "has_isa": bool,           # ISA_SIDECAR（与 impl 源码指纹一致）
  "has_records": bool,       # 本轮 runs/loop 记录
  "has_verdict": bool,       # ACCEPTED*/CALIBRATION_ONLY
  "has_champion": bool,      # best 已定
  "blocked": bool,           # gate 判据缺证据/状态非法
  "stopped": bool,           # stop_policy 判停
}
```

### 4.2 决策表（唯一路由；12 类 task）

| 优先级 | 条件（signature） | Decision |
|---|---|---|
| 1 | `stopped` | `deliver`（交付当前最好 + 报告未达标） |
| 2 | `blocked` | 不换 task：返回 `blocked[]`（rule_id/how_to_satisfy），让 agent 先补证据 |
| 3 | `not has_spec` | `card` |
| 4 | `has_spec and not has_roofline` | `analyze` |
| 5 | `has_roofline and not has_pending_candidates` | `direction`（登记候选） |
| 6 | `has_pending_candidates and not has_impl` | `implement`（plan+实现） |
| 7 | `has_impl and not has_isa`（若实现声明了 ISA 期望） | `isa`（对账） |
| 8 | `has_impl and not has_records` | `ab_test`（run） |
| 9 | `has_records and not has_verdict` | `ablate`/`paired`（按噪声与归因需要） |
| 10 | `has_verdict and not has_champion` | `claim`（claim PASS） |
| 11 | `has_champion and claim PASS and base 未更新` | `promote` |
| 12 | `has_champion` | `deliver` → `sediment` |

**不变量（测试必须覆盖）**：
- 决策表对每个 signature 恰好返回一个 task（互斥/完备）；
- `blocked` 优先级高于一切（不能“带着缺证据去 run”）；
- 同一 signature 输入两次输出完全一致（纯函数）；
- 每个 task 的 upstream ⊆ 当前 evidence，否则 Decision.blocked 非空（不允许把缺证据的动作发出去）。

### 4.3 状态迁移示例（moe 卡 attempt-64 抽象）

```
S: {has_spec=T, has_roofline=T, has_pending_candidates=F}
→ Decision(direction) → 写 candidates.yaml → S'
S': {has_pending_candidates=T, has_impl=F}
→ Decision(implement) → 写 kernels/ + impl → S''
S'': {has_impl=T, has_records=F}
→ Decision(ab_test, command="loop.py run impl-hip-gemm1") → 记录 → ...
S''': {has_records=T, has_verdict=F} → ablate/paired → claim → promote → deliver
```

---

## 5. Prompt / Instrument 体系

### 5.1 组装（每轮 prompt，目标 ≤100 行）

```
[全局硬规则]                    plugins/ops/prompts/global.md          ≤20 行
[状态模板]                      prompts/states/<prompt_key>.md         5 份 ≤40 行
[任务 instrument]               prompts/tasks/<task_type>.md           12 份 ≤20 行
[自动任务卡]                    render_task_card(bb, task)              ≤40 行
────────────────────────────────────────────────────────────────────
                               合计目标 ≤100 行（超出时先删状态模板的重复纪律）
```

- **全局硬规则**：预算/写权/不改卡外文件/不读 engine 内部推断规则/不造假/不用 `2>/dev/null`/被阻报告 rule_id。
- **状态模板**（`prompt_key`）：`no_candidate/has_candidate/has_champion/blocked/stop`，讲“这个生命周期阶段该做什么、别做什么”。
- **Task instrument**：来自 `TaskSpec.instrument`，讲“本 task 期间”的目标/步骤/验收/禁止/输出契约。
- **自动任务卡**：`render_task_card()` 从 Blackboard + TaskSpec 生成：
  `task_type/phase · upstream 缺口（带 rule_id）· downstream · tools（required/optional）· gate threshold · command · retry_hint`。

### 5.2 Instrument 写作规范

1. `objective` 一句话，必须可判定（“产出 X 使 gate Y 通过”，不是“优化性能”）；
2. `steps` 3–6 条，含工具调用顺序与命令；不写“读 engine 源码”这类步骤；
3. `acceptance` 对应 `downstream + gate`，写成可检查项；
4. `prohibited` 至少包含：绕门/改证据/造假数字/跳过 gate/在 GPU 争用窗口 claim；
5. `output_contract` 明确 artifact/记录字段/报告 JSON；
6. 长度 ≤20 行；细节放 `references`，不塞 instrument。

### 5.3 12 个 Task 的 instrument 摘要（详细见 `docs/design/P5-TASK-PROMPTS.md`）

| task | phase | objective（一句话） | 必用工具 | 验收 |
|---|---|---|---|---|
| card | intake | 建/修复卡面使 spec 可测 | card_doctor, measure_mode, check_expect | SPEC 完整 + baseline receipt |
| analyze | profile | 把“为什么慢”变成可复核画像 | kernel_trace, pmc_counters, isa_probe | ROOFLINE_SNAPSHOT + PMC/ISA 新鲜 |
| direction | route | 在已证伪/候选池里选下一方向并登记候选 | explore, design_space, method_options | candidates.yaml 有 pending 候选 + 单 change_scope |
| implement | select_plan+implement | 按 plan 落地最小改动并自证 ISA | derive_hip_plan, isa_probe, ablate | IMPL_CODE/BUILD + ISA_SIDECAR 对账 |
| ab_test | verify | 用引擎口径测出可 claim 的数字 | compare_bench, measure_mode, kernel_trace | RECEIPTS + BENCH + VERDICT |
| ablate | verify | 回答“哪个改动真有效” | ablate, att_trace | ABLATION |
| isa | implement | 证明声明的指令真的出现 | isa_probe | ISA_SIDECAR 与源码指纹一致 |
| paired | verify | 差异在噪声内时做四轮确认 | compare_bench, pmc_counters | VERDICT（paired 记录） |
| claim | sediment | 用五元组/闭环检查 claim 结论 | check_closed_loop, check_diagnosis | claim PASS/FAIL 记录 |
| promote | sediment | 把已验证冠军写回 base | compare_bench（校验） | BASELINE_RECEIPT（base.json） |
| deliver | sediment | 产出可复现交付物 | compare_bench, measure_mode | BENCH（claimable）+ report |
| sediment | sediment | 把结论变成机制/知识 | distill_knowledge, check_closed_loop | CLOSED_LOOP（knowledge 更新） |

---

## 6. 工具与门（关系）

### 6.1 三条绑定

1. `ToolBinding.tool → ToolSpec.id`（工具定义单一真源在 `tools/registry.py`）；
2. `ToolSpec.collects = ArtifactKind`（产物类型）→ 写 `Blackboard.evidence`；
3. `TaskSpec.gate → 门 id`；`ToolSpec.owner_gate` 声明哪个门消费该产物；`GateProblem.rule_id` 由门生成。

### 6.2 20 工具改挂 task（替换 stages）

| Tool | tasks（替代 stages） | collects | owner_gate |
|---|---|---|---|
| card_doctor | card | — | — |
| measure_mode | card, analyze, ab_test | calib | — |
| check_expect | card, ab_test | — | — |
| kernel_trace | analyze, ab_test | trace | perf_evidence |
| pmc_counters | analyze, ab_test | pmc | perf_evidence |
| isa_probe | analyze, implement, isa | isa | perf_evidence |
| att_trace | analyze, ablate | att | — |
| kernel_stack | analyze | stack | — |
| explore/method_options | direction | — | — |
| design_space | direction, implement | design | — |
| derive_hip_plan | implement | plan | — |
| ablate | implement, ablate | ablation | — |
| compare_bench | ab_test, paired, deliver | bench | — |
| check_means | ab_test | — | — |
| check_diagnosis/check_closed_loop | claim, sediment | diagnosis/closed_loop | — |
| distill_knowledge | sediment | sediment | — |
| toolbox_list/engine_status | meta（不挂 task） | — / status | — |

### 6.3 门分层（P4 同步落地）

- `safety`（写权/预算/契约/伪造卡）：常开；
- `task`（每 task 的 upstream/downstream/gate）：由 TaskSpec 数据驱动；
- `evidence`（PMC/ISA/trace 新鲜度 + isa_expect）：归 analyze/implement/ab_test；
- 所有拒绝统一 `GateProblem(rule_id, threshold, current, how_to_satisfy, retryable)`。

---

## 7. 模块与目录（目标）

```
Plugins/ops/
  engine/                      # 编排与 CLI（P3 已拆：loop 1472→ 继续瘦身）
    loop.py  loop_*.py         # CLI 门面 + 阶段函数
    persist/                   # P3 已拆的 12 write step 包
    plan/                      # P3 已拆的 nextstep 判定包
  pipeline/
    contracts.py               # ArtifactKind/StageSpec→TaskSpec/ToolSpec/GateProblem/Decision
    blackboard.py              # State（唯一事实源）
    task_registry.py           # ★ 12 条 TaskSpec + Phase + prompt_key
    decision.py                # next_task(bb) 决策表
    render.py                  # render_task_card(bb, task)
    gates/                     # 门谓词 + GateProblem（safety/task/evidence 分层）
  prompts/
    global.md
    states/{no_candidate,has_candidate,has_champion,blocked,stop}.md
    tasks/{card,...,sediment}.md
  tools/registry.py            # ToolSpec（tasks 字段）
  skills/ cards/ state/
```

**删除**（P5-C，影子代码，零运行时风险）：`pipeline/stage_registry.py`、`pipeline/scheduler.py` 的 stage 逻辑、`StageId`/`StageSpec`（`Phase` 保留为展示枚举）。

---

## 8. 迁移计划（P5）

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P5-A**（纯新增） | `task_registry.py`：12 TaskSpec（含 Instrument）+ Phase + prompt_key + 一致性测试；`P5-TASK-MODEL.md` | 12 全覆盖；tools/gate/artifact 三向一致；prompt_key 5 组合；JSON 往返 |
| **P5-B** | `decision.py::next_task(bb)` 取代 `next_stage`；`render.py` 渲染任务卡；5+12 份 prompt | 决策表穷举测试；渲染 ≤100 行；旧 5 模板仍可用 |
| **P5-C** | 删除 stage_registry/scheduler 的 stage 逻辑；`HOOK_GATE_HINTS` 迁入 TaskSpec；更新 docs/CODE_MAP | 全量 0 红；无 stage 引用（grep 测试） |
| **P5-D** | 全量 + char 29 + 真臂 A/B（与 P4 attempt-65/66 共用） | 真臂不回退；P0–P4 覆盖率统计正常 |

---

## 9. 验收与回滚

**验收**：
1. `tests/test_task_registry.py`：12 条、三向一致、prompt_key 5 组合、命令可渲染；
2. `tests/test_decision_table.py`：signature 空间穷举（合法组合）+ 不变量（blocked 优先、缺 upstream 必 blocked）；
3. char 25 条逐字节 + 全量 0 红；
4. 真臂 A/B：工具覆盖/门拒绝次数/记录数/性能不降；attempt-65 为基线。

**回滚**：P5 只新增 pipeline 文件、删影子 stage 代码；`OPS_BB=0` 回旧渲染；删除 stage 逻辑前保留 `wip/p3-integration` 分支与 tag；任何一步全量红即 `git revert`。

---

## 10. 现状快照（2026-12-06 09:5x）

- **P0**：口径冻结/ToolRegistry 单源/体积清理（19 commits）；
- **P1**：StopPolicy 影子 + Blackboard 影子（0 冲突 diff，13 commits）；
- **P2**：字段/枚举补齐、StageSpec+scheduler 影子（**将被 P5 移除**）、fail-closed 10/10、模型常量化；
- **P3**：persist 2888→124、loop 7257→1472（cmd_run 979→61，7 阶段）、nextstep 5225→766（14 plan 函数 + engine/plan 15 文件）；char 29 passed；clean 分片 1622 passed/9 ENV/0 CODE；main=`8377a64`；
- **attempt-64**：accuracy.ok=true、bench_std claimable 校准成功；暴露门禁三类问题（脏分母死锁、purpose 后门、不可解释）；
- **attempt-65**：P3 重构后真臂回归，运行中（arm60）；
- **P4**（待做）：task-66~69（脏分母基准/purpose 封口/next 可解释/attempt-65 对比）；
- **P5**（本 v2）：task-70~（A/B/C/D）。

---

## 附录 A：12 Task 全表（upstream/downstream/tools/gate/command）

| task | upstream | downstream | tools | gate | command 模板 |
|---|---|---|---|---|---|
| card | —（task.md/reference） | SPEC, BASELINE_RECEIPT | card_doctor, measure_mode, check_expect | card_gate | `python3 -I scripts/op_bootstrap.py --from-task {card}` |
| analyze | SPEC | ROOFLINE_SNAPSHOT, PMC, TRACE, ISA | kernel_trace, pmc_counters, isa_probe | analyze_gate | `python3 -I Plugins/ops/skills/op-roofline/derive.py -C {card} --shape {shape}` |
| direction | ROOFLINE_SNAPSHOT, PMC/ISA | DESIGN, ROUTE_DECISION | explore, design_space, method_options | route_gate | 编辑 `candidates.yaml` 后 `python3 -I Plugins/ops/engine/loop.py -C {card} next` |
| implement | ROUTE_DECISION, PLAN | IMPL_CODE, BUILD, ISA_SIDECAR | derive_hip_plan, isa_probe, ablate | implement_gate | 写 impl 并注册 variant → `python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}` |
| ab_test | IMPL_CODE, PLAN | RECEIPTS, BENCH, VERDICT | compare_bench, measure_mode, kernel_trace | verify_gate | `python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}` |
| ablate | RECEIPTS, IMPL_CODE | ABLATION | ablate, att_trace | ablate_gate | `python3 -I Plugins/ops/engine/loop.py -C {card} ablate --champion {tag}` |
| isa | IMPL_CODE, BUILD | ISA, ISA_SIDECAR | isa_probe | isa_gate | MCP `isa_probe(so_path, kernel)` |
| paired | RECEIPTS | VERDICT | compare_bench, pmc_counters | paired_gate | `python3 -I Plugins/ops/engine/loop.py -C {card} paired --control {control} --candidate {candidate}` |
| claim | RECEIPTS, VERDICT | claim result | check_closed_loop, check_diagnosis | claim_gate | `python3 -I Plugins/ops/engine/loop.py -C {card} claim --tag {tag}` |
| promote | claim PASS | BASELINE_RECEIPT | compare_bench | promote_gate | `python3 -I Plugins/ops/engine/loop.py -C {card} promote --tag {tag}` |
| deliver | VERDICT, BENCH | BENCH（claimable） | compare_bench, measure_mode | deliver_gate | `python3 -I Plugins/ops/engine/loop.py -C {card} run {tag} --bench-std {card}/results/bench_std.json --report {card}/report.md` |
| sediment | VERDICT, RECEIPTS | CLOSED_LOOP | distill_knowledge, check_closed_loop | sediment_gate | MCP `distill_knowledge(card={card})` |

## 附录 B：旧 v1 → v2 差异清单

| v1 | v2 |
|---|---|
| 7 StageSpec（requires/tools/produces/gate/prompt） | **删除**；契约全在 12 TaskSpec |
| `scheduler.next_stage(bb)` / `run_shadow` | `decision.next_task(bb)`；Phase 只展示 |
| `ToolSpec.stages` | `ToolSpec.tasks` |
| 5 个 action 模板（按 stage 映射） | 5 个 `prompt_key` 状态模板 + 12 task instrument + 渲染任务卡 |
| StageId 作为流程游标 | Blackboard 无 stage 字段；`phase` 派生 |
| CardState（讨论中） | **不引入**，用 `prompt_key` 属性 |

## 附录 C：本轮约束（P4/P5 施工红线）

1. 不绕过门（purpose/证据门 off 后门封死，P4-B）；
2. 不读 engine 内部推断规则；被阻报告 `rule_id`；
3. 不改卡外文件；不用 `2>/dev/null`；不手写 bench_std；
4. 每步显式路径提交、char/全量/真臂三级验证、保留回滚分支。
