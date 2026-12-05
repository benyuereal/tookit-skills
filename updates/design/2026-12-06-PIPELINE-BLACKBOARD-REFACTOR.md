# Pipeline + Blackboard 重构设计（2026-12-06）

> 目标：把现在的「引擎大杂烩 + 分散门禁 + 26 个 skill 目录」重构为
> **Stage 契约驱动 + 单一黑板 + 工具注册表** 的流水线；先设计后施工，分阶段、可回滚。
> 数据均来自仓库实测（HEAD=00ddf89，2026-12-06 00:2x）。

---

## Part A · Review：现在比 attempt-54 左右更好吗？

### A1. 结论

| 维度 | 结论 | 证据 |
|---|---|---|
| **流程/纪律** | **明显更好** | 证据门强制；ISA sidecar；20 个 MCP 工具真执行；brief 解冻并带读数；status/prompt 同源；14 道门有测试；attempt-59 门拦 2 次→agent 采 ISA+PMC；全量 2100 例以 2061 passed 为基线（修 4 红后应更高） |
| **性能产出** | **没有更好** | champion 仍 `impl-kpack` 0.15696 ms；attempt-55~59 的 HIP 全部更慢（0.24→3.34 ms）；roofline achieved/util 三次变动 89.67→102.49→54.73，口径不稳定 |
| **代码体积** | **变大了** | 236 files changed / +3963−603（0fa25e0..HEAD）；engine +1100 行（new perf_evidence 525 + mcp_tool_owners）；hooks +457；brief.py +387；workspace 152M、.git 56M |
| **可维护性** | **变差了** | loop.py 7191 行、nextstep.py 5129 行、persist.py 2888 行；14 道 gate 分散；toolbox 17 vs MCP owners 20 不一致；skills 26 目录/126 md/10.6k 行 |

一句话：**纪律和“判据依据”明显进步，但复杂度和体积同步膨胀；工具植入仍是“点状”，性能没突破，需要结构化重构。**

### A2. attempt-54 前后增量（0fa25e0 → HEAD）

- 新增/改动：12 added / 137 modified / 0 deleted（236 files）
- 核心新增：`engine/perf_evidence.py`(+525)、`engine/mcp_tool_owners.py`、
  hooks 证据门(+457)、`scripts/brief.py` digest(+387)、`scripts/tools/` 统一目录（15 个脚本）
- 关键 commit：`9ed0f51` 证据门+ISA sidecar+MCP 归属表；`2c10840` 工具统一+20 工具真执行；
  `19860cc`/`00ddf89` ISA 断言（本次）；`9df761e`/`342177b`/`c03181c` roofline/perf 口径修复
- 仍未变：`loop.py`/`nextstep.py`/`escalation.py` 的规模与职责边界（只加了分支）

### A3. 现在的问题（已核实）

1. **状态源多套**：brief / summary / stage_prompt / status / knowledge / base.json / roofline
   各自渲染“当前局势”，数字会互相矛盾（本轮已见 roofline achieved 从 89.67→102.49→54.73）。
2. **门禁点状分布**：14 个 gate 函数 + loop 内拒绝逻辑 + harness enforce，重复且无统一契约。
3. **工具注册表不一致**（详细见 Part B）。
4. **Stage 概念名不副实**：`stage_prompt` 只有 5 个 action 模板
   (`no_candidate/has_candidate/has_champion/stop/blocked`)，不是流水线阶段；
   与 prompts/instrument 的 task 模板、nextstep 的 task_type 形成三套词表。
5. **skills 边界混乱**：17 张算子卡 + 9 个支撑 skill 平铺在 `Plugins/ops/skills/`；
   卡片目录塞了 `runs/`（24M）、`kernels/reference/`（1.3M）、`.bak` 备份；
   文档 126 个 md / 10.6k 行，大量重复的“纪律/口径/门禁”说明。
6. **做题知识 vs 运行时状态混存**：候选/账本/知识/brief 都在卡目录，但 harness 每轮拷整棵树；
   跨轮状态靠 persist 文本回写，易丢/易分叉。

---

## Part B · 工具植入盘点（业主最关心的“必选工具作为 stage 上下文”）

### B1. 工具注册三份事实（已核实不一致）

| 来源 | 数量 | 内容 |
|---|---|---|
| `engine/toolbox.py::TOOLS` | **17** | distill_knowledge, card_doctor, explore, design_space, method_options, check_means, check_expect, isa_probe, measure_mode, ablate, check_diagnosis, check_closed_loop, compare_bench, kernel_trace, att_trace, kernel_stack, pmc_counters |
| `engine/mcp_tool_owners.py` | **20** | 上述 17 的变体 + toolbox_list, explore_surfaces, engine_status, measure_mode_help, ablate_help（其中 2 个名字不同：measure_mode↔measure_mode_help，ablate↔ablate_help） |
| `nextstep._TOOLS_OF_TASK` | **6 类 task** | analyze/direction/implement/ab_test/ablate/isa/claim → 仅 12 条提示 |

> 阈值：**有名字 ≠ 有用**。真臂证据：attempt-59 MCP 调用 3 次（isa_probe×2+pmc_counters×1），
> 其余 17 个工具在最近真臂中 **0 次**；attempt-61 前 23 次调用 0 次 MCP。

### B2. 强制/上下文植入现状矩阵

| 工具 | MCP | brief 提到 | stage_prompt | nextstep 提示 | gate 强制 | 覆盖缺口 |
|---|---|---|---|---|---|---|
| pmc_counters | ✓ | ✓ | - | ✓ | ✓ 证据门 | 只在 run 前按 direction 要，不区分 stage |
| kernel_trace | ✓ | ✓ | - | ✓ | ✓ 证据门+_tool_gate | 同上 |
| isa_probe | ✓ | - | - | ✓ | ✓ 证据门 | 无“何时必须看 ISA”的阶段契约 |
| att_trace | ✓ | - | - | ✓(ablate) | ✓ 证据门(direction) | 只在部分方向要求 |
| kernel_stack | ✓ | - | - | - | ✓ 证据门(direction) | 无 stage 归属 |
| measure_mode(_help) | ✓ | ✓ | - | ✓(ab_test) | - | ab_test 前无强制口径核对 |
| method_options | ✓ | - | - | ✓(implement) | - | implement 前不强制查清单 |
| design_space | ✓ | - | ✓ | ✓(direction) | - | route 后无强制 |
| explore / explore_surfaces | ✓ | - | - | ✓(direction) | - | route 阶段无强制攻击面枚举 |
| compare_bench | ✓ | - | - | ✓(ab_test) | - | 多变体对比无强制 |
| ablate(_help) | ✓ | ✓ | ✓ | ✓(ablate) | - | 消融无 stage 化 |
| check_means / check_expect | ✓ | - | - | - | - | 校准/期望无强制 |
| check_diagnosis / check_closed_loop | ✓ | - | - | ✓(claim) | - | claim 阶段无强制 |
| distill_knowledge | ✓ | ✓ | - | - | - | sediment 阶段无强制（attempt-59 沉积断） |
| card_doctor | ✓ | - | - | - | - | intake 阶段无强制 |
| engine_status | ✓ | - | - | - | - | 无归属（应仅在状态页提示） |
| toolbox_list | ✓ | - | - | - | - | 无归属 |

结论：**目前只有“run 前按 direction 要证据”这一条真正硬植入（加上任意 MCP 一次的门）**；
其余 15+ 工具靠 nextstep 文案“建议”，没有 stage 级的“必须产出→否则不进下一 stage”的契约。

### B3. 应有设计（目标）

每个 stage 声明 **必需工具 + 产物 + 消费方**，注册表单一来源，生成提示与门禁：

| Stage | 必需工具（产物） | 下游消费 |
|---|---|---|
| S0 Intake | card_doctor（环境/卡可用性）、check_expect（数值期望） | 禁止带病进 profile |
| S1 Profile | kernel_trace（kernel 占比）、pmc_counters（瓶颈轴）、isa_probe（ISA sidecar） | roofline/blackboard；run 前的 evidence gate |
| S2 Route | explore/explore_surfaces（已证伪方向）、method_options（候选方法）、design_space（空间） | 产出 route 决策；禁止无候选直接 implement |
| S3 Plan/Select | measure_mode（口径）、derived plan（derive_hip_plan） | 决定 language/strategy/candidate |
| S4 Implement | isa_probe（ISA 期望对账，isa_expect）、ablate(spec)（若声明多改动） | 产出切分/实现；run 前证据+ISA 断言 |
| S5 Verify | compare_bench（多变体）、check_means/check_expect（精度/校准）、trace/PMC（复测） | promote/claim 门 |
| S6 Sediment | distill_knowledge（机制沉淀）、check_closed_loop/check_diagnosis | 写回知识；下一轮 brief |

---

## Part C · 目标架构（Pipeline + Blackboard，适配本仓库）

### C1. 目录/模块目标

```
Plugins/ops/
  engine/                      # 只留编排与 CLI
    cli.py  loop.py(<=1k)      # 参数/子命令转发
  pipeline/
    blackboard.py              # 单一状态源（schema+读写+渲染）
    contracts.py               # StageSpec/ToolSpec/Artifact 类型
    scheduler.py               # 驱动 stage 序列/回退/止损
    stages/{intake,profile,route,select,implement,verify,sediment}.py
    stop_policy.py             # 唯一止损策略
  tools/
    registry.py                # 20 工具单一注册（MCP/引擎/提示/门 全从这里生成）
    runners/*.py               # 实际执行（原 scripts/tools）
  gates/
    safety.py                  # 写权/预算/契约/伪造卡/路径（常开、便宜）
    stage.py                   # registry 驱动：本 stage 必需 artifacts 新鲜
    evidence.py                # 性能证据/ISA 断言（原 perf_evidence）
  prompts/stages/<stage>.md    # 5-7 个模板，只含规则；上下文由 blackboard 渲染
cards/<op>/                    # 只放“题面”：contract/shapes/bench/baselines/adapters/candidates(拆分)
state/<host>/<op>/             # runs/ evidence/ blackboard.json（gitignored，跨轮稳定）
skills/                        # 支撑知识 <=10 个
```

### C2. Blackboard（单一事实源）

```python
@dataclass
class Blackboard:
    spec: CardSpec                  # contract/shapes/bench/baselines sha
    stage: str                      # 当前 stage
    roofline: RooflineSnapshot      # 含 denominator_policy（见 C4）
    evidence: dict[str, ArtifactRef]  # pmc/isa/trace 的 path+sha+ts
    candidates: list[CandidateState]
    history: list[TrialRef]         # 只存摘要+指针，不存全文
    best: BestKnown                 # tag/ms/shape/sha
    stop: StopState                 # 由 stop_policy 计算
    next_action: Action             # 引擎唯一输出（prompt 只渲染它）
```

- 所有“当前局势”文本（brief/status/stage_prompt）**只从 Blackboard 渲染一次**；
  写操作统一 `bb.commit(artifact, producer)`，禁止直接写 brief/summary。
- 跨轮：`state/` 是唯一稳定目录；harness 每轮拷贝 `cards/`（题面），`state/` 挂载/软链。

### C3. Stage/Tool 契约（伪代码）

```python
@dataclass(frozen=True)
class ToolSpec:
    id: str; mcp_name: str; stage: str
    collects: ArtifactKind          # pmc|isa|trace|design|calib|sediment
    freshness: FreshnessRule        # source_sha + ttl
    cost: Literal["cheap","mid","expensive"]
    prompt: str                     # 一句话用途（生成提示用）

@dataclass(frozen=True)
class StageSpec:
    id: str; requires: tuple[ArtifactKind, ...]
    tools: tuple[str, ...]          # 必须至少调用/已有新鲜产物
    produces: tuple[ArtifactKind, ...]
    gate: Callable[[Blackboard], list[str]]   # 返回问题清单
    prompt: str                      # prompts/stages/<id>.md
```

`scheduler.run(bb)`：按 stage 序列执行；每 stage 入口 `stage.py` 检查
`requires`（缺 → 返回“去采集”的 action，不进入下一 stage）；出口写 `produces`；
`stop_policy.tick(bb)` 在每 stage 后判停。**全部门禁只在这里 + safety 里。**

### C4. StopPolicy（统一止损）

```python
THRESHOLDS = {
  "achieved_ratio": 0.70,       # achieved/achievable（与现有 ACHIEVED_RATIO_TARGET 对齐）
  "bandwidth_util": 0.85,      # PMC 计算的 DRAM 利用率（DCU 特有口径）
  "compute_util": 0.75,
  "max_direction_refutes": 2,
  "budget_wall_s": 2400,
  "stagnation_rounds": 2,
}
```

- 判停条件与动作一一对应：达标→finish；方向全封→给 P0/换语言/换算法（不要只是“stop”）；
  预算到→交付当前最好+报告未达标；连续无提升→换 stage 回退。
- **禁止 LLM 自判“打满即停”**：阈值与读数必须来自 Blackboard/PMC/roofline 模块。
- 现状 4 处判停（escalation 方向预算 / perf_targets ratio / ops_stop 门 / harness budget）
  合并到 `stop_policy`，其余只读。

### C5. 与业主设计文档的对应

| 业主文档 | 本设计 | 现状 |
|---|---|---|
| Stage1 Profiler | S1 Profile（kernel_trace+PMC+ISA sidecar→roofline） | 已有工具/证据门，缺 stage 契约 |
| Stage2 Router | S2 Route（explore/method_options/design_space→route） | 有 nextstep 路由，无强制枚举/方法清单 |
| Stage3 Selector | S3 Select（strategy.py + measure_mode + derive plan） | strategy.py 已有，未接入 stage |
| Stage4 Coder | S4 Implement（isa_expect/derive/ablate→run） | 有，但靠 14 门拼凑 |
| Stage5 Validator | S5 Verify（compare_bench/check_means→promote/claim） | 有 perf_targets/deliverable，未 stage 化 |
| Blackboard | `state/blackboard.json` | **缺失**（多套渲染） |
| Stop condition | `stop_policy.py` | 分散 4 处 |
| 海光特化先验 | skills/hip-kernel + cards 知识 | 有，散落 126 md |

### C6. 必须补的点（相对业主设计）

1. **Blackboard 单源**（P0）
2. **ToolRegistry 单源 + 自动生成提示/门**（P0，能直接解决“工具没植入”）
3. **StageSpec 契约 + scheduler**（P1）
4. **StopPolicy 统一**（P1）
5. **skills 数据/知识分离 + 体积压缩**（P1）
6. **S6 Sediment 显式 stage**（P1，attempt-59 沉积断）
7. **fallback 契约**：Coder 失败→Route 的“带 history 回退”要写进 scheduler，不能靠 agent 自觉
8. **denominator policy 冻结**：roofline 的 achieved/achievable 口径必须先定一个（现在 3 个版本）

---

## Part D · 体积压缩（现状 152M / .git 56M）

| 项 | 现在 | 处理 | 预计 |
|---|---|---|---|
| `cards/op-moe-layer-l1/runs/` | 24M（未跟踪） | 移到 `state/`；harness 不再拷 | −24M working |
| 卡内 `kernels/reference/`（hbird-gemm） | 1.3M（跟踪） | 已移到仓库共享 `docs/reference/hbird-gemm/`（2026-12-06 P0-C 执行；避免每卡重复） | −1.3M/卡 |
| `candidates.yaml.bak-*` | 52K | 删除（persist 已留 history） | −52K |
| `__pycache__`/`*.pyc` | 多 | .gitignore + 清理 | — |
| `.git` 历史（含旧大文件） | 56M | 可选 filter-repo 清历史；至少 `git gc --aggressive` | 目标 ≤25M |
| skills md | 126 files / 10.6k lines | 合并支撑 skill（见 D2），卡只留生成 brief | 目标 ≤40 files / ≤4k lines |
| engine | 33.4k lines | 拆分/抽象（nextstep/loop/persist 减半） | 目标 ≤20k |
| hooks | 2.5k lines / 14 gates | 合并到 gates/{safety,stage,evidence} | 目标 ≤0.9k / ≤6 gates |

### D2. skills 合并方案

保留 10 个支撑 skill：
`auto-iteration`、`roofline`、`hip-kernel`（合并 op-hip-compile + cuda-to-hip）、
`profiling`（合并 op-profiling）、`contract`、`gate`、`bench`、`source-patch+stack-design`、
`knowledge-distill`、`op-cards/README`。
算子卡只保留 `contract/shapes/bench/baselines/adapters/candidates`（数据），
`SKILL.md` 删除——其内容由 Blackboard 渲染为 `status`/brief（避免每卡复制纪律文档）。
每个 skill：`SKILL.md ≤120 行`，`references/ ≤3 个`，且必须有 `verified:` 行指向实测。

---

## Part E · 迁移计划（小步、可回滚）

| 阶段 | 内容 | 验收 | 回滚 |
|---|---|---|---|
| P0（半天） | ① 冻结 roofline/denominator（ADR+一致性测试：achieved≤ceiling≤achievable，brief/status/roofline 同源断言）；② ToolRegistry 单源（20 条，生成提示/gate/归属表；删 mcp_tool_owners 手写）；③ 清理 .bak/pycache/runs 出仓 | 新测试绿；brief/status 数字一致；20 工具 CI 一致 | 纯新增，可 revert |
| P1（1-2 天） | Blackboard v0（JSON schema + 只读渲染 brief/status/stage_prompt）；StopPolicy 单源（先影子模式，双跑对账） | 同 attempt 双渲染 diff=0；停判回归测试 | 开关 `OPS_BB=0` 回旧路径 |
| P2（2-3 天） | StageSpec+scheduler（先 profile/route 两 stage 影子执行），再 implement/verify；旧 14 门逐步迁到 stage gates | 真臂 attempt A/B：同一 seed/卡对比 tool 覆盖、门误拦率、perf 不降 | 影子模式仅观测不阻断 |
| P3（2-3 天） | 拆 loop/nextstep/persist into pipeline modules；skills 合并/压缩；删旧模板/旧门 | 全量测试+一轮真臂通过；代码/体积目标达标 | 按 module 逐个切换 |

---

## Part F · 风险与反模式

1. **不要让 LLM 自判止损**（业主文档原意是对的）：阈值/读数必须来自代码模块。
2. **P0–P3 与现有 P0–P4 要映射**：现有 P0 换库/P1 结构/P2 执行配置/P3 ISA/P4 算法，
   业主文档 P2 细化为访存；迁移时保留现有词表做别名，别双轨。
3. **DCU 特化阈值不同**：bandwidth_util 需从 PMC（SQ_INSTS_VMEM_RD/WR、DRAM 有效带宽）算，
   通用 roofline 的 “bw>85%” 不能直接套；先把口径实现并测试，再进 StopPolicy。
4. **brief 不能再当状态源**：它只应是 Blackboard 的渲染视图（否则又回到多源矛盾）。
5. **一次只迁一个 stage**，保留旧路开关；真臂 A/B 对比后才删旧代码。
6. **工具注册表必须 CI 一致**：否则又会漂移成 17/20/6 三套。

---

## Part G · 建议立即执行的三件事（本次只设计，施工待批）

1. **ADR-001 冻结口径**（0.5 天）：roofline 的 achieved/achievable/binding/denominator 定义；
   加 4 条一致性断言测试；把 brief/status/stage_prompt 数字改为读同一函数。
2. **ToolRegistry 单一来源**（0.5-1 天）：20 工具 id 统一（消除 toolbox_list/explore_surfaces/
   engine_status/measure_mode_help/ablate_help 与 TOOLS 的不一致），自动生成：
   MCP server 注册、`loop.py toolbox`、`_TOOLS_OF_TASK`、prompt 提示、brief 工具行、gate 所需 artifact。
3. **开始收体积**：`runs/` 移出卡、删 `.bak`、vendored reference 去重、skills md 合并清单冻结。

> 建议先做 1+2（低风险、收益直接），再进入 Blackboard/Stage（会动运行时，需要真臂 A/B）。
