# 算子优化 Agent：Pipeline + Blackboard 完整设计（2026-12-06）

> 范围：`tookit-skills` 仓库（engine / hooks / skills / cards / harness 接口）。
> 目的：先给出 **review + 盘点 + 完整设计**，经确认后再分阶段施工。
> 数据基线：HEAD `e00f712`（含 2026-12-05 另外几个 agent 的 15 提交 / 232 文件改动）。
> 所有数字均可复核（见附录 A 的取数命令）。

---

## 0. TL;DR

1. **流程/纪律比 attempt-54 时代明显更好**：证据门、ISA sidecar、20 个 MCP 工具真执行、brief 解冻并带读数、status/prompt 同源、14 道门有测试；全量测试 **2064 passed / 1 failed**（code map，已修）。
2. **性能没有更好**：champion 仍是 `impl-kpack` 0.15696 ms；attempt-55~59 的 HIP 实现全部更慢（0.24→3.34 ms）；roofline 的 `achieved_tf` 三次变动（89.67→102.49→54.73），口径不稳定。
3. **体积/复杂度明显膨胀**：engine 33.4k 行、14 道 gate、26 个 skill 目录、126 个 md / 10.6k 行、workspace 152M / `.git` 56M。
4. **工具植入是“点状”的**：真正被硬植入的只有 `pmc/isa/trace`（按 direction 在 run 前强制）；其余 15+ 工具没有任何 stage 级强制或上下文消费。三份“工具清单”还互不一致（17 / 20 / 6 类 task）。
5. **结论**：Stage 不做成 Skill，而是做成「执行契约（代码）」；Skill 收缩为 3 个知识域；引入单一 Blackboard 与单一 ToolRegistry；用 P0–P3 小步迁移，全部可回滚。

---

## 1. 现状 Review：现在 vs attempt-54 前后

### 1.1 量化对比

| 维度 | attempt-54 前后（0fa25e0） | 现在（HEAD e00f712） | 评价 |
|---|---|---|---|
| 性能冠军 | impl-kpack 0.15696 ms | impl-kpack 0.15696 ms | **无变化** |
| 真臂 HIP 最好成绩 | 0.4396 ms（attempt-46，2.79×） | 0.2405 ms（attempt-52，1.53×）；attempt-59 3.34 ms（21×） | 无有效突破，且出现更差实现 |
| 证据强制 | 无（“建议先调工具”） | run 前按 direction 强制 PMC/ISA/trace + `isa_expect` 对账 | **明显更好** |
| MCP 工具 | 10 个只返回使用说明（rc=2） | 20 个全部真执行 | **明显更好** |
| brief | 行数超限被冻结（≈168 行） | auto 区行数上限 + 5 行读数 digest，正常刷新（172 行） | **明显更好** |
| roofline `achieved_tf` | 89.67（长期冻结） | 89.67→102.49→54.73（三次变） | **更差（口径不稳）** |
| 代码/仓库规模 | engine ~32.3k 行 | engine 33.4k 行（+1100）；hooks +457；brief +387 | 膨胀 |
| 测试 | ~1984（含 3–4 环境红） | 2064 passed / 1 failed（code map 已修） | 增加且更稳 |
| 目录/文档 | 26 skill 目录 / 126 md | 同（+新设计文档） | 无改善 |

### 1.2 做对了什么（保留）

1. **“判据不成立时不该产出结论”**：`perf_evidence.py` 把证据从“流程建议”升级为“run 前硬门”，按 direction 要 PMC/ISA/trace，且只认产物+源码指纹，不认调用次数。
2. **ISA sidecar**：`isa_probe` 落盘时带被测源码 sha256，解决“ISA 早于源码”的过期问题。
3. **工具统一目录 + MCP 真执行**：15 个脚本移到 `scripts/tools/`，20 个 MCP 工具不再假执行。
4. **brief 解冻 + 读数 digest**：PMC/ISA/kernel_trace 摘要直接进简报，agent 不必再自己摸。
5. **本次新增的 ISA 断言**：候选声明 `isa_expect`（`mfma>=1`），对账最新 ISA；SIMT FMA 版（`v_fmfa=0`）在 run 前被拦（attempt-59 的 21× 教训）。
6. **门禁有测试**：证据门 22 条、ISA 断言 4 条、tier/gate 回归等。

### 1.3 遗留问题（本次要解决的）

| # | 问题 | 影响 |
|---|---|---|
| P1 | **多套状态源**：brief / summary / stage_prompt / status / knowledge / base.json / roofline 各自渲染 | 数字互相矛盾（roofline 三变），agent 被错误引导 |
| P2 | **门禁点状分布**：14 个 gate + loop 内拒绝 + harness enforce | 重复、难测、误拦与漏拦并存 |
| P3 | **工具注册三套不一致**：toolbox TOOLS 17 / MCP owners 20 / `_TOOLS_OF_TASK` 6 类 | 工具“有名字没植入”，提示与门不同源 |
| P4 | **Stage 概念名不副实**：`stage_prompt` 只有 5 个 action 模板，不是流水线阶段；prompts/instrument 的 task 模板、nextstep 的 task_type 形成三套词表 | agent 不知道“现在到底在哪个阶段、该产出什么” |
| P5 | **skills 边界混乱**：17 张卡 + 9 个支撑 skill 平铺；卡片塞 `runs/`(24M)/`reference/`(1.3M)/`.bak`；126 md/10.6k 行 | 上下文臃肿、拷贝开销、知识重复、难维护 |
| P6 | **止损分散**：escalation 方向预算 / perf_targets ratio / ops_stop 门 / harness budget 四处 | 阈值不一致，LLM 可能被“文字止损”误导 |
| P7 | **无 fallback 契约**：Coder 失败后回 Router 靠 agent 自觉 | 原地重试耗预算（attempt-51/53 实测） |
| P8 | **无单一 Blackboard**：跨轮状态靠 persist 文本回写，易丢/易分叉（attempt-43 曾丢 4KB 记录） | 跨轮不可靠 |

---

## 2. 工具植入盘点（业主最关心的部分）

### 2.1 三份“工具事实”不一致（已核实）

| 来源 | 数量 | 内容/差异 |
|---|---|---|
| `engine/toolbox.py::TOOLS` | **17** | distill_knowledge, card_doctor, explore, design_space, method_options, check_means, check_expect, isa_probe, measure_mode, ablate, check_diagnosis, check_closed_loop, compare_bench, kernel_trace, att_trace, kernel_stack, pmc_counters |
| `engine/mcp_tool_owners.py` | **20** | 上述集合的变体，多 toolbox_list / explore_surfaces / engine_status；名字差异：measure_mode↔measure_mode_help、ablate↔ablate_help |
| `nextstep._TOOLS_OF_TASK` | **6 类 task / 12 条提示** | analyze/direction/implement/ab_test/ablate/isa/claim |

> 结论：**工具清单必须先归一，否则“植入”无从谈起。** 统一到 `tools/registry.py` 后由 CI 保证三处一致。

### 2.2 强制 / 上下文植入矩阵（现状）

| 工具 | MCP | brief | stage_prompt | nextstep 提示 | gate 强制 | 真臂使用（近期） |
|---|---|---|---|---|---|---|
| pmc_counters | ✓ | ✓ | - | ✓ | ✓ 证据门 | attempt-59 1 次 |
| kernel_trace | ✓ | ✓ | - | ✓ | ✓ 证据门+_tool_gate | attempt-59 0 次* |
| isa_probe | ✓ | - | - | ✓ | ✓ 证据门+isa_expect | attempt-59 2 次 |
| att_trace | ✓ | - | - | ✓(ablate) | ✓ 部分方向 | 0 |
| kernel_stack | ✓ | - | - | - | ✓ 部分方向 | 0 |
| measure_mode(_help) | ✓ | ✓ | - | ✓(ab_test) | - | 0 |
| method_options | ✓ | - | - | ✓(implement) | - | 0 |
| design_space | ✓ | - | ✓ | ✓(direction) | - | 0 |
| explore / explore_surfaces | ✓ | - | - | ✓(direction) | - | 0 |
| compare_bench | ✓ | - | - | ✓(ab_test) | - | 0 |
| ablate(_help) | ✓ | ✓ | ✓ | ✓(ablate) | - | 0 |
| check_means / check_expect | ✓ | - | - | - | - | 0 |
| check_diagnosis / check_closed_loop | ✓ | - | - | ✓(claim) | - | 0 |
| distill_knowledge | ✓ | ✓ | - | - | - | 0 |
| card_doctor | ✓ | - | - | - | - | 0 |
| engine_status / toolbox_list | ✓ | - | - | - | - | 0 |

\* attempt-59 的 MCP 总计 3 次（isa×2 + pmc×1），见 handoff；attempt-61 前 23 次调用 0 次 MCP。

### 2.3 缺口：按 stage 的“必需工具/产物”尚不存在

| Stage | 应有必选工具（产物） | 现状 |
|---|---|---|
| S0 Intake | card_doctor / check_expect / measure_mode | 无 stage 契约 |
| S1 Profile | kernel_trace + pmc_counters + isa_probe（+att_trace/kernel_stack 诊断） | 仅 direction 证据门 |
| S2 Route | explore_surfaces + method_options + design_space | 仅 nextstep 文案 |
| S3 Select/Plan | measure_mode + derive_hip_plan | strategy.py 有，未接 stage |
| S4 Implement | isa_probe(isa_expect) + ablate（多改动归因） | 一半（证据门+ISA 断言） |
| S5 Verify | compare_bench + check_means/check_expect + trace 复测 | 无 |
| S6 Sediment | distill_knowledge + check_closed_loop/check_diagnosis | 无（attempt-59 沉积断） |

---

## 3. 设计原则（12 条）

1. **单一事实源**：Blackboard 是运行时唯一状态；brief/status/stage_prompt 只是渲染视图。
2. **Stage 是契约不是知识**：skill = 被动知识；stage = 主动执行契约（requires/tools/produces/gate/fallback）。
3. **缺证据不进下一 stage**：stage gate 按 registry 的 artifact 判，不靠模型自觉。
4. **工具单一注册表**：20 条 ToolSpec 生成 MCP/toolbox/提示/brief/gate，CI 校验一致。
5. **止损代码化**：阈值与读数来自模块，不允许 LLM 自判“打满即停”。
6. **失败必须有回退目标**：S4 失败→S2（记机制 refute），不是原地重试到死。
7. **上下文切片**：每 stage 注入 ≤60 行，只含目标/当前最好/瓶颈/必需工具/历史摘要/预算。
8. **可重放**：stage 输入只依赖 blackboard+artifacts，不依赖上一 stage 对话历史。
9. **数据/知识分离**：cards 只放题面数据；skills 只放可复用知识；runs/evidence 放 state/。
10. **小步迁移、影子运行**：新路径先只读双跑对账，A/B 后再切换；开关默认旧路。
11. **DCU 特化**：bandwidth_util 等阈值必须从 PMC 口径算，不套通用 GPU 数字。
12. **每个删除都有测试兜底**：迁移前先补 characterization tests（CLI 输出、brief digest、gate 行为）。

---

## 4. 目标架构

### 4.1 模块树

```
Plugins/ops/
  engine/                      # 只留编排与 CLI
    loop.py                    # <=1k 行：参数解析 + 子命令转发（不再含业务）
    cli.py
  pipeline/
    blackboard.py              # schema + 读写 + 渲染（brief/status/stage_prompt）
    contracts.py               # StageSpec / ToolSpec / ArtifactKind / BlackboardView
    scheduler.py               # stage 序列、requires 检查、produces 校验、fallback
    stages/
      s0_intake.py
      s1_profile.py
      s2_route.py
      s3_select_plan.py
      s4_implement.py
      s5_verify.py
      s6_sediment.py
    stop_policy.py             # 唯一止损策略（阈值+动作矩阵）
  tools/
    registry.py                # 20 条 ToolSpec（单一来源）
    runners/                   # 原 scripts/tools/*（17 个执行器）
  gates/
    safety.py                  # 写权/预算/契约/伪造卡/路径（常开、便宜）
    stage.py                   # registry 驱动：本 stage 必需 artifacts 新鲜
    evidence.py                # 性能证据/ISA 断言（原 perf_evidence）
  prompts/
    stages/<stage>.md          # 5-7 个模板，只含 <role>/<rules>；context 由 blackboard 渲染
    safety.md                  # 全局硬规则（预算/写权/口径）
cards/<op>/                    # 只放“题面”：contract/shapes/bench/baselines/adapters/candidates(拆分)
state/<host>/<op>/             # runs/ evidence/ blackboard.json（gitignored，跨轮稳定）
skills/                        # 支撑知识 <=3 个（见 §9）
```

### 4.2 数据流

```
S0 Intake ──spec/baseline──▶ S1 Profile ──roofline+evidence──▶ S2 Route
     ▲                                                          │ route_decision
     │                                                          ▼
S6 Sediment ◀──verdict/knowledge── S5 Verify ◀──impl+receipts── S4 Implement ◀──plan── S3 Select/Plan
     ▲                                                          │
     └────────────── next iteration（未达标且未完）◀────────────┘
每步：requires 检查 → 注入 context → 执行 tools/actions → 校验 produces → stage gate → blackboard.commit
     stop_policy.tick() 在每步后判定：继续 / 回退 / finish
```

### 4.3 与现状资产映射

| 现有资产 | 去向 |
|---|---|
| `perf_evidence.py` | `gates/evidence.py`（保留 API，加 stage 包装） |
| `perf_targets.py` ratio/门 | `stop_policy.py` + `S5 Verify` gate |
| `escalation.py` 方向预算/升级链 | `S2 Route` 的 direction 状态查询 |
| `nextstep.py` 的 plan_next | 拆为 `S2/S3` 的 `next_action` 生成（保留 CLI 兼容层） |
| `persist.py` 12 步 | `S6 Sediment` 的子步骤（先包一层，不重写） |
| `hooks/ops_gate.py` 14 门 | 按性质拆：safety（6）/ stage（由 registry 生成）/ evidence（2） |
| `scripts/brief.py` | 只做“Blackboard → 文本”渲染器 |
| `stage_prompt.py` + 5 action 模板 | 替换为 `pipeline/blackboard.py::render_stage()` + 7 个 stage 模板 |
| `candidates.yaml` / `knowledge/` / `runs/` | candidates 拆分+移 state；knowledge 保留在卡；runs 移 state |
| `skills/op-hip-compile`、`cuda-to-hip` 外部 skill | 合并进 `skills/hip-kernel` |

---

## 5. 核心数据结构

### 5.1 Blackboard

```python
@dataclass
class Blackboard:
    spec: CardSpec                  # contract/shapes/bench/baselines 的 sha 与路径
    stage: StageId                  # 当前 stage（唯一游标）
    iteration: int
    roofline: RooflineSnapshot      # binding/bound/achieved/achievable/ceiling + denominator_policy
    evidence: dict[ArtifactKind, ArtifactRef]   # pmc/isa/trace/design/calib...
    candidates: list[CandidateState]            # id/level/direction/status/expect/cost/isa_expect
    history: list[TrialRef]         # 最近 N 次：strategy/tag/decision/cand_ms/base_ms/Δ
    best: BestKnown                 # tag/ms/shape/sha（champion）
    stop: StopState                 # 由 stop_policy 计算（reason/action）
    next_action: Action             # 引擎唯一输出
    warnings: list[str]

@dataclass
class ArtifactRef:
    kind: str; path: str; sha256: str; ts: str; producer: str   # 工具 id
```

**约束**：`brief/status/stage_prompt/report 摘要` 只能调用 `bb.render(view)`，禁止各自再读文件拼数字。

### 5.2 ToolSpec / StageSpec

```python
@dataclass(frozen=True)
class ToolSpec:
    id: str                       # e.g. "pmc_counters"
    mcp_name: str                 # e.g. "pmc_counters"
    stage: tuple[StageId, ...]    # 归属 stage（可多）
    collects: ArtifactKind        # 产物类型：pmc/isa/trace/design/calib/sediment
    freshness: Freshness          # 源码 sha + ttl
    cost: str                     # cheap/mid/expensive
    prompt: str                   # 一句话用途（生成提示用）
    owner_gate: str               # 哪个 gate 消费它

@dataclass(frozen=True)
class StageSpec:
    id: StageId
    purpose: str
    requires: tuple[ArtifactKind, ...]
    tools: tuple[str, ...]        # ToolSpec.id
    produces: tuple[ArtifactKind, ...]
    gate: Callable[[Blackboard], list[str]]
    fallback: Fallback            # retry_max + goto_stage + mark_refuted
    prompt_template: str          # prompts/stages/<id>.md
```

### 5.3 每个 Stage 的 8 个槽位（通用组成）

| 槽位 | 内容 | 由谁保证 |
|---|---|---|
| `purpose` | 一句话职责，只做这件事 | 设计评审 |
| `requires` | 入口 artifact 类型+新鲜度+源码指纹 | scheduler 检查 |
| `tools` | 强制工具（每个绑定 collects），来自 registry | stage gate 校验产物 |
| `context` | 注入的 ≤60 行 Blackboard 切片 | `render_stage(bb)` |
| `actions` | 允许的引擎动作白名单（命令+参数范围） | scheduler/loop 校验 |
| `produces` | 出口 artifact（路径+sha） | scheduler 写 blackboard |
| `gate` | 出口硬门（问题清单） | 不满足→fallback |
| `fallback` | 重试上限 / 回退 stage / 是否记 refute / 是否 stop | stop_policy |

**上下文切片统一 6 块**（缺的显示 —）：
1. 目标（卡/形状/must_beat）
2. 当前最好（tag/ms/shape/record sha）
3. 瓶颈画像（binding + 关键 PMC/ISA 摘要 + 新鲜度）
4. 本 stage 必需工具与产物（registry 生成，含可复制命令）
5. 历史摘要（最近 3 次 trial 的 strategy/decision/Δ + 已封方向）
6. 预算/停止条件（墙钟、成本、refute 额度）

---

## 6. 各 Stage 详细设计

### S0 Intake — 确认“这题能测、口径对、基线可跑”

| 项 | 内容 |
|---|---|
| requires | `CardSpec`（contract/shapes/bench/baselines + sha） |
| tools | `card_doctor`（环境/卡可用）、`measure_mode`（口径）、`check_expect`（数值期望） |
| produces | `spec`、`baseline_receipt` |
| gate | 契约合法；卡与依赖可用；基线 receipt 可 claim；口径唯一（event_batched） |
| fallback | 缺依赖→带错误清单结束；口径冲突→回填 spec 修复（不进 S1） |
| 常见错误 | 拿题面旧基线当 champion；口径混用；没确认 GPU 独占 |

### S1 Profile — 把“为什么慢”变成可复核画像

| 项 | 内容 |
|---|---|
| requires | spec、baseline_receipt |
| tools | `kernel_trace`（各 kernel 占比）、`pmc_counters`（瓶颈轴）、`isa_probe`（ISA sidecar）；stall 可疑时 `att_trace`/`kernel_stack` |
| produces | `roofline_snapshot`、`evidence{pmc,isa,trace}`（带源码 sha） |
| gate | 证据齐且新鲜；`binding` 与 PMC 不矛盾；ISA 与源码指纹一致；一致性断言 `achieved ≤ ceiling ≤ achievable`；利用率读数可复算 |
| fallback | 证据过期→重采；口径矛盾→回 S0 冻结分母（禁止带病路由） |
| 常见错误 | 用 mtime 判 ISA 新鲜；拿旧 PMC 归因新代码；binding 与 bound 混用 |

### S2 Route — 在“已证伪/候选/瓶颈”里选下一方向

| 项 | 内容 |
|---|---|
| requires | roofline_snapshot、direction 状态、候选池 |
| tools | `explore_surfaces`（攻击面+已封方向）、`method_options`（方法+失效原因）、`design_space`（空间枚举） |
| produces | `route_decision`（level/direction/shortlist + 理由 + 已排除项） |
| gate | 候选已登记且 direction 未封；`change_scope` 单改动；`cost_account` 非 net_negative；跳级需 `skip_level_reason/evidence`；语言与 strategy.py 一致 |
| fallback | 无可做→P0 换库/换语言/换算法分支；方向全封→stop_policy 判停 |
| 常见错误 | 不枚举就选方向；对已封方向重试；P0 换库被当性能结论 |

### S3 Select / Plan — 选语言与实现形态，给可验收预算

| 项 | 内容 |
|---|---|
| requires | route_decision、roofline |
| tools | `measure_mode`（口径）、`derive_hip_plan`（公式推导 tile/VGPR/LDS 预算）、可选编译沙盒 |
| produces | `plan`：语言/tile/每 CTA 驻留/目标 us/`isa_expect`/单一 `change_scope`/`cost_account` |
| gate | plan 数字可由公式/实测复算；`isa_expect` 已声明；预期收益有依据；不写“预置答案参数”，只写推导约束 |
| fallback | 推不出收益→回 S2 换方向；语言门冲突→重新选 |
| 常见错误 | 直接抄参数当“预置答案”；tile 与 VGPR 预算矛盾；没有验收指标 |

### S4 Implement — 按 plan 落地最小改动

| 项 | 内容 |
|---|---|
| requires | plan、证据 sidecar |
| tools | `isa_probe`（对账指令真的出现）；`ablate`（仅当声明多改动时拆归因） |
| produces | `impl_artifacts`（代码+构建+ISA sidecar） |
| gate | 可编译；语言/实现一致；`isa_expect` 对账通过；禁用模式检查（整层换库/dense-N×/多趟 HBM）；写权/路径安全 |
| fallback | 重试 ≤2（带编译/ISA 错误）；仍失败→回 S2，并把该做法记 refuted 机制 |
| 常见错误 | VGPR 暂存替代 async copy；SIMT FMA（v_mfma=0）；重复 run 同一命令 |

### S5 Verify — 用引擎口径裁决“是否更好”

| 项 | 内容 |
|---|---|
| requires | impl_artifacts、baseline |
| tools | `compare_bench`、`pmc/trace`（复测归因）、`check_means`/`check_expect`（精度）、`check_closed_loop`/`check_diagnosis`（结论链） |
| produces | `receipts` + `verdict`（ACCEPTED/REJECTED/INCONCLUSIVE + 显著性） |
| gate | 精度过硬；口径与五元组齐全；显著性够；可 claim；报告有证据引用 |
| fallback | 未通过→记 refuted/direction refutes，回 S2；通过→promote 并进 S6 |
| 常见错误 | 奖励脏分母；噪声当收益；不记 refute 就换方向 |

### S6 Sediment — 把结论变成下一轮可用的机制/知识

| 项 | 内容 |
|---|---|
| requires | verdict、refuted、新证据 |
| tools | `distill_knowledge`、`check_closed_loop` |
| produces | `knowledge_update`（mechanism/refuted/brief/direction counts） |
| gate | 新 refute 必带 mechanism/PMC 引用；brief/status 由同一 blackboard 渲染一致；沉积断=门拒 |
| fallback | 沉淀失败→标 blocked（不许静默丢）；下一轮从 S0/S2 继续 |
| 常见错误 | 只写“试过，慢”；不更新方向计数；knowledge 与账本分叉 |

---

## 7. ToolRegistry（单一来源，20 工具归一）

### 7.1 归并规则

1. 以 MCP 名为主键；`measure_mode_help`/`ablate_help` 与 `measure_mode`/`ablate` 合并为一条（`help` 由 `toolbox --show` 渲染，不再单独占 id）。
2. `toolbox_list`/`engine_status` 不是“性能工具”，归 `meta` 类，不参与 stage 强制，只在状态页出现。
3. `explore_surfaces` 与 `explore` 合并为 `explore`（surfaces 为其子命令）。
4. 每条记录：`id / mcp_name / stages / collects / freshness / cost / prompt / owner_gate`。
5. 生成物（全部自动）：
   - `scripts/mcp_toolbox_server.py` 的 `@mcp.tool()` 注册
   - `loop.py toolbox --all/--show` 列表
   - `nextstep._TOOLS_OF_TASK`（按 stage 取）
   - `brief` 的“工具读数”行
   - `gates/stage.py` 要求的 artifact 集合
6. CI：`test_tool_registry.py` 断言 20 条在 5 个消费点都一致（替代手写 `mcp_tool_owners.py`）。

### 7.2 每 Stage 的工具（目标）

| Stage | tools |
|---|---|
| S0 | card_doctor, measure_mode, check_expect |
| S1 | kernel_trace, pmc_counters, isa_probe（att_trace/kernel_stack 可选） |
| S2 | explore, method_options, design_space |
| S3 | measure_mode, derive_hip_plan（脚本，非 MCP） |
| S4 | isa_probe, ablate（条件） |
| S5 | compare_bench, pmc_counters/kernel_trace（复测）, check_means, check_expect, check_closed_loop, check_diagnosis |
| S6 | distill_knowledge, check_closed_loop |

---

## 8. Gate 分层（14 → ≤6）

| 层 | 数量 | 内容 | 特点 |
|---|---|---|---|
| `gates/safety.py` | 5 | 写权/预算/契约/伪造卡/写路径 | 常开、便宜、不依赖 stage |
| `gates/stage.py` | 1（registry 驱动） | 本 stage 的 requires/produces 齐全且新鲜 | 数据驱动，新增 stage 零代码 |
| `gates/evidence.py` | 2 | 性能证据（pmc/isa/trace）+ ISA 断言 | 归 S1/S4 |
| ~~旧 14 门~~ | 0 | read-loop/masked-stderr/repeat-run 等改为 prompt 提示或并入 safety | 删旧代码 |

保留的“行为提示”不进 gate（避免误拦）：`read_loop`/`masked_stderr`/`repeat_run` 进 `prompts/safety.md` + brief 顶部；只保留真正会产出错误结论的门。

---

## 9. StopPolicy（唯一止损）

```python
THRESHOLDS = {
  "achieved_ratio_target": 0.70,     # achieved/achievable（与现有 ACHIEVED_RATIO_TARGET 对齐）
  "bandwidth_util_max": 0.85,        # 从 PMC 计算（DCU 有效带宽口径）
  "compute_util_max": 0.75,
  "max_direction_refutes": 2,
  "budget_wall_s": 2400,
  "stagnation_rounds": 2,
}

ACTIONS = {
  "achieved_ratio": "finish: 已达标，交付 + 报告",
  "all_directions_dead": "改路线：P0 换库/换语言/换算法（不是只 stop）",
  "budget": "交付当前最好 + 报告未达标",
  "stagnation": "回 S2（换方向）/ 或 finish if 无新方向",
}
```

- 判断函数只读 Blackboard（roofline/evidence/history），不读模型文字。
- 现状 4 处判停（escalation / perf_targets / ops_stop / harness budget）合并。
- `bandwidth_util` 计算必须给公式与采样方法，并用一条测试固定；DCU 的“打满”阈值不套通用 GPU。

---

## 10. Skills 重构（3 个知识域，不做 per-stage skill）

| skill | 内容 | 上限 |
|---|---|---|
| `auto-iteration` | 流程总则、五元组口径、证据期望、门禁语义、P0–P4 词表与升级链 | SKILL.md ≤120 行 |
| `hip-kernel` | HIP/CUDA 迁移、mfma/async-copy/LDS swizzle、DCU 踩坑（合并 op-hip-compile + cuda-to-hip） | SKILL.md ≤120 行 + references ≤3 |
| `perf-roofline` | roofline/PMC/ISA 读数解释、denominator 口径、binding 判定、止损语义 | SKILL.md ≤120 行 |

- **卡片不再有 SKILL.md**：卡只放题面数据；brief 由 Blackboard 生成。
- 支撑目录从 9 个合并到 3 个；其余知识进 references（不要新开 skill）。
- Stage 专属小知识：`pipeline/knowledge/stages/<stage>.md`（≤40 行），由引擎内联注入；增长到长文时进 references。

---

## 11. 体积压缩计划

| 项 | 现状 | 动作 | 目标 |
|---|---|---|---|
| `cards/.../runs/` | 24M（未跟踪） | 移 `state/`，harness 不拷 | −24M working |
| `kernels/reference/`（每卡） | 1.3M | 移到共享 `skills/hip-kernel/reference/` | −1.3M/卡 |
| `candidates.yaml.bak-*` | 52K | 删（history 已有） | −52K |
| `__pycache__`/`._*` | 多 | `.gitignore` + 清理（本轮已清 3 个 AppleDouble） | 0 |
| `.git` 历史 | 56M | `git gc`；可选 filter-repo 清大文件 | ≤25M |
| skills md | 126 / 10.6k 行 | 合并到 3 skill + 卡数据 | ≤40 / ≤4k |
| engine | 33.4k 行 | 拆 pipeline（loop 1k、nextstep/persist 减半） | ≤20k |
| hooks | 2.5k / 14 gates | 合并到 gates/{safety,stage,evidence} | ≤0.9k / ≤6 门 |

---

## 12. 迁移计划（小步、可回滚）

| 阶段 | 任务 | 验收 | 回滚 |
|---|---|---|---|
| **P0（约 1 天）** | ① ADR-001 冻结 roofline/denominator + 一致性断言测试；② ToolRegistry 单源（生成 MCP/toolbox/提示/brief/gate，CI 校验）；③ 体积清理（runs 出卡、删 .bak、reference 去重；清 pycache/._*） | 新测试绿；brief/status 数字同源；20 工具 5 处一致；workspace 下降 | 纯新增/删除，可 revert |
| **P1（约 1–2 天）** | Blackboard v0（schema + 只读渲染 brief/status/stage_prompt）；StopPolicy 单源（影子模式，双跑对账） | 同一 attempt 双渲染 diff=0；停判回归测试；真臂 1 轮无回归 | 开关 `OPS_BB=0` 回旧路 |
| **P2（约 2–3 天）** | StageSpec + scheduler；先 profile/route 影子执行，再 implement/verify；旧 14 门逐步迁到 stage gates | 真臂 A/B：同卡同 seed 对比工具覆盖、误拦率、性能不降 | 影子只观测 |
| **P3（约 2–3 天）** | 拆 loop/nextstep/persist；skills 合并；删旧模板/旧门；代码量/体积达标 | 全量测试 + 一轮真臂通过；体积/LOC 目标 | 按 module 切换 |

**每阶段必须补的 characterization tests**：CLI 输出快照、brief digest 快照、gate 行为矩阵、roofline 一致性、工具注册一致性、stage 渲染唯一性（同卡 3 stage 必须不同）。

---

## 13. 与业主设计文档的对应/差异

| 业主文档 | 本设计 | 差异说明 |
|---|---|---|
| Stage1 Profiler | S1 Profile | 一致；证据门已有基础 |
| Stage2 Router | S2 Route | 增加“已证伪方向枚举/方法清单/设计空间”强制 |
| Stage3 Selector | S3 Select/Plan | 增加 `derive_hip_plan` 公式预算与 `isa_expect` |
| Stage4 Coder | S4 Implement | 增加 ISA 断言与禁用模式门 |
| Stage5 Validator | S5 Verify | 增加五元组/显著性/精度三重门 |
| Blackboard | `state/blackboard.json` | **新增**（现在多源） |
| Stop condition | `stop_policy.py` | 统一 4 处判停 |
| 海光特化先验 | `skills/hip-kernel` + card knowledge | 保留，但不再散落 126 md |
| Coder 失败→Router fallback | `StageSpec.fallback` | 显式契约，不靠 agent 自觉 |

---

## 14. 风险与反模式

1. **不要让 LLM 决定 stop**：阈值/读数必须来自模块（业主原意正确，但实现必须代码化）。
2. **P0–P3 与现有 P0–P4 要映射**：保留别名，避免双词表。
3. **DCU 阈值不能套通用 GPU**：bandwidth_util 需从 PMC 定义+测试。
4. **brief 只做渲染**：否则又回到多源矛盾。
5. **一次迁一个 stage**：影子模式 + 真臂 A/B 后再删旧代码。
6. **工具注册表必须 CI 一致**：否则又漂移成 17/20/6。
7. **不要给 stage 写长文档**：规则 ≤40 行，知识放 references。

---

## 15. 建议立即执行的 P0（等业主确认）

1. **ADR-001：冻结 roofline 口径**（achieved/achievable/binding/denominator），加 4 条一致性断言测试，brief/status/stage_prompt 统一读同一函数。
2. **ToolRegistry 单一来源**（20 条）：生成 MCP/toolbox/提示/brief/gate；CI 校验；删除手写 `mcp_tool_owners.py`。
3. **体积清理**：`runs/` 移出卡、删 `.bak`、reference 去重、清 pycache/AppleDouble；`git gc`。

---

## 附录 A · 取数命令

```bash
# 仓库规模
du -sh /workspace/tookit-skills
git count-objects -vH
# 模块 LOC
wc -l Plugins/ops/engine/*.py | sort -n | tail
wc -l Plugins/ops/hooks/*.py
# 工具注册三份
python3 - <<'PY'  # 需要 repo 路径
import importlib.util, ast, re
from pathlib import Path
R = Path('/workspace/tookit-skills')
spec = importlib.util.spec_from_file_location('tb', R/'Plugins/ops/engine/toolbox.py')
tb = importlib.util.module_from_spec(spec); spec.loader.exec_module(tb)
print('TOOLS', [t.get('id') for t in tb.TOOLS])
print('owners', len(ast.literal_eval(re.search(r'^[A-Z_]+\s*=\s*(\{.*?\n\})', (R/'Plugins/ops/engine/mcp_tool_owners.py').read_text(), re.S|re.M).group(1))))
PY
# 与 attempt-54 前后 diff
git diff --stat 0fa25e0..HEAD | tail -1
# skills md 行数
find Plugins/ops/skills -name '*.md' | wc -l
find Plugins/ops/skills -name '*.md' -exec cat {} + | wc -l
```

## 附录 B · StageSpec 示例

```python
S4_IMPLEMENT = StageSpec(
    id="s4_implement",
    purpose="按 plan 落地最小改动，并证明声明的指令真的出现",
    requires=("plan", "pmc", "isa"),
    tools=("isa_probe", "ablate?"),
    produces=("impl_code", "build", "isa_sidecar"),
    gate=s4_gate,          # 编译 ok / 语言一致 / isa_expect 过 / 禁用模式 / 写安全
    fallback=Fallback(retry_max=2, goto="s2_route", mark_refuted=True),
    prompt_template="prompts/stages/s4_implement.md",
)
```

## 附录 C · 迁移检查清单（每阶段）

- [ ] 新增测试（characterization + stage gate 矩阵 + registry 一致）
- [ ] 影子模式双跑对账（同 attempt 双渲染 diff=0）
- [ ] 真臂 A/B（工具覆盖 ≥ 旧路；误拦率不升；性能不降）
- [ ] 体积/LOC 目标检查
- [ ] 旧代码删除前已保留回滚开关 ≥1 轮真臂
