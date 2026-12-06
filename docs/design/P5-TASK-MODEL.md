# P5 Task 模型（TaskSpec / Instrument / loader）设计（2026-12-06，P5-A）

> **状态**：P5-A 已落地（纯新增、未接运行时）。业主 rev6 最终结构：**契约与 prompt 按职责
> 分目录**；`task.py` 只放机器契约，`prompts/tasks/<task>.md` 放 prompt + instrument 文本，
> `pipeline/task_registry.py` 只做 loader（严格校验 + 缓存）。
> **基础**：main `41ca65b`；配套 `2026-12-06-pipeline-blackboard-design.md`（v2，去 stage 层）
> 与 `P5-TASK-PROMPTS.md`（12 task 的 instrument 草案）。
> **边界**：不改 loop/nextstep/persist/hooks/stage_registry/scheduler，不删旧代码，不接 CLI；
> 执行归 P5-B 的 executor。

---

## 1. 职责划分（唯一真源）

| 文件 / 目录 | 职责 | 内容 | 禁止 |
|---|---|---|---|
| `Plugins/ops/tasks/<task>/task.py` | **机器契约** | `SPEC = TaskSpec(task_type/phase/purpose/upstream/downstream/tools/gate/hook_gates/command/executor/fallback/retryable)` | prompt 正文、instrument、`def run/execute`、I/O、GPU、网络、import 副作用 |
| `Plugins/ops/prompts/tasks/<task>.md` | **prompt + instrument 文本** | YAML front-matter 六字段（objective/steps/acceptance/prohibited/output_contract）+ 正文（动作指南/示例/反模式） | `2>/dev/null`、`OPS_GATE_PERF_EVIDENCE=off`、绕门提示 |
| `Plugins/ops/pipeline/task_registry.py` | **loader** | 扫描 import 12 个 task.py 取 `SPEC` → 读 prompt 解析 front-matter 为 `Instrument` → **注入** `instrument` + `prompt_addendum` → `TASKS: dict[TaskType, TaskSpec]` + `Phase` + `prompt_key()` + `phase_for()` + `task_for_phase()` | 执行、读卡/账本、import engine |
| `Plugins/ops/prompts/states/`（P5-B） | 生命周期模板 5 份 | `no_candidate/has_candidate/has_champion/blocked/stop` | 本轨不创建 |
| `Plugins/ops/prompts/global.md`（P5-B） | 全局硬规则 | 不读 engine 内部/不绕门/不造假/命令规范 | 本轨不创建 |
| P5-B `executor`（未来） | **执行层** | validate(upstream/gate) → render(prompt+instrument+command) → dispatch(agent/mcp/auto) → 记录 artifacts | 不在 task.py 里 |

**为什么拆开**：契约会被代码/测试消费（必须是纯数据、import 零副作用）；prompt 是文案
（会被 P5-B 迭代、要人读/评审）。混在一个文件里会让「改一句 prompt」也动到契约模块。

## 2. 目录树

```
Plugins/ops/
  tasks/                          # 机器契约（本轨新增）
    README.md                     # 12 task 索引表
    card/task.py                  # SPEC = TaskSpec(...)
    analyze/task.py
    direction/  implement/  ab_test/  ablate/  isa/
    paired/  claim/  promote/  deliver/  sediment/
  prompts/
    tasks/                        # prompt + instrument（本轨新增占位）
      card.md analyze.md direction.md implement.md ab_test.md ablate.md
      isa.md paired.md claim.md promote.md deliver.md sediment.md
    stages/                       # 旧 5 份状态模板（v1 兼容；P5-B 迁到 states/）
  pipeline/
    task_registry.py              # loader（本轨新增）
```

- 不用 YAML 契约 / JSON schema：**Python 即 schema**，形状校验复用
  `TaskSpec.validate()` / `Instrument.validate()` / `contracts` 的解析助手。
- `tasks/README.md` 是 12 行索引（task × phase × upstream/downstream × gate × executor ×
  tools × command），不参与加载，只供人读。

## 3. loader 行为（`pipeline/task_registry.py`）

```
load_all(tasks_root=TASKS_ROOT, prompts_root=PROMPTS_ROOT)
  1) 目录覆盖：tasks/<12 个 TaskType>/ 必须齐全；未知目录/孤儿 prompt → 报错
  2) 目录内容：每个 task 目录只允许 task.py（prompt 正文按职责在 prompts/tasks/）
  3) import task.py（importlib，按路径 sha1 命名；失败清理 sys.modules）→ 取 SPEC
  4) SPEC 必须是 TaskSpec 且 task_type 与目录名一致（machine 契约校验）
  5) 读 prompts/tasks/<task>.md：
       - 首行/闭合 '---' 的 YAML front-matter；六字段齐全且非空、无多余字段
       - 正文非空；禁止词（2>/dev/null、OPS_GATE_PERF_EVIDENCE=off）直接拒绝
  6) 注入：instrument=Instrument(front-matter) + prompt_addendum='Plugins/ops/prompts/tasks/<task>.md'
  7) 全量 validate()（枚举/ArtifactKind/工具绑定/gate/hook/executor/fallback/retryable）
  8) 任何问题**一次性汇总**后抛 TaskRegistryError（不静默、不部分加载）；成功则缓存
```

- **缓存**：同一 `(tasks_root, prompts_root)` 的第二次 `load_all()` 返回**同一对象**；
  `clear_cache()` 清缓存并把模块级 `TASKS` 同步为默认 root 重新加载的结果。
- **严格失败**（测试逐条覆盖）：缺目录 / 缺 task.py / import 抛错 / SPEC 类型错 /
  prompt 缺失 / front-matter 缺字段 / 正文空 / 禁止词 / task 目录多余文件 / 未知目录 /
  孤儿 prompt。
- 测试可用临时目录：`load_all(tasks_root=..., prompts_root=...)`，便于负例构造。

## 4. task.py 声明规范

```python
# Plugins/ops/tasks/card/task.py（示意；实际 12 份同构）
from pipeline import contracts as C
from pipeline.task_registry import Executor, Phase, TaskSpec, TaskType, ToolBinding

SPEC = TaskSpec(
    task_type=TaskType.CARD,
    phase=Phase.INTAKE,
    purpose="建/修复卡面：题面、形状、基准、基线可复核且可 claim",
    upstream=(C.ArtifactKind.SPEC,),
    downstream=(C.ArtifactKind.SPEC, C.ArtifactKind.BASELINE_RECEIPT),
    tools=(ToolBinding("card_doctor", None), ToolBinding("measure_mode", C.ArtifactKind.CALIB)),
    gate="s0_intake_gate",
    hook_gates=("_fake_card_gate", "_read_loop_gate"),
    command="python3 -I scripts/op_bootstrap.py --from-task {card}",
    executor=Executor.AUTO,
    fallback=C.Fallback(retry_max=1, stop=True),
    retryable=True,
)
```

- 顶层只允许：module docstring、import（`__future__/sys/pathlib/pipeline`）、`_OPS` 常量、
  `sys.path` 引导 `if`、`SPEC = TaskSpec(...)`；**不允许函数/类/执行块**。
- `instrument` 与 `prompt_addendum` 由 loader 注入；task.py 里显式传它们会被校验拒绝
  （避免 12 份文件手抄同一路径/文案）。

## 5. prompt 文件规范（`prompts/tasks/<task>.md`）

```markdown
---
objective: 建/修复卡面（SPEC），使 contract/shapes/bench/baselines 可复核并产出可 claim 基线
steps:
- 用 `python3 -I scripts/op_bootstrap.py --from-task {card}` 生成 6 件套骨架
- ...
acceptance:
- SPEC 六件套齐全且 CardSpec.validate() 无问题
- ...
prohibited:
- 手写 bench 数字或伪造基线收据
- ...
output_contract: 卡目录 6 件套 + 首条 baseline 记录（runs/loop/*.jsonl）
---

# card —— 动作指南
（正文：动作指南 / 示例命令 / 反模式 / 输出契约；P5-B 填全）
```

- **六字段即 Instrument**；`steps` 3–6 条、其余非空单行；loader 严格解析。
- 正文 P5-A 是完整占位（非空），P5-B 再按 `P5-TASK-PROMPTS.md` 扩成 ≤20 行的规则/示例。
- 全文禁止 `2>/dev/null`、`OPS_GATE_PERF_EVIDENCE=off`（测试 + loader 双查）。

## 6. 12 行 TaskSpec 表

> `gate` 是**过渡映射**（业主裁决 Q2）：暂用现有 sN_* stage gate，P5-C 改名 task gate。
> `executor` 取值 `auto/agent/mcp`（P5-A 默认值，P5-B executor 消费）。

| # | task | phase（展示） | executor | upstream | downstream | gateway（过渡） | tools |
|---|---|---|---|---|---|---|---|
| 1 | `card` | intake | auto | spec | spec, baseline_receipt | s0_intake_gate | card_doctor, measure_mode, check_expect |
| 2 | `analyze` | profile | auto | spec | roofline_snapshot, pmc, trace, isa | s1_profile_gate | kernel_trace, pmc_counters, isa_probe |
| 3 | `direction` | route | agent | roofline_snapshot, pmc | design, route_decision | s2_route_gate | explore, design_space, method_options |
| 4 | `implement` | implement | agent | route_decision, plan | impl_code, build, isa_sidecar | s4_implement_gate | derive_hip_plan, isa_probe, ablate(可选) |
| 5 | `ab_test` | verify | auto | impl_code, plan | receipts, bench, verdict | s5_verify_gate | compare_bench, measure_mode, kernel_trace |
| 6 | `ablate` | verify | auto | receipts, impl_code | ablation | s5_verify_gate | ablate, att_trace |
| 7 | `isa` | implement | mcp | impl_code, build | isa, isa_sidecar | s4_implement_gate | isa_probe |
| 8 | `paired` | verify | auto | receipts | verdict | s5_verify_gate | compare_bench, pmc_counters |
| 9 | `claim` | sediment | auto | receipts, verdict | verdict（TODO） | s6_sediment_gate | check_closed_loop, check_diagnosis |
| 10 | `promote` | sediment | auto | verdict（TODO） | baseline_receipt | s6_sediment_gate | compare_bench |
| 11 | `deliver` | sediment | auto | verdict, bench | bench（TODO：report 未建模） | s6_sediment_gate | compare_bench, measure_mode |
| 12 | `sediment` | sediment | mcp | verdict, receipts | closed_loop | s6_sediment_gate | distill_knowledge, check_closed_loop |

**命令模板**（`SPEC.command`）：

| task | command |
|---|---|
| card | `python3 -I scripts/op_bootstrap.py --from-task {card}` |
| analyze | `python3 -I Plugins/ops/skills/op-roofline/derive.py -C {card} --shape {shape}` |
| direction | 编辑 `candidates.yaml` 后 `python3 -I Plugins/ops/engine/loop.py -C {card} next` |
| implement | 写 impl 并注册 variant → `python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}` |
| ab_test | `python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}` |
| ablate | `python3 -I Plugins/ops/engine/loop.py -C {card} ablate --champion {tag}` |
| isa | MCP `isa_probe(so_path, kernel)` |
| paired | `python3 -I Plugins/ops/engine/loop.py -C {card} paired --control {control} --candidate {candidate}` |
| claim | `python3 -I Plugins/ops/engine/loop.py -C {card} claim --tag {tag}` |
| promote | `python3 -I Plugins/ops/engine/loop.py -C {card} promote --tag {tag}` |
| deliver | `python3 -I Plugins/ops/engine/loop.py -C {card} run {tag} --bench-std {card}/results/bench_std.json --report {card}/report.md` |
| sediment | MCP `distill_knowledge(card={card})` |

**ArtifactKind TODO（Q1：不新增枚举，先用最接近值）**

- `claim` 的 PASS/FAIL 结果、`promote` 的 `claim PASS` 输入 → 暂用 `VERDICT`；
- `deliver` 的 `report.md` 没有 ArtifactKind → 暂只声明 `BENCH`（claimable）；
- 待 P5-C/后续补 `CLAIM_RESULT` / `REPORT` 等（新增枚举只加不改，历史黑板仍可读）。

## 7. Instrument（每个 task 的说明书，loader 注入）

`Instrument(objective, steps, acceptance, prohibited, output_contract)`：

- 当前 task 期间给 agent 的「目标 / 步骤 / 验收 / 禁止 / 输出契约」；
- 与状态模板（`prompt_key` 选）互补：状态模板讲生命周期该做什么，instrument 讲本动作；
- 写作规范（设计 v2 §5.2）：objective 可判定、steps 3–6 条带命令/工具顺序、acceptance
  对应 downstream+gate、prohibited 至少覆盖绕门/造假/跳证据门。

12 条 objective 摘要：

| task | instrument.objective |
|---|---|
| card | 建/修复卡面（SPEC），使 contract/shapes/bench/baselines 可复核并产出可 claim 基线 |
| analyze | 把「为什么慢」变成可复核画像：roofline 三数 + binding + PMC/ISA/TRACE 证据 |
| direction | 在已证伪方向与候选池约束下选下一方向，并在 candidates.yaml 登记可执行候选 |
| implement | 按 plan 落地最小改动实现，注册 variant，并自证 isa_expect 真的出现 |
| ab_test | 用引擎口径测出可 claim 的数字并落账本（对照基线，不重复跑同一命令） |
| ablate | 回答「冠军的哪个改动真有效」：逐项消融并落 runs/ablate 记录 |
| isa | 证明声明的 low-level 优化真的进了指令流（ISA 对账） |
| paired | 冠军与上代差异落在噪声内时，用四轮配对复测确认是否真差异 |
| claim | 用五元组与闭环检查裁决冠军是否可 claim（PASS/FAIL） |
| promote | 把已验证冠军写回 base：base.json / baseline_history / defaults.base 三处一致 |
| deliver | 产出可复现、可 claim 的交付物（bench_std + report） |
| sediment | 把本轮结论变成可用知识：mechanism/refuted/brief 更新，方向计数回写 |

## 8. Phase（保留，仅展示）

`Phase` 7 值 = `intake / profile / route / select_plan / implement / verify / sediment`，
由 `TaskSpec.phase` 派生展示（`phase_for()` / `task_for_phase()` 反查），**不做契约、不参与
门禁**。映射（业主裁决 Q5）：

| phase | tasks |
|---|---|
| intake | card |
| profile | analyze |
| route | direction |
| select_plan | **无**（保留；旧 S3 select/plan 已并入 implement；TODO P5-B/C） |
| implement | implement, isa |
| verify | ab_test, ablate, paired |
| sediment | claim, promote, deliver, sediment |

## 9. prompt_key（不建 CardState）

按 Blackboard 事实推导 5 个 key，优先级：

```
stop > blocked > has_champion > has_candidate > no_candidate
```

| key | 事实来源 |
|---|---|
| `stop` | `bb.stop.should_stop`（兼容 `stop.action == "finish"`） |
| `blocked` | `Decision.blocked` 非空 / `stop.action|reason == "blocked"` / `next_action.kind == ActionKind.BLOCKED` |
| `has_champion` | `bb.best is not None` |
| `has_candidate` | 存在 status ∈ {todo, doing} 的候选 |
| `no_candidate` | 其余 |

返回值 = `prompts/stages/<key>.md` 的 5 个文件名（v1 兼容；P5-B 迁到 `prompts/states/`）。
**不引入 CardState 枚举**：状态只是模板 key，避免再出现一个「状态类」。

## 10. 与旧概念的映射

| 旧概念（v1/P2） | 新概念（P5-A） | 说明 |
|---|---|---|
| `contracts.StageId`（7 个游标） | `Phase`（7 个展示标签，派生） | stage 层去掉；Phase 不做 requires/tools/gate |
| `contracts.StageSpec`（requires/tools/produces/gate/fallback/prompt_template） | `TaskSpec`（12 条动作契约） | 粒度从「阶段」换成「动作」；每条带 instrument |
| `pipeline/stage_registry.py::SPECS` + `GATES` + `HOOK_GATE_HINTS` | `tasks/*/task.py` 的 gate/hook_gates；P5-C 删 stage_registry | gate 谓词过渡期仍解析 stage_registry.GATES |
| `engine/nextstep.py::TASK_TYPES`（12） | `TaskType`（12，同名同序） | 测试 AST 读源码锁一致（不 import engine） |
| `contracts.ACTION_KIND_BY_TASK`（12 键 + 旧别名） | 同名 12 task_type 是规范名 | ActionKind 是**引擎输出**枚举；TaskSpec 是**动作契约**，两者靠 task_type 对齐 |
| `engine/stage_prompt.py::_STAGE_OF_ACTION`（action→5 模板） | `prompt_key(bb)`（事实→5 key） | 不再按 action 猜状态，按 Blackboard 事实推导 |
| `engine/nextstep.py` 的 `_TOOLS_OF_TASK`（每 task 最多 2 条提示） | `TaskSpec.tools`（ToolBinding：tool/collects/required） | 工具真源仍是 `tools/registry.py`；本表声明「本动作该用哪些 + 产什么」 |
| `prompts/tasks/<task>.md`（rev3 方案） | `Plugins/ops/prompts/tasks/<task>.md`（rev6） | 路径固定；task.py 不再引用路径（loader 派生注入） |

**迁移后概念对比**：v1 的 4 个一等公民（StageSpec / StageId / stage_prompt / nextstep
task_type）收口为 **2 个一等公民**：`Blackboard`（状态）+ `TaskSpec`（动作契约）；
`Phase` 只是展示派生标签，`Decision` 是 P5-B 的引擎输出（本轨不实现）。

## 11. 验收（P5-A，`pytest Plugins/ops/tests/test_task_registry.py -q`）

1. 12 目录 / 12 prompt 全覆盖、无孤儿、无多余文件、无 YAML/schema；
2. task.py 只声明的 AST 检查（无函数/类/`if __name__`/I-O/subprocess/网络）；
3. loader 注入 + 12 条 `validate()==[]`（Instrument/gate/hook/executor/fallback/retryable）；
4. prompt front-matter 六字段完整、正文非空、loader 解析结果与文件一致；
5. prompt 无 `2>/dev/null` / `OPS_GATE_PERF_EVIDENCE=off` / 绕门提示；
6. loader 严格失败 10 个负例（缺目录/缺文件/import 错/SPEC 错/缺字段/正文空/禁止词/
   多余文件/未知目录/孤儿 prompt）+ 幂等 `load_all() is load_all()`；
7. tools 在 `tools/registry.py`、collects 一致；gate 在 `stage_registry.GATES`；
   hook 函数在 `hooks/ops_gate.py` 且等于 `HOOK_GATE_HINTS[gate]`；
8. 与 `nextstep.TASK_TYPES`（AST）12 一致；与 `ACTION_KIND_BY_TASK` 12 键一致；
9. prompt_key 5 组合 + 优先级（真实 Blackboard）；JSON 往返；
10. 本轨不接线（运行时文件不引用 task_registry、loader 不 import engine）。

## 12. 待办（P5-B / P5-C，不在本轨）

- **P5-B**：`decision.next_task(bb)` 决策表；`executor`（validate→render→dispatch
  agent/mcp/auto→记录 artifacts）；`render_task_card`；`prompts/states/` 5 份与
  `prompts/global.md`；12 份 prompt 正文填全（当前是占位 + instrument）。
- **P5-C**：删 `stage_registry`/`scheduler` 的 stage 逻辑；gate 从 sN_* 改名 task gate；
  `HOOK_GATE_HINTS` 迁入 TaskSpec（届时本轨的 hook 相等测试同步更新）。
- **TODO（Q1）**：claim 结果 / report.md 补 ArtifactKind；**TODO（Q5）**：SELECT_PLAN
  给 implement 拆子标签或删除；**TODO**：`executor` 实际派发策略（当前只是默认值）。
