# ARCHITECTURE 附录

> 从 `ARCHITECTURE.md` 拆出（2026-12-04 文档规范化：单文档 ≤400 行）。
> 主体见 [`ARCHITECTURE.md`](ARCHITECTURE.md)。

**目录**

- [A.1 引擎模块全清单（24 个，§3.1 只列了 11 个）](#a1-引擎模块全清单24-个31-只列了-11-个)
- [A.2 脚本全清单（70 个，按七族）](#a2-脚本全清单70-个按七族)
- [A.3 ★ 暴露面：70 个脚本，被测 agent 只被告知 2 个](#a3--暴露面70-个脚本被测-agent-只被告知-2-个)
- [A.4 架构债：6 个编排器并存](#a4-架构债6-个编排器并存)
- [A.5 一个历史证据：同一个问题 4 天前就被诊断过](#a5-一个历史证据同一个问题-4-天前就被诊断过)
- [A.6 与 hygon-hip-kernel-optimizer 的流程对照](#a6-与-hygon-hip-kernel-optimizer-的流程对照)
- [A.7 欠缺清单（按性质分三类）](#a7-欠缺清单按性质分三类)
- [A.8 优化点（按 ROI 排序）](#a8-优化点按-roi-排序)
- [A.9 一句话](#a9-一句话)
- [A.10 引擎可信性契约：base 由引擎定、交付物 impl fail-closed（2026-12-02 修）](#a10-引擎可信性契约base-由引擎定交付物-impl-fail-closed2026-12-02-修)

---

## A.1 引擎模块全清单（24 个，§3.1 只列了 11 个）

| 模块 | 职责 | §3.1 有吗 |
|---|---|---|
| `loop.py` | 队列 → 单实验 → 机器判定 → 落盘；唯一跑 bench 的地方 | ✅ |
| `caliber.py` | 五元组指纹 | ✅ |
| `judge.py` | 可执行判据 + 冻结容差 | ✅ |
| `contract.py` | IterationRecord / Backend 协议 / 噪声策略 | ✅ |
| `ledger.py` | 候选计划、判死/停滞流水、overlay、replan | ✅ |
| `nextstep.py` | 「下一步」唯一策略实现 | ✅ |
| `backends.py` | 四类 backend + RealBackend 门面 | ✅ |
| `orchestrator.py` | 迭代控制流 + CLI | ✅ |
| `iterate.py` | 工作流反转 driver | ✅ |
| `guard.py` | 命令级守卫：测量只能走 loop.py run | ✅ |
| `driver.py` | 兼容 shim（已迁到 orchestrator） | ✅ |
| **`ablate.py`** | **消融流水线（只编排不判定）** | ❌ 漏 |
| **`card.py`** | **读卡的唯一入口（格式归一化）** | ❌ 漏 |
| **`floor.py`** | **地板：能优化多少只由这一处算** | ❌ 漏 |
| **`propose.py`** | **信号 → 候选（拟做）** | ❌ 漏 |
| **`signals.py`** | **采信号（判断需要哪些事实）** | ❌ 漏 |
| **`task_split.py`** | **把候选拆成 20 分钟能做完的事** | ❌ 漏 |
| **`prompt.py`** | **给 agent 的 prompt 填上下文** | ❌ 漏 |
| **`cli.py`** | **explore / floor 的薄 CLI** | ❌ 漏 |
| **`_loader.py`** | **按路径加载模块的唯一实现** | ❌ 漏 |
| `__init__.py` | 包说明 | — |

**漏了 13 个。** 其中 `floor.py` / `propose.py` / `signals.py` / `task_split.py`
恰恰是「分析→方向」那条链的核心，之前没进架构图。

## A.2 脚本全清单（70 个，按七族）

| 族 | 脚本（数量） |
|---|---|
| **① 测量**（12） | `measure_mode` `opbench` `segment_profile` `efficiency` `geomean` `compare_bench` `results_schema` `probe_stream` `probe_pattern` `pmc` `pmc_probe` `caliber_stamp` |
| **② 模型预测**（7） | `design_space` `lang_select` `kernel_scaffold` `variant_forge` `forge_step` `floor` `derive`(in op-roofline) |
| **③ 归因诊断**（5） | `isa_probe` `minimal_repro` `recall` `distill_knowledge` `ablate` |
| **④ 评估评分**（8） | `depth` `scorecard` `evalrate` `skill_eval` `run_evals` `rank_impls` `self_iteration` `opbench_progress` |
| **⑤ 门禁守卫**（17） | `check_means` `check_expect` `check_diagnosis` `check_closed_loop` `check_semantics` `check_transform` `check_curriculum` `check_s_direction` `check_schema_fields` `check_card_semantics` `opverify` `opcheck` `opmanifest` `opgate_checks` `gpu_guard` `guard` |
| **⑥ 卡与吸纳**（10） | `op_bootstrap` `card_sync` `card_spec_check` `gen_card_index` `gen_gaps` `gen_code_map` `inbox` `ingest` `ingest_check` `review_apply` |
| **⑦ 探针/杂**（10） | `tool_probe` `env_probe` `gen_tool_registry` `json_schema_mini` `template_render` `doc_cmd_check` `state` `smoke_e2e` `fmla_patch` |
| **编排器**（6，见 A.4） | `advance` `coordinate` `self_evolve` + `engine/orchestrator` `engine/iterate` `engine/driver` |

## A.3 ★ 暴露面：70 个脚本，被测 agent 只被告知 2 个

`toolkit-opbench/harness/arms/c.py` 是 C 臂（挂本插件）的 `.claude` + `CLAUDE.md` 生成器。
在它里面 grep `scripts/*.py`，只命中两个：

```
scripts/advance.py       ← 出现 1 次，位置在「队列空了怎么办」那一段
scripts/op_bootstrap.py  ← 出现 1 次
```

**其余 68 个脚本 0 次提及**，包括：

| 未暴露 | 它本该解决什么 |
|---|---|
| `coordinate.py` | **专治「agent 自己当协调者」**（见 A.5）|
| `self_iteration.py` | 六步链路（定位→天花板→归因→选刀→实验→收敛）评分 |
| `self_evolve.py` | 赢家封存为下一代基线 |
| `design_space.py` | 枚举 tile 配置并预测哪个好 |
| `variant_forge.py` / `forge_step.py` | 把候选变成可测的源码 |
| `ablate.py` | 消融归因 |
| `check_means.py` | 手工候选必须先写清成本账 |
| `isa_probe.py` | 让 agent 自己看汇编 |
| `segment_profile.py` | 按 kernel 拆段 + 量段间空隙 |

**→ 这是本次盘点最重要的数字：暴露率 2/83 = 2.4%。**

> **2026-12-02 18:29 更新**：`scripts/` 实测已 83 个（原写 70）。
> 且 A-1/A-2 的「0 处提及」**已部分过期** —— `loop.py:1987`（cmd_next）与
> `2064/2070`（cmd_status）已在打印 `advance.py` 命令（`4bde7ac`，12-02 16:31）。
> 见下表 A-1 的「现状」列。

### 后果（实测）

- C 臂跑完 `loop.py status`（看到「待做 7 / 共记录 0」）就走了，转头自己写 bench
- opt 子 agent 手写 7 个脚本、跑十几组实验，全程没用引擎
- 两者都没有产出可 claim 的记录

## A.4 架构债：6 个编排器并存

| 编排器 | 定位 |
|---|---|
| `scripts/advance.py`（879 行）| 「多轮编排的**唯一入口**」plan→gate→批量run→replan→stop |
| `scripts/coordinate.py` | 「运行时协调者：由它决定跑什么，agent 只负责实现」|
| `scripts/self_evolve.py` | 「把赢家封存成下一代基线，再打一轮」|
| `engine/orchestrator.py` | 「迭代 driver：控制流 + CLI」|
| `engine/iterate.py` | 「工作流反转 driver」|
| `engine/driver.py` | 兼容 shim |

**六个都在做「编排」这件事，没有一个被明确指定为唯一主入口并被暴露。**
这是 C 臂「自己当协调者」的结构性原因之一——**连引擎自己都没定谁说了算**。

## A.5 一个历史证据：同一个问题 4 天前就被诊断过

`scripts/coordinate.py` 的 docstring（2026-11-28）：

> 「我们一直假设『把 loop.py 写进 CLAUDE.md + 加一条 hook，agent 就会用』。
> 实测相反：C 臂收到的是『本插件强制』+ 五条硬规则，它照做的是——
> #2 Build GPU-event benchmark with L2 flush
> #3 Run measurement and write bench_std.json ← **自己出数**
> #4 Run loop.py on the card ← **引擎在最后，打卡**
> 也就是说 **agent 自己当了协调者**：它建任务清单、自己排序、把引擎排到第四位。」

**2026-12-02 的 C 臂做的一模一样。**

**差别是：11-28 写了 `coordinate.py` 来修，但它没被暴露给 arm（0 次提及）。**

→ **问题不在"没想到"，在"想到了但没接上"。**

## A.6 与 hygon-hip-kernel-optimizer 的流程对照

### hygon 的流程（`README.hygon-hip-kernel-optimizer.md` §工作原理，Mermaid 源图简写）

```
需求+真实调用链
   ↓
读取历史经验（核对适用条件与原件）
   ↓
有可运行基线及 HCU 环境? ──缺基线──► 建保守 HIP 基线 ──┐
   │                                 环境不可用 ──► 静态准备+记录阻塞（不声称硬件验证）
   ▼ 具备条件
冻结 reference / baseline / benchmark / 矩阵，跑基线正确性+稳定计时
   ↓ 通过
核对热点 + 采集（遇瓶颈必须采集 XProf/hipprof）
   ↓
按难度/复杂度/收益空间选择分析：上限评估 / 融合分析 / 汇编流水（可单项或联动）
   ↓
汇成可证伪假设与下一项实验
   ↓
按证据选实现层次：局部调参(1-3 方法) / 结构实验 / 汇编实现
   ↓
串行测试候选（正确性、多规模回退、稳定计时）
   ↓ 有合格候选
选 champion → 与当前 best 做**四轮交替独立确认**
   ↓
采集 champion + 对比前后原件 + ISA/消融/机制复核
   ↓ 正确且配对确认通过?
晋级 best → 报告 + 经验留存（实测事实/条件/反例/未决路线）
```

### 逐阶段对照

| 阶段 | hygon | 我们 | 差距 |
|---|---|---|---|
| 环境门 | `hardware_gate`（建 ctx + 找 ncu，3 次失败即停）| `env_probe` / `gpu_guard` | ✅ 有 |
| 经验复用 | `experience.md` 四问（测到什么 / 什么条件 / 怎么复查 / 下次怎么用）| `knowledge/best_known.json` 只有 ms | **缺四问** |
| 基线冻结 | "冻结 reference/baseline/benchmark/矩阵；**benchmark 改动也要重测基线**" | `retest-base`（12-02 刚做）| ⚠️ 半有 |
| **分析前必须先测量** | **ncu_gate 通过后才 `makedirs(itervN)`** | 无 | **缺** |
| 采集是必选 | "**遇到瓶颈时用性能分析工具是必选步骤**，不能只靠扫 tile/读源码/ISA grep" | `pmc_probe` 有，未接成门 | **缺接线** |
| **不许扫参饱和当极限** | 明文"**不能把扫参饱和直接当作硬件极限**" | 我们 12-02 差点犯这个错 | **缺硬规则** |
| 分析结构化 | `analysis.md` 五段式（输入+kernel → 观察及原件 → **候选修改** → 预期变化 → **推翻假设的结果**）| `check_diagnosis` 有四字段 | ⚠️ 半有，未接 |
| 方法结构化 | `methods.json`（ID/改什么/为何有效/预期证据/精确目标证据/跳过理由 + retry_reason）| `candidates.yaml` 有 `methods:` schema，**0 张卡用** | **缺数据** |
| 空槽预建 | `branches/b1..bK` 先建好 | 无 | **缺** |
| **K 分支选冠军** | `branch_explore.py` 串行跑 + 选 champion + 非冠军进 frontier | **`advance.py` 已实现**（批量 top-K + base 只测一次）| ✅ **有** |
| **四轮 ABBA 配对** | `paired_measurement.py`，四轮全过才 improved | 只有 `_significant` 3×MAD 单次 | **缺** |
| 消融归因 | `ablate.py` | `scripts/tools/ablate.py` + `engine/ablate.py` | ✅ 有 |
| ISA 验证 | `sass_check.py`（**符号唯一匹配，匹配不到不许扫整文件**）| `isa_probe.py`（整文件扫）| ⚠️ 缺符号作用域 |
| 三方法分类 | `effective` / `ineffective` / `implementation_failed`（SASS ✓/✗ + attribution >/≤ noise）| 只有 `INCONCLUSIVE` | **缺** |
| 终止语义 | 缺产物 → 终止整个 run（**这条我们不抄**）| 记 blocked 继续 | ✅ **我们更好** |
| 交付前诚实 | "未跑项目测试/race/硬件验证明确列出"；"流程闭合 ≠ 项目验收" | 无强制 | **缺** |

## A.7 欠缺清单（按性质分三类）

### A 类 · 能力有但**不可见**（最高 ROI，改文案即可）

| # | 能力 | 现状 | 修法 |
|---|---|---|---|
| A-1 | 多轮编排 `advance.py` | ✅ **已暴露（文案层）**：`cmd_next`/`cmd_status` 已在打印命令（`4bde7ac`）| 剩「代码级入口未接」→ 接成 `loop.py advance` 子命令 |
| A-2 | 协调者 `coordinate.py` | **0 处提及**；**设计已由 `nextstep.py` 扩 12 类取代**（见 `ARCH-COORDINATOR.md`）| 不暴露独立 CLI，标 deprecated |
| A-3 | 17 门禁 + 12 测量 + 8 评分器 | 0 处提及 | `engine/toolbox.py` 按状态暴露 3-5 条 |

### B 类 · 能力**真缺**

| # | 缺什么 | 为什么重要 |
|---|---|---|
| B-1 | **四轮 ABBA 配对测量** | 只有单次 3×MAD；12-02 已证明单次口径会被 host 间隙骗（4MB clone 量成 35.2µs，真实 9.3µs）|
| B-2 | **`layer` / `ceiling` 字段** | 无法量化"为什么只能跑 89.7 TF"（opt 自己手推了 "1 CTA/CU 下 ~90 TF" 却没进模型）|
| B-3 | **implementations registry** | 不知道去哪学结构（hbird/DeepGEMM/lightop 的六字段无人登记）|
| B-4 | **ISA 符号作用域** | `isa_probe` 整文件扫，会把别的 kernel 指令算进来 |
| B-5 | **experience 四问** | `best_known.json` 只有 ms，没有"什么条件下有效/失效/重开条件" |
| B-6 | **分析前必须先测量的门** | 我们可以先写分析后测量，hygon 强制反过来 |
| B-7 | **三方法分类** | 只有 `INCONCLUSIVE`，无法区分"没效果"和"实现失败" |

### C 类 · 架构债

| # | 债 | 表现 |
|---|---|---|
| C-1 | **6 个编排器并存** | 连引擎自己都没定谁说了算 |
| C-2 | **两个入口视角不一致** | `loop.py status` 单轮视角 / `advance.py` 多轮视角，互不提及 |
| C-3 | **`methods` schema 有但 0 卡用** | 写了没人用，等于没有 |

## A.8 优化点（按 ROI 排序）

| 优先级 | 做什么 | 预期效果 |
|---|---|---|
| **P0** | `status` 第一屏暴露 `advance.py` + `engine/toolbox.py` | 暴露率 2/83 → 12/83（`c58ec5b` 已部分兑现：toolbox 12 条）|
| **P0** | `engine/paired.py`（四轮 ABBA）| 测准能力从"单次"到"配对" |
| **P0** | 口径硬规则（小 kernel 禁 `event_isolated` / JIT artifact 检测）| 12-02 已证明口径会骗出错误结论 |
| P1 | `layer`/`ceiling`（模型层）+ registry（参照层）| 分析与参照补上 |
| P1 | ISA 符号作用域 + experience 四问 | 质量 |
| P1 | 分析前必须先测量的门 | 对齐 hygon |
| P2 | 编排器收敛 6 → 1 主 + 5 标注 deprecated | 消除架构歧义 |
| P2 | moe 卡补一份 `methods:` 段作样例 | 让 schema 活起来 |

## A.9 一句话

> 我们不是缺引擎。引擎有 **24 个模块 + 83 个脚本 + 20+ 检查器**，
> 但把说明书只交给了使用者的 **2.4%**（`c58ec5b` 后升到约 14%）。
>
> 而 4 天前就有人（`coordinate.py` 的作者）诊断出同一件事并写了修法，
> 修法没接上，于是 12-02 又踩一遍。
>
> **本轮的真正任务不是"建能力"，是"把已有能力接到唯一的那个入口上"。**

## A.10 引擎可信性契约：base 由引擎定、交付物 impl fail-closed（2026-12-02 修）

> 起因：`updates/handoff/ASSESSMENT-AUTONOMOUS-OPT-2026-12-02.md` 记的两个真跑漏洞
> ——① base 由 agent 选造成「假胜利」；② 交付物 `impl` 字段不校验造成 harness
> 判 `impl 文件不存在`、整轮交付物作废。它们决定「引擎说的话可不可信」。

### A.10.1 `loop.py run` 的 base 怎么定

| 优先级 | 来源 | `base_provenance` | 判定 |
|---|---|---|---|
| 1 | `--base-impl <变体>`（agent **显式**覆盖）| `agent-override` | base 不是该 shape 的当前最强 → `ACCEPTED_VS_TASK_BASELINE` |
| 2 | `runs/loop/base.json`（引擎上一轮 claim PASS 后晋升）| `promoted-base` | 按引擎记录的当前最强处理 |
| 3 | `<卡>/knowledge/best_known.json` 的 `best[<shape>].variant` | `best-known` | 正常 `ACCEPTED_*` |
| 4 | 卡声明的 `defaults.base`（题目基线）| `task-baseline` | `ACCEPTED_*` 一律降级 |

- **按 shape 精确匹配**：本轮测哪些档从卡 `bench_args` 的 `--shapes`/`--shape` 读；
  只认 `best[<同一 shape>]`，绝不拿 pub-2048 的数当 pub-4096 的分母
  （hygon：Shapes are never silently resized）。knowledge 有可采纳最好成绩、但本轮
  档位一个都对不上 → `BaseContractError` 拒绝跑，不静默换形状。
- 某档 `ms: null`（未测）或多档最强不是同一实现 → 该档不能声称「打赢当前最强」：
  记录 `base_is_best=false`，判定降级、**不晋升**。
- 账本每轮留痕：`base_variant / base_provenance / base_is_best / base_known_best /
  base_provenance_source / base_source_sha256 / base_source_frozen`。
- knowledge 记了 `impl_sha256` 时核对卡内实现文件；不一致 → `base_source_frozen=false`
  + 「start a new run and remeasure baseline」（借鉴 hygon 的 setup 时冻结）。

真跑证据（2026-12-02，真卡 `op-moe-layer-l1`，GPU6）：

- 不传 `--base-impl`：`base：impl-a（provenance=best-known）`，实际调用被改成
  `--base impl-a`，实测 `base_ms=0.18376`（knowledge 记 0.1824），
  `base_known_best={variant: impl-a, ms: 0.1824}`、`base_source_frozen=true`。
- 传 `--base-impl lightop-1000-128`：候选 impl-a 快 68.2%，原判
  `ACCEPTED_NO_NUMERICS` → 降级 `ACCEPTED_VS_TASK_BASELINE`（`decision_original`
  留痕），且**不写 base.json**（降级判定不晋升）。

### A.10.2 交付物 `impl` 契约（`write_bench_std`，fail-closed）

格式 `<路径>.py:<入口>`（可带 `— 一句话说明`，与 opbench harness 的
`.split("—")[0]` 同口径）。写盘前过三关，任一不过 → `ImplContractError`，
**不写交付物**（已存在的旧文件也不覆盖）：

1. **格式**：`path.py:entry`（entry 允许 `Class.method` 点分属性）；
2. **路径真实存在**：绝对路径 / cwd / 卡根 / 仓库根依次解析到真实 `.py`；
3. **入口真实存在**：ast 解析该文件的顶层函数 / 类属性（不 import ——
   校验发生在测量后，import 带 CUDA/Triton 顶层代码的实现会真的初始化设备）。

`bench_std.json` 额外写 `impl_verified: {path, entry, sha256}` 供追溯。
不传 `--impl-str` 时回落到卡声明的 `defaults.impl` 或 `_common.py:get_runner`，
**同样过三关** —— 引擎自己编的默认值也必须可解析。

真跑证据：旧默认值
`op-moe-layer-l1/bench/ab.py:_measure  —  变体 impl-b（...）`（路径前缀是卡名）
从任何位置都解析不到 → harness 判 `accuracy.ok=false / impl 文件不存在`。
新实现下同类输入直接抛错、不落盘；变异验证（删掉校验）→ 6 条测试红、还原后 12 条绿。
