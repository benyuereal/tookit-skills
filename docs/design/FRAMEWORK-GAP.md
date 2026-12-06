# FRAMEWORK-GAP：对照 `cuda-optimized-skill` 的框架缺口与吸收清单

> 写于 2026-12-07。分支 `wip/framework-absorb`，base main `1f45005`。
> 参考仓：`yuguo-Jack/cuda-optimized-skill` @ `5e4d1a7`（MIT，(c) 2026 aa24aa）。
> 我方：`/workspace/tookit-skills` main `1f45005`（容器内独立 clone `/workspace/fwabsorb`）。
>
> **口径（业主 2026-12-07 补充）**：**以我们为主，只吸收机制上真能推进闭环的东西**。
> 不为了凑工具加工具；每个吸收项必须回答「解决我们哪个具体卡点」。
> 所有落地必须能过一次真臂验证，方案里写明怎么验。
>
> **clone 限制（实测）**：容器内 `git clone --depth 1 https://github.com/...` 直连失败
> （`GnuTLS recv error (-110): The TLS connection was non-properly terminated`，
> 重试与 `GIT_HTTP_VERSION=HTTP/1.1` 均无效）。改用**容器内已有的完整 clone**
> `/tmp/cuda-opt-skill`（remote 指向同一 GitHub 仓、`5e4d1a7`、5.2MB、135 文件），
> 复制为 `/tmp/ref-cuda-opt-skill` 后逐文件精读。仓内容与 GitHub HEAD 的差异未核验，
> 下文所有行号/文件数均以此 commit 为准。

---

## 0. 结论先行

1. **精读结论：对方不是一个"框架"，是一套「把优化写成可验证实验」的工作流 + 三张表。**
   真正值钱的不是它的脚本规模（22 个 HIP 脚本 + 469 行 orchestrate），而是三件事：
   ① **方法/指标/ISA 三张 registry**（method 75+31 条、ISA 签名 66+31 条、metric 15 条），
   每条都带 `trigger_metric/trigger_direction/required_features/not_applicable`；
   ② **测量物身份绑定**（bench JSON 必须回传 `source_sha256`/`samples_ms`，晋级另做
   四轮 AB/BA 配对 + 消融**双证据**）；
   ③ **重复测量/选择性偏差的硬门**（≥5 个真实样本、CV≤10%、`average_ms` 必须与
   `samples_ms` 对得上）。
2. **我们缺的不是"更多工具"，是「归因链的最后一公里」**。实测证据（attempt-66/68/69/70/71）：
   `ablate` 在真臂日志里出现 **0 次**，`runs/ablate/*.jsonl` **一条都没新增**
   （attempt-70 里那 7 条 mtime 全是 `2026-12-05 12:50`，是镜像继承的旧文件）。
   根因不是 agent 不想用，而是**两条独立的断链同时存在**：
   - **断链 A（跑不通）**：`f8f0f051` 把 `engine/ablate.py` / `engine/paired.py` 当 dead
     模块删了、CLI 改成 `return 2`，但 `plan/decisions.py::_PLAN_STEPS` 仍然派发
     `loop.py ... ablate --champion <tag>`。`next` 给出的是一条**保证失败**的命令。
     已实测复现：`next` 派发 ablate → `loop.py ablate` rc=2。
   - **断链 B（测了也不进决策）**：`ablate_state` 只要求 `measurable_n > 0`。attempt-70
     的 op-silu-mul `measurable_n=2`、但**两项 `claimable` 全为 False**
     （`script_status=no_significant_attribution`：跨 measure_mode / baseline 漂移）
     ⇒ 旧判据回 `done=True`，next 认为归因做完、直接往下走；
     而方法级状态永远停在 `unverified_methods`。
3. **落地 2 项（都是「修断链」而不是「加工具」）**：
   - **落地 1**：恢复 `engine/ablate.py` 作为**编排层**（判据仍只有
     `scripts/tools/ablate.py` 一份），接回 `loop.py ablate`；
   - **落地 2**：把「不可 claim 的归因」变成**可执行的下一步**（`ablate_state` 改判
     claimable + `next` 派发「对齐口径重测」的 implement，而不是静默跳过）。
4. **明确不吸收**：三轴 Δ + near_peak 硬停、K 分支共享方法的 prose 约束、
   `unfilled_budget`/`skipped_higher` 的 P1..P42 方法预算硬校验、
   方法状态机四桶、固定四 worker/12h 预算的编排参数。理由见 §4。

---

## 1. 参考仓「它有什么」

### 1.1 结构（两层）

```
skills/
  cuda-kernel-optimizer/            30 文件 — NVIDIA 版（SKILL.md 391 行 / 17KB）
    references/{method_registry.json 75 条, metric_registry.json 15 条,
                sass_signatures.json 66 条, ncu_metrics_guide.md 225 行,
                optimization_catalog.md 722 行}
    scripts/{roofline, branch_explore, ablate, sass_check, state, validate_methods,
             strict_validation, orchestrate, workload_matrix, summarize, ...}.py
    templates/{iteration_report.md, methods.schema.json}
  hygon-hip-kernel-optimizer/       41 文件 — DCU 移植（SKILL.md 103 行 / 13.7KB）
    references/ 13 份 md（performance-limits-and-fusion 113 / assembly-guided 109 /
      hcu-isa-guide 170 / optimization_catalog 257 / architecture-search 81 /
      experiment-artifacts 127 / hcu-workflow-contract 150 / dcu_metrics_guide 63 …）
    scripts/ 22 个 py（benchmark 605 / profile_hipprof 551 / orchestrate 469 /
      state 462 / sass_check 345 / preflight 271 / analyze_sqtt 268 / validate_methods 210 /
      branch_explore 229 / run_iteration 163 / check_env 167 / ablate 139 /
      paired_measurement 135 / experiment 129 / roofline 120 …）
    templates/{methods.schema.json, iteration_report.md, workloads.example.json}
  hygon-triton-kernel-optimizer/    15 文件 — Triton/Inductor 捕获与调优
  hygon-hip-baseline-generator/      5 文件 — 从参考生成可验证 HIP 基线
tests/test_hygon_workflows.py       — CPU 回归（不声称 HCU 结果）
```

**它没有「卡」这种东西**。它的沉淀单位是**一次 run 目录**（`run_YYYYMMDD_HHMMSS/` +
`iterv{N}/` + `state.json`），跨会话复用靠任务工程里的 `experience.md`
（`references/architecture-search-and-experience.md:52-64`）。我们的「卡」是**跨 run 的
一等公民**（算子语义 + 形状 + 参考实现 + 候选 + 账本 + 知识）。
**这是我们的优势，不是差距** —— 所以下文的对照表里，「沉淀物」一行是**我们赢**。

### 1.2 它怎么驱动一次优化（以 HIP skill 为准）

```
check_env → preflight → state init（冻结 baseline/ref/benchmark 哈希）
  ↓
orchestrate open-iter：profile best → dcu_top → roofline → axis budgets
  ↓  （agent 写 K 个 branch kernel + methods.json + analysis.md）
orchestrate close-iter：
  branch_explore（K 分支逐个 bench + 多 scale 加权几何平均选冠军）
  → profile champion → ablate（单方法消融）
  → isa check（符号作用域内 grep 签名）
  → state update（四桶方法状态 + frontier + roofline_history）
  ↓
orchestrate finalize → summary.md（模板 iteration_report.md）
```

**谁决定方向**：agent 读 roofline 的三轴 gap 与 axis budget，从 method_registry 里按
`axis`/`trigger_metric` 挑 1..3 项（每轴 ≤2），写进 `methods.json` 并过
`validate_methods.py` 的硬校验。
**谁写代码**：agent（脚本不生成 kernel，只校验/测/选）。
**谁验证**：`benchmark_gate`（正确性 + ≥5 样本 + CV≤10% + 源码哈希）→
`branch_explore` 选冠军 → `paired_measurement` 四轮 AB/BA → `ablate` 单方法归因。
**谁决定保留**：`state.py::cmd_update`，且**必须**「配对改善 + 消融可 claim + 机制评审
verified」三件齐才进 `effective_methods`（`state.py:213-225,291-301`），否则进
`unverified_methods`。

### 1.3 它的三张表（最值钱的部分）

| 表 | 条数 | 字段 | 消费方 |
|---|---|---|---|
| `method_registry.json`（HIP 版） | 31 | `axis / priority / trigger_metric / trigger_direction / required_features / requires_target_probe / reference_impl / evidence_scope` | `method_options`、`validate_methods` |
| `dcu_isa_signatures.json` | 31 | `isa_patterns / require_any / not_applicable` | `sass_check`（**但强制 `verified=False, inconclusive=True`**，`:268-271`） |
| `metric_registry.json`（CUDA 版） | 15 | `aliases / unit / direction / axes / missing / confidence` | `profile_ncu` |

**我们已经抄了这两张表**：`Plugins/ops/references/method_registry.json`（31 条，来自同一上游，
`_provenance` 记了 `source_commit: 5e4d1a7` 与逐文件 sha256）、
`references/isa_signatures/dcu_isa_signatures.json`（2.1-merged）。
**所以「读 ISA 的方法→指令表」这一项不再算缺口** —— 见 §2 表第 6 行。

---

## 2. 对照表：能力 | 参考仓 | 我们 | 差距 | 优先级

| # | 能力 | 参考仓（文件:行） | 我们（文件:行） | 差距 | 优先级 |
|---|---|---|---|---|---|
| 1 | **方法→触发指标表** | `method_registry.json` 31 条（HIP）/75 条（CUDA） | `Plugins/ops/references/method_registry.json` 31 条 + `method_catalog.md`；`scripts/tools/method_options.py` 按 axis/binding 排序 | **无差距**（已抄，带 provenance） | — |
| 2 | **方法→ISA 签名表** | `dcu_isa_signatures.json` 258 行 / 31 条 | `references/isa_signatures/dcu_isa_signatures.json` 2.1-merged；`scripts/tools/isa_probe.py` 按符号作用域消费 | 差距在**证据强度**：我们 `isa_probe` 只是"声明→指令在不在"，对「声称 vs 机制」的语义复核仍靠人 | P2 |
| 3 | **测量物身份绑定** | `experiment-artifacts.md:11-24` + `sass_check.py:291-301`：bench JSON 必须回传 `source_sha256`/`binary_sha256`，与当前文件不符即 `measured_binary_missing_or_changed` | `engine/caliber.py::make_stamp` 五元组（caliber/code/env/window/denominator）+ `scripts/opmanifest.py` 执行身份冻结 | **部分**：五元组比它强（它没有 sclk/争用/分母）；但 ISA 证据与「量过的那份产物」的绑定，我们是靠 `artifact_sha256` 可选字段，不是硬门 | P2 |
| 4 | **重复测量硬门** | `experiment.py:70-100`：`samples_ms` ≥5 个有限正样本、`cv = pstdev/mean ≤ 0.10` 才 `stable`，`average_ms` 必须与样本均值 `isclose`（rel 1e-6）；`run_json` 每次先删输出文件 | `engine/loop.py::judge/_significant` 用 **3×max(MAD)**；`engine/gpu_window.py` 争用快拒；`deliverable.py` 有 `OPS_MIN_ITERS=50` 下限 | **我们更强**：3×MAD 比 CV 稳（CV 对双峰分布无感），且我们有争用窗与迭代下限。**它的 `samples_ms` 可审计性值得抄**：我们的 ab.py 只报中位数+MAD，样本不上行 | P1 |
| 5 | **四轮 AB/BA 配对门** | `paired_measurement.py:83-98`：四轮全过噪声门才 improved，每 case 独立 `max_regression_pct` | `loop.py paired` 已实现（`plan/plans.py::plan_paired` 派发）——**但 `engine/paired.py` 被删、命令 `return 2`** | **断链 A**：设计有、实现无。与 ablate 同因（`f8f0f051` dead 模块批 A） | **P0** |
| 6 | **归因（消融）** | `ablate.py:228` + `state.py:213-225,291-301`：`attribution = ms_ablated − ms_champion`；**双证据**（配对消融可 claim + `mechanism-review.json` verified）才进 effective | `scripts/tools/ablate.py` 判据**比它严**（3×MAD + 跨口径不可减 + 负 Δ 视为 spec 写错）；`engine/ablate.py` **已被删** | **断链 A + B**：判据在、编排亡；`ablate_state` 又把"测到但不可 claim"当完成 | **P0** |
| 7 | **方法状态机（4 桶）** | `state.py:299-333`：selected/effective/ineffective/implementation_failed + `unverified_methods` | `engine/selfdev.py:910-925` 三状态（unconfirmed/not_improved/unverified_methods）+ `derive_ablation_evidence` 生产者 | **粒度不同**：我们按 candidate/tag，它按 method。硬搬=第二套状态 | P3（不吸收） |
| 8 | **三轴 Δ + axis budget** | `roofline.py:84-162`（Δ=1−实测利用率）、`:169-259`（B=3/cap=2/<0.10 归零） | `engine/opt_matrix.py` P0-P3 阶梯 + `floor.py` 地板 + `pef_targets.py` 目标；**无三轴 Δ、无预算分配** | 它的 DCU 移植版自己废了 near_peak（`hygon roofline.py:98-102` 固定 `bound:"unresolved"`, `near_peak:False`）；我们明文禁止硬判到顶 | P3（不吸收硬停） |
| 9 | **多 scale 加权几何平均择优** | `branch_explore.py:358-377` + `workload_suite.py:74-78` | `scripts/geomean.py`（零件在，未接线）；`loop.py run` 多档是同批记录，按 `skv/shape` 分开 | **零件有、未接进择优**：一次跑多档时没有"谁是冠军"的单一算法 | P2 |
| 10 | **frontier（非冠军落盘）** | `branch_explore.py:464-474` + `state.py:363-369` | `scripts/advance.py:263-340` `write_frontier` 已实现（append-only `runs/frontier.jsonl`，冠军口径复用 `selfdev.batch_standings`） | **已抄** | — |
| 11 | **候选/方法预算硬校验** | `validate_methods.py:97-140`：方法数=预算和、每轴≤预算、cap2 | `engine/ledger.py::build_plan` 是「一次跑几个不同方向，top3」；方向预算按**被证伪次数**封方向 | 维度不同（它按 gap 分槽位，我们按证伪封方向）。硬搬会与现有门冲突 | P3（不吸收） |
| 12 | **失败阶段区分** | `assembly-guided-optimization.md:104-110`：汇编/链接失败、ABI/资源不一致、运行/数值错、有效但不快、环境/采集失败分别记录 | `engine/decisions.py` 判定字符串（ACCEPTED*/REJECTED_NO_GAIN/REJECTED_ACCURACY/INCONCLUSIVE/IMPL_BROKEN/ERROR）+ `plan/blocked.py` 五字段 `rule_id/threshold/current/how_to_satisfy/retry_hint` | **我们更强**（判定字符串 + 阻塞五字段可机读） | — |
| 13 | **经验跨会话复用** | `architecture-search-and-experience.md:52-64`：`experience.md` 记「测到什么/什么条件/怎么复查/下次怎么用」 | `knowledge/best_known.json`（知识）+ `runs/loop/*.jsonl`（证据）**分离**；`scripts/tools/distill_knowledge.py` 蒸馏 | **我们更强**：知识/证据分离是它没有的（它的经验是散文） | — |
| 14 | **按需分析的时机规则** | `hcu-workflow-contract.md` §分析深度 + `performance-limits-and-fusion.md:7-20`：停滞/回退/偏离预期时**必选**采集；复杂问题可提前；不要求每轮全做 | `docs/design/OPTIMIZATION-PLAYBOOK.md` §1（证据分级 A/B/C/D）+ `perf_evidence.py` 证据门 | **部分**：我们的证据门管「有没有产物」，它的 prose 管「什么时候必须去看」。**我们的缺口是"触发器"不是"判据"** | P1（见吸收项 4） |
| 15 | **上游参考证据（PR/源码/KernelWiki）** | `hcu-workflow-contract.md:20-83` 7 步查证路径 | 无 | **不吸收**：需要 HCU-Knowledge / KernelWiki 内网知识库，我们没有访问权限（见 §4） | — |
| 16 | **性能分析工具适配层** | `profile_hcu.py` / `profile_hipprof.py` / `analyze_sqtt.py` / `analyze_perfetto_trace.py` | `scripts/pmc_tools.py`（探测→真采→证据落盘，**只认工具自己的日志签名**）+ `scripts/tools/rocprof_trace.py` | **我们更强**：它有 4 个适配器但只产原件；我们的落盘带 `status=collected` 与 `csv_sha256`，且失败/未验证不许当输入 | — |
| 17 | **自动搜索（tile/stage 枚举）** | 无（`design_space` 这类不在参考仓） | `scripts/tools/design_space.py`：486 组合枚举 + 资源模型过滤 + 预测排序 + `model_limit` 免责；已接 `toolbox` stage `no_candidate` | **已领先**：参考仓明确不做自动搜索（`architecture-search-and-experience.md:74-80`「现有脚本是实验工具，并未实现自动架构搜索」） | — |
| 18 | **真臂可观测性** | 无 | `scripts/design_metrics.py`（engine 读占比 / 首次 run 耗时 / 门拒绝 rule_id 覆盖率 / 可 claim 记录数） | **已领先** | — |

**表读法**：18 项里 **5 项我们已领先或已抄（1/10/12/13/16/17/18）**，**3 项强于它（4/6/15 判据层）**，
真正的缺口只有 **2 项 P0（断链 A/B）、3 项 P1、3 项 P2**，其余明确不吸收。

---

## 3. 立即可吸收的机制（6 条，按性价比排序）

### 吸收项 1（P0，已落地）· 归因编排层：让 `next` 派发的命令**跑得通**

**机制描述**：把「找消融件记录 → 生成 spec → 调唯一判据 → 合并缺件 → 落 `runs/ablate/`」
做成一层纯编排（`engine/ablate.py`），判据仍只有 `scripts/tools/ablate.py` 一份。

**为什么有效**：对方是「脚本能跑，agent 才会用」。我们是**脚本恒失败，agent 再听话也没用**。
实测证据（本轮）：`next --json` 在冠军已定、`runs/ablate` 空时**必然**派发
`loop.py ablate --champion <tag>`；退役后 rc=2。真臂 attempt-66/68/69/70/71 日志里
`loop.py ... ablate` 出现 **0 次**、`runs/ablate/*.jsonl` **0 条新增**（attempt-70 的 7 条
mtime 全是 `2026-12-05 12:50:46`，镜像继承）。这不是"agent 不主动"，是**命令不可能成功**。

**落地方式**：`Plugins/ops/engine/ablate.py`（新增 752 行）+ `loop.py` 的
`_retired_ablate → _cmd_ablate` + `--write-spec` 通道；登记进 `gen_code_map.py`。

**预估收益**：短链。让 `ablate`/`attribution` 从「结构性不可达」变成「可跑」，
是后续一切归因价值的**前提**（前置条件不成立时，量化收益无意义）。
真臂侧的可观测改进：`loop.py ... ablate` 调用数应 >0、`runs/ablate/*.jsonl` 应有新增。

**风险**：① 编排层与判据层可能各长一套（已用「本模块不算 3×MAD、`significant/claimable/share`
全部来自脚本」的测试钉住）；② 老记录字段不齐（已兼容：无 `changes` 时退回
`measured_n + script_status=="ok"`）。0 行为回退：`ablate` 此前恒 rc=2，任何新行为都不比它更差。

### 吸收项 2（P0，已落地）· 把「测了但不可 claim」变成可执行的下一步

**机制描述**：`ablate_state` 的 done 判据从 `measurable_n > 0` 提到
**`claimable=True` 至少一项**；`plan` 在「测到但全不可 claim」时派发一条
**修口径**的 implement（而非静默跳过，也非原地重跑）。

**为什么有效**：这是「归因没反馈到决策」的第二因。实测（attempt-70 op-silu-mul）：
`runs/ablate` 有 7 条记录、`measurable_n=2`，但两项 `claimable` 全 False
（`script_status=no_significant_attribution`，原因跨 `event_isolated`/`event_batched`
与 baseline 漂移）。旧判据回 `done=True` ⇒ next 认为归因完成 ⇒ 直接跳 promote/claim，
而 `selfdev.candidate_state` 永远回 `unverified_methods`。**引擎把"测了"读成"归因成立"**。

**落地方式**：`engine/plan/tasks.py::ablate_state`（新增 `claimable_n/blocked_n`）+
`engine/plan/plans.py::plan_implement("champion_ablate")` 新增 `ablate_status="not_claimable"`
出口 + 三条 `manual_steps`（同口径重测 / 共用 baseline / 重跑要到 claimable）。

**预估收益**：把「死循环」变「一步可修」。真臂可验：attempt 中 `ablate_status` 应出现
`not_claimable`，且 agent 的下一条命令是**同口径 run**而不是重复 ablate。

**风险**：更严的 done 判据可能让链更慢（多一轮重测）。缓解：`blocked_n>0` 时才拦，
且 `manual_steps` 明确「重跑 ablate 只会得到同一结论」，避免无效重复。

### 吸收项 3（P1）· 样本级可审计（`samples_ms` 上行）

**机制描述**：测量记录除 `median_ms/mad` 外，**落原始样本数组**（`samples_ms`）与
`cv`（`pstdev/mean`），并断言 `median` 与样本可复算。

**为什么有效**：参考仓 `experiment.py:70-100` 的硬门是「≥5 个真实样本 + CV≤10% +
`average_ms` 与样本均值对得上」。我们现在只落 `median/mad`，**事后无法审计**
「这轮到底采了几个、有没有双峰」。3×MAD 对双峰分布无感（MAD 只看中位附近），
而 CV + 样本数组能看出来。这是**补证据可审计性**，不是换判据（3×MAD 保留）。

**落地方式（旁路，最小）**：`bench_ab.py::_measure` 已算 `vals`，把 `vals` 落进
`runs/loop` 记录的 `samples_ms`（`write_bench_std` 不消费它，交付物不变）；
新增 `tests/test_measure_samples.py`：双峰样本（CV 大但 MAD 小）必须被标 `bimodal_suspect`。

**预估收益**：让「这轮数可不可信」从"看 MAD"变成"看分布"，直接服务噪声熔断。
**风险**：记录体积增大（50 样本 × 每记录 → 账本变大）。缓解：只存 `samples_ms` 到
`runs/loop`，`noise/` 隔离区不存；配 `--no-samples` 开关。

### 吸收项 4（P1）· 「什么时候必须去看」的触发器（不是判据）

**机制描述**：把参考仓 `performance-limits-and-fusion.md:7-20` 的**触发条件**
（收益停滞 / 明显回退 / 耗时显著偏离预期 / 无法解释 compute-memory 双轴）做成
`plan/blocked.py` 的一条 `rule_id`，由 `next` 在检测到这些信号时**派发证据采集**。

**为什么有效**：我们的 `perf_evidence.py` 管「有没有产物」，但**不回答"现在该去看吗"**。
attempt-70 的真实形态：agent 反复跑 `run` 被 GPU 争用门拒，**没有一次转去采 PMC**
（因为没有任何东西告诉它"现在该看证据了"）。参考仓把它写成 prose 强制（`SKILL.md`
"遇到 kernel 优化瓶颈时，使用性能分析工具是必选步骤"），但它自己也只有 prose
（`dcu_metrics_guide.md:35-45`），没有机器触发。

**落地方式**：`plan/blocked.py::RULES` 新增 `evidence.due`（`threshold` = 连续 N 轮
REJECTED_NO_GAIN 或 INCONCLUSIVE > M 条；`how_to_satisfy` = `pmc_collect`/`kernel_trace`）；
`plan/implement` 在命中时把 `required_actions` 的 `evidence` 项提到首位。

**预估收益**：把"盲调参"变成"先看再改"。**风险**：误报会打断正常迭代。
缓解：阈值取保守（连续 2 轮无增益）且**只提优先级不阻断**（`blocked` 里给 `retry_hint` 而非 `blocked_by`）。

### 吸收项 5（P2）· 多 shape 冠军的单一算法（接线 `geomean.py`）

**机制描述**：一次跑多档（`pub-2048`/`pub-4096`）时，用**加权几何平均加速比**选冠军，
大 shape 回退超阈值一票否决 —— 参考仓 `branch_explore.py:358-377` + `workload_suite.py:74-78`。

**为什么有效**：我们现在多档是"分开的记录"，没有「这笔批的冠军是谁」的单一算法；
`scripts/geomean.py` 有零件（`geomean_speedup`、`min_shapes=2`、`gate`）但**没接进择优**。
参考仓的硬门「某 case 退化 > `max_regression_pct` 一票否决」正是 `geomean.py` 缺的那半。

**落地方式**：`scripts/advance.py::write_frontier` 附近加 `batch_champion(records)`，
调 `geomean.geomean_speedup` + 每 case 回退门；`selfdev.batch_standings` 在
`len(shapes)>1` 时改用它（单一真源不变：仍从账本派生）。

**预估收益**：多档卡的"冠军"从"挑一个好看的档"变成"所有档一起算"。
**风险**：与现有 `batch_standings` 的 `noise_tie` 语义重叠；须保证单档时不改变行为。

### 吸收项 6（P2）· ISA 证据与「量过的产物」硬绑定

**机制描述**：`isa_probe` 的输出必须带「被反汇编的产物 sha256」与「产生该产物的
build 收据」，两者与 bench 记录的 `code.artifact_sha256` 不一致就 fail-closed。

**为什么有效**：参考仓 `sass_check.py:291-301` 的核心不是 grep，是
"a neighboring .so is not evidence of the executed binary"。我们现在 `artifact_sha256`
是**可选**字段，ISA 证据可以指向邻居 `.so`。

**落地方式**：`perf_evidence.py::isa_status` 在卡声明了 `isa_expect` 时要求
`artifact_sha256` 非空且与最近一条 bench 记录一致；否则 `isa_status` 降为 `stale`。

**预估收益**：堵住"ISA 证据证明的不是跑过的那份二进制"。
**风险**：现有卡多数没填 `artifact_sha256`，会集体变 stale。缓解：先在
`toolbox` 里给提示，`OPS_ISA_STRICT=1` 才硬拦（与现有 `OPS_FAILCLOSED` 风格一致）。

---

## 4. 明确「不吸收」的项及理由

| 不吸收项 | 出处 | 理由 |
|---|---|---|
| **三轴 Δ + axis budget（B=3/每轴 cap=2）** | `roofline.py:84-259`、`validate_methods.py:97-140` | ① 它的 DCU 移植版自己废了：`hygon/scripts/roofline.py:98-102` 固定 `bound:"unresolved"`、`near_peak:False`、`budget_kind:"advisory_maximum"`；② 我们用**按方向计证伪次数**封方向（`engine/ledger.py`），比"按 gap 分槽位"更贴我们的卡级状态机；③ 硬搬会与 `plan_direction` 的既有门冲突。**只吸收"advisory 提示"语义，不建第二套预算**。 |
| **near_peak 硬停（三 gap <0.15 就结束 run）** | `roofline.py:289-309` + `orchestrate.py:126-143` | 违反我们 OP-GATE-001「当前结构到顶 ≠ 物理到顶」（`op-gate/SKILL.md:214`）。我们的 `opt_matrix.py` 已有 `_COMPUTE_CEILING=0.75`/`LIB_CEILING=0.90` 的可审阅阈值，够用。 |
| **方法状态机四桶（selected/effective/ineffective/implementation_failed）** | `state.py:299-333` | 我们按 candidate/tag 记状态（`selfdev.candidate_state` + `plan/tasks.py`），按 method 记是第二套真相。**只吸收"未验证不许当有效"的语义**（已通过吸收项 2 落地）。 |
| **P1..P42 方法 registry + `skipped_higher`/`unfilled_budget` 硬校验** | `SKILL.md:200-217`、`methods.schema.json` | 我们的 method_registry 是 31 条扁平的（axis/priority/trigger），没有"同预算组/冲突"关系类型；建这套等于给 `candidates.yaml` 加一层 schema 迁移，**收益（防凑数）已被现有 `check_means.py`（算理 ≥15 字符）+ `batch_plan` top3 覆盖**。 |
| **K 分支共享方法组合（prose 约束）** | `SKILL.md:221-229`、`branch_explore.py:162-165` | 它自己也没做成机制（脚本只用 `method_ids` 判 e2e 口径，不校验 b1..bK 内容）。我们的 `scripts/advance.py --forge` 用**模板天然保证**同方法组合，比 prose 强。 |
| **`workload_model(dims)` 前置（ref.py 必须暴露 flops/bytes_min）** | `roofline.py:289-309` | 我们的 `op-roofline/models/` 已按卡建模（7 个模型带 `MODEL_SPEC`），且 `derive.py` 的 `achievable_tf` 要求**同形状实测**；再要求卡内 `ref.py` 暴露 `workload_model` 是重复契约。 |
| **NVIDIA 专属（NCU metrics / SASS / TMA / WGMMA / cluster / tcgen05）** | `cuda-kernel-optimizer/*`、`ncu_metrics_guide.md` | 我们是 DCU gfx938（wave64、`v_mmac`、`ds_*`、`dccobjdump`），NVIDIA 指令/指标名不能当 HCU 证据（参考仓自己也在 `hcu-workflow-contract.md:83-96` 警告这一点）。`metric_registry.json` 的 15 条 NCU 指标**一条都不用**。 |
| **HCU-Knowledge / KernelWiki 查证路径（7 步 PR/源码追查）** | `hcu-workflow-contract.md:20-83` | 需要内网知识库与 `hcu-knowledge-search` 权限，我们**没有**（容器内无该服务）。不建"假装能查"的接口。 |
| **固定编排参数（每轮 ≤4 分支、默认 3 迭代、12h/worker、多 Agent 并行）** | `architecture-search-and-experience.md:74-88`、`assembly-guided-optimization.md:104-110` | 我们的预算是 harness 级（`budget_wall_s` / `--max-usd`），且真臂实测单位成本高；固定 worker 数与我们"单臂单 attempt"的隔离设计冲突。 |
| **汇编/代码对象恢复与二进制补丁（AsmEvo 路线）** | `assembly-guided-optimization.md:60-96` | 参考仓自己说"当前脚本不支持自动恢复/改写 HSACO"；我们的 `dccobjdump` 只能读 `.hip` 源码产物（`.so` 被拒），做恢复需要另建工具链。**不在本轮范围**。 |
| **把 `runs/` 整目录当可继承状态** | `architecture-search-and-experience.md:52-64` | 与我们的 loop-evidence 门冲突（臂不能白拿历史证据）。我们已用**知识/证据分离**（`knowledge/best_known.json` 可拷、`runs/` 不可拷）解掉，这是我们的设计优势。 |

---

## 5. 落地项与真臂验证方案

### 5.1 落地清单（≤2 项，都是「修断链」）

| # | 文件 | 改动性质 | 判据 |
|---|---|---|---|
| 1 | `Plugins/ops/engine/ablate.py`（新增 752 行） | **纯新增**编排层 | 不自算 3×MAD；缺件记 None；落 `runs/ablate/` |
| 1b | `Plugins/ops/engine/loop.py` | `_retired_ablate` → `_cmd_ablate`；加 `--write-spec` | 命令可跑、JSON 契约行可解析 |
| 2 | `Plugins/ops/engine/plan/tasks.py::ablate_state` | done 判据 `measurable_n>0` → `claimable≥1` | 不可 claim 时 `done=False` 且原因点名 |
| 2b | `Plugins/ops/engine/plan/plans.py::plan_implement("champion_ablate")` | 新增 `not_claimable` 出口 | `next` 派发「对齐口径重测」+ 三条 manual_steps |
| — | `scripts/gen_code_map.py` / `docs/CODE_MAP.md` | 登记新模块 | `test_code_map.py` 绿 |

**零回退论证**：
- `ablate` 改动前恒 rc=2（`_retired_ablate`），**任何**新行为都不比它更差；
- `ablate_state` 的 done 只会**更严**（`claimable≥1` ⊂ `measurable_n>0`），
  最坏后果是多一轮重测，不会把"没做归因"读成"做完了"；
- `plan_implement` 新出口只在 `claimable_n==0 and blocked_n>0` 时命中，
  其余路径（`done=True` / `all_missing` / `methods<2`）**逐字节不变**。

### 5.2 真臂验证方案（不是只过单测）

单测只能证明"代码路径通"，证明不了"agent 真的会用"。真臂验收分三步：

**V1（离线，起臂前）**：在 `attempt-70` 的真实卡副本（只读）上跑
```
loop.py -C <att70>/op-silu-mul ablate --champion vec4-single-pass-triton --json
```
期望：`ok=true`、`status=partial`、`measurable_n=2`、`claimable=0`；
再跑 `next --json`，期望 `task_type=implement` 且 `detail.ablate_status=not_claimable`、
`why` 里点名「没有一项可 claim」。**这是断链 B 的直接证据**（改前是静默跳过）。

**V2（真臂，一次）**：起新一轮 C 臂（同 attempt-70 的命令，`budget 2400`/`--max-usd 12`），
在 `docs/design/FRAMEWORK-GAP.md` 落地后跑满一轮，验收四条**机读**指标
（`scripts/design_metrics.py` 已有口径）：

| 指标 | 改前（attempt-70） | 期望（验证轮） |
|---|---|---|
| `loop.py ... ablate` 调用数 | **0** | **≥1**（`next` 派发后能跑通） |
| `runs/ablate/*.jsonl` 新增条数 | **0**（7 条全是 mtime 12-05 的旧件） | **≥1**（新 mtime） |
| `ablate_status=not_claimable` 出现 | 无此字段 | 允许出现 1 次，且随后是**同口径 run** |
| `records_claimable.claimable_all` | false | 不要求变 true，但**必须**有一条 `claimable=True` 的消融记录或明确 blocked |

**V3（反证，防"只跑不想")**：同一轮里检查 agent 是否**真的用了归因结果**：
`gemm1`/`combine` 这类分段改动的候选，其 `candidate_state` 应从 `unverified_methods`
变成 `effective`/`ineffective`（`runs/ablate` 有 claimable 记录时自愈）。
若 V2 满足但 V3 不满足，说明**吸收项 2 的出口措辞不够可执行**，下一轮改 `manual_steps`。

**失败即回退**：V2 若 `ablate` 调用数仍为 0，先查 `next --json` 是否在**其它门**被更早
拦下（`gate.language` / `gate.preflight` 在 attempt-70 就排在 ablate 前面）——
那是另一回事，不能算吸收项 1/2 失败。

---

## 6. 附：本次精读的实际读取范围

**代码（逐行 / 结构级）**：
- `skills/hygon-hip-kernel-optimizer/scripts/`：`orchestrate.py:1-120`、
  `state.py:1-370`（含 `cmd_update` 全段）、`branch_explore.py:1-229`（全文）、
  `paired_measurement.py:1-135`（全文）、`experiment.py:1-129`（全文）、
  `workload_suite.py:1-86`、`ablate.py`（docstring + `TOP_N` 段）、
  `roofline.py:1-32`（docstring + 常量）、`sass_check.py`（结构 + `:268-301`）、
  `run_iteration.py:1-60`、`preflight.py:1-32`、`summarize.py:1-32`。
- `skills/cuda-kernel-optimizer/`：`metric_registry.json` 全量键、
  `hardware_gate.py:1-60`、`gpu_lock.py:1-60`。
- `tests/test_hygon_workflows.py:1-40`。

**文档（全文 / 重点段）**：
- `SKILL.md`（HIP）全文 103 行。
- `references/performance-limits-and-fusion.md` 全文 113 行（重点 §2 时间模型、§4 融合成本）。
- `references/assembly-guided-optimization.md:1-90`（§1-§3 全读，§4-§7 结构读）。
- `references/hcu-workflow-contract.md:1-90`（§1 查证路径、§2 环境、§4 测速）。
- `references/architecture-search-and-experience.md` 全文 81 行。
- `references/dcu_metrics_guide.md` 全文 63 行。
- `references/experiment-artifacts.md:1-80`（产物契约 + 独立确认）。
- `references/optimization_catalog.md`（结构 + MoE/gather 相关条目，非全文）。

**计数**：参考仓 4 个 skill / 135 文件 / `method_registry` 75+31 条 /
`ISA 签名` 66+31 条 / `metric_registry` 15 条 / workflow 脚本 22 个（HIP）。
