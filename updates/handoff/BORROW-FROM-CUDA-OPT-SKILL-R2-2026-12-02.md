# R2 · `cuda-optimized-skill` v2 四机制的逐行核对与可落地借鉴清单

> 写于 2026-12-02。对方仓库：`yuguo-Jack/cuda-optimized-skill` @ `5e4d1a7`（2026-11-27，MIT，(c) 2026 aa24aa）。
> 方法：**以代码为准**。逐行读了 `skills/cuda-kernel-optimizer/scripts/{roofline,branch_explore,ablate,sass_check,state,validate_methods,strict_validation,orchestrate,workload_matrix,summarize}.py` + `references/sass_signatures.json`，以及 DCU 移植 `skills/hygon-hip-kernel-optimizer/scripts/{roofline,isa,sass_check,ablate,state}.py` 和 references 下 8 份 md。README 只用于核对「它声称什么」。
> 我方：`/workspace/tookit-skills` HEAD `d241ab6`（读取时工作区干净；`engine/nextstep.py`、`Plugins/ops/hooks/`、`harness/` 有并行任务在改，行号以我读到的文件为准）。
> 只读对方仓库；本文件是唯一写入。行号只在上述 commit 上有效。

## 0. 结论先行（能动手的三条）

1. **真正"上一轮没有"的只有两件半**：
   - ① **方法 → ISA 的签名判据表**：`skills/cuda-kernel-optimizer/references/sass_signatures.json:1-338`，以及它的 DCU 移植版 `skills/hygon-hip-kernel-optimizer/references/dcu_isa_signatures.json:1-258`（258 行、`v_mmac/v_fma/ds_*` 现成）。上一轮只借了「`sass_check.py` 符号唯一匹配」，**没借这张表**。
   - ② **测量物身份绑定**：`skills/hygon-hip-kernel-optimizer/scripts/sass_check.py:291-301`（源码 sha / 产物 sha 必须与 bench 构建收据一致，否则 `measured_binary_missing_or_changed`）+ `experiment-artifacts.md:11-24`（bench JSON 必须回传 `source_sha256/binary_sha256`）。我们 op-gate 有同类思想（`Plugins/ops/skills/op-gate/SKILL.md:19-28` gate0），但 `scripts/isa_probe.py` 不绑定「量过的那份产物」。
   - ③ 半件 = **advisory 的方法预算**（不是 near_peak 硬停）：`skills/cuda-kernel-optimizer/scripts/roofline.py:169-259` + 硬校验 `scripts/validate_methods.py:97-140`。
2. **三轴预算 + near_peak 不能照抄**：它的 DCU 移植版自己废了——`skills/hygon-hip-kernel-optimizer/scripts/roofline.py:100-102` 固定 `bound:"unresolved"`、`near_peak:False`、`budget_kind:"advisory_maximum"`；理由在 `references/dcu_metrics_guide.md:63`：「roofline 只给建议，不自动判为 near-peak」。照抄会违反我们自己的 OP-GATE-001（`Plugins/ops/skills/op-gate/SKILL.md:214`：当前结构到顶 ≠ 物理到顶）。
3. **我们的缺口不是工具，是"判据表 + 证据写回"**：
   - `scripts/isa_probe.py:262-340` 已有符号作用域（上一轮成果），但没有方法→指令表；且 `--expect` **不带 `--kernel` 时被静默忽略**（`:573-589`）——传了 `--expect` 也不检查，这是最容易骗过人的一条。
   - `Plugins/ops/engine/selfdev.py:771-773` 读 `ablation_evidence` / `paired_verified`，但**全仓没有生产者**（grep 只有这一处）。三状态机的 `unverified_methods` 因此永远出不去。
   - `scripts/advance.py:493-530` 已是「同一模板一次枚举 K 组超参」的 branch 雏形，但**非冠军不落 frontier**。
   - `updates/handoff/STATUS-5Q-2026-12-02.md:57` 实测「isa 分支从没被调用」——工具存在 ≠ 机制存在。

---

## 一、V2 四机制：README 说的 / 代码做的 / DCU 移植 / 我们有的

### 1.1 Roofline-driven axis budget

**它声称**（`README.md:27`）：每轮算 compute/memory/latency 三个 gap（Δc/Δm/Δl），按比例分配 3 个方法预算（每轴 cap=2），三个 gap 都 <0.15 时 early-stop `near_peak:true`。

**代码实际做的**（`skills/cuda-kernel-optimizer/scripts/roofline.py`）：
- Δ 的定义是「1 − 实测利用率」，**纯反利用率，没有任何可调参数**（docstring `:4-9`）：
  - Δc = 1 − max(tensor/fp32/sm throughput)/100（`:100-116`）
  - Δm = 1 − dram throughput/100（`:118-124`）
  - Δl = max stall pct/100（`:126-147`，排除 pcsamp、只认 pct 型 stall）
- 不可观测时不伪造：`degraded` → 三轴 None（`:89-98`）。
- 预算算法（`:169-259`）：常量 `TOTAL_BUDGET=3 / MAX_PER_AXIS=2 / NEAR_PEAK_THRESHOLD=0.15`、tie-break 顺序 memory>latency>compute（`:169-174`）；<0.10 的轴归零（`:193-196`）；三轴全 <0.01 → 1/1/1（`:200-202`）；比例分配（`:204-205`）；cap 截断（`:210-215`）；溢出按 Δ 从大到小再分配（`:217-225`）；总量钉死为 3（`:227-257`）。
- **near_peak 有 README 没写的硬前置**：`ref.py` 必须暴露 `workload_model(dims) -> {flops, bytes_min}`，否则即使三个 gap 都 <0.15 也 `near_peak=False`（`:289-309`）；`roofline_mode` 区分 `workload_model` / `bottleneck_gap_heuristic`（`:333`）。
- 预算的「硬」不在 roofline.py，在下游 `scripts/validate_methods.py:97-140`：方法总数必须等于预算和（`:108-113`）、每轴数量不超预算（`:131-136`）、cap 2（`:138-140`）；缺 roofline 时默认 1/1/1（`:101-104`）。
- early-stop 的落地：`scripts/orchestrate.py:126-143`——near_peak 就不建 `branches/`、`run_status=completed`，整个 run 结束。

**DCU 移植版**（`skills/hygon-hip-kernel-optimizer/scripts/roofline.py`）：
- `compute_deltas` 只吃 `dcu_top.normalized.<axis>`，且必须带 `value/unit/definition/source/scope`（`:19-46`），缺一个就 `degraded=True`；「未知不是 0」写在 `:46`。
- 分配算法原样保留（`:49-82`），但 `near_peak` 永远 False、`bound` 永远 unresolved、预算标 `advisory_maximum`（`:98-102`）。

**我们的对应**：`Plugins/ops/skills/op-roofline/` 是**预测侧**模型（constants → rules → models → 绑定约束）：`derive.py:103-105` 给唯一 ceiling=`max(内存地板,算力地板)`，`:121-126` 给 `measured_us/floor_attainment/level2_within_1.5x_floor`；`models/grouped_gemm.py:15-20` 给 `binding/layer/withheld_bound`；`engine/selfdev.py:153-197` 用 launch 几何反推 4 值 layer（`:59`）。**没有**：实测利用率 → Δ、按轴分预算、near_peak、候选组成受预算约束的门。

**判定：改造后抄（只抄 advisory 预算，不抄 near_peak 硬停）。** 我们有它缺的东西——**可校准的分母**（`models/grouped_gemm.py` 已按真机 8 项验收校准），所以「预算 = 建议」这半件能在我们这成立；但「三 gap 小 ⇒ 停 run」违反我们的天花板纪律，最多作为 `nextstep` 的 `change_algorithm` 建议。

### 1.2 Branch-and-Select exploration

**它声称**（`README.md:28`；`SKILL.md:221-229`）：每轮 K 个分支（默认 4），**共享同一方法组合**，只变 tile/stage/warp/实现变体；最快的正确分支当冠军，其余进 `frontier`。

**代码实际做的**（`skills/cuda-kernel-optimizer/scripts/branch_explore.py`）：
- 「同一方法组合」**不由脚本校验**：`method_ids` 只在 `:162-165` 用于判断要不要 e2e 口径；b1..bK 里写什么脚本不管（`:172-199`）。→ 这是 SKILL.md 的 prose 约束，不是机制。
- 真正的增量是**测量结构**：多规模矩阵（`:254-262`，来自 `scripts/workload_matrix.py:242-318`，权重 .2/.3/.5）→ 每 scale 单独 bench、OOM 逐次缩规模重试（`:302-344`）→ 按 scale 权重算**加权几何平均加速比**（`:358-377`）→ 冠军 = 最高加权速度（`:438-441`），**大 shape 回退 >5% 一票否决**（`:166-167`、`:414-415`）。
- 前置门：并行编译 + OOM 单跑重试（`:202-230`）、静态 contract 先过再上卡（`:231-249`）、GPU 严格串行（`:251-357`）。
- frontier：非冠军且 valid 的结果入 `frontier`（`:464-474`），由 `state.py:363-369` 吞进 `state.frontier` 并回填 methods。
- 全部分支失败 → `status: all_branches_failed` + `write_stop(reason=iteration_no_valid_branch)`（`:420-433`；`strict_validation.py:66-90`），run 终止。

**我们的对应**：`scripts/advance.py:493-530` 已是「**一次枚举 K 组，不是选一组**」：同一 forge 模板 × 超参组合，逐个体检后登记为 pending（`:509-530`），再整批交给 `loop.py run`（`:688-699`）。差别：① 我们的 K 变体是模板生成，不是 agent 手写 K 份；② 没有显式 frontier 落盘；③ 没有「一次 run 跨多 shape 择优」的测量单位（`scripts/geomean.py:50-97` 只是跨 shape 结论工具，未接进择优）。

**判定：大部分已有，只补 frontier 落盘。明确不要新建 `engine/branches.py`**（`updates/handoff/DESIGN-OPTIMIZE-IV-2026-12-02.md:133` 计划里有，但它与 `advance --forge` 功能重叠，新建等于第二套 K 分支编排）。

### 1.3 Ablation-based attribution

**它声称**（`README.md:29`；`SKILL.md:265-279`）：`attribution(m) = ms_without_m − ms_champion`，正=有用。

**代码实际做的**（`skills/cuda-kernel-optimizer/scripts/ablate.py`）：
- 公式在 `:228`；`contributed = attr_pct > noise_threshold`（`:230`，2%）。
- 缺消融件 → `status:"inconclusive"` / `contributed:None`，**不记 0**（`:143-156`）；消融件正确性失败（`:197-210`）、无计时（`:212-225`）同样 inconclusive。
- **但分类处把 None 当"有效"**：`scripts/state.py:320-329` 的条件是 `contributed is True or contributed is None` + 整体 improved ⇒ 进 `effective_methods`。这与 `SKILL.md:309`「ablation inconclusive → unverified」自相矛盾（见 §五）。

**DCU 移植版**（更严，值得抄这一层）：`skills/hygon-hip-kernel-optimizer/scripts/ablate.py:92-111` 用 `paired_measurement.compare()` 四轮 AB/BA 判 direction（beneficial/harmful/None），无效消融写 `invalid_ablation_not_performance_evidence`；`scripts/state.py:213-225` 再用 `assess_comparison` 复核（`paired_evidence_verified`）；`:291-301` 要求「配对消融有效 **且** 机制评审 verified」双证据才进 effective/ineffective，否则 `unverified_methods`。

**我们的对应**：公式一致（`scripts/ablate.py:165-181`，delta=r_ms−c_ms），显著性 3×MAD 与 measure_mode 不可比检查在 `scripts/ablate.py:90-127`（`_not_comparable` 明写「MAD 缺失当 0 会让任意 delta 都显著」）；缺件=unknown 已实现（`engine/ablate.py:337-349` 注释 + `:376-408` `classify_ablations` 给 `attribution_ms:None / state:unverified_methods`；top-2 在 `:350`）。两处差异：① 负 delta 我们视为 spec 写错（`scripts/ablate.py:167-174`），它视为「方法有害」；② **归因结果只出报告，不写回账本**——这正是 `selfdev.py:771-773` 永远走不通的原因。

**判定：不抄公式（已有）；抄「结果写回 + 双证据复核」这条链（改造后抄）。**

### 1.4 SASS instruction-level verification + 签名表

**它声称**（`README.md:30,32`；`SKILL.md:281-289`）：`cuobjdump --dump-sass` 对 `sass_signatures.json` grep，确认声称的优化真出现在机器码；三分类按 SASS ✓/✗ × 归因。

**代码实际做的**（`skills/cuda-kernel-optimizer/scripts/sass_check.py`）：
- dump 在 `:39-50`；匹配在 `:53-104`：签名表结构 `methods.<method_id>.{sass_patterns, require_any}`，正则大小写不敏感（`:91-95`），无 pattern → `not_applicable`（`:84-87`），`target_symbol` 作用域（`:69-80`，符号找不到 → inconclusive，不扫整文件），tool 挂 → `tool_error`（`:171-182`）。
- 表本身：`references/sass_signatures.json:1-338`，70 条 method；**大量条目 patterns 为空**（例：`compute.launch_config` `:20-24`、`memory.kernel_fusion` `:131-135`、`latency.cuda_graphs` `:317-321`，运行时特性不可见）。空 ≠ pass，这是设计。
- **DCU 移植版**：`skills/hygon-hip-kernel-optimizer/references/dcu_isa_signatures.json:1-258`（`isa_patterns`，`v_mmac`/`v_fma`/`ds_*`，note 明写 "missing patterns are inconclusive"）；消费方 `scripts/sass_check.py:19,247-272`——但 `:268-271` **强制 `verified=False, inconclusive=True`**（"pattern scan is supporting evidence; verify exact kernel, target and mechanism in mechanism-review.json"）。真正的 verified 只能来自 `mechanism-review.json`（`scripts/state.py:234-244`：source_sha256 匹配 + 每方法 `status/explanation/artifact/artifact_sha256` 四项齐全才认）。
- 证据绑定：`scripts/sass_check.py:291-301` 要求先有 bench.json 构建收据且 `source_sha256`/`binary_sha256` 与当前文件一致，否则 `measured_binary_missing_or_changed`（"a neighboring .so is not evidence of the executed binary"）。

**我们的对应**：`scripts/isa_probe.py` 有反汇编 + 形态表（`:59-80` 写死 14 条 `buffer_load_dwordx4` 等）+ 符号作用域（`:262-340`，符号不唯一 exit 2）+ `--expect` 逐条 claim（`:345-353`）。缺口：
- ① `PATTERNS` 是「形态」不是「方法→它应产生的指令」，没有 method id；
- ② `--expect` 只有带 `--kernel` 才生效，不带时**静默走整文件 analyze，claims 被忽略**（`:573-589`）；
- ③ 无 `require_any/require_all`、无 `not_applicable`、无 `tool_error/inconclusive` 三态（只有 rc 0/2）；
- ④ 不绑定「测过的产物」，任意 .so 都能跑；
- ⑤ `Plugins/ops/op-atlas/{bound-to-class,dominant-to-surface}.yaml` 是「瓶颈→该试哪类面」映射，**与「声明→应该出现的指令」不是一回事**（用途不同，不能顶替）；
- ⑥ `updates/handoff/STATUS-5Q-2026-12-02.md:57`：实测 isa 分支从没被调用。

**判定：结构直接可抄，表内容改造后抄（DCU 表已是现成起点）。本轮第一优先。**

---

## 二、主表

| # | 它的机制 | 出处（文件:行） | 我们有对应吗 | 差在哪 | 值得抄吗 |
|---|---|---|---|---|---|
| 1 | Δc/Δm/Δl 三轴 gap（1−实测利用率） | `skills/cuda-kernel-optimizer/scripts/roofline.py:84-162` | **无**（我们只有 layer 单向判定 `engine/selfdev.py:153-197` + derive 预测 `derive.py:103-126`） | 没有「实测利用率→逆向 gap」这一步；我们的 layer 是 launch 几何判据，不是三轴 | 改造后抄 |
| 2 | 预算比例分配（B=3/cap=2/<0.10 归零/全小→1/1/1） | `roofline.py:169-259` | **无**（`engine/ledger.py` 的方向预算是「同一方向被证伪 2 次封方向」，`loop.py:318-368`） | 维度不同：它按轴 gap 分本轮方法槽位，我们按方向计证伪次数 | 改造后抄 |
| 3 | 预算的硬校验（方法数=预算和、每轴≤预算、cap2） | `scripts/validate_methods.py:97-140` | **无** | 没有「本轮候选组成必须匹配预算」的门；我们没有 methods.json 这一层 | 改造后抄（小） |
| 4 | near_peak early-stop + `workload_model` 前置 | `roofline.py:289-309`；`scripts/orchestrate.py:126-143` | **部分**（`layer=necessary_work` 只覆盖 compute 单轴；op-gate 两级天花板门 `op-gate/SKILL.md:214`） | 缺 memory/latency 两轴；且我们明文禁止硬判到顶 | **不抄硬停**；只抄 advisory |
| 5 | budget-aware priority scan + `skipped_higher` 理由码 | `SKILL.md:200-217`；`validate_methods.py:235-258`；`templates/methods.schema.json:41-56` | **部分**（候选 `priority` + `SKIPPED_REASONS` `engine/selfdev.py:517-518`，检查在 `:714-727`） | 我们没有 P1..P42 registry，也没有 `same_budget_group`/`conflicts` 关系类型 | 部分抄（理由码/占格语义） |
| 6 | `unfilled_budget` 逐轴理由字段 | `templates/methods.schema.json:11-16` | **无** | 预算没填满时没有「哪轴、为什么空」的机读字段 | 直接抄（约 1 小时） |
| 7 | K 分支共享方法、只变超参 | `SKILL.md:221-229` | **部分已有**（`scripts/advance.py:493-530` 同一模板一次枚举 K 组超参 + `:688-699` 批跑） | 脚本不校验同方法（`branch_explore.py:162-165` 只用于 e2e 判断）；我们由 forge 模板天然保证 | 已有，不重造 |
| 8 | 多 scale 加权几何平均择优 + 大 shape 回退一票否决 | `branch_explore.py:254-377,438-441,166-167` | **零件有、未接线**（`scripts/geomean.py:50-97`；`engine/paired.py:335` 有每 case `max_regression_pct`） | 我们没「一次跑多 scale 选冠军」的测量单位；我们的账本粒度是一实验一记录 | 改造（可选，低优先） |
| 9 | 非冠军进 `frontier`（迭代目录+state 都存） | `branch_explore.py:464-474`；`state.py:363-369` | **无显式 frontier**（非冠军只在账本里留记录） | 缺「非冠军 + 差冠军多少 + 参数」的聚合落盘 | 直接抄（2 小时） |
| 10 | 全部分支失败→durable stop + 退出码协议 | `branch_explore.py:420-433`；`strict_validation.py:66-90`；`SKILL.md:358-362` | **部分**（卡级常驻引擎有 `claim`/`refuted`，无 run 级 `stop.json`） | 我们是卡级跨会话引擎，没有「run 终止」概念 | 改造（按卡级 `blocked` 落盘） |
| 11 | 单方法消融公式 | `scripts/ablate.py:228` | **已有**（`scripts/ablate.py:165-181`；`engine/ablate.py:337-349`） | 公式一致；我们显著性更严（3×MAD vs 2%） | 不抄（已有） |
| 12 | 缺消融件=inconclusive/None | `ablate.py:143-156,197-225` | **已有**（`engine/ablate.py:376-408`） | 无差 | 已抄 |
| 13 | 消融配对复核 + 双证据（消融×机制） | `skills/hygon-hip-kernel-optimizer/scripts/ablate.py:92-111`；`state.py:213-225,291-301` | **部分**（`engine/paired.py` 有四轮；消融结果不写回账本） | 缺「写回账本」这一步，`selfdev.py:771-773` 的三状态读不到证据 | 改造后抄（半天） |
| 14 | 方法状态机 4 桶 + 重选阻断 | `state.py:299-333`；`validate_methods.py:213-233` | **部分**（`engine/selfdev.py:756-777` 三状态；候选 `refuted` 拒跑） | 粒度不同：我们按 candidate/tag，它按 method；硬搬=第二套状态 | 不抄（只抄「重选阻断」语义） |
| 15 | 方法→SASS 签名表 + require_any/not_applicable 语义 | `references/sass_signatures.json:1-338`；`scripts/sass_check.py:53-104` | **无**（`scripts/isa_probe.py:59-80` 是 14 条写死形态） | 无 method id、无 require_any、无 not_applicable、无 tool_error 三态 | 直接抄结构 |
| 16 | DCU ISA 签名表（`isa_patterns`） | `skills/hygon-hip-kernel-optimizer/references/dcu_isa_signatures.json:1-258` | **无** | 258 行现成 DCU 指令表（`v_mmac`/`v_fma`/`ds_*` 等） | 直接抄（带归属） |
| 17 | 测量物身份绑定（源码/产物 sha 与证据一致） | `skills/hygon.../scripts/sass_check.py:291-301`；`references/experiment-artifacts.md:11-24` | **部分**（`op-gate/SKILL.md:19-28` gate0 有 sha256 身份门 + `scripts/opmanifest.py`） | `isa_probe` 不绑定「量过的那份产物」；ISA 证据可以是邻居 .so | 改造后抄（2-3h） |
| 18 | `mechanism-review.json`（hash 绑定的解释） | `skills/hygon.../scripts/state.py:234-244`；`references/hcu-workflow-contract.md:141` | **无**（我们 verify 只有 `claim_gate` 自证，`loop.py:1194`） | 缺「每方法 status+explanation+artifact+artifact_sha256」这一层 | 改造后抄（并入 13） |
| 19 | 四视角工作量分层（necessary/interface/implementation/measured） | `references/performance-limits-and-fusion.md:18-27` | **已有**（`models/grouped_gemm.py:100` 明写借用；`engine/selfdev.py:59` 四值 LAYERS） | 无 | 已抄（上一轮） |
| 20 | 轻量时间模型 `t_est ≈ max(F/P, B/BW, ...)`，未知项不当 0 | `performance-limits-and-fusion.md:31-46` | **部分**（`derive.py:103-105` ceiling=max(内存,算力)；`grouped_gemm.py:110-112` `withheld_bound`） | 无显式「省略项列表」机制；我们靠 `not_accounted` 字段，粒度不同 | 已抄（部分） |
| 21 | 诊断探针不混入标准消融/交付候选 | `performance-limits-and-fusion.md:81`；`hcu-workflow-contract.md:140` | **无明确门** | 我们的候选可能把「删工作的探针」当候选登记 | 直接抄（文档+检查，1h） |
| 22 | 失败阶段分离（编译/ABI/数值/有效不快/环境） | `references/assembly-guided-optimization.md:81-88` | **已有**（`Plugins/ops/skills/op-optimize/references/failure-taxonomy.md:1-35` impl vs direction；`:36-81` M-1..M-8） | 无 | 已抄 |
| 23 | 组合后复验 / 候选谱系 / 去重 | `assembly-guided-optimization.md:81-88`；`architecture-search-and-experience.md:48-64` | **部分**（`advance.py` forge + `engine/ledger.py:228` replan 有谱系语义） | 无「两个各自有效的改动合并后不许累加收益」的机检 | 直接抄（检查规则，1h） |
| 24 | 四轮确认 + workload 矩阵 + 逐例回退 | `hcu-workflow-contract.md:96-99` | **已有**（`engine/paired.py:184-297`；`scripts/geomean.py:50-97`） | 无矩阵一次跑；这是形态差异不是缺口 | 不抄（已有） |

---

## 三、references 逐份扫：有没有我们**概念上没有**的

| 文件（hygon skill） | 概念 | 我们有没有 | 结论 |
|---|---|---|---|
| `performance-limits-and-fusion.md`（113 行） | 四视角工作量/时间分层（`:18-27`） | **有**（layer 4 值，上一轮已抄，`grouped_gemm.py:100` 有引用） | 已抄 |
| 同上 | 轻量时间模型 `max(...)` + 「未知不当 0」（`:31-46`） | 部分（ceiling + `withheld_bound`） | 已抄（形态不同） |
| 同上 | 双轴 roofline 解释不通的 6 类线索（`:48-63`） | **有**（`op-profiling/SKILL.md:57-90` 三级证据 + 瓶颈→动作表，DCU 化更细） | 已有，不需抄 |
| 同上 | 融合五项成本账 save/add/fits/store-recompute/concurrency（`:65-80`） | **有**（`engine/selfdev.py:509-516` FUSION_QUESTIONS，上一轮抄的） | 已抄 |
| 同上 | 诊断探针 ≠ 交付候选/标准消融（`:81`） | **无明确门** | **值得补（小）** |
| 同上 | 收尾/重开条件（`:87-92`） | 有（charter/工程纪律，未逐条核） | 已有 |
| `assembly-guided-optimization.md`（109 行） | 四层介入（源码→inline asm→重建汇编→二进制补丁）与各自验证重点（`:5-17`） | **无**（我们只有源码/HIP + isa_probe） | 不抄：我们没有 HCU 汇编重建工具链，且这是长期路线 |
| 同上 | 动态证据选汇编热点窗口 + 「原安排→预期安排+可证伪」（`:18-39`） | 部分（`isa_probe` 输出假设；op-profiling 三级证据） | 已有（弱） |
| 同上 | 失败阶段分离（`:81-88`） | **有**（failure-taxonomy.md） | 已抄 |
| 同上 | 父版本候选谱系/组合复验/去重/停滞换问题（`:81-88`） | 部分（replan/forge；无「合并后不许累加收益」断言） | **值得补（小）** |
| `architecture-search-and-experience.md`（81 行） | 两类参考起点（专家实现 vs 生成基线）及各自警惕点（`:5-16`） | 部分（我们的卡/参照层 implementations registry 有 readable 分级） | 已有，不必抄 |
| 同上 | 允许「正确但暂时更慢」的结构分支单独孵化（`:34-46`） | 有（`stalled` 状态不封方向，`loop.py:74-75`） | 已有 |
| 同上 | 经验记录四字段（测到什么/什么条件/怎么复查/下次怎么用）（`:48-64`） | 部分（`knowledge/best_known.json` 是数值沉淀，不是条件化经验） | 可选（低优先） |
| `hcu-workflow-contract.md`（150 行） | 测速/多规模/四轮注册表/每例回退（`:90-99`） | 有（paired.py；矩阵无） | 已有 |
| 同上 | ISA grep 只是线索；`.hcu-build/<id>/kernel.so` + SHA 绑定（`:138`） | **部分**（op-gate gate0 有身份门；isa_probe 不绑） | **值得补** |
| 同上 | `mechanism-review.json` + 四项字段（`:141`） | **无** | **值得补** |
| `experiment-artifacts.md`（127 行） | bench JSON 必含 `source_sha256/binary_sha256/inputs_sha256/signature`；旧 PASS 不得被拾取（`:11-33,56`） | 部分（opmanifest/caliber；账本记录只有 `tolerance_sha256`——`impl` 是描述串、`caliber` 是口径 dict） | 已有（口径不同） |
| 同上 | 消融在 `ablations/<method>/paired/` 存原件；混方向/近噪声保持未知（`:45`） | 部分（我们消融只读账本 tag，无 paired 原件目录） | 可改造（低优先） |
| `dcu_metrics_guide.md`（63 行） | 工具/产物分开；`dcu_top.json.normalized` 的 value/unit/definition/source/scope（`:55-63`） | 部分（`scripts/pmc.py` 只吐原值，无 normalized 契约） | **值得补（轻）**：给 pmc 输出加可选 normalized 块，否则三轴预算没有分母 |
| `optimization-playbook.md`（86 行） | 候选展开表（按算子类型）、数值变换前提、构建资源、失败/停止表（`:20-63`） | 大部分有（candidates.md / ophip-compile / 停止纪律） | 已有 |
| `dcu_isa_signatures.json` | DCU 方法→指令表（258 行） | **无** | **直接抄** |
| `hipprof-guide.md` / `xprof-xcompute-guide.md` / `hcu-isa-guide.md` / `method_registry.json` / `optimization_catalog.md` | 工具用法/指令语义/方法卡 | 有对应（op-profiling / op-hip-compile / op-atlas） | 不抄 |
| cuda skill 的 `ncu_metrics_guide.md` / `method_registry.json` / `metric_registry.json` / `optimization_catalog.md` | CUDA 指标/方法体系 | 不适用 | 不抄 |

**概念层真缺口只有 4 个**：ISA 签名表（+证据绑定+mechanism-review）、advisory 预算/预算硬校验、诊断探针隔离、合并复验断言。其余都是我们已有或形态不同。

---

## 四、分级与落地卡

### A. 直接可抄

#### A1. 方法→ISA 签名判据表（结构 + DCU 内容）
- **落点**：新建 `Plugins/ops/op-atlas/isa-signatures.yaml`（与 `bw-ladder.yaml`、`optimization-rules.yaml` 同层，进 `op-atlas/validate.py` 校验）；内容以 `skills/hygon-hip-kernel-optimizer/references/dcu_isa_signatures.json:1-258` 为第一批（MIT，注明来源 commit `5e4d1a7`）；把我们的 11–17 条 surfaces（`Plugins/ops/skills/op-optimize/references/surfaces.yaml`）映射到 method id，映射不上的写 `isa_patterns: []` + `note`（= not_applicable，不是 pass）。匹配器改 `scripts/isa_probe.py`（新增 `--method <id>`，`require_any` 语义，未知 id exit 2），`PATTERNS`（`:59-80`）降级为 fallback。
- **改动量**：半天（表 20 条起步 + 匹配器约 100 行 + 3 条 selftest）。
- **验收（可机检）**：
  1. `python3 -I scripts/isa_probe.py --selftest` 新增 3 例（命中 / 未命中 / 空 pattern→not_applicable）全绿；
  2. `--method` 未知 id → exit 2 并列出有效 id；
  3. `--expect` **不带 `--kernel`** → exit 2（当前是静默忽略，见 `scripts/isa_probe.py:573-589`，这是必改的骗人点）；
  4. 对 `op-moe-layer-l1` 真跑一次，输出含 `patterns_checked/patterns_found/is_applicable`，且 `evidence_kind` 指向真实 dump；
  5. 变异：删表里一条 pattern → 对应用例必须红。

#### A2. 证据三态（pass/fail/inconclusive/not_applicable/tool_error）语义
- **落点**：`scripts/isa_probe.py` 输出 JSON + `Plugins/ops/skills/op-profiling/SKILL.md` §三/§八（加一张「ISA 证据怎么读」小节）。
- **改动量**：2 小时（枚举 + 每态一个测试）。
- **验收**：5 个 fixture 各产出一个状态；`not_applicable` 永不等于 pass 的断言；grep 输出 JSON 五态枚举。

#### A3. `unfilled_budget` 逐轴理由字段
- **落点**：`Plugins/ops/engine/nextstep.py` 的计划输出（`updates/handoff/ARCH-COORDINATOR` 契约里加字段）；理由枚举直接复用 `engine/selfdev.py:517-518` 的 `SKIPPED_REASONS`。
- **改动量**：1 小时。
- **验收**：造「预算 3 只填 2」的临时卡 → `loop.py next --json` 输出含 `unfilled_budget: {axis: reason}`；reason 不在枚举 → exit 非 0；变异：去掉字段 → 测试红。

### B. 改造后抄

#### B1. 消融/配对证据写回账本（三状态闭环）
- **落点**：`Plugins/ops/engine/ablate.py`（输出 `ablation_evidence`）+ `Plugins/ops/engine/paired.py`（输出 `paired_verified`）→ 由 `Plugins/ops/engine/loop.py` 的 record 路径写入 `runs/loop/*.jsonl`；读取端 `engine/selfdev.py:756-777` 不动。参考字段形状：`ablation_evidence: {changes:[{id, attribution_ms, significant, method}], champion_tag, paired_verified}`。
- **改动量**：半天。
- **验收**：
  1. 对 `op-moe-layer-l1` 跑一次 `engine/ablate.py` top-2 + `engine/paired.py` → 账本新记录含两字段；
  2. `selfdev.candidate_state(rec)`：ACCEPTED+证据 → `None`（或 verified），ACCEPTED 无证据 → `unverified_methods`（当前恒为后者）；
  3. 变异：删掉写回字段 → 回到 `unverified_methods`。

#### B2. `isa_probe` 绑定「量过的那份产物」
- **落点（两半，先补生产者）**：
  1. `Plugins/ops/engine/loop.py` 写记录时新增 `impl_sha256`（变体实现文件内容 sha）与 `binary_sha256`（有编译产物/构建收据时；没有就写 `null` + `why`）。**现状记录里只有 `tolerance_sha256`**，`impl` 是描述串（`"op-moe-layer-l1/bench/ab.py:_measure — 变体 impl-a"`）、`caliber` 是口径 dict（实读 `Plugins/ops/skills/op-moe-layer-l1/runs/loop/20261201.jsonl`），所以这一步不能省。
  2. `scripts/isa_probe.py` 新增 `--from-record <card>/runs/loop/*.jsonl --tag <tag>`：比对 `.so`/binary 的 sha 与记录，不一致 exit 2。
- **改动量**：3-4 小时（含生产者）。
- **验收**：改一个字节的 `.so` → exit 2 且 reason=`measured_binary_changed`；一致 → 0；记录缺 sha → exit 2 并列出缺项（不许 fallback 成"扫整文件"）；对真卡跑一次贴输出；变异：删 `impl_sha256` 写入 → 对应用例红。

#### B3. advisory 三轴预算 + `near_peak_advisory`（不硬停）
- **落点**：`Plugins/ops/skills/op-roofline/models/*.py` 的 `to_roofline_json`（`derive.py:166-243` 组装处）增 `axis_gap` / `axis_budget` / `near_peak_advisory` / `budget_kind:"advisory_maximum"`；分母用 `op-roofline` 已校准的 ceiling（`derive.py:103-105`），实测值用 `scripts/pmc.py` 原值（注意：`op-profiling/SKILL.md:121` 规定 pmc 只吐原值，所以 gap 计算放 op-roofline，不塞进 pmc）；消费方 `Plugins/ops/engine/nextstep.py`（翻译成「本轮建议 compute 1 / memory 1」）与 `Plugins/ops/engine/toolbox.py`（注册工具）。`near_peak_advisory=true` **必须**同时满足：三轴分母都实测、模型 `calibrated` 标记为真、三 gap<0.15；否则 false + reason。**任何情况下不写 run 终止、不写 `at_floor` 状态。**
- **改动量**：一天。
- **验收**：
  1. 三个 fixture：全齐+已校准 → true；缺任一轴 → false+reason；模型未校准 → false+reason；
  2. 真卡 `loop.py next --json` 输出含 `axis_budget`（sum=3，cap≤2）与 `budget_kind:"advisory_maximum"`；
  3. `grep -rn "near_peak" Plugins/ops/engine | grep -v advisory` 为空（证明没有硬停路径）；
  4. 变异：去掉 calibrated 标记 → advisory 变 false。

#### B4. `frontier` 落盘（非冠军留证据）
- **落点**：`scripts/advance.py` 的 forge sweep（`:493-530`）写 `runs/advance/frontier.jsonl`（append-only；每行 = {ts, sweep, id, params, profile, status, ms?, why_not_chosen}）；`engine/ledger.py` 不改。与它 `state.frontier` 的差别：我们不做 state 聚合，只留证据（我们的账本才是权威）。
- **改动量**：2 小时。
- **验收**：K=3 的 sweep → frontier 恰 2 条且含 params；重跑 append 不覆盖；`--dry-run` 不写；测试断言条数与必填字段。

#### B5. `mechanism-review`（hash 绑定的方法级解释）
- **落点**：`Plugins/ops/skills/op-gate/` 的 verify 流程或 `runs/loop` 记录的可选字段：每方法 `{id, status, explanation, artifact, artifact_sha256}` + 记录级 `source_sha256`；`Plugins/ops/engine/selfdev.py` 的 candidate_state 只在四字段齐全且 hash 一致时把方法视为 verified。对应 `references/hcu-workflow-contract.md:141`。
- **改动量**：半天（与 B1 一起做可省）。
- **验收**：造 `mechanism-review.json`（artifact 存在且 hash 对）→ 方法 verified；篡改 artifact 一字节 → unverified；缺 explanation → unverified；单测三条。

### C. 不抄（附理由）

| 不抄项 | 出处 | 理由 |
|---|---|---|
| 三轴 gap 硬 early-stop | `roofline.py:289-309`；`orchestrate.py:126-143` | ① 它的 DCU 移植版自己废了（`hygon/scripts/roofline.py:98-102`）；② 违反我们 OP-GATE-001「当前结构到顶≠物理到顶」（`op-gate/SKILL.md:214`）；③ 我们有「一次一个实验、claim 才记账」的流程，提前停 run 会浪费已付的探针成本。只取 advisory 形态（B3） |
| 逐轮强制 full roofline + 三轴建模 | `README.md:174`；`SKILL.md:143-186` | 上一轮已判过「重流程」；我们接受首轮全量、后续只在瓶颈转移时重算（`HYGON-SKILL-MAP-2026-12-02.md:148`） |
| 固定 2% 噪声阈值 / K=4 编译预算 / 4×3×3 全量配对 | `state.py:281`；`README.md:197` | 我们用 3×MAD + measure_mode（`scripts/ablate.py:90-127`）与每 case 回退上限（`engine/paired.py:335`），双口径会冲突（上一轮已判） |
| P1–P42 registry 优先级扫描整体 | `references/method_registry.json`；`validate_methods.py` | 我们没有 42 方法 registry，候选由卡作者策展；我们的等价物是「direction + 2 次封方向」预算（`loop.py:318-368`）+ bounded surfaces 白名单。硬搬会造第二套优先级体系；只抄理由码/占格语义（A3/表 5） |
| CUDA 指标名与 SASS 助记符（dram__throughput / HMMA / WGMMA / TMA / UTMALDG） | `roofline.py:100-147`；`sass_signatures.json` | 我们是 HIP/DCU：用 `references/dcu_isa_signatures.json` 的 `v_mmac/v_fma/ds_*`；指标走 `op-profiling` 的 PMC 口径（`pmc.py` 只吐原值，`:121`） |
| 方法状态机 4 桶整体 | `state.py:299-333` | 我们粒度是 candidate/tag，已有 `unconfirmed/not_improved/unverified_methods`（`selfdev.py:519-522`）。硬搬=第二套状态，还会把 `contributed=None→effective` 的 bug 一起搬进来（`state.py:320-329`） |
| `branch_explore.py` 一次 run 跨 3 scale 选冠军 | `branch_explore.py:254-377` | 我们账本粒度是「一实验一记录」+ 配对确认（`engine/paired.py`）；跨 scale 择优可以由 `geomean.py` 在结论层做，不必进测量层。仅当要压缩上下文成本时再考虑 |
| `engine/branches.py`（照搬 branch_explore） | `updates/handoff/DESIGN-OPTIMIZE-IV-2026-12-02.md:133` 计划 | 与 `advance --forge`（`scripts/advance.py:493-530`）功能重叠；新建=第二套编排。只补 frontier（B4） |
| HCU 汇编重建/二进制补丁（AsmEvo 路线） | `assembly-guided-optimization.md:40-51` | 需要目标工具链支持与往返验证，我们的 op-hip-compile 尚无此能力；概念可留，不立项 |

---

## 五、它说了 vs 它做了（照抄前必须知道）

| # | 它声称 | 代码实际 | 证据 |
|---|---|---|---|
| 1 | 三个 gap <0.15 就 early-stop | 还要求 `ref.py` 有 `workload_model`；无模型时 `near_peak` 恒 False，只标 heuristic 模式 | `roofline.py:289-309,333` |
| 2 | K 分支「共享同一方法组合」 | 脚本不校验；`method_ids` 只用于判断 e2e 计时口径 | `branch_explore.py:162-165,172-199` |
| 3 | 冠军 = `(average_ms, branch_index)` | 实际是 max 加权几何平均加速比；无 baseline 才退回 ms | `SKILL.md:239` vs `branch_explore.py:438-441` |
| 4 | 三桶分类；ablation inconclusive → unverified | 代码 4 桶（多 `unverified_methods`），且 `contributed is None` + improved → **effective** | `README.md:32`、`SKILL.md:306-309` vs `state.py:162,313-329` |
| 5 | `implementation_failed` 只在强方法特定失败 | 任何非空签名未命中 → `implementation_failed` | `SKILL.md:307` vs `state.py:313-316` |
| 6 | SASS grep 命中 = verified | DCU 移植版把 pattern 强制成 `inconclusive`，真正 verified 只认 `mechanism-review.json` | `skills/hygon.../scripts/sass_check.py:268-271`；`references/hcu-workflow-contract.md:141` |

**对我们的直接含义**：②③ 说明「K 分支」不是机制只是 prose——我们要抄的是「同模板枚举 + 批跑 + 落盘」，不是新建编排器；④⑤ 说明它的三分类不能当模板抄，我们的 candidate_state 语义要自己定；⑥ 说明 **ISA 表只能做线索层，判定层必须是解释+回退**，这与我们 op-profiling 的三级证据纪律一致。

---

## 六、和既有计划的关系（避免重复造）

| 既有计划 | 内容 | 本轮结论 |
|---|---|---|
| `updates/handoff/DESIGN-OPTIMIZE-IV-2026-12-02.md:133` | 新建 `engine/branches.py` 抄 `branch_explore.py:157-190` | **降级**：K 变体枚举已由 `scripts/advance.py:493-530` 实现；只补 frontier 落盘（B4） |
| 同上 `:136` | 新建 `engine/isacheck.py`，`sass_check.py` 符号匹配 | **扩范围**：只做符号作用域没价值（`isa_probe.py:262-340` 已有）。必须一起做 A1（签名表）+ B2（身份绑定）+ B5（mechanism-review），否则又是一个没人调的工具（`STATUS-5Q-2026-12-02.md:57` 已实测） |
| `updates/handoff/REVIEW-3-ADVANCE-2026-12-02.md:100` | 「isacheck 只补 --kernel 符号作用域」 | **改判**：符号作用域已存在（`isa_probe.py:573-589` 才是真缺口：无 `--kernel` 时 `--expect` 静默失效） |
| `updates/handoff/REVIEW-PLAN-GAPS-2026-12-02.md:246` / `selfdev.py:756-777` | 三状态（unconfirmed/not_improved/unverified_methods） | 读者已实现，**缺 B1 生产者**；不做 B1，三状态永远停在 unverified |
| 无任何计划覆盖 | 三轴预算/预算硬校验 | 本轮唯一新机制候选，按 B3 做 advisory |

---

## 七、建议执行顺序（按性价比）

1. **A1 + B2**（半天+3h）：isa_probe 签名表 + 身份绑定 + `--expect` 静默修复。这是"agent 声称改了 X"唯一能机检的路径，且能直接接进现有 op-profiling/op-gate 流程。
2. **B1 + B5**（半天，可同做）：消融/配对/机制评审证据写回账本，让三状态机真正可动。
3. **A3 + B4**（约 3h）：unfilled_budget 理由 + frontier 落盘。小改动，直接减少"预算空着没解释/败者丢失"两类信息损失。
4. **B3**（一天）：advisory 三轴预算。前提是先把 op-profiling 的 normalized 口径补出来（`skills/hygon.../references/dcu_metrics_guide.md:55-63` 给了现成契约），否则没有分母。
5. 其余（A2、B5 的文档、探针隔离、合并复验断言）按 1 小时的粒度插空做。

---

## 附录 A：实际读过的位置（证明不是只看 README）

- cuda skill：`scripts/roofline.py` 全文 363 行；`branch_explore.py` 全文 530 行；`ablate.py` 全文 269 行；`sass_check.py` 全文 223 行；`state.py` 全文 524 行；`validate_methods.py` 全文 301 行；`strict_validation.py` 全文 90 行；`orchestrate.py` 选段（`:80-143,312-375`）+ grep 全量调用序；`workload_matrix.py` 结构+grep；`summarize.py` grep。`SKILL.md` `:44-68,155-312,337-391`。`README.md` 全文。`references/sass_signatures.json` 全文。
- hygon skill：`scripts/roofline.py` 全文 120 行；`isa.py` 全文 58 行；`sass_check.py` `:1-345`（重点 `:140-345`）；`ablate.py` 全文 139 行；`state.py` `:200-329` + grep 分类；`references/dcu_isa_signatures.json` 全文；`performance-limits-and-fusion.md` 全文；`assembly-guided-optimization.md` 全文；`architecture-search-and-experience.md` 全文；`optimization-playbook.md` 全文；`hcu-workflow-contract.md` `:76-150`；`experiment-artifacts.md` `:1-50`；`dcu_metrics_guide.md` 全文；`optimization_catalog.md` `:1-40` + P 列表。未逐行：`hipprof-guide.md`、`xprof-xcompute-guide.md`、`hcu-isa-guide.md`（只核目录/结论与本次结论无关）。
- 我方：`engine/selfdev.py` 选段+全量 grep；`engine/ablate.py` `:330-550`；`engine/paired.py` 全文 grep；`engine/ledger.py`、`signals.py` 选段；`engine/loop.py` 全量 grep（方向预算/claim/queue）；`scripts/advance.py` `:480-540,680-700`；`scripts/isa_probe.py` `:1-80,255-360,540-596`+selftest；`scripts/ablate.py` `:1-60,90-210`；`scripts/derive.py` 全文 grep；`models/grouped_gemm.py` `:1-120`；`op-optimize/references/failure-taxonomy.md` 全文；`op-profiling/SKILL.md` 全文；`op-gate/SKILL.md` 选段；`op-atlas/{bottleneck-surfaces,optimization-rules}.yaml` 选段；`op-optimize/references/{bound-to-class,dominant-to-surface}.yaml` 全文；handoff 计划的 grep 结果。

## 附录 B：核实命令（可复跑）

```bash
# 对方仓库位置（容器内）
docker exec qwen38-yuebin-dflash2 git -C /tmp/cuda-opt-skill log --oneline -1   # 5e4d1a7
docker exec qwen38-yuebin-dflash2 grep -n "near_peak\|axis_budget" \
  /tmp/cuda-opt-skill/skills/cuda-kernel-optimizer/scripts/roofline.py
docker exec qwen38-yuebin-dflash2 grep -n "dcu_isa_signatures" -r \
  /tmp/cuda-opt-skill/skills/hygon-hip-kernel-optimizer
# 我方
grep -rn "near_peak\|axis_budget\|delta_compute" --include=*.py /workspace/tookit-skills | grep -v archive   # 空
grep -rn "ablation_evidence\|paired_verified" --include=*.py /workspace/tookit-skills                     # 只有 selfdev.py 读，无写
grep -n "PATTERNS = \|if a.kernel\|res = analyze" /workspace/tookit-skills/scripts/isa_probe.py          # 59 / 573 / 588
```

## 附录 C：许可证

对方仓库 `LICENSE` = MIT（(c) 2026 aa24aa），我方 `LICENSE` = MIT（(c) 2026 DCU Toolkit Contributors）。`dcu_isa_signatures.json` 可整表搬用，但必须在新文件头注明来源仓库、commit `5e4d1a7`、原路径与许可。
