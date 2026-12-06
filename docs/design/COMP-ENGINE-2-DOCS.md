# COMP-ENGINE-2：engine docstring 精简归档

> 源码 docstring 只保留摘要行；以下是被移出的展开说明（原文，未改写）。
> 判据/规则本身仍在代码与 `docs/design/*` 里。


## `__init__.py` :: `<module>`

- ## 分层（下层不认识上层） ## 为什么这个文件几乎是空的

## `_loader.py` :: `<module>`

- ## 为什么要有它 ## 为什么不能裸 import

## `_loader.py` :: `load_module`

- `key` 是模块在 `sys.modules` 里的名字。同一个 key 第二次调用直接返回 第一次的模块对象（不重复 exec）。

## `caliber.py` :: `<module>`

- uuid 撞车            → 缺「口径」        （同一个 door 两条数，分不清是哪档） note 与字段矛盾      → 缺「口径」        （写死 event_isolated，实际 event_batched） iters=rounds(5)      → 缺「口径」        （分母未知，置信度无法判断） A 臂被 final_stats 覆盖 → 缺「代码 md5」  （跑的是两份不同文件，一对 md5 就露馅） 核心原则：**缺字段 = 不可比较 = 拒收**，不是警告。比较器 `scripts/tools/compare_bench.py` 只认 `caliber.sha256`，而指纹只覆盖影响可比性的字段（不含时间/sclk）。

## `caliber.py` :: `FiveTuple`

- 分工：**交付物优先，缺的由引擎就地补 —— 只补引擎有资格作保的**。 `caliber_sha256` / `denominator_variant` 只能来自交付物（它们是 「这份数按什么口径量的」的正式承诺），缺就保持 None。

## `caliber.py` :: `stamp_problems`

- `require_artifact=True` 时把「产物身份」也纳入必填：没有 `code.artifact_sha256` 就判缺 —— 用于「ISA/二进制证据必须绑定量过的那份产物」的调用方。 默认 False，保持存量账本（裸 impl 五元组）可读。

## `caliber.py` :: `verify_artifact_identity`

- 返回 `(ok, problems, record)`： · ok=False 时 problems 里必含 ``measured_binary_missing_or_changed``； · record 是可写进五元组 `code.artifact_sha256` / `code.impl_sha256` 的实测值。 **fail-closed**：既没给 expect_source_sha 也没给 expect_artifact_sha → 直接 False （否则等于没验，和「静默忽略」同类）。

## `card.py` :: `<module>`

- ## 为什么收口（这是修 bug，不是洁癖） ## 边界（为什么判定不在这里）

## `card.py` :: `normalize_candidates`

- `<path>` 只用于报错信息 —— 定位不到文件的报错等于没报错， 实测过一次「必须是 dict 或 list」但不知道是哪张卡。

## `card.py` :: `load_candidates`

- 每个 overlay 候选会打上 `_origin: advance-overlay`，记录里看得出来源。 没有 candidates.yaml 时返回**空壳**而不是报错：空白卡是合法状态 （bootstrap 刚建出来、或纯知识 skill），`status`/`queue` 要能照常跑。

## `card.py` :: `e2e_cmd`

- ① `<卡>/contract.yaml` 的 `e2e:` 字段（推荐 —— 与 gates 同一份契约） 写法： e2e: python3 -I scripts/opcheck.py robustness --contract "$OPS_CARD/contract.yaml" ... ② `<卡>/candidates.yaml` 的 `defaults.e2e`（临时覆盖/逐轮微调）

## `cli.py` :: `<module>`

- ## 薄到什么程度 ## 为什么 `scripts/tools/explore.py` 不直接写这些 ## 为什么 advance 的 main 不在这里

## `constants.py` :: `<module>`

- ## 为什么要这个模块（P0-E 审计风险 2） `CU_COUNT=64` 曾散在 12 个文件里各写一遍；`BW_PEAK/PEAK_BW_GBS` 1680 / 1730 / 1965 / 1692 混用；`VGPR_PER_CU` 196608 / 262144 并存。 同一个物理量多份字面量 ⇒ 改一处漏一处 ⇒ 分母变 ⇒ 达成率/判停方向翻转 （`achieved_tf` 三次跳变 89.67→102.49→54.73 的同源病灶之一）。 ## 单源在哪（本模块不发明数值） | 取值 | 权威源 | 校准依据 | |---|---|---| | `CU_COUNT=64` | `skills/op-roofline/constants.yaml::compute.cu_count` | torch props / hbird README / dmesg 三方一致（见该节点 source） | | `WAVE_SIZE=64` | 同上 `compute.wave_size` | AMD GCN 系谱 | | `VGPR_PER_CU=65536` | 同上 `compute.vgpr_per_cu` | 64 KB VGPR 文件 / CU | | `LDS_BUDGET=65536` | 同上 `compute.lds_per_cu`（64 KB） | 与 `op-hip-compile/inspect_so.py` 同口径 | | `VGPR_BUDGET=196608` | 校准证据 `skills/op-hip-compile/inspect_so.py::VGPR_BUDGET` | 768-VGPR 模式 = 4 SIMD × 64 lane × 768；hbird-gemm 172 VGPR×512 thr 实测 2 CTA/CU **只有 196608 复现**；65536 是非 768 模式，别混档 | | `BW_PEAK_BY_MODE` 四档 | `op-atlas/bw-ladder.yaml::layers.2_*` | 2026-11-26 实测；`constants.yaml::memory.stream_read_peak` 的 note 同口径 | **已作废值（只在这里留历史记录，任何计算不许再引用）**： ## 消费纪律 **读写比不同必须换档**，不许拿纯读档当所有算子的分母（见 bw-ladder.yaml 的 `2_read_only.note`：1965 的教训）。本模块是 `engine/` + `scripts/` 的单源； `skills/op-roofline/models/*.py` 里的模型内常量是历史遗留（P1-D 未迁， 清单见 `updates/handoff/P1-D-NOTES.md`），新代码不许再加一份。

## `constants.py` :: `bw_mode_for_rw`

- 判据（对应 `op-atlas/bw-ladder.yaml` 的四次标定）： · 只读 / 只写 → `read_only` / `write_only` · 读写 ≈1:1（0.8~1.25，elementwise / norm 类）→ `rw_1to1` · 读写 ≈2:1（1.5~3，GEMM 类）→ `rw_2to1` · 更偏读（≥3）→ 纯读档；更偏写（≤0.5）→ 纯写档 比值落在档间时取**最近档**（报告里应同时写出实际比值，别只报档名）。

## `ctx.py` :: `<module>`

- ## 为什么这样设计（2026-12-03 真臂实测） **结论**：状态不能是「独立命令」。它必须是 `status`/`run` 的**自动副作用**， agent 不需要知道它的存在。 ## 两条铁律 1. **phase 从产物推导，不存 json** —— 存了就会漂移（真臂 4 轮 task_type 不变的现场） 2. **ctx.json 只存「产物推不出来的事实」** —— 轮次、重试次数、失败方案、当前 expect

## `ctx.py` :: `_kernel_source_snapshot`

- ## 为什么要它（2026-12-05 实测）

## `ctx.py` :: `tool_evidence_fresh`

- 返回理由字符串，供门禁直接贴给 agent（说清为什么算/不算够用）。

## `ctx.py` :: `_plan_phase`

- **这是 phase 的真源**：引擎说下一步做什么，就是当前处于哪个阶段。 失败（import 不到/抛异常）返回 None，由调用方降级。

## `ctx.py` :: `derive_phase`

- **真源是 `plan_next`**（12 类 task_type 的权威判定），我做映射： card→BASELINE / analyze→PROFILING / direction→ANALYZING / implement→GENERATING / ab_test→EVALUATING / ablate|isa|paired|claim|promote→ABLATING / deliver|sediment→DELIVER `plan_next` 不可用时降级为「从产物推断」（下面的 all_phases）。 返回 {"phase", "reason", "evidence", "all_phases", "authority"}

## `decisions.py` :: `<module>`

- ## 为什么要有这个模块 | 判定 | 含义 | 能当冠军/晋升依据吗 | |---|---|---| | `ACCEPTED_BITEXACT` | 显著加速且逐位一致 | ✅ | | `ACCEPTED_NUMERICS` | 显著加速、非逐位 → 须过端到端 | ✅ | | `ACCEPTED_NUMERICS_PENDING_E2E` | 数对了，端到端未测 | ✅（claim/promote 会继续卡）| | `ACCEPTED_NO_NUMERICS` | 快了但缺精度证据 | ✅（同上）| | **`ACCEPTED_VS_TASK_BASELINE`** | **只赢了题目基线，没赢当前最强** | ❌ **不能** | ## 为什么要单独一个模块 ## 用法

## `decisions.py` :: `is_first_champion_decision`

- 记录内容层面的四道判据在 `nextstep.is_first_champion()` —— 这里只管 「判定名在不在白名单」。未知/新加的 `ACCEPTED_VS_*` 一律 False（fail-closed）。

## `deliverable.py` :: `_impl_rel_ok`

- ## 为什么单独一个函数（2026-12-03 轮3 实测 r2） 所以臂内必须按 attempt 根的语义校验。

## `deliverable.py` :: `_same_file_sha_in_card`

- ## 为什么（2026-12-03 轮 2 实测 rep10） 内容完全相同的拷贝件 → 直接用卡内原件（兄弟依赖就在旁边，导得进）。

## `deliverable.py` :: `_agent_impl_candidates`

- ## 为什么（2026-12-03 实测 rep7） agent 自造变体（`impl-b`）不在卡的 `VARIANTS` 里 → `get_runner` 抛错 → 引擎落回 `_common.py:get_runner`（工厂）→ harness 精度门 TypeError。

## `deliverable.py` :: `_impl_from_variant_runner`

- ## 为什么（2026-12-02 实测） 没有 `--impl-str` 时引擎回落成 `_common.py:get_runner`。它过了 impl 契约三关 （文件在、entry 在），但 `get_runner(name, **kwargs)` 是**变体工厂** —— harness 精度门按算子 callable 调用 `fn(x, gate_w, w1, w3, w2)` → TypeError → 整份交付物 `invalid:accuracy`（实测 r1/r2/r3 全中）。 ## 怎么反解（实测验证） 卡里的 `get_runner` 常返回**一层 lambda 包装**： if name == "impl-a": return _load_impl_a()      # 返回 lambda，closure 里是 _impl_a 模块 return lambda *a, **kw: impl(*a) 返回 (文件 Path, 入口名)；任何一步失败返回 (None, None)，调用方保持原兜底。

## `deliverable.py` :: `_cand_level`

- 为什么允许 unknown：交接文档 §6 硬约束 1「不许用推断代替记录」。 给没标层的候选编一个 P2，会让五层统计从第一天起就是假的。

## `deliverable.py` :: `_ceiling_action_problems`

- ## 为什么 P0 换库要豁免（真臂 attempt-18 实测，2026-12-05） 判据：`level == P0` 且（`direction == swap-library` 或声明了 `library`）。

## `deliverable.py` :: `_variant_backend`

- 判据顺序（**不 import、不跑代码**）： ① 变体名按 `_BACKEND_RULES` 前缀匹配 ② 反解到的实现文件路径里含关键字 ③ 都判不出 → "unknown"（**不猜**，交接文档 §6 硬约束 1）

## `deliverable.py` :: `_ledger_impl_text`

- ## 为什么改（2026-12-04，交接文档 §4 问题 2） 返回形如 `baselines/impl.py:moe_layer  —  变体 impl-a`； 反解失败返回 `unresolved(variant=<tag>)  —  变体 <tag>`。

## `deliverable.py` :: `_impl_locatable`

- 三条，任一不过就返回 (False, why)： ① 能把 `impl` 解析成 `path:entry`（`— 说明` 部分不算） ② path 不含 `bench/`、basename 不是 `ab.py`（那是计时循环，不是算子实现） ③ 解析后落在卡根内，且 basename 匹配 `impl*.py` 或在 `baselines/` 下

## `deliverable.py` :: `_impl_file_for`

- ## 为什么先看 impl_str（2026-12-02 实测）

## `deliverable.py` :: `_harness_impl_base`

- harness `launch.py::enforce_accuracy` 的解析链（attempt-62 实测原文）： rel 是绝对路径 → 直接用； 否则           → ipath = os.path.join(cwd, rel)，cwd = **臂的 attempt 根**

## `deliverable.py` :: `_verify_impl_contract`

- 三关，任一不过 → `ImplContractError`（**不写交付物**）： ① `path:entry` 格式（可带 `— 说明`） ② path 解析到真实存在的 .py（绝对路径 / cwd / 卡根 / 仓库根） ③ entry 是 ast 里真实存在的顶层函数 / 类属性 没有显式 `--impl-str` 时按卡声明回落（`defaults.impl` → `_common.py:get_runner`），**同样过三关** —— 引擎自己编的默认值也必须可解析 （原默认值 `%s/bench/ab.py:_measure` 的路径前缀是卡名，从哪都解析不到， 正是 harness 判「impl 文件不存在」的那一份）。 返回 `(写进交付物的 impl 字符串, impl_verified{path, entry, sha256})`。

## `deliverable.py` :: `_keep_better`

- ## 为什么（2026-12-02 实测，C 臂 moe-layer-l1）

## `escalation.py` :: `<module>`

- ## 为什么（2026-12-04 真实臂实测） ⇒ 引擎的 P 层调度只是「建议」，agent 可以不理。这样永远摸不到 P0 换库， 更摸不到 P4 降精度。 ## 晋升硬标准（任一命中 → **强制**升级，不受 agent 自由裁量） 判据全部来自**机器可核的数据**，不来自散文： | 代号 | 判据 | 数据来源 | |---|---|---| | **E1 同层无进展** | 该层连续 ≥2 条 `REJECTED_NO_GAIN` | 账本 `level`+`decision` | | **E2 流水线设计问题** | class=pipeline 无进展，或 SASS 显示 barrier/等待深度异常 | 账本 + `runs/isa/` | | **E3 无法精细化排布** | class∈{layout,residency,isa-policy} 无进展，或 SASS 仍是 `ds_read_b32`（未向量化） | 账本 + `runs/isa/` | | **E4 实现形态到顶** | 同层已试 ≥3 个变体，最好进展 <0.5% | 账本 `delta_pct` | | **E5 SASS 未验证** | 候选声明 `isa_expect` 但 `runs/isa/` 无对应证据 | 候选 + `runs/isa/` | | **E6 归因不成立** | `roofline.pmc_crosscheck` 的 limiter 与候选 class 不匹配（攻错方向） | `roofline.json` | | **E7 分支未优选** | SASS 热循环里仍有 `s_cbranch`（未展开/未特化） | `runs/isa/` | ## 语言晋升（换语言也是硬标准） | 天花板 | 对应 class | 换到 | |---|---|---| | barrier / 流水深度不可控 | pipeline | HIP | | LDS swizzle / 寄存器分配不可控 | layout, residency | HIP | | 指令选择不可控（矢量宽度/分支特化） | isa-policy | HIP | | fp8 细粒度缩放不可控 | precision | HIP | ⇒ 这些类上「同层已判走完」= **必须换 HIP/CUDA 原生实现**。 但**普通逐元素算子不换**（Triton 足够，换语言没有收益）——判据见 `ELEMENTWISE_OPS`。 ## 强制门 `loop.py run` 在六道门之后加 `gate_problems()`： · 候选层 < 强制晋升后的最低层 → 拒绝跑 · 候选语言 < 要求语言 → 拒绝跑 宁可拦住，也不许「规则对某个候选不生效」。

## `escalation.py` :: `_purpose_policy`

- 本模块不 import engine 兄弟模块（它是被 loop/plan 按路径加载的底层）， 所以就地按路径加载一次并缓存。缺失返回 None（单文件部署场景）。

## `escalation.py` :: `_failclosed_warn`

- 这里只做可见性：escalation 的输出直接喂晋升/判停判据，改返回值会动判停 语义（P2-C 明确禁止）—— 所以 C 类 #7/#8 只告警、不改判据。

## `escalation.py` :: `_has_attribution`

- 没有就说明账本太老（早期记录不带 level/direction）， 此时「候选跑没跑过」无从判断 —— 不许用「归不上」当成「没跑过」。

## `escalation.py` :: `level_pool_exhausted`

- **没有候选 != 走完** —— 没候选的层返回 False（由 required_level 跳过）。

## `escalation.py` :: `level_spent`

- 三条判据**任一**成立即算走完 —— 保留原有两条，新增「候选池耗尽」： | 判据 | 原/新 | 覆盖的情形 | |---|---|---| | 连续 >=2 次 `REJECTED_NO_GAIN` | 原 | 试了、测出来了、没变快 | | >=3 个变体且最好进展 <0.5% | 原 | 试了很多形态都不行 | | **候选池全部终结** | **新** | **测不出来**（库不支持/编译不过/能力缺失）|

## `escalation.py` :: `load_isa_evidence`

- 格式容错：不同版本写 `patterns` / `counts` / 顶层平铺都认。 **没有证据就返回空 dict** —— 不编造 SASS 结论。

## `escalation.py` :: `_perf_targets`

- 和 `_opt_matrix` 一样模块级单次加载、失败返回 None（保持容错语义）。

## `escalation.py` :: `_bottleneck`

- 返回： ``` {"kind": "memory|compute|mixed|library|unknown", "source": "...", "bound": "", "evidence": [...], "bw_util": .., "bw_ceiling": .., "compute_util": .., "compute_ceiling": .., "achieved_ratio": .., "m": .., "ceiling": bool, "ceiling_why": "", "hints": [...]} ```

## `escalation.py` :: `_level_available`

- 两个条件缺一不可： · 池空 → 没候选可跑（选中它只会让 required_level 指一个空层）； · 池非空但已走完（连挂 / 形态到顶）→ 再投它违反晋升铁律。

## `escalation.py` :: `nogain_streak`

- 只数 `REJECTED_NO_GAIN`：`INCONCLUSIVE` 是「没测准」不是「试过没用」， `ACCEPTED_*` 说明该层有效。判据写窄是为了不「一层只试了 2 次没测准就被判死」。

## `escalation.py` :: `_attr_of`

- ## 为什么需要回退（2026-12-05 真臂 attempt-9 实测） 归属顺序： ① 候选 id 命中（`tag == candidates[].id`）→ 用候选的 level/class（最硬）； ② 记录自带 `direction` → 查 `bound-to-class.yaml::class_members` 得 class； ③ 记录自带 level 有效 → 直接用。 都推不出来就返回 `("", "")` —— **不回退成「算它试过」**。

## `escalation.py` :: `_rec_level`

- ## 为什么（2026-12-05 真臂 attempt-16/17 实证） forge 生成的 `auto-p2-*` 变体不在 `candidates.yaml` 里，记录 `level` 全写成 `unknown` → `level_spent`/`nogain_streak` 按层统计恒为 0 → **P2 永远判不走完** → 路由永远停在 P2，P0/P1/P3/P4 永远排不到队（实测 9 条 NO_GAIN 全落在 P2， 却一直重试同一方向）。

## `escalation.py` :: `sealed_direction_ids`

- ## 为什么（真臂 attempt-26 实测，2026-12-05 08:21） 判据与 `loop.budget_problems` 同源：status exhausted / refutes≥2。

## `escalation.py` :: `level_stats`

- 字段：`total/alive/attempted/attempts/nogain/accepted/best_delta/no_progress`。 `attempted` = 该层候选中有记录的数量（按 id 或 variant 匹配）。

## `escalation.py` :: `_dynamic_level`

- 规则（业主口径「level 要随试过的方向/采集的数据动态变化」）： ① 首轮（首选层也从未试过）→ 保持 bottleneck 首选，不跳级； ② 已有数据 + 存在**从未试过**且有活候选的层 → 取层号最低的（P0 先， 「低位先做」；实测 P2 已被证伪 9 次却仍在重试，P0/P1 一条没跑）； ③ 都试过 → 按证据选：accepted 优先，NO_GAIN 少优先，再按 bottleneck 相邻性； ④ 没有活候选 → `(None, "")`。

## `escalation.py` :: `route_level`

- ## 判据（全部来自卡片自己的机器可核数据，不读散文） | 瓶颈信号 | 首选层 | 为什么 | |---|---|---| | `roofline.bound=memory`（或 `bandwidth_utilization` 触顶） | **P1** | 带宽到顶只有「少搬字节 / 抬驻留」有意义（layout/memory-path 在 P1、residency 在 P2） | | `roofline.bound=compute`（或 `compute_utilization` 触顶） | **P3** | 算力到顶要榨指令/矩阵单元（P3/ISA）；P4 换算法降计算量为次选 | | `roofline.bound=mixed` | **P2** | 两个地板都没顶到，挡路的是占用率/流水/依赖链（`bound-to-class` 的 first_try 全在 P2） | | 库能力不足（roofline 声明 unsupported / 非 P0 池全空、只剩换库） | **P0** | 换库是唯一出路；P0 不受 surfaces 类过滤 | | 没有任何瓶颈信号 | **线性** | 退化到旧语义（第一个未走完的层）—— 兼容性关键 | | 物理触顶（`opt_matrix.at_physical_ceiling`） | `""` + `blocked=True` | 到了就停，不再晋级 | `bound` 读取顺序：`roofline.bound` → `roofline.bound_by_regime[shape]` → `roofline.binding`（结构性口径）→ `candidates.yaml::bottleneck.bound`。 利用率口径复用 `opt_matrix.utilizations()`（阈值不另立）。 M 档触顶阈值只用 `opt_matrix.bw_ceiling_for_m(M)`（M=1→95% … M≥160→70%）。 ## P0 不能被永久排除 ## 三级回退链 首选层（候选池非空且未走完）→ 相邻层（按 `ROUTE_ORDERS` 的**瓶颈相邻性**， **不是层号**：compute 的回退顺序是 P3→P4→P2→P1→P0）→ 最后兜底 P0。 链写进返回值 `fallback`（元素 `{"level","why"}`，自解释）。 ## `roofline.gaps` 的定位（已确认语义） 返回： ``` {"level": "P1", "axis": "p"|"language", "reason": "...", "allowed_classes": [...], "allowed_dirs": [...], "blocked": False, "fallback": [{"level","why"}, ...], # 附加（诊断用，不参与判定）："preferred": "P1", "bottleneck": {...}} ```

## `escalation.py` :: `required_level`

- | 场景 | 返回 | 含义 | |---|---|---| | 有候选的层里第一个未走完的层 | 该层 | 从它起（更低层会被强制门拒） | | 所有有候选的层都走完 | 最高层+1（无则 `""`）| 该造新层候选 / 换语言 | | 没有任何候选 | `""` | 不强制（由换语言/换形态接管） | 有瓶颈信号时返回**路由结论**（可能高于线性最低层：例如 compute bound 且 P3 有候选 → 直接要 P3）。跳级由引擎自己授权，见 `gate_problems`。

## `escalation.py` :: `contains_gemm`

- 这类算子的卡点常在 grouped GEMM 的流水线上（launch / tile / 驻留 / combine 融合），Triton/tilelang 表达力同样到不了顶 → **允许直接上 hip**。 返回 `(bool, token)`。

## `escalation.py` :: `_step_up_available`

- 都不可用 → 返回 `("triton", note)`（triton 是底线，理论必装）。

## `escalation.py` :: `_required_language_ideal`

- 判据顺序（**顺序错了会误伤**）： ① **逐元素算子先豁免** —— 业主明确：普通 elementwise 不必换语言， 换语言对逐元素没有结构性收益，该换方向/算法。 ② E2/E3/E7 命中 → hip（Triton 结构性天花板） ③ 该层已试 class 映射到 hip → hip ④ 全层走完 → 非逐元素强制 hip

## `escalation.py` :: `_language_exempt`

- ## 为什么要收窄（业主指示 2026-12-05：「必须强制 hip」） 原实现：变体名只要在 `_common.py::VARIANTS` 里出现过就豁免语言轴 （为复测 attempt-22 的 impl-kpack 加的口子）。结果 agent 可以： 新写一个 Triton 变体 → 注册进 VARIANTS → 自动绕过「强制 hip」门。 语言门等于不存在。 现在只豁免两种**不产生新 Triton 依赖**的复测： · `purpose: calibration` 的候选（认证用途，不声称优化）； · 仓库当前冠军基线（`baselines/base.json::base` 的复测/复核）。 其余一律按语言轴判 —— 新实现必须是 hip（或更高档）。

## `escalation.py` :: `_declared_language_mismatch`

- 判据：读 `baselines/<变体>.py`（或 `variants/<变体>.json` 的 impl_path）； 出现 `triton`（import/装饰器/后端）且找不到任何 HIP 标记。

## `escalation.py` :: `_is_p0_swap`

- ## 为什么（业主 2026-12-05：「我们也接受其他路线，比如 cuda→hip、lightop」）

## `escalation.py` :: `gate_problems`

- · 候选层 < `required_level` → 拒（已判走完的层不许再跑） · 候选语言 < `required_language` → 拒（该换语言了）

## `floor.py` :: `<module>`

- ## 为什么收口：三份实现会给出三个地板 · `scripts/advance.py::read_roofline()`        —— 只读 `<卡>/roofline.json` · `scripts/floor.py::card_spec()`              —— 只读 `op-atlas/cards/<id>.yaml` 的 `floor_inputs` · `scripts/tools/explore.py::derive_floor()` / `floor_via_script()`                         —— 先试 `op-roofline/derive.py`， 失败再**起子进程**调 floor.py 同一个算子、同一时刻，三处能给出不同的地板，而三个数都会进报告。 「能不能再挖」这种判据出现三个数，等于没有判据。 ## 取数顺序（唯一） ## 不抛异常，也不猜 取不到就返回一个 `t_floor_us is None` 的 Floor，把缺什么写进 `missing` （"缺 roofline.json" / "contract.yaml 的 op=x 没登记模型" / "缺 floor_inputs"……）。 **故意不返回 None**：返回 None 时 missing 就没地方挂了，而「为什么算不出」 恰恰是这类工具最需要说清的事。用 `floor.ok` 判有没有数。 ## ③ 的算法是搬过来的，不是重写的

## `floor.py` :: `Floor`

- 字段刻意分三组，因为它们的**可信度不同**，混在一起就会有人拿 `t_actual_us is None` 去当「这个算子没优化空间」： `efficiency` = t_floor / t_actual（达成率，1.0 = 贴着地板）。 `remaining`  = t_actual / t_floor − 1（还剩多少空间，负数 = 判据错了）。 两个数方向相反，历史上被混用过（explore 里就同时用着两处的值）， 所以这里把名字写全，谁用哪个一看就懂。

## `floor.py` :: `atlas_spec`

- 返回 (spec, None) 或 (None, 原因)。`floor.py --card` 的 SKIP 行用的就是 这个原因串 —— 它是给人看的第一手线索，别改成 "N/A"。

## `floor.py` :: `resolve`

- 取不到时 `f.ok is False`，`f.missing` 里逐条写着「哪个来源、为什么不行」—— 这是排查「为什么这张卡算不出地板」的唯一入口，别把它吞掉。 部分成功（有地板、没实测耗时）**不算失败**：`t_actual_us` 为 None， remaining 也为 None。把「有上限没实测」和「连上限都没有」混成一个 `None` 是这类工具最常见的撒谎方式。

## `gpu_window.py` :: `<module>`

- ## 为什么要有它（attempt-66 R4 实测，2026-12-06） attempt-66 的唯一一次真实 A/B（12:30:09 起 `run impl-hip`）撞上**自家并行 track** 吃满 8 卡（W2 pytest 全量 / P3-A char / DELSTAGE pmc），12:30:44 才被 ab.py 前置检查 判「没有干净卡（HCU0=100%）」→ 0 记录。agent 拿到的是 `A/B 失败(rc=2)，没有记录`， **没有 rule_id、没有等待/采样命令、没有重试间隔**：它只能再跑一次 `hy-smi` 看到 100%，然后放弃（19 分钟里最后 4 分钟都在收尾）。下一次它还会原样再撞一次。 ## 判定（三层；读不到一律 fail-open —— 环境问题不许当窗口问题） 1. **即时采样**：`hy-smi` 采 3 次，目标卡 HCU 最大值 > `CONTENTION_PCT`(20%，与 engine/caliber.py 同源) → busy。 2. **上次窗口的证据**：`.artifacts/.../runs/loop/_gpu_window.json`（`retry_after_s` 内有效，默认 60s）。上次 A/B 前置检查 rc=2 且采样 > `PREFLIGHT_PCT` (10%，与 scripts/gpu_guard.py::MAX_UTIL 同源 —— ab.py 前置检查比引擎更严)， 或引擎自己刚拒过 → 现在即使 HCU 落在 10%~20% 也按「前置检查会再拒」快速拒测； 若本次采样 ≤10%（安静窗口）→ **自动放行并清掉标记**。 3. 没有证据 → 放行（首次运行、无 hy-smi 的测试环境都不受影响）。 ## 拒绝语义（`measure()` 在起 bench 子进程前调用本模块） ## 与环境变量的关系

## `gpu_window.py` :: `sample`

- 默认走 caliber.hcu_sample（hy-smi 解析的唯一实现）；模块缺失才退回本文件 的等价解析，保证单文件/裁剪部署下仍能判断。

## `gpu_window.py` :: `record_ab_failure`

- - rc==2 是 ab.py 前置检查约定的失败码（也可能是 argparse 参数错，所以要看证据）； 采样 max > ab 前置阈值(10%) → 认定窗口脏 → 写标记 + 打印 gpu.busy 提示； 采样干净 → 明说「不是窗口问题」，让 agent 去看 [preflight] 输出； - 其它 rc / 采样未知 → 不写标记（不把未知当窗口问题）。

## `guard.py` :: `<module>`

- ## 2026-12-02 改版：黑名单 → 写权边界 _EXEC_TARGETS = ("ab.py", "acc_probe.py")   # ← 已删 所以判据不再绑在**文件身份**上，改绑在**产物**上： | 动作 | 允许？ | |---|---| | 写自己的分析脚本、跑它 | ✅ 随便 | | 跑 `ab.py` / `acc_probe.py` | ✅ 也允许（但跑出来的数**没有收据**，不可 claim）| | **写引擎产物**（账本 / 交付物 / 基线 / 知识 / 收据）| ❌ 拒绝 | ## 谁在用 - `Plugin/ops/hooks/ops_gate.py`（PreToolUse，Write/Edit 路径） - 单测 `Plugins/ops/tests/test_guard.py`

## `ledger.py` :: `<module>`

- ## 为什么单独一个模块 ## 一条纪律

## `ledger.py` :: `RecordView`

- ## 为什么需要它（而不是「全仓改成属性访问」）

## `ledger.py` :: `Judgement`

- ## 为什么从裸 dict 改成类（2026-12-04 业主指出） `scripts/advance.py` 的 `run_advance` 用 `j["decision"]` 取值，测试也这么 读。这个形状只有一个生产者（`judge`），但**两个模块消费**（编排 + 测试）， 且 `decision` 为 `None` 是合法值（「本轮没有新增记录」）—— 用 `.get()` 读取 时，「字段拼错」和「值为 None」无法区分。属性访问 + 默认值把这两种情况分开。 ## 字段语义 decision  本轮最后一条新增记录的 decision；没有新增记录时为 None records   本轮新增的全部记录（**原样保留**，供报告/审计） reason    「为什么是这个判定」的一句话（人读；不是机器判据）

## `ledger.py` :: `parse_gain`

- 这是 plan 的**简化版**（完整 EV 归 plan.py，后续阶段）。它不是 EV： 只用于排序与 replan 的塌缩判据。取值口径写死如下，避免「凭感觉」： 20~60%  → 区间中点 0.40 ≤15%    → 上界 0.15 ≈0      → 0.0 约 2×   → 1.0（2 倍加速 = 收益 100%）

## `ledger.py` :: `Citation`

- ## 为什么从裸 dict 改成类（2026-12-04 业主指出） ## 字段语义 tag      被引用的候选 id verdict  上轮判定（`cited-by-candidate` = 候选自己写的理由， 否则是 runs/loop 记录里的 verdict/decision） card     记录所属卡名；来源是候选自带 cites 时为 None ts       记录时间戳；来源是候选自带 cites 时为 None

## `ledger.py` :: `ReplanDecision`

- ## 为什么从裸 dict 改成类（2026-12-04 业主指出） ## 关键约束：`to_dict()` 必须与改类之前逐字节相同

## `ledger.py` :: `register_directions`

- ## 为什么必须自动登记（2026-12-04） ## 边界 返回**本次新登记**的 id 列表（空 = 没新增）。

## `ledger.py` :: `write_overlay`

- loop.py 的 `load_candidates` 会合并它，并拒绝同 id 冲突。 这里也做一次同 id 检查：两次生成同名变体时应当停下，而不是让第二次静默赢。

## `ledger.py` :: `BudgetSpend`

- ## 为什么需要它（业主：「端点续传，不能每次都从最开始驱动引擎」） 这个类只记**事实**（每次会话花了多少秒、多少次），不猜「还剩多少」—— 剩余由调用方用 total_budget_s - spent_s 算，且 total 未知（None）时 不假装知道（返回 None 而不是 0）。 ## 字段语义

## `ledger.py` :: `_real_card_dir`

- 只在「目录名形如 op-* 且主仓存在同名卡」时映射，否则原样返回。

## `ledger.py` :: `append_round`

- 格式是契约（`scorecard.py::ledger_rounds`）：`### 轮 N` 标题 + 正文出现 adopt / refute / stalled 之一，两者取小才是轮次数。只追加，不改历史。

## `loop.py` :: `_reject`

- 只加前缀、不改原文 —— 拒绝理由的措辞是给 agent 看的，改文案会让既有 测试/账本对不上；`[rule_id]` 是给 metrics / status --json 消费的机器字段。

## `loop.py` :: `_engine`

- 返回 None 而不是抛异常：仓库里确实存在**只安装 engine/loop.py 的布局** （见 _FallbackCard 的说明），那种布局下兄弟模块缺失是"部署形态"， 不是程序错误 —— 但也不能静默降级，调用方必须显式处理。

## `loop.py` :: `_agent_cmd`

- ## 为什么必须唯一（2026-12-03 真臂实测） 臂里 cwd = `attempt-1/`，它的 `scripts/` 是 **agent 自己的**（impl_b.py / kernels.py）， 仓库脚本在 `attempt-1/skill/scripts/`。裸相对路径 `scripts/x.py` 必失败。 **规则：凡打印给 agent 的命令都必须走这里。**

## `loop.py` :: `_FallbackCard`

- 所以 loop.py 必须能单文件跑。口径上它**不是第二套判据**：读的文件、 归一化规则（裸 list → dict、五段缺省）、报错文案都与 card.py 一致， 少的只有 `runs/advance/overlay.yaml` 合并 —— 单文件部署里没有 advance， 也就不存在 overlay。

## `loop.py` :: `repeat_measure`

- R1：噪声底必须是**同一次测量**的重复 spread，不是跨轮比值的 max-min。 失败返回 None（调用方负责退出码）。 `fail_hook(rc)`（FIX10，可选）：子进程失败时把 rc 交给调用方**归因** （测量层据此区分「窗口脏」与「参数/构建错」并写窗口标记）。默认 None = 行为与旧实现完全一致；hook 自己抛异常不影响失败返回。

## `loop.py` :: `_claimable_mode`

- ## 为什么要有它（2026-12-04） · atlas `floor_inputs.t_actual_us` 恒 null → 地板算不出 → explore 出不了题 · atlas `D3 comparison` 永不写 · `report.md` 把 event_batched 记录渲染成「不可 claim」（与判定相反） · `signals.achieved_us` 忽略 150 条记录 → 达成率失真 **判据必须只有一个**：`scripts/tools/measure_mode.py::claimable()`。 本函数是它在 loop.py 里的薄封装（带模块缓存，避免热路径反复 import）。 import 失败时**保守退化**为只认 event_isolated（fail-closed）—— 与 `nextstep._claimable_mode` / `ablate._measure_mode_claimable` 同策略。

## `loop.py` :: `sync_atlas_comparison`

- 与 `sync_atlas_measurement` 分工：那个写 `floor_inputs`（算地板）， 这个写「跟谁比」。三条 fail-closed（见 `PLAN-D-EXEC` §2）： · 口径不是 `event_isolated` → 不写（不可 claim 的数不能进分母） · 基线 role 取自 variants.yaml；取不到 / 是 correctness_only → 不写 （打赢未优化的参考实现没有工程意义，硬写等于把 D3 刷高） · 没有 atlas 卡 → 不写（建卡是 op_bootstrap 的事）

## `loop.py` :: `budget_problems`

- 三条其实是同一件事：**方向预算对这个候选不可计，或它属于已封的方向** ⇒ 2 次上限保护不到它 ⇒ 拒绝跑。宁可拦住，也不许「规则对某个候选不生效」。

## `loop.py` :: `bottleneck_problems`

- 两条判据： 1. candidates.yaml 顶层必须有 bottleneck 块，且含 bound 与 derive_evidence 2. 每个 pending 候选的 direction 必须属于 bottleneck.bound 允许的 class

## `loop.py` :: `done_when_problems`

- 理由：adopted 是「做完了」的断言，而**模型说做完不算数**——它必须能被一个 单独的 evaluator 跑出来（`loop.py verify --tag <id>`）。没有命令的 adopted 等于没有参照物的自我批准，所以 `run` 拒绝受理它。

## `loop.py` :: `load_tolerance_json`

- 返回 dict（含 max_ulp/cosine/atol/evidence_kind/sha256）；没有就返回 {}。 **完整性**：除 sha256 字段外规范化后重算，对不上直接拒绝 —— 说明容差在 run 期间被改过（A4）。

## `loop.py` :: `load_contract_tol`

- 实现搬到 engine/card.py（容差的键路径只该有一处知道）；名字留在这里是因为 `cmd_run` 与测试都直接点名它。签名与缺省值必须与旧实现完全一致。

## `loop.py` :: `load_allowed_actions`

- 产物来源：`<卡>/roofline.json` 里的 `bound` 字段（由 op-roofline 的 derive.py 产出）。卡里没有这个文件时返回 None —— **不校验**， 因为不是每张卡都做过 roofline 分析；但有就必须遵守。

## `loop.py` :: `promote_base`

- `to_card=True`（`loop.py run --promote-to-card`）时**同时回写用户文件**： - `candidates.yaml` 的 `defaults.base`（以及 bench_args 里的 --base）； - `variants.yaml` 里补 `role: competitor`（没有该变体就追加一条）。 这样「发现更快的实现 → 它成为新基线」不再只活在 `.artifacts/.../base.json` 这个运行态里（换会话就丢）。默认关闭：改用户文件要显式开关。

## `loop.py` :: `_known_bests`

- **只收有 variant 且有数值 ms 的档**：`ms: null`（未测）不猜，直接不入表； `iters`/`impl_sha256` 原样带出用于追溯，缺失就是 None，不假装有。

## `loop.py` :: `_target_shapes`

- ab.py 的调用形态是 `--shapes a,b`（一档一个 run）或 `--shape a`；两者都没有 就返回 `[]` —— 此时没法按 shape 精确匹配 knowledge，调用方按「无已知最强」处理。

## `loop.py` :: `_known_variant_tags`

- 只读、拿不到返回空集 —— 调用方据此决定「能不能按已知变体放行」。

## `loop.py` :: `_synth_calibration_candidate`

- ## 为什么（真臂 attempt-13 实测，2026-12-05） ## 语义边界（不越权）

## `loop.py` :: `_bump_direction_in_text`

- 返回 `(new_text, new_refutes, sealed, changed)`。支持两种写法（真实卡两种都有）： · 内联：`- {id: occupancy, level: P2, status: open, refutes: 0}` · 块式：`- id: occupancy` + 若干缩进行（含 `refutes:` / `status:`） **只动该方向的计数与状态**；注释、其它方向、其余段落逐字节不动。

## `loop.py` :: `_bump_direction_refutes`

- 判据：该 tag 的所有 shape 记录都是 `REJECTED_NO_GAIN` / `REJECTED_ACCURACY` （只要有一个 ACCEPTED / INCONCLUSIVE 就不算证伪）。`direction` 必须是 P 层方向（有 level）—— baseline/performance 这类不参与方向预算。 返回 `[(direction, new_refutes, sealed), ...]`。

## `loop.py` :: `_champion_remeasure_problem`

- ## 为什么（定时巡检 attempt-41 实测，2026-12-05）

## `loop.py` :: `_card_variant_names`

- `_common.py::VARIANTS`）。拿不到就返回空集（调用方据此不校验）。 ## 为什么需要（2026-12-03 回归实测） 所以在回落时校验：base 不在变体表里 → 当作脏状态忽略。

## `loop.py` :: `_read_promoted_base`

- ## 为什么必须读 2（实测）

## `loop.py` :: `_resolve_run_base`

- 返回 dict；字段经 `_base_record_fields()` 原样写进账本。

## `loop.py` :: `_apply_base_to_defaults`

- 返回 `(ok, why)`。`ok=False` 表示卡没声明 `bench_args`，引擎**无法**保证 ab.py 真的用了这个 base —— 这种轮次不能在记录里声称「对最强」。

## `loop.py` :: `_is_suspect_inconclusive`

- ## 为什么（真臂 attempt-21/24/26 实测，2026-12-05）

## `loop.py` :: `_should_downgrade`

- ## 铁律与例外（2026-12-05 attempt-22 实测） 返回 True 表示必须降级。

## `loop.py` :: `_bn_signal`

- 没有就返回 None —— 不许编一个。signal 是 diagnose.py 从 PMC 算出来的， 人写的不算。

## `loop.py` :: `_mcp_calls_this_round`

- 找 transcript 的路径：claude 把会话写在 `~/.claude/projects/<cwd slug>/*.jsonl`。 拿不到就返回空集（fail-open：不因为是新环境就把所有 run 判 invalid）。

## `loop.py` :: `_check_evidence_gate`

- 判据（业主：一个数字 + 一个名字即可）： · 本轮没调分析类工具 → 通过（evidence 段会是「未调用工具」） · 调了但 evidence 段仍是模板注释/空 → 不过 · 段里出现 kernel/pmc/占比/ms/% 等 → 通过

## `loop.py` :: `_selfdev_precheck`

- 判据全在 engine/selfdev.py（单一实现）。这里只做两件 **loop.py 才能做**的事： 1. cost_account 判 neutral/net_negative 的候选 → **直接写进 refuted 段**， 依据（basis）一起落账，然后拒绝跑 —— **不消耗实验轮次** （opt 否掉「combine 融 gemm2」用的就是这条：一次实验都没浪费）。 2. 把 forge 生成变体派生出的纪律字段打进日志（_auto=true，事后可审计）。 返回 (problems, derived, refuted_any)。

## `loop.py` :: `cmd_enumerate`

- 这是给人和 agent 看的候选菜单：direction 只能从这张表里挑， 不再允许凭空发明。已封的方向直接标出来，避免白跑。

## `loop.py` :: `round_stats`

- 一条 round = (card, shape, direction, tag) 的**首次出现**； 同 key 之后的行是 rerun（重复测同一个东西，不产生新信息）。 为什么必须分开：R0 的 5 条记录是同一个 tag 重跑 5 次，不是 5 轮实验。 如果 DS 的 D4（≥3 轮）按 jsonl 行数算，重跑 3 次就"达标"了—— 那是刷分，不是迭代。所以 D4 只许数 round，且每轮 verdict 必须 ∈ {adopt, refute, stalled} 之一。

## `loop.py` :: `_next_stage_tool`

- 两处必须一致：同一个 action 在 status 和 next 里出现时，「工具/参数」行 不许出现两个版本（agent 会两个都读，看到不一致就自己猜）。

## `loop.py` :: `_next_v2_prompt_segment`

- 复用 `status` 的同一条渲染链（``stage_prompt.render_stage_block`` → Blackboard → ``compose.plan_next`` → 整轮 prompt），但**只取 v2 段**（段首 = ``stage_prompt._V2_HEADER``）：`next` 已有自己的首屏（决策 + 阻塞 + 性能目标）， 再打一遍 v1 模板块只会重复；v2 段本身的 ≤100 行截断由 `stage_prompt` 负责。 降级纪律：模块缺失 / 模板缺失 / 渲染异常 / 段没出现 → 返回空串（调用方原样 输出旧内容），**不抛、不 print、不改 rc**。

## `loop.py` :: `_chain_cmd_safety`

- 规则（与 _cmd_do 的 docstring 同源）： ① 不是 shell 命令（例如 implement 的「编辑 <卡>/_common.py」）→ 不执行， 只打印。那种步骤必须模型动手，subprocess 代跑没有意义； ② 命令里调 `loop.py` 且子命令是 `next` / `do` → 拒绝。**这两个会再次 进入协调器**，do→next→do 就是环；其它 loop.py 子命令（run/claim/ promote/... 一次跑完就退出）放行。

## `loop.py` :: `_cmd_do`

- ## 防递归：选择「明确拒绝执行（只打印）」，不静默跳过

## `loop.py` :: `_knowledge_lines`

- `ms: null` 的形状必须显示「未测」—— 不许把没测过的形状说成有数。 没有 knowledge 文件时返回空列表（`status` 保持原样，不打印噪声）。

## `loop.py` :: `_brief_line`

- ## 为什么必须在第一屏（2026-12-03 真臂实测）

## `loop.py` :: `_budget_from_records`

- 注：拿不到总预算时返回 None（模板会写「—」，不编造）。

## `loop.py` :: `_gate_blockers`

- ## 为什么 status 要比 next 多算一步（attempt-64 实测）

## `loop.py` :: `_status_records`

- ## 为什么不能直接用 `read_records`（2026-12-05 实测） op-moe-layer-l1: `status` 共记录 24 条 / `next` 记录 365 条 ## 仍然丢掉无 `tag` 的行

## `loop.py` :: `_probe_skip_notes`

- 两个来源：JSON 里的 `skipped` 字段（顶层或每个 run），以及 stderr 的 `variant=<name> 跳过: <reason>` 行。取不到就留空，由调用方再按 .so 判定。

## `loop.py` :: `_probe_hip_variants`

- 只读字面量，**不执行卡片代码**（执行会 import torch / 加载 .so）。 读不出返回空 dict（调用方退回「未返回该变体」）。

## `loop.py` :: `_probe_skipped`

- 判定顺序（不猜）：ab.py 自己的跳过说明 → kernels/<x>.so 是否缺失 → 兜底「ab.py 未返回」。返回顺序与 `--variants` 一致。

## `loop.py` :: `cmd_probe`

- 测量仍复用卡自己的 `bench/ab.py`（与 run 相同的 argv 构造），只是把 `--rounds` 设小（默认 3）。`--json` 时 stdout 只有一段 JSON，日志走 stderr。

## `loop.py` :: `cmd_record`

- 这是"自由迭代 + 强制留痕"：agent 用自己喜欢的方式测， 但要想让结论成立，必须能通过 `claim` 的五项审计。

## `loop.py` :: `cmd_claim`

- `--json` 输出 `{tag, found, verdict, exit_code, checks:[{key,name,passed,why}], reasons:[key...]}` —— 会话控制流（driver/iterate）只许读它，不再解析中文文案。

## `loop.py` :: `evaluate_e2e_gate`

- ## 它解决什么问题（A1） `ACCEPTED_NUMERICS_PENDING_E2E` = 「微基准数对了、端到端还没测」。 这类记录永远停在「疑似赢了」：没有下一步、也没有任何证据能把它变成可晋升的 判定。实测真卡冠军 impl-b 就是 PENDING_E2E，且 `plan_next` 反复推 `deliver` 却永远转不了正（deliver 只是重跑微基准，`decide()` 仍返回 PENDING_E2E）。 ## 执行口径（刻意与 `execute_done_when` 完全一致，避免第二套） · cwd = 仓库根（共享脚本按仓库根相对路径写才对） · `OPS_CARD` / `OPS_REPO_ROOT` / `OPS_VARIANT` 三个环境变量给命令用 · 超时按失败算（rc=124）—— 「跑不完」不能读成「通过」 · 返回的 tail 只留最后 E2E_TAIL_LINES 行（账本不该塞整份日志）

## `loop.py` :: `apply_e2e_decision`

- 返回 `(new_decision, e2e_info, why_suffix)`： · 不是 PENDING_E2E、或没给命令 → 原样返回，info=None，suffix="" （**绝不自动转正** —— 不许把「没测」读成「过了」） · e2e rc=0 → ("ACCEPTED", info, "；端到端质量门通过…") · e2e rc≠0 → ("REJECTED_ACCURACY", info, "；端到端质量门失败…")

## `loop.py` :: `direction_refuted_index`

- ## 为什么必须按 direction 反查（FIX12 的核心缺陷） `direction-refuted` 落盘时写的是 `- id: <被证伪的那个候选 id>` + `direction: X` （见 yaml_edit.to_refuted）。所以方向级证伪的 id **不是方向 id**： op-moe-layer-l1 的条目是 `id: p2-grid-tail` / `direction: grid-tail`。 而旧 `precheck` 只做 `refuted = {r["id"]: r}`、只按 **tag 同名**判死 —— 于是 同一份数据在两种情况下都会出错： · 同方向新候选（id 不同）→ 本该「方向有历史证伪，需说明为什么不同」， 旧实现**完全看不见**（连 caveat 都没有）； · id 撞上（attempt-67：候选块被 append 进 `refuted:` 段）→ 被当成 「这个实现已判死」，而它其实既没有 kind=impl 也没有 reason。 返回 `{direction: [entry, ...]}`；`entry` 原样保留（不改卡片数据）。

## `loop.py` :: `refuted_verdicts`

- ## 为什么（FIX12 / attempt-67 实测） 裁决表（判据只此一份，`precheck` 不再内联）： | 条目形状 | 裁决 | |---|---| | `kind=impl`（含老卡 kind 缺省）且 reason 非空 | 实现级判死：拒跑；`--force` 覆盖 | | `kind=direction` 且 reason 非空 | **不判死**：方向预算仍由 `budget_problems` 管；change_scope 不同 → 放行 + caveat | | id 未命中，但候选 `direction` 有方向级证伪条目 | 同上（按方向反查，避免「同方向历史」对 agent 不可见） | | `kind=claim`/其它未知 kind | 保持旧行为（拒跑，`--force` 覆盖）—— 不是候选实现，避免误放 | | reason 为空 | 不是判据：不判死；带候选字段则指出 YAML 落错段 | 返回 `(blocks, forced, caveats)`：`blocks` 是拒跑文案（非空即 rc=2）， `forced` 是显式 `--force` 覆盖的 tag（下游方向预算门据此放行）， `caveats` 是 `(tag, 文案)` —— 放行时必须打给 agent 的警告，同时按 tag 写进账本记录（`refute_caveats`），事后能查「为什么放它进实测队列」。

## `loop.py` :: `measure`

- 返回 None = 继续下一阶段；1 = A/B 子进程失败；2 = **快速拒测** （GPU 窗口被占：没有启动 bench、没有写账本、不计方向 refute，见 FIX10）。

## `loop.py` :: `base_trust`

- 判据顺序（先归因，再比较）： ① contended 采样 → 本轮所有结论不可信（INCONCLUSIVE_DIRTY），重测即可； ② 有该 base 自身历史 → 与**自己的近期中位数**比，偏离 >3% 熔断； ③ 无历史 → 用同轮重复测量方差（base_mad/median > 5% 熔断）； ④ 都没有 → fail-open（不误伤首轮 / 新 base）。 **不与冠军/全局最好比** —— 校准/复测允许 base 慢于冠军。

## `loop.py` :: `_flush_purpose_warnings`

- 读卡层（engine/card.py）在纯函数调用链里只登记、不打印（见 engine/purpose_policy.py::warn_once）；CLI 进程结束前在这里统一打一次， 保证 arm 里仍然看得见「豁免件缺 exempt_reason，已自动登记」的提示。 `OPS_PURPOSE_WARN=0` 静音输出（不影响判据）。

## `mcp_tool_owners.py` :: `<module>`

- ## 历史（为什么曾有这张表，保留作背景） 第 3 条的答案现在是 registry 的 `owners` / `owner_gate` 字段；本 shim 只是 把 registry 的声明转回旧 dict 形状（`name → {executes, owners, note}`）。 ## 一致性

## `nextstep.py` :: `<module>`

- ## 为什么要有它（2026-11-28 的结论） ## 决策顺序（为什么是这个顺序） 1. **有实测却没有下一步** → 先看地板：贴地板就收工（继续抠是浪费预算） 2. **没有可 claim 的实测** → 先跑基线（calibration）。没有基线， 后面任何"快了 x%"都没有分母 —— 这是六步循环的第 2 步，不能跳。 3. **有可跑候选** → 跑它（六道门会再筛一遍，这里只挑"有变体"的） 4. **有候选但变体没实现** → 实现它（这是唯一必须模型做的步骤） 5. **队列空** → 出题（explore.py 从通用信号生成「拟做」） 现在照 `docs/architecture/ARCH-COORDINATOR.md` §3 的 12 类 task_type 重写判定顺序， 每个分支都返回 `task_type` + `upstream` + `downstream` + `blocked_by` （老字段 `action`/`why`/`cmd` 保留，`action` = task_type 的兼容别名）。 判据一律是**产物存在性**（roofline 的 layer / candidates 状态 / runs/loop 的 记录与 decision / claim 字段 / bench_std.json / knowledge），不是猜： stop → card → analyze → direction → implement → ab_test → ablate/isa → paired → claim → promote → deliver → sediment → 回到① 两个硬闸门： · `analyze`：缺 roofline.json、或 layer=measured/unknown → 禁止往下走； · `ab_test`：变体没实现（upstream 缺失）→ 只能 implement，不许跳步跑实验。

## `nextstep.py` :: `preflight`

- 复用 loop.py 自己的六道门函数 —— 不在这里另写一套判据（那正是本仓反复 在消灭的"两份口径"）。跑在 1 秒内，不碰 GPU。

## `nextstep.py` :: `_attach_required_actions`

- ## 为什么（真臂 attempt-11 实测，2026-12-05）

## `nextstep.py` :: `_plan_without_exempt`

- 实现方式：临时包一层 `card.load_candidates`（plan 包内部读卡也走它）。 plan/ 包本身一行不改（P4-C 在改它；判据不该长在渲染层）。

## `nextstep.py` :: `_purpose_exempt_guard`

- 行为： · 计划没引用豁免候选项 → 原样返回（零开销路径）； · 引用且 task_type 在主张/实现面 → 用「去掉豁免候选」的队列重算， 给出真正可执行的下一步（可能是正常候选的 ab_test/implement，也可能是 direction/stop）；重算失败则保留原计划（宁可少拦，不许弄崩 next）； · 原计划与新计划的差异写进 `detail.purpose_guard`（可审计）。

## `nextstep.py` :: `_fragments`

- 可选段落（self_checks/problems/...）在没有条目时必须**整段消失**，而 `{{key}}` 替换只能把值换成空串、删不掉它周围的标题文字 —— 所以标题与 条目前缀也留在模板里，按名字取片段后再填动态条目。占位符语义与 `instrument.render` 相同（`{{key}}`，缺失渲染成空串）。

## `nextstep.py` :: `_orphan_placeholders`

- 这是案例 1 的**直接**根因：代码填 `ctx["reason"]`、模板写 `{{why}}`， `_fill` 对缺键返回空串 —— 于是「为什么：」后面什么都没有，还 exit 0。

## `opt_matrix.py` :: `<module>`

- ## 它和 escalation 的分工 | 模块 | 管什么 | |---|---| | `escalation.py` | **什么时候该晋级**（同层无进展 / 结构天花板 / 跳级）| | `opt_matrix.py`（本模块） | **每一层具体做什么、什么时候必须停**（传统手段的止损铁律）| | `p4-algorithmic.yaml` | P4 创新算法（数据加载重叠 / 等价变换 / 减少中间落地）| ## 业主口径（2026-12-04） > 「下面是传统的 P1 到 P4 的优化手段，你也形成文档，这样我们优化手段阶梯就覆盖到了 >   P1 到 P4。你用代码实现好。」 > > 「**打满（85%+）即停**的铁律」： > · HBM 带宽实测 > **85%** → 触顶，停止调优 > · TC 算力实测 > **75%** → 触顶，停止调优 > · 库性能达理论 **90%** → 任务结束 > · 本卡（海光 DCU）P2 已近死路 → **快速穿越 P2，不在 LDS 切块上死磕** ## 设计原则 1. **止损条件是硬门**：命中即返回"停止/触顶"，不再是建议 2. **每层只做该层的事**：P0 不写代码（换库/改 flag），P3 才动指令 3. **判据全部机器可核**：利用率来自 `roofline.json` / `floor.py`，不来自散文 4. **缺数据不猜**：利用率算不出来就明确标 `unknown`，不假装达标或未达标

## `opt_matrix.py` :: `bw_ceiling_for_m`

- · m 未知（None/0/解析失败）→ 用**最保守（最高）**阈值，不是最宽松的 （判据纪律：不知道就别轻易宣布触顶，但也别用低标准放行） · m ≤ 第一档 → 第一档值；m ≥ 最后一档 → 最后一档值

## `opt_matrix.py` :: `parse_m`

- 来源优先级：`roofline.shape.M` → 卡 `shapes.yaml` 单档的 M → 形状名里的数字（`decode-m1`/`pub-2048`/`prefill-8k`）。

## `opt_matrix.py` :: `_achievable_quality`

- ## 为什么（真臂 attempt-27 实测，2026-12-05 08:44）

## `opt_matrix.py` :: `achievable_reference`

- ## 为什么（2026-12-05 真臂 attempt-19 实测：误判物理触顶） roofline schema 演进： · **旧卡**：`achievable_tf` = 同形状实测可达（本卡 213.9）； · **新卡**（derive 改判后）：`achievable_tf` = **同结构**实测上限 （本卡 90.0 = ceiling.occupancy_bound_tf），另给 `achievable_tf_dense_reference` = 同形状 dense 实测可达（213.9）。 旧消费方仍拿 `achievable_tf` 当分母 → `compute_util = 89.67/90 = 99.6%` → `at_physical_ceiling` 判「物理触顶」→ **整卡停止优化**（真实 Claude 因此没跑 P0）。 返回 `{tf, basis, structure_ceiling_tf}`： · 有 `achievable_tf_dense_reference` → 用它（basis=…dense_reference）； · 否则用 `achievable_tf`（旧卡兼容）； · 都没有 → `tf=None`（不猜）。

## `opt_matrix.py` :: `utilizations`

- 返回 `{compute_util, bw_util, source, unknown}`： · compute_util = achieved_tf / achievable_tf（roofline） · bw_util      = bw_gbs / peak_bw_gbs（roofline 或 floor）

## `opt_matrix.py` :: `at_physical_ceiling`

- 这是业主口径的**硬止损**： · HBM 带宽实测 > **按 M 分档的阈值**（M=1→95%，M≥160→70%） · TC 算力实测 > 75% 两者都算不出来 → 不判触顶（不猜），但会写进 `unknown` 提示先补数据。

## `opt_matrix.py` :: `recommend_stage`

- 返回： ``` {"stage": "P0..P3"|"stop", "reason": str, "actions": [...], "skip": [...], "ceiling": bool, "unknown": [...], "hygon": bool} ```

## `opt_matrix.py` :: `traditional_plan`

- 顺序：物理极限 → P0 库 → P1 融合 → P2 访存（海光跳过 tiling）→ P3 指令。

## `opt_matrix.py` :: `ceiling_blocks_escalation`

- 返回 `(blocked, reason)`。这是 `escalation.required_level()` 的输入之一： 触顶 → 不该逼 agent 去试更高层，而应该收尾（stop/sediment）。

## `perf_evidence.py` :: `_failclosed_warn`

- 只负责「可见性」，是否改变返回值由调用点自己决定：C 类里证据链断的点 （如 isa_status）会据此返回显式错误；可恢复/会改判停语义的点只告警。

## `perf_evidence.py` :: `isa_status`

- ISA 产物是裸汇编（`runs/isa/<kernel>.ISA`，实测 49KB），**没有配套 JSON 记录**， 没有 `profiled_source_sha256`。所以「代码没变可免采集」这条只能靠 mtime： .ISA 比被测源码新 ⇒ 认；源码在它之后改过 ⇒ 过期重采。 （给 isa_probe 补一条带源码 hash 的 sidecar 是更稳的做法，见 TODO。）

## `perf_evidence.py` :: `pmc_records`

- 返回按 mtime 降序的 `[{"file","ts","kernel","ok","why"}]`。

## `perf_targets.py` :: `<module>`

- ## 为什么要有这个模块（一次真实失败的复盘） achieved_tf = 89.67      同形状实测可达 achievable_tf = 213.9   → 只到 41.9% gaps        = {compute: 0.5808, memory: 0.8089, latency: 0.0093} ceiling     = cta_per_cu_bound, max_tf_at_current_grid = 90.0 也就是说：**它把 41.9% 抬到约 47% 就宣布胜利了**，而引擎的 `next` 也同意了 —— 因为 `nextstep` 的「收工」判据只有「12 类产物链齐了 + roofline 比冠军记录新」， **从来没有判过「性能够不够」**。判据缺一层，agent 就会在最便宜的地方停下。 ## 目标从哪来（全部机器可核，一处也不猜） | 目标 | actual 取自 | target 取自 | 计入门禁 | |---|---|---|---| | `bw_util` | `roofline.bw_gbs / peak_bw_gbs`；退而用 `contract.floor.peak` 当峰值；再退用 `gap_evidence.memory` 的 PMC 读带宽（**下界**）| `opt_matrix.bw_ceiling_for_m(M)`（M=1→95% … M≥160→70%，档间线性插值）| 只在 actual **不是下界**时计（下界证明不了"未达标"）| | `compute_util` | `achieved_tf / peak_tf`（硬件峰值）| `opt_matrix._COMPUTE_CEILING`（业主口径 75%）| 只在有硬件峰值 `peak_tf` 时计 | | `achieved_ratio` | `achieved_tf / achievable_tf`（同形状实测可达）| `ACHIEVED_RATIO_TARGET` = 0.70 | ✅ 主判据 | | `latency_tail` | `gaps.latency`（尾部/固定开销 stall 占比）| `LATENCY_TAIL_MAX` = 0.10 | ❌ 只报告 | **为什么 `latency_tail` 不计入门禁**：`roofline.json` 自己写着 `gaps.gap_note` = 「只用于排序，**不用于宣布 bound / near_peak**；三轴都小也不许 early-stop」。把卡里明示"advisory，不是判据"的字段抬成停收工判据，就是**违背卡片 自己的数据契约**。所以它只在首屏显示，不参与 `stop` 判定。 ## 判据纪律 1. 推不出来 → `unknown` + **写明缺哪个字段**（`unknown` 列表），绝不猜一个数； 2. 所有判据都不可解 → `verdict=unknown` → **不许拿未知当"未达标"卡死流程** （那会把缺数据的卡永久锁在 `next` 里），也**不许当"达标"**（文案写明）； 3. 物理触顶（`opt_matrix.at_physical_ceiling`）优先级最高：触顶即可停； 4. 容差 `TOL`=0.5pt：实测噪声内的差距不算未达标，否则门禁会抖。 **判据只有一份**：阈值/分档全部来自 `opt_matrix`（`bw_ceiling_for_m`、 `_COMPUTE_CEILING`、`at_physical_ceiling`），本模块不另立一套。 ## 冻结口径（P0-A，2026-12-06；决策见 `docs/adr/ADR-001-roofline-denominator.md`） view = roofline_view(card)   # achieved / achievable / ceiling / binding / util 全从这里出 口径（写死，别处不许另算）： ``` achieved_tf   = FLOPs(该模型/该形状的测量范围) / measured_us(同一范围) / 1e6 / 1e12 achievable_tf = 按 DENOMINATOR_POLICY 取（同形状实测 > · > 纯算力地板 > unknown） util          = achieved_tf / achievable_tf gap/headroom  = achievable_tf / achieved_tf 断言          = achieved ≤ ceiling.max_tf ≤ achievable；0 ≤ util ≤ 1； binding ∈ BINDING_VALUES；分母来源（source/path/quality）可追溯 ``` `measured_us` 只认**声明过、与 FLOPs 同范围**的三个来源（`roofline_inputs.json` 的 `shapes.<shape>.measured_us` → `roofline.t_actual_us/measured_us` → `roofline.binding_evidence.measured_us`）。**账本整层耗时不再当段算力的分母** —— 范围不明就 `unknown`，绝不 fallback 到旧的不一致值（如 54.73）。

## `perf_targets.py` :: `_failclosed_warn`

- 这里只做可见性：perf_targets 的分母/判据直接决定 stop 门，改返回值会动 判停语义（P2-C 明确禁止）—— 所以 C 类 #38/#40/#43 只告警、不改判据。

## `perf_targets.py` :: `_leb_bw_from_ledger`

- 口径**只认 event_isolated / event_batched / end_to_end**（与 `scripts/tools/measure_mode.py::claimable` 同源），back-to-back 不算 —— 那口径的 kernel 会重叠，比值系统性偏乐观。

## `perf_targets.py` :: `hardware_context`

- ## 为什么（2026-12-05 的真冲突） **不改判据**：达成率仍用 achievable 口径；`nominal` 只用来回答「离硬件上限多远」。

## `perf_targets.py` :: `_pick_shape`

- · `roofline.shape` 命中 → 用它（**唯一无歧义**的选法）； · 只有单档 → 用它； · 多档 + roofline 没写形状名 → 返回 `("", {})`：**不猜**（M 未知 → 带宽目标 unknown）。

## `perf_targets.py` :: `_ledger_best_us`

- 与 `_leb_bw_from_ledger` 同一套筛选（acc_ok / significant / 口径可 claim）， 只是返回耗时而不是带宽 —— 算力达成率用的是同一个「最快的有效测量」。

## `perf_targets.py` :: `_bw_actual`

- 取数优先级（越靠前越硬）： ① `opt_matrix.utilizations()` 能算出 → 顶层 `bw_gbs/peak_bw_gbs`（**硬值**）； ② 有实测带宽、峰值只在 `contract.floor.peak` → 用它（GB/s 才认，别的单位不认）； ③ PMC 口径 `gap_evidence.memory` 的读带宽 / stream_read_peak → **下界** （roofline 自己写明「只计读、不含写 ⇒ 是内存利用率的下界」）； ④ 都没有 → unknown + 缺哪个字段。

## `perf_targets.py` :: `_den_quality`

- 判据复用 `opt_matrix._achievable_quality`（唯一声明），拿不到才用同款兜底； 不在这里另立一套关键词表。

## `perf_targets.py` :: `_is_structure_number`

- 典型：新 schema 的 `achievable_tf` = `ceiling.occupancy_bound_tf` = 90.0 （attempt-19 拿它当分母 → 99.6% → 误判触顶）。判据：字段自述含「同结构 / structure」，或数值与 ceiling 的结构上限在 2% 内相等。**不猜**：没有证据就 False。

## `perf_targets.py` :: `_achieved_candidates`

- 只认「FLOPs 与 measured_us 同范围」的来源；账本整层耗时**不在此列** —— 范围不明的高频错误正是 54.73 的来源（段 FLOPs ÷ 整层 ms）。

## `perf_targets.py` :: `roofline_view`

- 返回（**所有字段都给，缺的就是 None/空；绝不构造数值**）：

## `perf_targets.py` :: `evaluate`

- 返回 dict（**所有字段都给，缺的就是 None/空**）：

## `persist.py` :: `<module>`

- ## 为什么需要它（state-audit 2026-12-02 实测结论） | 产物 | 源（attempt 内） | 目标（仓库卡内） | |---|---|---| | 账本 | `<skill>/.artifacts/*/<卡>_*/runs/loop/*.jsonl` **和** `<卡>/runs/loop/*.jsonl` | `<卡>/runs/loop/*.jsonl`（按文件合并去重）| | receipts | `<卡>/runs/receipts/*.json` | `<卡>/runs/receipts/`（按文件名去重）| | knowledge | `<卡>/knowledge/best_known.json` | `<卡>/knowledge/best_known.json`（只在 attempt 更新时写）| | base | `.artifacts/.../runs/loop/base.json` | `<卡>/baselines/base.json` + `<卡>/baselines/baseline_history.jsonl`（append 去重）| | overlay | `<卡>/runs/advance/overlay.yaml` | `<卡>/runs/advance/overlay.yaml`（整体替换，保留 updated_at 最晚那份）| | variant（B4）| attempt 里的冠军实现源码（`scripts/` / `baselines/` / `_common.py::_load_<tag>` 指向的文件）| `<卡>/baselines/<tag>.py` + `<卡>/variants/<tag>.json` + `<卡>/_common.py`（**只追加**注册）| | brief | 由卡内数据**重新派生**（不来自 attempt）| `<卡>/knowledge/brief.md` 的 auto 区（人工区一字不动；见 `scripts/brief.py`）| | 卡资产 | `<卡>/contract.yaml`（e2e 门等契约改动）+ `<卡>/*_adapter.py`（opcheck adapter）| 同路径写回（`detail.card_assets`；**不进 `written` 六类**，写回协议不变）| ## 四条硬要求 ## B4：冠军变体源码持久化（2026-12-03 真臂实测） `base.json` 晋升的冠军 tag（如 `impl-b`）如果**不在卡内 `_common.py::VARIANTS`**， 下一轮 agent 跑 `ablate --champion impl-b` 直接失败、只能从 impl-a 重写——上一臂 0.1755 ms 的成果丢失。所以**晋升成功时**额外做三件事（找不到源码只 skipped）： ## 卡资产：contract.yaml 与 *_adapter.py（2026-12-06，attempt-66） 补的 step 是 `engine/persist/assets.py::_step_card_assets`：白名单只认 `contract.yaml` 与卡根 `*_adapter.py`（写前 YAML/compile 校验、仓库更新时 拒绝覆盖、写后读回比对字节；dry-run 只算不写）。它**不改变**原有六类 `written` 协议，结果在 `detail.card_assets` 与 `skipped` 里可查。 ## brief：每轮写回后刷新简报的 auto 区（2026-12-03） 本步骤只做一件事：把**仓库卡里**的 brief.md 用卡里**已有的**数据重新派生一遍 （`scripts/brief.py::update_card`，等价于 `brief.py --update`）。三条硬约束： 1. **不新建**：卡里没有 brief.md 就 skipped（它是人立的资产，不是自动生成的产物）； 2. **只动 auto 区**：渲染前后对人工区取 sha256，不一致就拒绝写入并记 warning； 3. **失败不进 errors**：简报不是证据，写不进去不该把整轮判 invalid （B4 冠军源码是证据，所以那里失败进 errors；这里不同）。但**必须可见** —— 写进 `warnings` 与 `detail["brief"]`，不许静默。 ## 只读约定

## `propose.py` :: `<module>`

- ## 这里的规则为什么长这样 每条规则都必须能回答三问：**看到什么、指向哪个攻击面、怎么验收**。 答不出来的方向，提出来只会浪费一次方向预算（同方向证伪 2 次就封）。 ## 它不绕过任何一道门 * 生成的候选 `status: proposed`，**不是** `pending`； * `loop.py run` 仍然拒绝它（变体确实还不存在，冒名跑等于造假账）； * `expect` 一律 `0%` + `expect_basis`，不许编一个百分比去搅乱 EV 排序； * 方向**只允许**来自 `references/surfaces.yaml`，不许发明（forge_next 同规矩）。 ## 为什么和 probe 分家

## `propose.py` :: `propose`

- 返回 (proposals, skipped)。skipped 是「为什么没出题」的逐条原因 —— 它和 proposals 一样重要：**没有候选时，用户唯一需要知道的就是为什么**。

## `purpose_policy.py` :: `<module>`

- ## 封的是什么（attempt-64 实测） agent 在某轮真臂里发现「消融件（`purpose: ablation`）不受层/语言门约束」， 随后把想做的实现挂到 `purpose: ablation` / `purpose: calibration` 上： · 绕过语言门（强制 HIP 不拦）、层门（跳级/走完的层不拦）、方向预算门； · 跑出来的 ACCEPTED 记录还能被 champion_of/claim/promote 当成真胜利。 ## 白名单（schema 层，加载期校验） | purpose | 语义 | 参与 claim/promote/冠军链 | |---|---|---| | （缺省）/ `performance` / `normal` | 正常优化候选 | ✅ | | `ablation` | 消融对照，只产出 attribution | ❌ | | `calibration` | 校准复测，只产出认证数据 | ❌ | | 其它任何值 | **schema 错误**：load 期 fail-closed | —— | `normal` 是 `performance` 的别名（归一成 `performance`）。缺省 = `performance`。 ## 豁免件必须满足（本模块强制） ## 纪律 判据、白名单、文案、decision 归一**只在本模块**。其它模块只 import 这里的函数， 不许再写第二份 `== "ablation"` / `== "calibration"` 判断（本仓最贵的一类 bug 就是两份判据漂移）。

## `purpose_policy.py` :: `normalize_document`

- 做三件事： ① 校验 purpose 白名单 / 豁免候选的 status 约束（不合法 → 抛 `PurposePolicyError`，由读卡层转成 fail-closed 的 SystemExit）； ② 豁免候选**强制记录** `exempt_reason`（缺就自动登记，不空着）； ③ 豁免候选强制 `counts_as_optimization=false`（就算卡里写成 true 也纠正）。 返回 `(doc, warnings)`：warnings 是给人看的补登提示。**本函数不打印** （纯）：读卡层用 :func:`warn_once` 登记，真实运行路径结束前用 :func:`flush_warnings` 投递一次 —— 见文件末尾「提示投递」一节。

## `purpose_policy.py` :: `flush_warnings`

- `OPS_PURPOSE_WARN=0` 时静音（队列照常清空，避免同进程后续重复登记）。 返回写出的条数。

## `receipts.py` :: `<module>`

- ## 它解决什么问题 | 数字 | 来源 | 能否进结论 | |---|---|---| | **diagnostic** | 任意脚本、任意工具 | ❌ 不计入 | | **claimable** | **本模块发的收据** | ✅ | ## 与 PMC 的 `tool_signature` 同构 `hipprof` 那条硬闸门不是"禁止采集"，是"禁止**没有采集痕迹却声称采集过**"。 收据是同一件事：有收据 = 可信；没收据 = 不可信，但**不禁止采集**。 ## 收据长什么样 ## 三条不可绕过的性质 ## 失败语义（消费方统一用） | reason | 含义 | |---|---| | `receipts_missing` | 整条测量链路从没跑过（`runs/receipts/` 不存在或空）| | `unbacked_number` | 这个数找不到任何收据（可能来自自建脚本）| | `caliber_mismatch` | 找到了收据但 `measure_mode` 不一致 | | `receipt_corrupt` | 收据读不出来 / 缺必需字段 |

## `receipts.py` :: `write`

- 返回收据路径。写失败抛异常（fail-closed：没有收据就没有 claimable 数）。

## `receipts.py` :: `load_all`

- 坏收据**不静默跳过** —— 记进 problems，消费方据此拒绝。

## `receipts.py` :: `find_for_number`

- `measure_mode` 给了就**只认同口径**的收据；不一致的收据会被记进 issues （reason=`caliber_mismatch`），从而让消费方区分"没测过"和"测过但口径不同"。

## `selfdev.py` :: `<module>`

- 判据只写一份。`loop.py run` 的前置校验与 `diagnose` 都走这里，不另写。 ## 四角色（写路径硬门） | 角色 | 文件 | 可变 | |---|---|---| | oracle | `_common.py` | 否（正确性唯一锚）| | frozen_baseline | `baselines/impl.py`、`baselines/kernels.py` | 否（Δ 的分母）| | confirmed_best | 账本 ACCEPTED + claim PASS | 是（只能来自账本）| | exploring_impl | `best/`、`explore/` | 是（不进交付）| ## 与 hygon / V4.1 的对应 | 本模块 | 出处 | 落点 | |---|---|---| | `diagnose` | EXECUTION-PLAN §10.3 | layer → tune/structure/换算法/补分析 | | `ROLES` / `guard_role_write` | hygon §3 四种起点 | 冠军只进「当前 best」，绝不碰 oracle/冻结基线 | | `cost_account_problems` | V4.1 §3.1 | neutral/net_negative → 直接 refuted，**不跑实验** | | `fusion_check_problems` | V4.1 §3.2 | fusion 五问缺一 → 拒绝跑 | | `change_scope_problems` | V4.1 §3.4 | 候选声明单个改动名（每次一个变化）| | `candidate_state` | §10.7 | unconfirmed / not_improved / unverified_methods（+ effective / ineffective）| | `derive_ablation_evidence` / `derive_paired_verified` | BORROW-R2 §B1 | 断链1 的生产者：从 runs/ablate、runs/paired 派生证据并回填记录 | | `refutation_evidence_problems` | §10.8.1 | 证否需两条独立证据，或一条 cost_account 流量账 | | `batch_standings` | REVIEW-3 §3 | 冠军/frontier **从账本派生**，不建第二份真相 | ## 已知硬结论（**不许重复试**；这里是机器判据，不是文档） 1. split-K 三票否决：K=1024 太短；hornetgemm 每 split 需 ≥10 k-pair；partial 流量 2sMN4 在 s=2 时 67MB ≫ payload。 2. persistent：本卡实测 **+18.6% 更慢**（359.1 vs 302.3 µs），路线已删。 3. combine 融 gemm2：**持平也输** —— bf16 atomic 20.97MB = 现状 20.97MB（正好持平），但 atomic RMW 每字节代价 > 纯 store，还多一次 zeros；fp32 = 54.5MB。 4. A gather 压连续：gemm1 只快 **0.84%**，端到端 **+3.2%**（两条独立证据）。 5. tile/stage/权重转置：6 组全更慢 —— **仅在 grid=40（<1 CTA/CU）前提下**；grid<64 时驻留 CTA 数被钉死，换 tile 不改变结构。**先修 grid 再重扫**（§10.1）。 6. opus（aiter.gemm_a16w16_opus）：23.3 TF 且**数值错**。 7. lightop gate-up GEMM：150 µs，比我们慢 **1.57×**。 8. hbird grouped 的 **M_e > 16 不适用**（16 行 tile 会重复读 B）。 前 4/6/7 条机制级否决；第 5 条带边界条件（`guard: grid>=2cta`），所以只有 `cta_per_cu >= 2` 时才允许重扫。

## `selfdev.py` :: `launch_geometry`

- **不要用 `ctas`** —— 它是 block 维口径（`nbm1 = cdiv(M*TOPK,BM)+E = 40`）， 而真实 launch 是 `launch_ctas = ctas × n_n_tiles = 320`。把 40 当「grid 只用了 62.5% CU」会得出 grid_quantization / interface_split 的错误结论。

## `selfdev.py` :: `derive_layer`

- 判据（优先级从上到下）： 1. measured ≤ compute_floor×1.3          → necessary_work（贴着算力地板） 2. launch_ctas < cu_count                → interface_split（launch 真的没填满机器） 3. resident_cta_per_cu < 2 且 waves ≥ 2  → implementation（驻留受限，延迟掩盖不足） 3b. binding=memory 且 launch 已填满机器   → implementation（纯访存算子的固定开销问题） 4. 其它                                   → measured（不归类，先补证据） **不读 `ctas`（block 维）判 grid**。

## `selfdev.py` :: `derive_next_move`

- **mode 不在这里定**：mode 是编排路径，next_move 是**具体下一步**，两者分开。 implementation + tile/flat 已扫饱和 ⇒ change_impl（继续扫 tile 是把预算花在 已被证明平的维度上）；未扫饱和 ⇒ retune。

## `selfdev.py` :: `diagnose`

- 返回 dict：ok / layer / layer_declared / layer_derived / binding / next_move / mode / already_tried / why / next_cmd。

## `selfdev.py` :: `guard_role_write`

- hygon §3 的违规示例正是：把当前 best 当 oracle 比正确性、用候选替换 baseline 后拿新 baseline 算 Δ。这两条在文件层面就是「写了不该写的文件」⇒ 硬门。

## `selfdev.py` :: `_cta_per_cu`

- 不能用 roofline 的 `cta_per_cu` —— 那是 block 维口径（40/64=0.625），真实 launch 是 320/64=5.0。guard 问的是「grid 是否已 ≥2 CTA/CU」，必须用 launch 几何。

## `selfdev.py` :: `_change_scope_parts`

- | 形态 | 改动数 | |---|---| | `change_scope: [a, b]`（YAML list）| 2 | | `change_scope: "a; b"` / `"a；b"`（含分号）| 2 | | `change_scope: "改 epilogue store，顺手把 tile 提到 128"`（只有逗号）| 1 | | `change_scope: "tile BM=128"`（无分隔符）| 1 |

## `selfdev.py` :: `_auto_cost_account`

- 派生的判断不许有「直接判 refuted」的权力（见 derive_forge_disciplines 约束 1）。

## `selfdev.py` :: `derive_forge_disciplines`

- 约束（缺一不可）： 1. 派生结果一律 `_auto: true`，且 `verdict` **只能是 unknown**。 2. `_auto` 条目不许进 knowledge/、不许在 report 里当「已验算过成本账」引用。 3. `expected_evidence` 写实话：「K 组并排、expect=0%（未实测）」，不许伪装预测。 另外：**fusion 类不许派生** —— 超参扫描不可能产生融合类候选，真出现了说明 forge 有问题，直接拒绝（返回 error）而不是自动补。

## `selfdev.py` :: `cost_account_problems`

- 返回 (problems, refutations)。refutations 由 loop.py 写进 refuted 段 （依据 = cost_account.basis），不消耗实验轮次。

## `selfdev.py` :: `change_scope_problems`

- 改动个数由 `_change_scope_parts` 按业主规格判：**只认显式列表或分号**， 句内逗号不拆（自然语言描述不会被拆分符误伤）。

## `selfdev.py` :: `derive_ablation_evidence`

- 取**该 tag（冠军）最新一条**消融记录，归纳成方法级证据： · `contributed is True` 的可测项 ⇒ `verdict: effective`（去掉它变慢 = 有正贡献） · 只有 `contributed is False` 的可测项 ⇒ `verdict: ineffective` · 全部缺件（`attribution_ms: None`）⇒ 返回 None：**「没测」不许当「无效」**。 `noise_floor_ms` 恒为 None：3×MAD 阈值在 scripts/tools/ablate.py 里用完就丢了， 记录里没有回存 —— 不编造；显著性以记录的 `significant`/`claimable` 为准。

## `selfdev.py` :: `derive_paired_verified`

- 四轮 AB/BA 配对门（`engine/paired.py`）的下游：只有 `assessment.status` 是 `improved`/`harmful`、且跑满 ≥4 轮才算证据；`inconclusive`/轮次不足 ⇒ None。

## `selfdev.py` :: `evidence_state`

- 优先级：四轮配对（更强的 A/B 口径）> 消融归因。两者矛盾时配对赢。 证据不 decisive ⇒ None（调用方回 `unverified_methods`）。

## `selfdev.py` :: `batch_standings`

- 本函数**只派生不落盘**：`scripts/advance.py::write_frontier` 把「非冠军但 ACCEPTED」的条目追加进 `<卡>/runs/frontier.jsonl`（索引；账本仍是唯一权威）。

## `signals.py` :: `<module>`

- ## 为什么单独一个模块 拆开之后职责变成一句话： · **probe**：取事实。取不到的项显式记 None + 原因，**绝不猜一个数**。 · **propose**：消费事实，产出候选。每条都必须能回答「看到什么 / 指向哪个 攻击面 / 为什么 / 怎么验收」。 ## 纪律

## `signals.py` :: `load_surfaces_detail`

- ## 为什么需要（2026-12-04） 生成侧要把 surface 变成候选，而候选必须带 `level`（P0–P4）—— `load_surfaces()` 只返回 id，level 在这一处被丢掉了， 于是「按层调度」在生成侧就断了（全仓候选 level 分布曾是 {None:75, P0:5}）。 返回 list[dict]；表读不到返回 []（**不编兜底** —— 兜底没有 level， 编一套假的 level 分布比没有更糟）。

## `signals.py` :: `_claimable_mode`

- 与 `loop._claimable_mode` / `nextstep._claimable_mode` 同语义，**三处必须一起改**。 本模块被 explore/propose 按路径加载，不能 import loop（会拖起整套引擎）。

## `signals.py` :: `_rec_shape_name`

- 同语义，改一处必须改两处。**

## `signals.py` :: `achieved_us`

- 只认 `measure_mode=event_isolated` 或未标注的记录：`back_to_back` 口径 永远不可 claim（见 loop.py 的口径说明），拿它算达成率等于自己骗自己。

## `signals.py` :: `Signals`

- ## 为什么改成对象（2026-12-04 业主指出） ## 与对外契约的关系 `explore --json` 的 `signals` 字段名**是契约**（测试与 agent 都在读）。 所以 `to_dict()` 只需输出**非 None** 的字段 —— 与旧 dict「写过才有」 的行为一致（旧代码从不写 None 到 dict 里，除少数显式 None 分支）。 ## 兼容

## `signals.py` :: `collect`

- 返回的 dict 就是 `explore --json` 里的 `signals`，字段名是**对外契约** （测试与 agent 都在读 `signals.roof` / `signals.achieved_us` / `signals.missing`）。 地板只在这里取一次（`floor.resolve`），不再「先试 derive、失败再起子进程 调 floor.py」—— 那个顺序现在是 engine/floor.py 里的唯一实现。

## `signals.py` :: `_floors_from_roof`

- ## 为什么需要（2026-12-04 实测） 三条地板全都在产物里，只是没接线；这里按 derive 的口径换算， **不发明数字**： · compute = `binding_evidence.compute_floor_us`（flops / 同形状可达） · memory  = 必要字节 / 同口径实测带宽（与 `gap_evidence.memory` 同一算法） · overlap = max(memory, compute)   —— derive 的 overlap 定义 · serial  = memory + compute       —— derive 的 serial 定义 任一条凑不齐就返回空 dict（保持「算不出」而不是「0」）。 这与 `op-roofline/models/grouped_gemm.py::_three_axis_gaps` 里 Δm 的 建模口径同源（读 1870 / 写 1692 GB/s，constants.yaml 实测档）。

## `signals.py` :: `_lds_ratio_from_roof`

- grouped_gemm 把 LDS 放在上下文里（没有平铺 `lds_ratio`），而 surfaces 的 `lds-read-form` / `occupancy` 判据要的正是这个比值。读不到常量就返回 None。

## `strategy.py` :: `<module>`

- | baseline 后端 | 策略 | 做法 | |---|---|---| | triton | `hip-rewrite` | Triton 有结构性天花板 → 分段替换/重写为 HIP（本卡） | | cuda | `port-then-optimize` | 先 hipify 到 DCU，**保持原算法结构**再按 ISA/PMC 优化 | | hip | `native-tune` | 已经是 HIP → 直接 tile/ISA/PMC 调优 | | vendor（hipBLASLt/lightop/aiter/rocBLAS…） | `vendor-tune` | 围绕库优化（调用参数/fusion/边界），**不重写 kernel** | 读取顺序：卡 `defaults.strategy`（auto 或显式）→ 性能等级（roofline）→ baseline 实现链推断。

## `strategy_memory.py` :: `<module>`

- ## 为什么要有它 这份记忆是「有状态优化」的最小载体：方法 id + 参数 + 判定 + 证据路径。 不落进卡里，下一轮（或下一条臂）就只能从零开始重试。 ## Schema（严格照 `docs/archive/WORKFLOW-FIX-PLAN.md` §2 B1） ## API load(card)                                        -> dict（缺文件返回空记忆） append(card, entry)                               -> dict（去重追加 / 同键更新） query(card, *, binding=None, backend=None, verdict=None) -> list as_refuted(card)                                  -> {method_id: reason}（死路） ## 纪律

## `strategy_memory.py` :: `load`

- 与「读不到就当没有」不同：**文件存在但 JSON 损坏要抛**， 因为损坏的记忆静默变空 = 死路过滤失效，agent 会再踩一遍。

## `strategy_memory.py` :: `_norm_entry`

- 必填：`method_id`（非空字符串）、`verdict`（三选一）。 其余字段有默认值；`params` 必须是对象。

## `strategy_memory.py` :: `append`

- 去重键见模块 docstring：同键 → 更新那一条（`entry` 缺省字段沿用旧值、 其余覆盖），不新增条目。这是幂等的，`loop.py run` 失败重跑不会灌重复。

## `tool_evidence.py` :: `format_evidence`

- · 每个工具取**最新一条** · 失败结果（以 ✗ 开头）也带上，并标注——失败本身也是证据 · 总长超限就截断，并注明

## `toolbox.py` :: `_stages_text`

- 三类工具分开写，别让 agent 把「meta 不参与 stage」误读成「这工具没用」： 仓库性能工具 → 三个历史状态；meta → 明确写 meta； 卡内脚本（derive_hip_plan）→ 它的流水线阶段（select/plan）。

## `toolbox.py` :: `resolve_path`

- ## 为什么必须是唯一入口（2026-12-03 实测） 实测后果：agent 读到「可用工具」却一条都跑不通，猜路径也错， 最后回 `loop.py run` → 注册表工具使用数 ≈ 0。 **规则：凡给 agent 的命令，路径必须来自这个函数。**

## `toolbox.py` :: `stage_for_tool`

- ## 为什么需要（2026-12-03 实测） `status` 里 stage 由 `best`（**只认 ACCEPTED，排除 NUMERICS_PENDING_E2E**）算， 而「下一步」由 `nextstep.plan_next`（**从 knowledge 看冠军**）算 —— 两套冠军判定。 改成：stage 从「下一步」的 action 反查注册表 → 两边同源。

## `toolbox.py` :: `selfcheck`

- 返回 `{"ok": bool, "n": int, "bad": [{id, path, why, rc, tail}]}`。 **每条都验**，不抽样 —— 因为给 agent 的命令必须条条能跑。

## `toolbox.py` :: `show_one`

- ## 为什么需要（2026-12-05 实测） 找不到 id 时**返回报错文本而不是空串**：空串会让调用方以为「工具存在但 没有输出」，与「id 拼错」分不开。

## `toolbox.py` :: `detail`

- 文本骨架在 `instrument/prompts/toolbox/detail.txt`；这里只把 `TOOLS` 摊成 模板要的字段（`if t.get("tool")` 那三行的条件由模板的 `{{if:…}}` 段表达）。

## `v2_shadow.py` :: `<module>`

- 卡目录 → pipeline.shadow.build_blackboard(card) → pipeline.compose.plan_next(bb) → 摘要 dict（signature/decision/execution/prompt） → `loop_views.cmd_next` 的 `next --json` 输出新增 `v2` 键

## `v2_shadow.py` :: `_pipeline`

- 为什么惰性：单文件部署/裁剪副本可能没有 `pipeline/` 包 —— 那时 `next` 仍要 能跑，本模块 import 也必须成功。两模块都是纯只读的（P1-B/P5-F 边界）。

## `v2_shadow.py` :: `mode_name`

- **非法值回退 ``shadow``（fail-safe）**：开关解析失败只许改变 v2 分支， 不许改变 `next` 的旧路径/rc —— 与 V2-WIRING-PLAN §2 的 fail-safe 一致。

## `v2_shadow.py` :: `build_blackboard`

- :param card: 卡目录（str / Path；与 `loop.py -C` 同一个路径）。 :return: 合法 ``Blackboard``；任何失败 → ``{"ok": False, "error": "<类型>: <信息>"}`` （**不抛**：v2 影子块失败不许影响 `next`）。

## `v2_shadow.py` :: `shadow_next`

- :return: 成功 ``{"ok": True, "schema": 1, "signature": {...}, "decision": {...}, "execution": {...}, "prompt": {...}, "blocked": [...], "notes": [...], "render_ms": <float>}``；失败 ``{"ok": False, "error": "<类型>: <信息>"}``。

## `v2_shadow.py` :: `next_block`

- :return: ``(None, "")`` = 不输出（off）；``(None, 告警)`` = 未接线档（prompt）； ``(dict, 告警)`` = 输出块（非法值告警，块已回退 shadow）。

## `yaml_edit.py` :: `<module>`

- 为什么文本级而不是 yaml.safe_dump：safe_dump 会重排注释、引号、多行折叠， 把人工维护的卡文件洗成机器格式。卡是给人读的，所以改写必须**只动目标区域**。 缩进规则（本模块存在的理由）：卡片的列表缩进不统一 —— moe 是 `  - id:`（两格）， flash-mla / silu-mul 是顶格 `- id:`。任何往条目里写字段的地方都必须按 **该段现有条目的实际缩进**推，写死缩进会在顶格卡上生成坏 YAML。 这条规矩出过 5 次 bug，所以集中到 `section_item_indent` 一个真源。

## `yaml_edit.py` :: `item_block`

- 边界：同一缩进的下一个 `- id: ` 或**顶格非空行**（顶格条目的边界）。 只在指定段里找，避免 directions / candidates / refuted 三处同名 id 互相误伤。

## `yaml_edit.py` :: `to_stalled`

- 与 _to_refuted 的区别只有一条：stalled **不计方向预算**，所以方向不会被封。 结构上必须记 `what_changed`（结构上变了什么），否则「变慢」就退化成 「试过，慢」——那是本仓库明令禁止的写法，也没法当父代复用。

## `plan/actions.py` :: `<module>`

- P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。

## `plan/actions.py` :: `_route_perf_view`

- 返回 view dict；模块不可用/抛错 → None（调用方按「不可判定」处理， **不回落**到 roofline.json 的旧字段 —— ADR-001）。

## `plan/actions.py` :: `_route_eval_hint`

- ## 为什么（真臂实测） ## 判据 ## 产出

## `plan/actions.py` :: `_tool_cmd`

- 取不到（toolbox 模块不在 / id 不存在 / 渲染失败）就返回 ""—— 宁可不给命令，也不给一条一跑就 FileNotFound 的假命令。

## `plan/actions.py` :: `_remeasure_actions`

- 只看每个 tag 的**最后一条**记录：最后一条仍是 `INCONCLUSIVE` 且 |Δ|≥1% → 说明它还没被重测干净；若之后已有 ACCEPTED/REJECTED 结论，就不再要求。

## `plan/blocked.py` :: `<module>`

- ## 为什么要有这个模块（attempt-64 实测） · 08:22:08 `grep loop.py purpose|calibration|champion` —— 找「重测冠军」的例外； · 08:26:52 `grep loop.py force_language` —— 找语言门判据； · 08:36:35 `grep loop.py 撤下|bench_std.rejected` —— 找交付物为什么被撤； · 08:44:29 `grep engine/*.py 达成率|achievable_tf` + `sed perf_targets.py` —— 反推 70% 目标； · 08:44:56 读到 `escalation.py` 的「消融件不受层/语言门约束」→ 拿它绕过语言门。 结论：**阻塞信息只在源码里**，agent 只能逆向工程。这一层要把它变成产物： 每条阻塞给出五字段（`rule_id` / `threshold` / `current` / `how_to_satisfy` / `retry_hint`），且 `how_to_satisfy` 必须是**可执行动作**，不许只写 「缺证据 / 被拒」——那种文案等于没说，agent 还得回去读源码。 ## 设计约束

## `plan/blocked.py` :: `render_lines`

- 文本 `next` 与 `status` 共用；**不许退回「缺证据/被拒」式空话**。

## `plan/common.py` :: `<module>`

- P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。

## `plan/context.py` :: `<module>`

- P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。

## `plan/context.py` :: `_PlanCtx`

- 生命周期 = 一次 `plan_next` 调用；不跨调用缓存，不写盘。

## `plan/context.py` :: `premise_state`

- 返回 dict：`active`（该分支是否命中）、`repairable`、`hard_hit`、 `first_cand`/`first_problems`（命中时可用的第一条）。

## `plan/context.py` :: `perf_gate`

- 原实现每个收工路径只调一次；拆成 implement/stop 两个 phase 后两边都要读 同一份结论（stop 文案要用 why/ev），按 `head` 缓存避免二次求值。 返回 `(plan|None, why, ev)`，语义与 `_perf_gate_plan` 完全一致。

## `plan/context.py` :: `_perf_gate_plan`

- 为什么复用 `implement` 而不是新造 action：继续压 = **写新实现**（换结构 / 抬驻留 / 换指令），与 ⑨ implement 的语义完全一致；新造 action 要同时改 12 类契约、`ctx.TASK2PHASE`、账本写入和可达性用例，收益只是换个词。 区别放在文案与 detail：`perf_gate=True` + `perf_gap` + `perf_targets`。 返回 `(plan|None, why, ev)`：plan=None 表示**可以停**（达标 / 触顶 / 不可判定），why 由调用方写进 stop 文案。

## `plan/decisions.py` :: `<module>`

- P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。

## `plan/decisions.py` :: `_plan_next_impl`

- 判据全部是产物存在性（roofline 的 layer / candidates 的状态 / runs/loop 的 记录与 decision / claim 字段 / bench_std.json / knowledge），见各分支注释。 `gates`：{(判定函数, phase): gate(ctx) -> bool}，False 表示跳过该步； `hooks`：传给 `_PlanCtx` 的注入函数（preflight / _real_hip_candidates）。

## `plan/plans.py` :: `_run_key`

- → 已知最强变体优先（先拿基线）→ priority。

## `plan/preflight.py` :: `<module>`

- P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。

## `plan/roofline.py` :: `<module>`

- P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。

## `plan/roofline.py` :: `_norm_resource`

- 不认识的保留小写原文（调用方再判断认识不认识），空值 → ""。

## `plan/roofline.py` :: `roofline_selfcheck`

- 返回字段（**恒定存在**，供 status / plan_next 直接消费）： · real_limiter:  PMC 判的真实 limiter（lds/vgpr/hbm/l2/occupancy）； pmc_crosscheck 缺失/没数 → None · selfcheck:     "ok"（自洽）/ "mismatch"（矛盾）/ "unknown"（没数据可比） · blocked_by:    矛盾时的中文阻断理由（str；自洽/未知 → ""） · selfcheck_why: 判据说明（status 展示 / 排障用） 向后兼容：老 roofline 没有 pmc_crosscheck → 不阻塞、selfcheck="unknown"。

## `plan/roofline.py` :: `roofline_state`

- layer/launch 几何的判据**只有一份实现**（`engine/selfdev.py::diagnose`）， 这里只把它的返回值翻译成「分析做完没有」，不重写第二份判据。 特别地：`layer=measured/unknown` 一律不许往下走（hygon：「null 是未知， 不是 0」），返回 done=False + 补分析命令。

## `plan/roofline.py` :: `_first_shape`

- 优先 decode 档（工作量最大、信号最容易暴露问题），其次第一个非自检档； 全是自检档时退回第一个（不返回 ""：卡里确实只有它，让人看到那个形状）。

## `plan/roofline.py` :: `_needs_missing_card_inputs`

- 判据要**窄**，否则会把「不知道模型」的旧卡/夹具也判成不可达： · `contract.yaml` 存在且写了 `op:`（= 这张卡自己声明了算子） · 该 op 推出的模型在 `_NEEDS_CARD_INPUTS` 里（要逐卡参数） · 卡里没有可用的 `roofline_inputs.json` 三条同时成立，才认定「引擎给的 derive 命令**必然失败**」→ 空 cmd + need。

## `plan/roofline.py` :: `analyze_cmd`

- ⇒ 这种情况返回**空串**，由 analyze 分支补 `blocked_by` + `need` （`fail-closed` 优于 `fail-guaranteed`）。 ## ★ 2026-12-04 修（业主：「能测就测，别让流程走不动」） `scripts/roofline_inputs.py` 能从卡内登记推导这些结构性字段，实测类 （measured_us / achievable_tf / route_counts）写 null = 未知（derive 要求的口径）。 所以现在返回**两条命令串联**：先推导/写 inputs，再跑 derive —— 是一条真能跑通的命令（推导不齐时它自己 rc=1 并列出缺哪几个字段）。

## `plan/roofline.py` :: `analyze_need`

- 两类： ① cmd 为空（逐卡模型缺 roofline_inputs.json）→ 缺哪个文件、字段从哪来。 ② roofline.json 有了但 `layer` 不可判定（`layer=measured`）→ 判 layer 需要**同形状实测耗时**（`derive_layer` 的第一条判据就是 `measured <= compute_floor*1.3`），没有它永远判不出层。 这里只说要补什么，不暗示瓶颈在哪。

## `plan/roofline.py` :: `explore_cannot_propose`

- **判据要窄**（失败关闭的边界：只覆盖确定失败），三条与 `engine/cli.py::explore_report()` / `engine/propose.py` 的早退条件对应： ① 拿不到档位（shapes.yaml 为空）→ `explore_report` 直接返回 proposals=[] （`pick_shape()` 返回 None 就 return）。 ② 攻击面白名单为空 → `propose.allow()` 会把每一条方向都拒掉。 ③ 没有已实现变体 **且** 没有地板来源 → 规则 0（校准候选）出不来， 而 `propose()` 在「既没有 derive 模型也没有 floor」时直接 return out。 取不到/判不出时一律返回 False（**按能出题处理**）—— 宁可保留原命令， 也不把一条可能能跑的路径挡死。只有三条里任一成立才判「必然失败」。

## `plan/roofline.py` :: `_pmc_reading_present`

- ## 时序，不是策略（2026-12-04，业主指出）

## `plan/roofline.py` :: `direction_plan`

- · 能出题 → 原样给 `explore --apply`（**正常卡行为完全不变**）； · 必然出不了题 → `cmd=""` + `need`（人给方向/补输入）+ `blocked_by`， 不再推一条 100% 失败的命令。

## `plan/route.py` :: `<module>`

- P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。

## `plan/route.py` :: `_level_done`

- 为什么必须换判据：`_level_exhausted` 只看账本（连续 2 次 NO_GAIN）， 看不到候选池 —— 「该层还有 8 条候选从没跑过」时它会判走完，于是 nextstep 跳过整层；而 `run` 的强制门用的是 `level_spent`，认为该层没走完。 同一张卡两套结论 = 引擎自相矛盾（本次要收的第二个不一致）。

## `plan/route.py` :: `_route_snapshot`

- **失败不吞**：路由判据全来自卡片自己的机器字段（roofline / candidates / 账本），读不出来说明卡坏了 —— 该报错就报错，不许静默退回旧语义 （否则「next 讲 P0、run 拒 P0」的死锁会换了「无瓶颈信号」的壳复发）。

## `plan/route.py` :: `_below_route`

- `req` 为空（无瓶颈信号 / 路由给不出层）时恒 False —— 兼容旧语义。 「没标层」的候选不算低于：`gate_problems` 对空层不做 P 轴拦截。

## `plan/route.py` :: `_candidate_sort_key`

- `level_done` 传 card-aware 包装（plan_next 里是 `_route_done`）；不传则 退回旧判据 `_level_exhausted`（无卡片的调用方/单测）。

## `plan/route.py` :: `_skip_level_note`

- 为什么必须写：不写的话 agent 看到 P2 候选只会照着做， 永远不会知道「P0 换库根本没试」——那是本仓最贵的浪费（最便宜的一层被跳过）。 理由只写**能从数据读出来的**，不编（按优先级取第一条）： · 有瓶颈路由：该层低于路由层 → **路由有意跳过**（run 会拒，附路由 reason 短摘要） · 该层已走完（新判据 `level_done` = `escalation.level_spent`）→ 走完了 · 该层候选已实现（不在待实现池里）→ 会在跑实验时处理 · 该层候选被前提拒（`premise_rejected`）→ 不可跑

## `plan/route.py` :: `_other_workable`

- 为什么要这个判据：一条候选撞硬结论不该关停整张卡。 实测 op-moe-layer-l1：28 条里 1 条 split-K 被证伪 → 原逻辑直接 stop， 27 条候选（含 4 条 P0 换库）全被无视。

## `plan/state.py` :: `<module>`

- P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。

## `plan/state.py` :: `_run_ledger_dir`

- ## 为什么必须有它（2026-12-04 实测「数据落错位置」） ## 返回 None 的语义 拿不到 `loop.artifact_dir`（单文件部署 / 循环 import）时返回 None， 调用方退回「只读卡内」—— 与改动前行为一致，不制造新的失败模式。

## `plan/state.py` :: `read_records`

- ## 两个位置都要读（2026-12-04） | 位置 | 是什么 | 谁写 | |---|---|---| | `.artifacts/<arm>/<卡>_<run>/runs/loop/` | **本轮真账本** | `loop.py run` | | `<卡>/runs/loop/` | 卡内历史（staging 带入 / 旧布局） | persist 镜像、历史 |

## `plan/state.py` :: `round_records`

- ## 为什么单独一个函数（2026-12-04） 实测 attempt-9：本轮 impl-a INCONCLUSIVE ×2 历史 impl-b ACCEPTED_NUMERICS_PENDING_E2E 0.1755 ⇒ 合并视图选出的冠军是 impl-b，而它不在 candidates.yaml 队列里 → deliver/promote 全部被拒 → 后半段永久走不到。 返回空 list 表示「本轮还没跑过」—— 调用方应据此回落或报「先跑一轮」， **不要**悄悄用历史填坑。

## `plan/state.py` :: `claimable`

- **判据是 `measure_mode.claimable`（唯一真源），不是硬编码的某个模式名。**

## `plan/state.py` :: `_claimable_mode`

- import 失败时**保守退化**为只认 event_isolated（而不是放行一切）—— fail-closed 优于 fail-open。

## `plan/state.py` :: `read_knowledge`

- ## 为什么知识要单独一层（2026-12-02 的实测根因）

## `plan/state.py` :: `deliver_target`

- ## 2026-12-04 修：跨仓库调用时误判成仓库根

## `plan/tasks.py` :: `<module>`

- P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。

## `plan/tasks.py` :: `_task_dirs_under`

- ## 为什么门槛是 `definition.json` 而不是「两个文件有其一」 `workload.jsonl` 缺席**不**影响入选（题面可能只给了定义），此时返回 `(dir, ["definition.json"])`，与卡根分支的既有语义一致。

## `plan/tasks.py` :: `task_definition_dir`

- 扫描顺序（**找到就返回**）： 多个 `tasks/*/` 命中：名字含任务 id 的优先，否则 mtime 最新（`_pick_task_dir`）。 扫到的子目录必须带 `definition.json`（理由见 `_task_dirs_under`）。 边界：**只找到一个文件也返回**（`definition.json` 有、`workload.jsonl` 缺 → `(目录, ["definition.json"])`），缺哪个由调用方判。都没有 → `(None, [])`。

## `plan/tasks.py` :: `has_current_best`

- 读不到/格式不认识 → False（fail-closed：不能当首轮冠军）。

## `plan/tasks.py` :: `is_first_champion`

- 四道记录级判据，缺一不可 —— 任一条不过就 False（fail-closed）：

## `plan/tasks.py` :: `first_champion_of`

- 与 `champion_of()` 严格分开：它**不**放宽 `champion_of` 的判据， 只在「没有真正冠军」时给冠军链一个起步点（见模块级注释的语义边界）。

## `plan/tasks.py` :: `claim_state`

- 判据来源：记录里有 `claim` 字段（审计产物）就以字段为准；没有就调 `loop.claim_gate()`（**claim 的唯一实现**，不在这里重写一份五项判据）。

## `plan/tasks.py` :: `_perf_gate`

- 四种结论（判据全在 `perf_targets`，这里只做分类）： · `short`   → blocked，why 写明**还差多少**（带宽/算力/达成率各差几个 pt） · `ceiling` → 允许 stop，why=「已到物理极限，停止」 · `met`     → 允许 stop，why=「达标：…」 · `unknown` → 允许 stop，why=「目标不可判定（缺 X）」—— **不拿未知当未达标**（会把缺数据的卡永久锁死），也**不拿未知当达标** （文案写清缺哪个字段）。

## `templates/acc_probe_generic.py` :: `<module>`

- ## 为什么必须有它 if not a.no_acc and (card / acc_adapter).exists(): ## 契约 {"qscale": {"1": {"ref_absmax": <float>, "rows": [ {"tag": "...", "max_abs": <float>, "mean_abs": <float>, "cosine": <float>, "max_ulp": <float>, "nonfinite": 0}, ...]}}} ## 判据用 ULP 而不是固定 max_abs ## 这个文件是**模板**

## `persist/assets.py` :: `<module>`

- ## 断点（attempt-66，2026-12-06 实测） · `<卡>/contract.yaml` 增加 `e2e:` 质量门（冠军 PENDING_E2E 转正要用； `engine/card.py::e2e_cmd` 读的就是 `contract.yaml::e2e`） · `<卡>/e2e_adapter.py` 新增 opcheck adapter shim（`--adapter e2e_adapter`） ## 与 P3.4 拆包无关（同一夹具 A/B 已核实） ## 白名单（只认卡根，不递归） | 文件 | 为什么回写 | |---|---| | `contract.yaml` | 卡契约本体：e2e 门 / 容差 / gates 的载体，`card.py::e2e_cmd` 直接读 | | `*_adapter.py` | opcheck adapter（`e2e_adapter.py` / `acc_adapter.py`）；`--adapter` 按模块名 import，必须在卡根 | ## 铁律

## `persist/assets.py` :: `_step_card_assets`

- 返回 `{"status", "wrote": [相对路径...], "skipped": [...], "count": n}`。

## `persist/attempt.py` :: `persist_attempt`

- :param attempt_dir: attempt 根目录（内含 `skill/`；也接受直接传 skill 根） :param card_name: 卡目录名（`Plugins/ops/skills/<card_name>`，只接受单层名） :param dry_run: True 时只算「会写什么」，不落盘、不写读回证据 :param repo_root: 仓库根（默认按本文件位置向上找 `.git`；测试可传临时仓库） 返回（调用方用它判本轮交付是否 invalid）： ```python { "ok": bool,                       # False ⇒ 至少一步写失败（errors 非空） "written": {"ledger": n, "receipts": n, "knowledge": bool, "base": bool, "history": n, "overlay": bool}, "skipped": [{"what": ..., "reason": ...}],   # 幂等跳过的要能看见 "errors": [{"what": ..., "reason": ...}],    # 显式失败 "readback": {"ledger_n": ..., "base_variant": ..., "overlay": bool, ...}, "detail": {步骤: 详情}, "artifact_dirs": [...], } ```

## `persist/base.py` :: `_step_accepted_variants`

- ## 为什么（真臂 attempt-22 实测，2026-12-05）

## `persist/base.py` :: `_step_promote_accepted`

- ## 为什么（真臂 attempt-24 实测，2026-12-05 07:10）

## `persist/brief.py` :: `_load_brief_script`

- 加载失败返回 None —— 老仓库/裁剪副本里可能没有这个脚本，那不是错误。

## `persist/brief.py` :: `_step_brief`

- 幂等：同状态渲染结果逐字节相同 → 不写盘、报 `no-op`。 不新建：卡里没有 brief.md → `absent`（**不是错误**，只是这张卡还没立简报）。 人工区保护由 `brief.update_card` 内部保证（渲染前后 sha256 比对）。

## `persist/candidates.py` :: `_infer_action_class`

- 真臂 attempt-29 后冠军复测被天花板动作类门拒：「未声明 action_class， 天花板约束无法生效」→ **冠军自己没法被复测**（证据链断在认证环节）。 自动条目不能靠人补；按实现源码特征推断，判不出返回 None（不猜）。

## `persist/candidates.py` :: `_ensure_candidate_entry`

- ## 为什么（D25 第二半，真臂 attempt-13 实测 2026-12-05）

## `persist/candidates.py` :: `_set_refutes_text`

- 与 `loop._bump_direction_in_text` 同一格式口径（改动格式时两处同步）； 这里只做「设值」，幂等。返回 `(new_text, ok)`。

## `persist/candidates.py` :: `_step_direction_counts`

- ## 为什么（2026-12-05 真臂实证） 方向证伪回写发生在 attempt 卡；不写回仓库卡的话每轮 persist 后计数归零 → 「P0–P4 覆盖 / 方向预算」下一轮全丢（P2 被证伪 9 次仍显示 refutes=0）。 语义：按 direction id 取 `refutes = max(attempt, repo)`；任一 exhausted 或 refutes ≥ 2 → exhausted。**不动**候选列表/其它段/注释（文本级设值 + YAML 校验）。

## `persist/candidates.py` :: `_append_to_section`

- 返回 `(new_text, added_count)`。找不到段 / 无可加 → 原样返回。

## `persist/candidates.py` :: `_step_candidates_merge`

- ## 为什么（真臂 attempt-25 实测，2026-12-05 07:49）

## `persist/candidates.py` :: `_ts_at_least`

- ## 为什么允许「更新」（真臂 attempt-25 实测，2026-12-05）

## `persist/champion.py` :: `_ledger_impl_sha`

- `code.impl_sha256`）。

## `persist/champion.py` :: `_resolve_delivery_shim`

- ## 为什么（真臂 attempt-24 恢复事故，2026-12-05 10:20） 冠军源码定位选中了 arm 里的 `scripts/moe_layer_impl.py`（**交付入口 shim**： 拼 `skill/Plugins/...` 路径再 exec 真正的 `baselines/<tag>.py`）。 persist 把 shim 当实现写回仓库 → 在仓库里加载必失败 （`FileNotFoundError: <card>/skill/Plugins/...`），且 shim 的 sha 与真实 实现体的 sha 不同（证据链对不上）。判据：源码里同时出现 `exec_module` 和 `"skill"` 路径拼接 → 视为 shim，改取 attempt 卡 `baselines/<tag>.py`。

## `persist/champion.py` :: `_common_registration_state`

- 返回 `{variants, loader, branch, normal}`；`_common.py` 语法坏了返回 None。

## `persist/champion.py` :: `_persist_champion_variant`

- 写失败是真错误（显式进 `errors`），但**只影响冠军持久化这一步**：base.json 的写回已经成功，不让它被回滚/误判。找不到源码 → `skipped`，`ok` 仍为 True。

## `persist/io.py` :: `record_key`

- `ts + tag + cand_ms` 兜底。

## `persist/io.py` :: `_artifact_card_dirs`

- 目录形态：`<skill>/.artifacts/<arm>/<卡>_<cwd名>/`。不同 cwd 名的账本 是不同批实验（OPS_RUN_ID = cwd 目录名），全部要回写、不能只取第一个。

## `persist/readback.py` :: `verify_readback`

- - `ledger_records`(int，至少这么多条)、`ledger_keys`(list，每条去重键都要在) - `receipts`(int，至少这么多张)、`receipt_names`(list) - `knowledge_updated`(str)、`base_ts`(str)、`history_records`(int) - `overlay_sha256`(str) 返回 `{"ok": bool, "read": {...}, "missing": [...], "errors": [...]}`。 `read` 是真实读到的内容摘要（JSON 可序列化），可直接落盘当证据。

## `persist/steps_basic.py` :: `_step_sediment`

- 返回 {"status", "wrote": [相对路径...], "skipped": [...]}。
