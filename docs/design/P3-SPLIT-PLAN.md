# P3 拆分计划：`loop.py` / `nextstep.py` / `persist.py`

> 轨：**P3-A**（特征测试网 + 拆分计划）· 2026-12-06
> 基线：`tookit-skills` HEAD `227e397`（P2 验收后）；全量 `pytest` 基线 **1668 passed / 0 红**
> 配套守卫：`Plugins/ops/tests/test_characterization.py`（25 条输出快照 + 4 条结构/环境断言）
> 数据来源：`docs/design/CODE-QUALITY-AUDIT.md`（P0-E，快照 HEAD `641e811`/`cd00f10`）+
> 本轨在 HEAD `227e397` 上用同一口径（AST 近似 McCabe）复核的行数/CC。

---

## 0. 一页结论

1. **先铺网，再动刀**。拆分是"纯搬运"，但 `status/next/queue/toolbox/brief` 的
   stdout 与退出码是**给 agent 的对外契约**；搬运时最危险的是"少一个空行/改一个路径"
   而现有单测仍绿。所以 P3-A 先冻结 25 条真实输出快照，**任何一步拆分都必须让这 25 条逐字节不变**。
2. 三个文件的拆分边界按"**判定 / 视图 / 执行 / 落盘**"四层切，而不是按行数平均切：
   - `loop.py` 先剥出「输出契约、账本/atlas、六道门与主张、base 可信性、视图命令」五个
     无副作用层，最后才动 `cmd_run`（979 行/CC284）；`loop.py` 本体退化为 CLI 门面（目标 ≤900 行）。
   - `nextstep.py` 的 `_plan_next_impl`（1956 行/CC463）**不是拆文件问题，是拆函数问题**：
     先把它按 12 类 task_type 拆成 12 个 `plan_<task>()` 纯判定函数 + 1 个 ≤200 行调度器，
     再谈把模块拆成包。顺序反了会同时失去可验证性和可读性。
   - `persist.py` 按"12 个 write step"切：step 之间本来就靠 `ctx` dict 通信，边界最干净；
     `verify_readback`（207 行）单独成模块，它是"证据"不是"写回"。
3. 迁移顺序按**依赖倒序**：被依赖的纯函数先搬（它们有现成单测 + 快照双重守卫），
   编排函数最后搬（只搬壳，逻辑已在前面拆好）。每一步一个 commit、显式路径，
   跑「char 子集 + 相关模块单测 + 全量」三级验证。
4. 约束（task-47）：**不改 engine 行为**、不碰 `Plugins/ops/pipeline/` 新文件、
   不 kill 真臂、显式路径提交。拆分期间任何"顺手优化"一律拒绝 —— 行为变化会让
   快照红，而真红与假红混在一起就没人看了。

---

## 1. 现状量化（P0-E 审计 + HEAD 复核）

### 1.1 P0-E 审计结论（`docs/design/CODE-QUALITY-AUDIT.md` §0/§2.5/§2.9）

| 位置 | 函数 | 行数 | CC（近似 McCabe） | 审计原文 |
|---|---|---|---|---|
| `engine/nextstep.py:2832`（审计时行号） | `_plan_next_impl` | **1951** | **491** | "全仓最复杂函数，下一步决策全在这里；P3 已列入拆分" |
| `engine/loop.py:4818`（审计时行号） | `cmd_run` | **942** | **279** | "六道门 + 测量 + 记账；任何门改动都碰它" |
| `engine/loop.py:3450`（审计时行号） | `cmd_status` | 329 | 112 | "状态渲染又做判定" |
| `engine/persist.py:2436`（审计时行号） | `verify_readback` | 207 | 72 | 持久化回读校验 |
| `engine/persist.py:2719`（审计时行号） | `persist_attempt` | 170 | 25 | 落盘编排 |
| `engine/loop.py:4227`（审计时行号） | `write_report` | 162 | 47 | 报告写盘 |
| `scripts/brief.py:1243` | `render_summary` | 228 | 99 | 渲染里混判定（A 轨在改） |

审计的总体结论（原文摘）：
- 全仓 >80 行函数 **169 个**（60 个 >120 行）、CC>30 **107 个**；
- `loop.py` **7191 行**（有效 5591）、`nextstep.py` **5129**、`persist.py` **2888**、
  `escalation.py` 2061、`selfdev.py` 1526；
- engine 43 文件 33,447 行、**421 处 print**（"库层混 CLI"）；
- P0-E 的建议：**"先测量后拆——用现成的 `tests/_case_matrix.py` 把 Top5 函数每个分支
  补 1 个 case 再动手；P3 拆 loop/nextstep/persist 时把 `_plan_next_impl` 的 7 个候选
  分支各自提成函数（它是 1951 行里大量 if/elif 链的集合）"** —— 本计划的第 2 条就是
  把这句话落成可执行顺序（12 类 task_type，而不是 7 个 action）。

### 1.2 本轨在 HEAD `227e397` 的复核（口径同 P0-E，AST 近似）

| 文件 | 行数 | 顶层函数数 | 最大函数（行 / CC） | `print(` 数 |
|---|---|---|---|---|
| `Plugins/ops/engine/loop.py` | **7257** | 147 | `cmd_run` **979 / 284** | **280** |
| `Plugins/ops/engine/nextstep.py` | **5225** | 126 | `_plan_next_impl` **1956 / 463** | 8 |
| `Plugins/ops/engine/persist.py` | **2888** | 75 | `verify_readback` **207 / 70** | 0 |

> 复核口径：`1 + 决策点`（if/elif/for/while/except/assert/and/or/推导式/三元），
> 与审计 ±10–20% 同级；**排序意义大于绝对值**。P2 之后行数变化（`cmd_run` 942→979、
> `_plan_next_impl` 1951→1956）来自 P2-C fail-closed 与 P2 验收，属于同量级。

其它拆分相关数字（HEAD 复核）：
- `loop.py` 的第二个大函数 `cmd_status` **329 行**；`main`（argparse 分发）301 行；
- `nextstep.py` 里 `_plan_next_impl` 一个函数 = 全文 **37.4%**；
- `persist.py` 顶层 12 个 `_step_*` 函数合计约 **900 行**，彼此已通过 `ctx` dict 解耦；
- 三文件对 `pipeline/` 的依赖为 **0**（P3 不碰 `pipeline/`，见 §5 风险 4）。

---

## 2. 拆分原则（每一步都适用）

1. **行为冻结优先**：每步先跑
   `python3 -m pytest Plugins/ops/tests/test_characterization.py -q`，
   25 条快照必须逐字节一致；再跑相关模块单测；最后跑全量。
2. **纯搬运**：允许改 `import`、改函数引用、加 `__all__` / re-export；**不允许**在拆分
   commit 里改判定逻辑、改文案、改默认值。需要改的行为单独 commit 且单独 regen 快照。
3. **shim 保名**：所有被外部 import 的名字（`loop.load_candidates`、`loop.append_record`、
   `nextstep.plan_next`、`nextstep.render`、`persist.persist_attempt`、
   `persist.verify_readback` 等）在旧模块里保留 re-export（`# noqa: F401` + 注释"P3 兼容层"），
   确保 `tests/`、`scripts/`、hooks、真臂里的 `_engine("loop")` 按路径加载不炸。
4. **按依赖倒序搬**：叶子函数/纯函数先走，编排函数最后走；新模块只依赖"更底层"的新模块，
   禁止 `loop_run.py → loop.py → loop_run.py` 的循环 import。
5. **可回滚**：每一步一个 commit，commit message 写清「搬了哪些函数 / 输出零变化证据 /
   验证命令」；任何一步导致 25 条快照不一致且无法解释 → 整步 revert。
6. **不动 `pipeline/`**：P0-D/P1/P2 的 `contracts/blackboard/shadow/stop_policy/...`
   是"新骨架"，P3 只拆旧引擎；两者的接线是另一个任务。

---

## 3. `loop.py` 拆分（7257 行 → 门面 ≤900 行 + 6–8 个模块）

### 3.1 现有结构（按行段）

| 行段 | 内容 |
|---|---|
| 1–291 | docstring / import / 常量（`MEMORY_WRITE`、`REPO_ROOT`、`_engine`） |
| 292–332 | **`--json` 契约**（stdout 重定向到 stderr，只留 `_json_line` 一行） |
| 333–1064 | 卡读取 / 主张门的前置（`load_candidates` re-export、`read_records`、`repeat_measure`、promote_base） |
| 1065–1288 | atlas 对比（`sync_atlas_measurement/comparison`、`_mirror_ledger`、`append_record`） |
| 1289–1583 | **主张门**（口径五问：`claim_gate`、`decide`、`judge`） |
| 1584–2534 | **base 可信性**（`_read_best_known`…`_check_base_role`、方向预算 `_bump_direction_refutes`） |
| 2535–3978 | **子命令/视图**（`cmd_enumerate/resume/next/status/queue`、`_cmd_do`、知识/brief/ctx 行） |
| 3979–4418 | **impl 契约**（impl 字段解析、技术栈、transcript MCP 检测、`_evidence_filled`） |
| 4419–4844 | 基线晋升（`can_promote`、`cmd_promote`、history、`_selfdev_precheck`） |
| 4845–5823 | **`cmd_run`（979 行）** |
| 5827–6930 | 探测/记录/claim/report/verify 等一次性动作命令 |
| 6933–7257 | 卡名检查 + `main()` argparse |

### 3.2 目标模块与函数归属

| 新模块 | 从 `loop.py` 搬走的函数（行号见 §1.2 清单） | 估计行数 |
|---|---|---|
| `engine/loop_output.py` | `_agent_cmd`、`_c`、`_want_json`、`_json_line`、`_json_child_stdio`、`_rel_to_card`、`REPO_ROOT`/`_engine` 的路径解析 | ~120 |
| `engine/loop_ledger.py` | `read_records`、`repeat_measure`、`_mirror_ledger`、`append_record`、`is_noise_record`、`_claimable_mode`、`sync_atlas_measurement`、`sync_atlas_comparison`、`_baseline_*`、`direction_table` | ~450 |
| `engine/loop_gates.py` | `claim_gate`、`decide`、`judge`、`_significant`、`bottleneck_problems`、`budget_problems`、`done_when_problems`、`stalled_parent_problems`、`_bound_map`/`_class_of`、`load_tolerance_json`/`load_contract_tol` | ~520 |
| `engine/loop_base.py` | `_read_best_known`…`_check_base_role`（base 可信性整段，23 个函数）、`_bump_direction_*`、`_champion_remeasure_problem`、`_self_compare_problem`、`_resolve_run_base`、`_should_downgrade`、`_downgrade_decision` | ~700 |
| `engine/loop_views.py` | `cmd_status`、`cmd_queue`、`cmd_resume`、`cmd_next`、`cmd_enumerate`、`_enumerate_by_scenario`、`_status_records`、`_knowledge_lines`、`_brief_line`、`_ctx*_line`、`_budget_*`、`_surface_json_rows`、`_queue_json`、`next_step_hint`、`round_stats`、`_nextstep` | ~1,300 |
| `engine/loop_impl.py` | impl 契约整段（`_report_fragments`、`_mcp_calls_this_round`、`_evidence_filled`、`_shape_section`、`_check_evidence_gate`、`_base_health`）+ `write_report` | ~500 |
| `engine/loop_promote.py` | `can_promote`、`cmd_promote`、`_write_variant_promotion`、`_append_history`、`_read_history`、`current_base`、`check_baseline_integrity`、`_latest_record_for`、`_five_tuple_of`、`_bench_std_roots`、`_five_tuple` | ~420 |
| `engine/loop_run.py` | `cmd_run` + `_env_fingerprint` + 探测辅助（`_probe_*`）；`cmd_run` 内部按阶段拆成 `preflight → gates → bench/measure → decide → write_record → report/promote → deliver` 7 个阶段函数 | ~1,200 |
| `engine/loop_actions.py` | `cmd_probe`、`cmd_record`、`cmd_claim`、`cmd_report`、`cmd_impl_broken`、`cmd_direction_refuted`、`cmd_stalled`、`cmd_refute`、`cmd_verify`、`cmd_adopt`、`_cmd_do`、`_cmd_toolbox`、`execute_done_when`、`evaluate_e2e_gate`、`apply_e2e_decision` | ~1,400 |
| `engine/loop.py`（保留） | 模块 docstring、公共 re-export（`load_candidates`/`append_record`/`artifact_dir`/`db_dir`/`decide`/`claim_gate`…）、`main()` argparse + 命令分发表 + `_fake_card_dir_problem` | ~800 |

> 说明：行数是按"函数行 + 文件头/import"粗估，不要求精确；验收看的是
> **`loop.py` 本体行数与输出零变化**，不是每个新模块必须等长。

### 3.3 `cmd_run` 内部拆分（979 行 / CC284 的真正难点）

`cmd_run` 不是"搬文件"能解决的：它内部是 7 个阶段的 if 链。建议在同一模块内先拆成
**7 个阶段函数**（每步都过 char 网 + 现有 `test_loop.py` 等单测），再整体搬去 `loop_run.py`：

| 阶段 | 职责 | 出参 |
|---|---|---|
| `run_precheck(...)` | 卡/变体/预算/环境预检，返回 `RunCtx` | rc 或 ctx |
| `run_gates(...)` | 六道门（方向预算/瓶颈归因/done_when/天花板/成本账/改动范围） | 拒绝原因列表 |
| `run_measure(...)` | `repeat_measure` + bench 子进程 + 噪声熔断 | ab 结果/rc |
| `run_decide(...)` | `decide`/`_should_downgrade`/`_check_base_role` | 记录 dict |
| `run_write_record(...)` | 账本/镜像/atlas/memory | 写盘路径 |
| `run_report(...)` | `write_report` + 证据门 | report 路径 |
| `run_promote(...)` | `can_promote`/晋升/交付 | promote 结果 |

每阶段函数 ≤150 行；`cmd_run` 只留 7 次调用 + 错误转 rc（目标 ≤80 行）。

### 3.4 迁移顺序（6 步）

| 步 | 搬什么 | commit 名 | 必须保持绿的 char 子集 |
|---|---|---|---|
| **L1** | `loop_output.py`（`--json` 契约 + 路径/命令格式化） | `refactor(p3): loop 输出契约抽模块` | 全部 25 条（尤其命令串里的 `loop.py -C …` 与 JSON 单行） |
| **L2** | `loop_ledger.py` + `loop_gates.py` | `refactor(p3): loop 账本/六道门抽模块` | `*__status_json`、`*__next_json`、`*__queue`、`history_moe__*` |
| **L3** | `loop_views.py`（5 个视图命令 + 渲染） | `refactor(p3): loop 视图命令抽模块` | `*__status_plain`、`*__status_json`、`*__queue`、`history_moe__status_json/next_json` |
| **L4** | `loop_base.py` + `loop_impl.py` + `loop_promote.py` | `refactor(p3): loop base/impl/晋升抽模块` | `history_moe__report_json/claim*` + `*__next_json` |
| **L5** | `cmd_run` 拆 7 阶段，再搬 `loop_run.py`；`loop_actions.py` | `refactor(p3): loop run/动作命令分层` | 全部 25 条（`next` 的 `cmd` 字段会随实现变，但**只能变一次且必须解释**；节奏上先拆阶段、零行为变化） |
| **L6** | `loop.py` 收成门面：只留 `main()` + re-export + 公共常量；删掉不再被引用的 import | `refactor(p3): loop 门面化` | 全部 25 条 + `pytest Plugins/ops/tests/test_loop*.py` + `test_toolbox*` |

---

## 4. `nextstep.py` 拆分（5225 行 → 包 + 门面；`_plan_next_impl` 1956 行 → 12 × ≤180 行）

### 4.1 现有结构

| 行段 | 内容 |
|---|---|
| 1–726 | 常量 / 账本与知识读取 / `preflight` / smoke / 变体可跑性 |
| 727–1858 | **12 类 task_type** 常量与判定辅助（层级、路由、HIP scaffold、fix_steps、task 目录） |
| 1859–2132 | 死锁 A/B 判据（roofline/analyze/explore/direction/paired） |
| 2133–2912 | 死锁 C 判据（5 个 state 判定：ablate/isa/paired/claim/promotion/deliverable/perf） |
| 2913–4868 | **`_plan_next_impl`：1956 行 / CC463**（12 类 task_type + stop/fix 的巨型 if/elif） |
| 4871–5003 | `_attach_required_actions`（96 行） |
| 5006–5013 | `plan_next`（薄封装） |
| 5016–5225 | `render` + 状态行/模板填充辅助 |

### 4.2 目标模块与函数归属

| 新模块 | 内容 | 估计行数 |
|---|---|---|
| `engine/nextstep/state.py` | `read_records`、`round_records`、`claimable`、`_claimable_mode`、`read_knowledge`/`knowledge_*`、`floor_state`、`rec_shape_name`、`_run_ledger_dir`、`_jsonl_in` | ~350 |
| `engine/nextstep/preflight.py` | `implementable_variants`、`_load_common_module`、`smoke_adapter`、`preflight`、`_preflight_fingerprint`、`premise_hard_problems`、`_smallest_shape`、`deliverable_args` | ~420 |
| `engine/nextstep/route.py` | `_level_*`、`_route_*`、`_below_route`、`_is_p0_swap_cand`、`_hip_*`、`_real_hip_candidates`、`_candidate_sort_key`、`_skip_level_note`、`_other_workable`、`ctx_engine_path` | ~450 |
| `engine/nextstep/tasks.py` | `analyze_*`、`direction_plan`、`paired_control_problem`、`explore_cannot_propose`、`ablate_state`、`isa_state`、`paired_state`、`claim_state`、`promotion_state`、`deliverable_state`、`deliver_target`、`perf_targets_state`、`_perf_*`、`five_tuple_missing`、`champion_of`/`current_best_card` 等 | ~900 |
| `engine/nextstep/roofline.py` | `roofline_selfcheck`、`roofline_state`、`_pmc_*`、`_narrated_resources`、`_derive_model`、`_needs_missing_card_inputs` | ~420 |
| `engine/nextstep/planner.py` | `_plan_next_impl` 拆成 `plan_stop/plan_card/plan_analyze/plan_direction/plan_implement/plan_ab_test/plan_ablate/plan_isa/plan_paired/plan_claim/plan_promote/plan_deliver/plan_sediment/plan_fix` 14 个判定函数 + `dispatch(card, ctx)` 调度器（≤200 行） | ~1,300 |
| `engine/nextstep/actions.py` | `_attach_required_actions`、`_tool_registry`/`_tools_hint`/`_tool_cmd`、`_route_eval_hint`、`_pending_segment_tag`、`_instrument_command` | ~350 |
| `engine/nextstep/render.py` | `render`、`_fragments`、`_fill`、`_block`、`_status_line`、`_empty_critical`、`_orphan_placeholders`、`_tell`、`_knowledge_note` | ~250 |
| `engine/nextstep.py`（保留门面） | 常量（`TASK_TYPES`/`ACTION_ALIAS`/`LEVEL_ORDER`）、公共 re-export（`plan_next`/`render`/`preflight`/`read_records`/`smoke_adapter`/…）、`_load` shim | ~350 |

### 4.3 拆 `_plan_next_impl` 的方法（先拆函数，后拆文件）

1. **先建 `PlanCtx` dataclass**：把 1956 行里反复重算的 `records/claimable/route/perf/knowledge`
   收进一个不可变上下文（一个函数内 precompute 一次），判定函数只读 ctx。
2. **按 `TASK_TYPES` 顺序抽 12 个 `plan_<task>()`**：每个函数签名
   `plan_x(card, ctx) -> dict | None`；返回 `None` = 该类不可达（继续下一个）。
   判定规则沿用 `docs/architecture/ARCH-COORDINATOR.md` §3 的两条：
   "上游产物不存在 → 不可达"、"下游产物已存在且有效 → 已完成"。
3. **抽 `plan_stop` / `plan_fix` / `plan_card`**：这三个是前置短路（当前在 2913 行开头）。
4. **保留单一调度器** `dispatch()`：顺序表 + 短路，禁止再写长 if 链；
   出口映射 `ACTION_ALIAS` 与 `render()` 的标签表继续留在门面（对外契约）。
5. **分 6 个 commit**（stop/fix/card → analyze/direction → implement/ab_test →
   ablate/isa/paired → claim/promote/deliver/sediment → 抽模块），每个 commit 后
   char 网 + `test_nextstep*.py` 全绿。

### 4.4 迁移顺序（5 步）

| 步 | 内容 | 必须保持绿的 char 子集 |
|---|---|---|
| **N1** | 抽 `state.py`（账本/知识读取） | 全部 `*__status_json`/`*__next_json`；`history_moe__next_json` |
| **N2** | 抽 `preflight.py` + `route.py` + `roofline.py` | 全部 `*__next_json`（preflight/route 文案全在 next 输出里） |
| **N3** | 抽 `tasks.py` + `actions.py` | `history_moe__next_json/report_json/claim*`、`*__status_json` |
| **N4** | `_plan_next_impl` 拆 12 判定函数（同文件内，行为零变化） | 全部 `*__next_json` + `history_moe__next_json` + `*__status_plain`（status 里嵌 next 摘要） |
| **N5** | 拆成 `engine/nextstep/` 包，`nextstep.py` 留门面；删死代码（`_cands_mtime` 在 P0-E 审计已标零引用） | 全部 25 条 + `pytest Plugins/ops/tests/test_nextstep*.py test_required_actions.py` |

---

## 5. `persist.py` 拆分（2888 行 → 包 + 门面）

### 5.1 现有结构：12 个 write step + 3 类基础设施

`persist_attempt()` 的步骤顺序就是拆分边界（顺序**不可调**，有注释说明理由）：

```
ledger → roofline → direction_counts → candidates_merge → receipts → knowledge
       → sediment → base → accepted_variants → promote_accepted → overlay → brief
```

### 5.2 目标模块与函数归属

| 新模块 | 内容 | 估计行数 |
|---|---|---|
| `engine/persist/io.py` | `_repo_root`、`_now`、`_sha256`、`_safe_name`、`_ensure_regular`、`_read_*`、`_load*`、`_write_bytes`、`_parse_ts`、`_ts_is_newer`、`_is_newer`、`record_key`、`_record_impl_sha`、`_find_skill_dir`、`_artifact_card_dirs` | ~300 |
| `engine/persist/steps_basic.py` | `_step_ledger`、`_step_receipts`、`_step_sediment`、`_step_knowledge`、`_step_roofline` | ~330 |
| `engine/persist/champion.py` | `_impl_scan_dirs`、`_ledger_impl_sha`、`_resolve_impl_rel`、`_declared_impl_candidates`、`_named_impl_candidates`、`_sha_scan_candidates`、`_find_champion_source`、`_validate_python_*`、`_common_registration_state`、`_loader_source`、`_edit_common_text`、`_register_champion_in_common`、`_champion_pipeline`、`_persist_champion_variant` | ~700 |
| `engine/persist/candidates.py` | `_step_candidates_merge`、`_append_to_section`、`_yaml_list_item_lines`、`_step_overlay`、`_overlay_updated_at`、`_ts_at_least`、`_set_refutes_text`、`_step_direction_counts`、`_ensure_candidate_entry` | ~500 |
| `engine/persist/base.py` | `_step_base`、`_base_history_entry`、`_history_key`、`_step_accepted_variants`、`_rec_shape_name`、`_current_base_tag`、`_record_certifiable`、`_step_promote_accepted`、`_infer_action_class` | ~450 |
| `engine/persist/brief.py` | `_render_faststart`、`_inject_faststart`、`_apply_faststart`、`_step_brief`、`_load_brief_script` | ~250 |
| `engine/persist/readback.py` | `verify_readback`、`_expected_from_detail` | ~260 |
| `engine/persist/attempt.py` | `persist_attempt` 编排器、`_run_step`、`_summarize_written` | ~230 |
| `engine/persist.py`（门面） | `PersistError`、公共 re-export（`persist_attempt`/`verify_readback`/`record_key`）、`SKILLS_REL` 等常量 | ~120 |

### 5.3 迁移顺序（4 步）

| 步 | 内容 | 必须保持绿的 char 子集 |
|---|---|---|
| **P1** | `io.py`（纯 IO/时间戳/去重键） | `persist__dry_run`、`persist__real_run` + `test_persist.py` 全量 |
| **P2** | `steps_basic.py` + `readback.py`（**先把证据层独立**） | 同上 |
| **P3** | `champion.py` + `candidates.py` + `base.py` + `brief.py` | 同上（real_run 报告里 champion/candidates/base/brief 四段 detail 是逐字段冻结的） |
| **P4** | `attempt.py` 管编排，`persist.py` 收门面；删 `_card_has_variant`（P0-E 审计已标零引用，且与 `loop._card_has_variant` 语义重复） | 全部 25 条 + `pytest Plugins/ops/tests/test_persist.py` |

---

## 6. 每步用哪些 char 测试（速查）

| 拆分动作 | 最小守卫集（快照用例 id） |
|---|---|
| 任何 `loop.py` 公共函数搬家 | 全部 `op-moe-layer-l1__*` / `op-flash-mla__*` / `op-silu-mul__*` |
| `loop.py` 输出/JSON 契约 | `*__status_json`、`*__next_json`（含 `cmd` 命令串）；`*__toolbox_all` |
| `loop.py` 视图/渲染 | `*__status_plain`、`*__queue`；`history_moe__status_json` |
| `loop.py` 账本/claim/base/report | `history_moe__next_json`、`history_moe__report_json`、`history_moe__claim*` |
| `nextstep.py` 任何拆分 | 全部 `*__next_json` + `history_moe__next_json` + `*__status_plain` |
| `persist.py` 任何拆分 | `persist__dry_run`、`persist__real_run` + `test_persist.py` |

> 快照 id 与覆盖矩阵见 `test_characterization.py` 的 `CASES` 表；
> 25 条 = 18 条真实卡输出（3 卡 × 6 命令）+ 5 条带账本历史 + 2 条 persist 报告。

---

## 7. 验收标准与风险

### 7.1 每步验收（缺一不可）

1. `pytest Plugins/ops/tests/test_characterization.py -q` → **全绿（0 failed / 不新增 skip）**；
2. 相关模块单测 + 相关 scripts 测试全绿（loop：`test_loop*.py`/`test_toolbox*`；
   nextstep：`test_nextstep*.py`/`test_required_actions.py`；persist：`test_persist.py`）；
3. `pytest Plugins/ops/tests Plugins/ops/hooks -q` 全量绿（基线 1668 passed / 0 红不下降）；
4. `git diff --stat` 里只有"搬走的函数 + import + re-export"，没有逻辑 diff；
5. 显式路径提交（`git commit -- <路径>`），不碰并行 WIP 的 15 个文件。

### 7.2 风险与对策

| # | 风险 | 对策 |
|---|---|---|
| 1 | **循环 import**：`loop_run → loop → loop_run` | 严格按 §3.2 依赖方向；新模块只 import "更底层"的兄弟，禁止反向；门面 re-export 但不 import 上层 |
| 2 | **按路径加载的模块名冲突**：`_engine("loop")` 在 `sys.modules` 里缓存同名模块 | 新模块统一用 `engine/_loader.sibling` 的 `_ops_engine_<name>` 键；门面保留原名 |
| 3 | **输出脆点**：命令串里的绝对路径、JSON 字段顺序、全角标点 | char 网已冻结；`_agent_cmd`/`_json_line` 抽到 `loop_output.py` 时先跑 L1 子集 |
| 4 | **误碰 `pipeline/`**：新骨架与旧引擎有同名概念（`StageSpec`/`Blackboard`） | P3 只拆旧模块，不 import `pipeline/*`；`git status` 里出现 `Plugins/ops/pipeline/` 即中止 |
| 5 | **`cmd_run` 拆阶段时改行为**：六道门顺序/短路语义很细 | 阶段函数只做"搬 + 传参"，不改条件；每阶段搬完跑现有 `test_loop*.py`；`cmd_run` 的 char 覆盖靠 `history_moe__next_json` 的 `cmd` 与 `self_checks`，真正的 run 路径由现有单测兜底（GPU 真跑留给 P3 后的 attempt） |
| 6 | **快照环境漂移**：快照由 GPU 容器生成，换了 DTK/torch 版本输出会变 | 快照文件头 + 本文件记录规范环境；非 `/opt/dtk` 环境整文件 skip；**不得**在非规范环境 regen |
| 7 | **并行 WIP**：工作树有 15 个早前别家 WIP 文件 | 拆分 commit 显式路径；不 `git add -A`；不 stash 别人的改动 |

### 7.3 目标数字（软性，按实际质量取舍）

- `loop.py` ≤ **900 行**（现 7257）；最大函数 ≤ **180 行**（现 `cmd_run` 979）；
- `nextstep.py` 门面 ≤ **400 行**（现 5225）；`_plan_next_impl` 消失 → 调度器 ≤ **200 行**；
- `persist.py` 门面 ≤ **150 行**（现 2888）；最大函数 ≤ **120 行**（现 207）；
- 三文件合计 ≤ **2000 行**（现 15,370）；engine print 数不增加；
- 全量 pytest 仍 **1668 passed / 0 红**；char 网生成快照后新增
  25 条快照用例 + 4 条结构断言（= **1697 passed**，无 skip）。

---

## 8. 附：特征测试网现状与用法

- 文件：`Plugins/ops/tests/test_characterization.py`；快照目录：
  `Plugins/ops/tests/fixtures/char_snapshots/`。
- **本 commit 状态：快照待 GPU 容器生成**。当前 char 文件的设计是：
  - 非规范环境（无 `/opt/dtk`）→ 整文件声明式 skip；
  - 规范环境但快照缺失 → 逐条 skip（所以"代码先入库、快照随后"不会红）；
  - 快照齐全后 → 逐字节比对，红了给 unified diff。
- 生成/更新（必须在 GPU 容器内、快照变更必须与拆分 commit 分开评审）：

      OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q

- A/B 对比（worktree / git stash 两种方式）写在 `test_characterization.py` 模块
  docstring 的「A/B 指南」一节。
- 已知边界（诚实声明）：
  1. `status --json` 的**人读输出走 stderr**，char 网只冻 stdout（JSON 契约）+
     另用 `status` 纯文本命令冻渲染输出；stderr 里的诊断行不冻（避免环境噪声）；
  2. `runs/` 是 gitignore 的本机账本，复制卡时被排除 —— 真实卡快照冻结的是
     "git 里的卡数据 + 空账本"这一常见新臂起点；带账本的路径由 `history_moe__*`
     合成夹具覆盖，**不是**真实臂的历史数据；
  3. `cmd_run` 的真实测量路径无法在无 GPU 的 pytest 里跑，char 网不覆盖它；
     该路径的守卫是现有 `test_loop*.py` + 后续真臂。
