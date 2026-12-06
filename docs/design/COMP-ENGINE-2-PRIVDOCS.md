# COMP-ENGINE-2：私有 helper docstring 归档

> 这些是 `_` 开头内部函数的说明，源码里已移除（保留在本文档）。


## `caliber.py`

- **`_impl_sha256`** — 卡内实现文件的 sha256（第一个存在的候选）。
- **`_contention`** — 测量窗口是否无争用。preflight 被跳过或没判空闲 ⇒ None（不猜 clean）。

## `card.py`

- **`_as_path`** — 接受 str / Path，统一成 Path。调用点传参习惯不统一（有 Path 有 str）。
- **`_tolerant_yaml`** — `scripts/opverify.parse_yaml` 的按路径加载；拿不到/解析失败返回 None。
- **`_purpose_policy`** — `engine/purpose_policy.py` 的按路径加载（读卡层唯一的 purpose schema 判据）。
- **`_yaml_stamp`** — (mtime_ns, size) 或 None（文件不存在 / 读不到）。
- **`_merge_overlay`** — 把 overlay 里的候选追加进 d["candidates"]，冲突即报错。

## `cli.py`

- **`_engine`** — 按路径加载 engine/ 下的兄弟模块（见 engine/loop.py::_engine 的说明）。

## `constants.py`

- **`_read_yaml`** — 读 YAML；PyYAML 不在/文件坏 → None（调用方走兜底，不抛）。
- **`_scalar`** — `node[key]`；若它是 `{value: ...}`（constants.yaml 的写法）取 `value`。
- **`_num`** — 有限正数 → float；bool/字符串/NaN/0 → None（不猜）。
- **`_read_inspect_vgpr_budget`** — 从校准工具 `inspect_so.py` 读 `VGPR_BUDGET`（同源断言的对端）。
- **`_load`** — 装配全部常量。返回 `(values, sources)`；缺项走 `_FALLBACK`。

## `ctx.py`

- **`_kernel_source_snapshot`** — kernels/ 下源码的 {文件名: sha256} 快照。
- **`_direction_fingerprint`** — 候选方向的指纹（8 位）。读不到就返回 None（不因缺文件失效）。
- **`_records`** — 账本记录。**必须走 paths.db_dir** —— 账本在 `.artifacts` 里， 直接拼 `card/runs/loop` 会永远读到空（实测：本函数此前恒返回 []， 而消费方据此判「本卡没有记录」）。
- **`_must_beat`** — 门槛：题面 definition.json > knowledge/best_known.json 推算。
- **`_plan_phase`** — 调 `nextstep.plan_next` 拿权威判定，映射成 phase。

## `deliverable.py`

- **`_purpose_policy`** — P4-B：purpose 豁免的判据源（engine/purpose_policy.py）。缺失返回 None。
- **`_failclosed_warn`** — 开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。
- **`_bench_std_note`** — note 必须跟随实际口径 —— 写死 event_isolated 会与字段自相矛盾 （DISPATCH-17 实测：measure_mode=event_batched 而 note 写 isolated）。
- **`_shape_name_of`** — 按 params 反查卡里 `shapes.yaml` 的形状名（uuid）。
- **`_impl_rel_ok`** — 这个相对路径能不能被 **harness** 解析？
- **`_same_file_sha_in_card`** — 卡内有没有和 `path` **内容完全相同**的 .py？有就返回那份（可导入）。
- **`_agent_impl_candidates`** — 扫 agent 自己写的实现文件，返回 [(Path, entry, nargs)]。
- **`_c_entry_symbol`** — 从 HIP/C++ 源里取第一个 `extern "C"` 导出函数名。返回 (path, name|None)。
- **`_impl_from_variant_runner`** — 从变体的 runner 反解**真实实现文件:入口**（交付物 `impl` 兜底用）。
- **`_cand_level`** — 候选的 `level`（P0–P4）。**候选没写就 "unknown"**，不猜层。
- **`_ceiling_action_problems`** — 天花板动作类门的问题清单：`(offenders, undeclared)`。
- **`_variant_backend`** — 变体的技术栈（triton / hip / vendor-lib:<name> / unknown）。
- **`_ledger_impl_text`** — 账本记录的 `impl` 字段：变体跑的是**哪个文件:入口**。
- **`_impl_locatable`** — 账本 `impl` 是否指向**卡内真实实现**（A2 ④ 门的判据）。
- **`_impl_file_for`** — 被测实现的文件。优先**本次实际跑的**那个（`--impl-str`），再回落卡声明。
- **`_base_us`** — 本次的 base 中位数（微秒）；取第一档即可（多档时比较器会逐档看）。
- **`_harness_impl_base`** — harness 解析交付物 `impl` 的基准目录 —— 必须与 harness 的 cwd 一致。
- **`_resolve_impl_file`** — 把 impl 的路径部分解析成真实文件：绝对路径 > cwd > 卡根 > 仓库根。
- **`_ast_entry_ok`** — entry 必须是该 `.py` 里真实存在的顶层函数 / 类属性（ast 解析，不 import）。
- **`_split_impl_str`** — 拆 `path:entry  —  说明` → (head, note)。说明是人读的，可以不写； `head` 必须能解析成 `path:entry`，编不出真实实现就 fail-closed。
- **`_verify_impl_contract`** — 校验交付物 `impl` 字段（漏洞 2，fail-closed）。
- **`_keep_better`** — 拿新结果和磁盘上已有的比：**同一 impl 下，只让更快的覆盖**。
- **`_match_row_record`** — 把 bench_std 的一档和本轮账本记录对上（按 median_ms 精确匹配）。
- **`_load_candidates`** — `_CARD.load_candidates` 的本地别名 —— 保持搬来的函数体原样。

## `escalation.py`

- **`_purpose_policy`** — P4-B：purpose 豁免判据（engine/purpose_policy.py，唯一实现）。
- **`_failclosed_warn`** — 开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。
- **`_cand_terminal`** — 候选是否已终结。返回 `(bool, 原因)`。**只认明确记录**，不猜。
- **`_touched_ids`** — 该层账本里出现过的 `(tags, directions)` —— 用来判断候选跑没跑过。
- **`_has_attribution`** — 该层账本里**至少有一条**记录能归属到具体候选（带 tag 或 direction）。
- **`_load_records`** — 读账本（卡内 runs/loop）。只做读，不做判定。
- **`_class_of`** — 候选的 class。优先显式 `class`，其次按 direction 反查 surfaces。
- **`_opt_matrix`** — 懒加载 `opt_matrix`（物理天花板 / 利用率的**单点定义**）。
- **`_perf_targets`** — 懒加载 `perf_targets`（冻结口径 `roofline_view` 的唯一入口，ADR-001）。
- **`_perf_view`** — `roofline_view(card, roof=roof)`；无卡/模块不可用/抛错 → None。
- **`_bound_to_class`** — 读 `bound-to-class.yaml`（bound→class、class→direction 的单一真源）。
- **`_class_members`** — `class → [direction]`。**值就是候选的 `direction` 字段**（防拼错）。
- **`_bound_classes`** — 某 bound 允许的攻击面 class（`bound_to_class[bound].classes`）。
- **`_bound_first_try`** — 某 bound 的 `first_try`（只用于**排序** allowed_dirs，不删其它方向）。
- **`_surfaces_by_level`** — `{level: {direction: class}}`（surfaces.yaml 的 level/class 视图）。
- **`_num`** — 字段转有限 float；转不了（None / NaN / inf / 类型错）返回 None —— 不猜。
- **`_shape_key`** — roofline 的 shape 名（`bound_by_regime` 的键）。取不到 `""`。
- **`_roofline_bound`** — 取 bound（memory/compute/mixed）→ `(bound, 来源, 证据)`；取不到 `("", "", "")`。
- **`_utilization`** — 带宽 / 算力利用率与达成率 → `{bw_util, compute_util, achieved_ratio}`。
- **`_library_gap`** — 库能力不足 → P0 换库是合法首选。返回 `(bool, 为什么)`。
- **`_bottleneck`** — 读卡上的**瓶颈信号**（不猜：没有字段就是 unknown）。
- **`_level_available`** — 该层现在**有活可干**：池里还有非终态候选，且该层未被判走完。
- **`_attr_of`** — 一条记录的 `(level, class)` 归属。**三层回退，不猜**。
- **`_tried_classes`** — 这些记录在 `level` 层「试过哪些 class」。
- **`_lowest_unfinished_level`** — 最低的、有候选且未走完的层（`""` = 没有）。跳级门用它。
- **`_linear_level`** — **旧语义**：第一个「有候选且未走完」的层；全走完 → 最高层的下一层。
- **`_route_surfaces`** — 该层在该瓶颈下允许的攻击面 → `(allowed_classes, allowed_dirs)`。
- **`_route_fallback`** — 三级回退链：首选层池空/走完 → 相邻层 → **最后兜底 P0**。
- **`_route_why`** — 一句话判据（可核：把命中的字段与数值写进 reason）。
- **`_rec_level`** — 记录归属层：`record.level` 缺失/unknown 时，经 candidate/variant/direction 反查。
- **`_dynamic_level`** — **按数据**选层：返回 `(level, reason)`；`(None, "")` = 交给既有回退逻辑。
- **`_route_level`** — `route_level` 的实现（可传入已加载的 candidates/records，省一次读盘）。
- **`_is_elementwise`** — 普通逐元素算子（Triton 完全够用，换语言没有结构性收益）。
- **`_op_blob`** — 卡名 + `candidates.yaml::op` 的小写拼接（算子类别判据的唯一来源）。
- **`_match_tokens`** — 在 blob 里找 token。短 token（≤4 字符）按**词边界**匹配。
- **`_step_up_available`** — 从 lang 起往上找**第一个可用**的档。返回 `(lang, note)`。
- **`_required_language_ideal`** — 强制晋升后的**最低实现语言**。返回 `(lang, reason)`。
- **`_language_exempt`** — 语言轴豁免：**只给「当前冠军复测」与「calibration 认证」**。
- **`_declared_language_mismatch`** — 候选声明 hip/asm，但实现体明显还是 Triton → True（骗门要拦）。
- **`_is_p0_swap`** — P0 换库（换实现栈）—— **不受 P 层晋升/跳级门约束**。

## `floor.py`

- **`_engine`** — 按路径加载 engine/ 下的兄弟模块（见 engine/loop.py::_engine 的说明）。
- **`_num`** — 数字或 None。bool 要挡住：YAML 里 `launch_us: false` 会变成 0/1。
- **`_fill_accounting`** — 把 t_actual / efficiency / remaining / gate 补齐（能补多少补多少）。
- **`_fake_ladder`** — selftest 用的假阶梯：值固定，避免依赖真实标定。
- **`_check_launch_additive`** — launch 地板是加性项：小 kernel 的地板 = 搬运 + 43 µs，不是只算搬运。
- **`_check_below_launch`** — topk 那类「已低于空 kernel 地板」必须老实判 below_floor。
- **`_check_reduction_discount`** — 归约折扣必须真的放宽地板，否则成熟实现会算出 +50% 假空间。

## `gpu_window.py`

- **`_sibling`** — 加载 engine/ 下的兄弟模块；加载失败返回 None（**不许让检查器自己崩**）。
- **`_caliber`** — engine/caliber.py（HCU 采样 + CONTENTION_PCT 的权威实现）。
- **`_paths`** — engine/paths.py（artifact 目录的唯一真源）。
- **`_run`** — 跑一条读命令；失败返回空串（与 caliber._run 同语义，不抛）。
- **`_parse_hy_smi`** — 解析 `hy-smi` 行 → {卡号字符串: HCU%}。解析不了的卡不出现。
- **`_hcu_values`** — 把采样列表收敛成数值列表（None/非法值剔除 —— 读不到不等于 0）。
- **`_run_dir`** — 本轮 artifact 的 runs/loop 目录（读/写都走 engine/paths.py 的唯一真源）。
- **`_retry_hint`** — 可执行的重试提示（agent 照抄即可；含采样命令）。
- **`_entry_from_mark`** — 窗口标记 → blocked 五字段（与 plan/blocked.py 同结构）。

## `guard.py`

- **`_norm`** — 归一化路径：消 `.`/`..`/重复斜杠，统一分隔符。**不解析符号链接**。
- **`_artifact_reason_one`** — 单一（未解析链接的）路径判定。
- **`_fnmatch`** — 极小的 fnmatch 子集（只支持 `*.ext` 和 `*`），避免 import fnmatch 的意外语义。

## `ledger.py`

- **`_card`** — 按路径加载 card 模块（见 engine/loop.py::_engine 的说明）。
- **`_real_card_dir`** — workspace 副本路径 → **主仓**卡路径（DISPATCH-14 §1）。
- **`_f`** — 兼容 dataclass（属性）与 dict（键）两种 record —— 两个入口各用一种。

## `loop.py`

- **`_reject`** — 统一拒绝文案：`[rule_id] 拒绝跑：<原文>`（幂等：已带同一前缀不重复加）。
- **`_engine`** — 按路径加载 engine/ 下的兄弟模块；**文件不存在时返回 None**。
- **`_sibling`** — 兼容旧 loop_*.py 内部的兄弟加载名；实现只剩 _engine 一份。
- **`_agent_cmd`** — **给 agent 的命令**：脚本路径绝对化。这是唯一入口。
- **`_FallbackCard`** — `engine/card.py` 缺失时的最小读卡器 —— **只用于单文件部署**。
- **`_load_measure_mode`** — 加载 scripts/tools/measure_mode.py —— measure_mode 的**唯一真源**。
- **`_load_caliber`** — 加载 `engine/caliber.py`（五元组）。与 `_load_measure_mode` 同一套路。
- **`_want_json`** — 命令行是 dest=json_out，少数老调用方/测试用 json= —— 两者都认。
- **`_json_line`** — 把一段已序列化的 JSON 写到真正的 stdout，并标记「本命令已给过契约行」。
- **`_json_default`** — `json.dumps(default=)`：YAML 日期 → ISO-8601 字符串。
- **`_json_dumps`** — **输出**用 `json.dumps` 的统一入口：默认带 `_json_default`（日期 ISO 化）。
- **`_json_child_stdio`** — --json 模式下把**子进程**的 stdout 也挪到 stderr。
- **`_rel_to_card`** — 机器读输出里的相对路径：能相对卡目录就相对，退不回则原样给绝对路径。
- **`_load_floor`** — 延迟加载 engine/floor.py（拿 Floor 对象给报告用）。
- **`_nextstep`** — 延迟加载 engine/nextstep.py（本仓没有 packaging，按路径加载）。
- **`_claimable_mode`** — 某个 `measure_mode` 能不能当「可 claim 的结论」。
- **`_baseline_name`** — 基线名：`defaults.base`，或 `bench_args` 里的 `--base <name>`。
- **`_baseline_info`** — (基线名, role)。**role 只从 variants.yaml 真取**，取不到返回空串。
- **`_baseline_forbidden`** — 基线名是否命中 `baseline-policy.yaml::forbidden_impl_patterns`（E27）。
- **`_mirror_ledger`** — 把权威记录双写一份到 `<卡>/runs/loop/<date>.jsonl`（**兼容副本**）。
- **`_bound_map`** — 读 bound-to-class.yaml（derive 的 bound → 可试的攻击面 class）。
- **`_class_of`** — direction(surface id) → class。
- **`_caliber_get`** — 读口径字段，容忍 thermal/state 两种写法与布尔值。
- **`_record_caliber`** — 把记录里的口径补齐成一个 dict。
- **`_least_loaded_gpu`** — 没有显式指定卡时，选当前 HCU 占用最低的一张。
- **`_card_tol_mode`** — 卡声明的容差口径（contract.tolerance.vs_fp32_ref.mode），读不到返回 None。
- **`_card_max_ulp`** — 卡自己声明的 ULP 上限（contract.tolerance.vs_fp32_ref.max_ulp），没有就用默认。
- **`_significant`** — (significant, ratio, why) —— **委托给 judge()，不再自己算一套**。
- **`_write_back_base`** — 把晋升结果写回卡片（保守：只改 base 那一行 + 补 role，不动别的）。
- **`_read_best_known`** — 读 `<卡>/knowledge/best_known.json`；读不到 / 格式不认识 → `{}`（不抛）。
- **`_known_bests`** — knowledge → `{shape: {variant, ms, iters, impl_sha256}}`。
- **`_target_shapes`** — 本轮 A/B 实际要测的形状档，**从卡声明的 bench_args 读**（不猜）。
- **`_task_target_card_warning`** — **跑错卡**提醒：与 `cwd/tasks/*/task.md` 里写的目标卡不一致时返回警告文案。
- **`_known_variant_tags`** — 卡的已注册变体名（`_common.py` 的 `VARIANTS` 元组 + `HIP_VARIANTS` 字典）。
- **`_synth_calibration_candidate`** — 为「**已注册变体**但不在候选队列」的 tag 合成一个 calibration 候选。
- **`_bump_direction_in_text`** — 在 candidates.yaml 文本里把 `direction` 的 refutes+1；达上限改 exhausted。
- **`_failclosed_warn`** — 开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。
- **`_bump_direction_refutes`** — 把本轮**确证证伪**的候选方向回写入 `<卡>/candidates.yaml`（每 tag 一次）。
- **`_backfill_calibration_classes`** — 给**老卡上已存在的** calibration 候选补 `class`（归因门需要）。
- **`_autosynth_known_variants`** — 把 tags 里「已知变体但未登记」的补进 `cands`/`declared`；返回补上的列表。
- **`_champion_remeasure_problem`** — 重测 **champion**（即使换弱 base）不产生新结论 —— 返回问题文案；空 = 放行。
- **`_self_compare_problem`** — 候选 == 当前 base（且没显式指定对照）时的问题文案；空 = 没问题。
- **`_card_variant_names`** — 卡的已知变体名集合（candidates.yaml 的 `variant` + `defaults.base` +
- **`_read_promoted_base`** — 上一轮的晋升基线。两个位置：
- **`_base_source_identity`** — base 源码身份：knowledge 记了 `impl_sha256` 就核对卡内实现文件。
- **`_resolve_run_base`** — 解析本轮 base：**默认取 knowledge 的当前最强**，显式覆盖必须留痕。
- **`_apply_base_to_defaults`** — 把解析出的 base 写进本轮真正传给 ab.py 的 `defaults`（含 bench_args）。
- **`_base_record_fields`** — 一条记录里必须留痕的 base 元数据（`--base-impl` 覆盖也要一眼看出来）。
- **`_downgrade_decision`** — base 不是当前最强 ⇒ `ACCEPTED_*` 一律降级，**不许叫 ACCEPTED**。
- **`_is_suspect_inconclusive`** — INCONCLUSIVE 但相对变化 ≥1% → **可疑收益**，必须加采样重测。
- **`_should_downgrade`** — base 不是当前最强时是否要降级判定。
- **`_check_base_role`** — P0-2：基线必须是可作性能对比的角色。
- **`_cid_of`** — 变体名 → 候选 id 的反查。没有映射就返回 None。
- **`_bn_signal`** — 从 roofline.json 读 bottleneck signal（M2.5 diagnose.py 的产出位置）。
- **`_falsified_of`** — decision → falsified 三态的**唯一映射**（v4 螺栓 B1）。
- **`_report_fragments`** — `report.md` 的命名片段（`<!-- name -->` 分隔）。
- **`_mcp_calls_this_round`** — 扫当前会话 transcript，返回本轮调过的 MCP 工具名集合。
- **`_evidence_filled`** — evidence 段填了吗。只看非注释、非空的实质行。
- **`_shape_section`** — B4：逐档耗时表（base vs cand），**每档独立一行，禁止跨档对比**。
- **`_check_evidence_gate`** — B3：report 的「依据」段填了吗。返回 (ok, why)。
- **`_base_health`** — 本次 retested 分母健康吗。返回 {ok, deviation_pct, history_ms, why}。
- **`_read_history`** — 读 baseline_history.yaml（只追加，不改历史）。没有就返回 []。
- **`_latest_record_for`** — runs/loop/*.jsonl 里该 tag 的最后一条记录。
- **`_five_tuple_of`** — 五元组：记录里有就用记录的，否则回落到卡内 results/bench_std.json。
- **`_bench_std_roots`** — `bench_std.json` 的可能位置，**按真臂优先级**排。
- **`_write_variant_promotion`** — variants.yaml：给新 base 补 role: competitor + promoted_* 审计字段。
- **`_append_history`** — baseline_history.yaml：**缺文件先拷模板**（模板带字段说明），再追加一行。
- **`_selfdev_precheck`** — 自研层纪律前置校验（吸收纪律 1/2/4 + §10.5 四字段 + 已知硬结论）。
- **`_surface_json_rows`** — 把 enumerate 的人读行翻成机器读的攻击面列表。
- **`_scenarios_json`** — scenarios.yaml 的机读形态。`priority` = 场景内给定的优先序（第几条先试）。
- **`_enumerate_by_scenario`** — 按场景列出攻击面优先序——回答「这个场景该先试哪几条」。
- **`_budget_line`** — 剩余预算一行。harness 注入 `OPBENCH_DEADLINE_TS`（绝对 unix 秒）。
- **`_next_v2_block`** — W1（V2-WIRING-PLAN）：`next --json` 的 v2 只读影子块 → (block|None, warning)。
- **`_v2_prompt_enabled`** — 只有显式 ``OPS_V2=prompt`` 才让 `next` 追加 v2 prompt 段（与 `status` 同一个开关）。
- **`_next_stage_tool`** — `next` 的 stage 工具映射 —— 与 `cmd_status` 的 ``_stg_map`` 取同一套值。
- **`_next_v2_prompt_segment`** — FIX11：`next` 非 JSON 输出末尾要追加的 v2 prompt 段 → ``str``。
- **`_chain_cmd_safety`** — `do --exec` 执行前检查 → (ok, why)：防递归、防「不是命令的命令」。
- **`_cmd_do`** — `loop.py -C <卡> do [--exec] [--json]` —— 把协调器收口成一条命令。
- **`_knowledge_lines`** — `status` 的知识层行：每形状一行，形如
- **`_knowledge_json`** — `status --json` 的 knowledge 段：只给数，**不参与证据/轮次判定**。
- **`_brief_line`** — status 第一屏的「简报」一行：**先读这个再动手**。
- **`_ctxmod`** — 惰性加载 `engine/ctx.py`。失败返回 None，**绝不抛**。
- **`_ctx_line`** — status 第一屏的进度行。失败返回空串（**绝不因为 ctx 崩 status**）。
- **`_budget_from_records`** — 从账本最近一条的 ts 推「这一轮已过了多少秒」→ 余量。
- **`_budget_left_s`** — 剩余预算秒数（读 OPBENCH_DEADLINE_TS 环境变量）。拿不到返回 None。
- **`_blocked_entry`** — 造一条阻塞；`plan.blocked` 不可用时返回 None（调用方过滤）。
- **`_blocked_merge`** — 去重合并（`plan.blocked` 不可用时原样返回非空项）。
- **`_blocked_lines`** — 人读行；`plan.blocked` 不可用时给一行兜底（不许静默消失）。
- **`_gpu_blockers`** — FIX10：GPU 窗口标记 → `gpu.busy` 五字段（next/status 共用；失败返回 []）。
- **`_gate_blockers`** — `status` 的阻塞全量 = plan 的阻塞 + **运行期才会撞到的门**（P4-C）。
- **`_status_records`** — `status` 的账本视图：**与 `next` 同源**（本轮 `.artifacts` + 卡内历史）。
- **`_queue_json`** — `queue --json` 的形状：方向预算 + 待做 + 停滞 + 已判死。
- **`_five_tuple`** — 五元组行。实现在 engine/caliber.py 的 `FiveTuple`（口径的东西归口径管）。
- **`_env_fingerprint`** — 环境指纹：复现的前提。取不到就写 unknown，不编。
- **`_probe_log`** — probe 的日志一律走 stderr：`--json` 时 stdout 必须只有一段 JSON。
- **`_probe_set_opt`** — 把 `--opt value` 写进 argv 列表：有就替换值，没有就追加。
- **`_probe_drop_opt`** — 从 argv 列表里摘掉 `--opt value`（probe 自己决定 json/rounds）。
- **`_probe_env`** — 选卡环境（与 cmd_run 同一套优先级，但不改 cmd_run）。
- **`_probe_floor`** — 尝试算地板；算不出返回 None（**不编**）。
- **`_probe_skip_notes`** — 收集 ab.py **主动声明**的跳过说明，返回 {变体名: 原因}。
- **`_probe_hip_variants`** — AST 读 <卡>/_common.py 的 `HIP_VARIANTS`：{变体名: .so 文件名}。
- **`_probe_skipped`** — `请求集合 − 返回集合`，逐个给出**具体、可执行**的原因。
- **`_cmd_toolbox`** — `loop.py toolbox` —— 工具清单的唯一入口（实现在 engine/toolbox.py）。
- **`_norm_scope`** — change_scope 归一（只用于比较异同）：list 拼成分号串，压连续空白。
- **`_ensure_dirty_order`** — 把 `INCONCLUSIVE_DIRTY` 插进判定序，返回**新 list**（不改 loop.py 的 order 表）。
- **`_ledger_roots`** — 候选账本根（按优先级去重）。
- **`_read_ledger_records`** — 读本卡账本（旧→新、去重）。坏行/读不到一律跳过（fail-open，不拦跑）。
- **`_base_history`** — **该 base 自己**在同 shape / 同口径下的历史 base_ms（旧→新）。
- **`_contended_evidence`** — 本轮采样是否落在 contended 窗口。返回原因列表（空 = 没发现争用证据）。
- **`_dirty_retry_hint`** — 脏采样 → 可执行的重测提示（写进记录 retry_hint，next/人读都用得上）。
- **`_base_trust_for_run`** — `base_trust` 的本轮缓存（同 shape/base_ms/口径 只扫一次账本）。
- **`_decide_variant`** — 单变体判定（搬自 cmd_run 判定段）：decide/脏分母熔断/降级/e2e/best 跟踪 + 表格行。
- **`_record_variant`** — 单变体记账（搬自 cmd_run 记账段）：记录装配 + 五元组回填 + append_record。
- **`_fake_card_dir_problem`** — `-C` 指向"任务名当卡目录"的自建卡 → 返回问题文案；空 = 正常卡。
- **`_flush_purpose_warnings`** — 把读卡层登记的 purpose 补登提示投递到 stderr（真实运行路径唯一输出口）。
- **`_retired_paired`** — paired（四轮 AB/BA 配对测量）已随 COMP-ENGINE 压缩下线；CLI 形状保留一版。
- **`_retired_ablate`** — ablate（冠军 top-2 归因）已随 COMP-ENGINE 压缩下线；CLI 形状保留一版。
- **`_run_shape`** — 这个 run 对应哪个 shape（优先级：run.shape > ab.shape > shape_names[i]）。

## `mcp_tool_owners.py`

- **`_registry`** — 按路径加载单一真源 `Plugins/ops/tools/registry.py`。
- **`_build`** — registry → 旧形状（MCP 注册名作键，含兼容 alias）。

## `nextstep.py`

- **`_finish`** — preflight 的统一收尾：写缓存 + 返回。
- **`_real_hip_candidates`** — 真正交付了 HIP 实现的候选（声明 hip 且实现体不是 Triton 伪装）。
- **`_attach_required_actions`** — 给 plan 的 `detail` 补 `required_actions` —— **本轮必做的动作清单**。
- **`_plan_exempt_refs`** — 计划引用了哪些 exempt-purpose 候选（返回 [(name, purpose)]；空 = 干净）。
- **`_plan_without_exempt`** — 按「候选队列去掉豁免 purpose」重算一次计划（不改进程级缓存/不写盘）。
- **`_purpose_exempt_guard`** — next 的 purpose 闸门：豁免件不能成为「实现/claim/promote」的推荐对象。
- **`_analyze_gate`** — analyze 判定器是否可以跑（False = 该 phase 一定返回 None）。
- **`_ablate_gate`** — ablate 判定器是否可以跑（False = 该 phase 一定返回 None）。
- **`_fragments`** — `next_step.md` 的命名片段（`<!-- name -->` 分隔）。
- **`_block`** — 一段「空行 + 标题 + 缩进条目」；items 为空就整段消失。
- **`_empty_critical`** — 渲染上下文里**必须有值却没有**的关键字段（已去重保序）。
- **`_orphan_placeholders`** — 模板里出现、但 ctx 没有对应键的 `{{key}}`（去重保序）。
- **`_tell`** — 把渲染自检的发现报到 stderr。不抛 —— `next` 仍要给出可读文本， 但**不再静默**：说清是「值空」还是「模板键在 ctx 里不存在」。

## `opt_matrix.py`

- **`_load_bw_tiers`** — 读 M 分档表。文件读不到就用内置默认（同一份数值）。
- **`_load_floor`** — 读 floor 侧的达成率（`floor.py` 的产物，若有）。
- **`_is_hygon`** — 判断是不是海光 DCU（P2 tile 搜索近死路）。只认明确标识，不猜。
- **`_achievable_quality`** — achievable 分母的证据质量：`authoritative` / `lower_bound` / `unknown`。
- **`_inputs_achievable`** — 读 `<卡>/roofline_inputs.json` 的 achievable_tf（权威同形状实测可达）。

## `perf_evidence.py`

- **`_failclosed_warn`** — 开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。
- **`_resolve`** — 把记录里的 `rel` 解析成真实路径。
- **`_pmc_freshness`** — (是否新鲜, 说明)。优先用记录自带的 profiled_files 逐个重算，mtime 兜底。
- **`_isa_sidecar_for`** — 找这条 ISA 对应的 sidecar：同名优先，其次 `isa_file` 指向它的记录。

## `perf_targets.py`

- **`_failclosed_warn`** — 开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。
- **`_opt_matrix`** — `engine/opt_matrix.py`（阈值与触顶判定的**唯一**来源）。
- **`_leb_bw_from_ledger`** — 从账本最新**可 claim** 记录算实测带宽。返回 `(bw_gbs|None, source)`。
- **`_f`** — 转 float；None/bool/非数/NaN/inf → None（**不把坏值当 0**）。
- **`_pick_shape`** — 选 roofline 描述的那一档 shapes.yaml。
- **`_ledger_best_us`** — 账本里最快的一条**可 claim** 实测耗时（µs）。取不到返回 None。
- **`_bw_actual`** — `(actual, source, is_lower_bound, missing)`。
- **`_ceiling_tf`** — `(max_tf_at_current_grid, kind, upgrade_path, note)` —— 当前**结构**上限。
- **`_inputs_doc`** — `<卡>/roofline_inputs.json`；读不到返回 {}（缺 = 未知，不构造）。
- **`_view_shape`** — view 用的形状名：roofline.shape 优先；否则 inputs 只有单档时用它。
- **`_pick_measured_us`** — `(measured_us, path)`：**与 FLOPs 同范围**的实测输入（自我声明口径）。
- **`_den_quality`** — 分母证据质量：`authoritative` / `lower_bound` / `unknown`。
- **`_is_structure_number`** — 这个 `achievable_tf` 是不是**结构上限**（而不是达成率分母）？
- **`_denominator`** — 按 `DENOMINATOR_POLICY` 取 achievable_tf（严格逐档，缺了不猜）。
- **`_ceiling_block`** — 结构上限（`ceiling.max_tf_at_current_grid`，缺了退 occupancy/grid 界）。
- **`_flops_of`** — `(FLOPs, basis)`：模型算力分子；`mmas × 8192` 与 `flops` 二选一。
- **`_achieved_candidates`** — achieved_tf 的候选来源，**按同步范围可信度排序**。
- **`_achieved_conflict`** — 候选 achieved 与**同范围**硬证据矛盾吗？返回原因（空=通过）。
- **`_achieved_block`** — 按候选顺序取第一个**通过一致性检查**的 achieved；全不过 → unknown。
- **`_best_ledger_layer_us`** — 账本里**可采纳**记录的最快整层耗时（ms→us）；没有返回 None。
- **`_sync_achieved_from_counts`** — 没有线性缩放参考点时，**直接从 mmas/flops 算** achieved_tf 并落盘。

## `persist.py`

- **`_load_package`** — 按路径加载 `engine/persist/` 包（三种加载方式下都能用，口径同 loop._engine）。

## `propose.py`

- **`_roof_block`** — roof 三行（地板 / 几何 / 达成）；没有 derive 模型时整块为空。

## `selfdev.py`

- **`_decisions`** — 判定字符串的唯一解释处（见 engine/decisions.py 的 docstring）。
- **`_agent_cmd`** — 给 agent 的命令：脚本路径绝对化（与 loop.py::_agent_cmd 同规则）。
- **`_cta_per_cu`** — 当前**真实 launch** 的 CTA/CU（§10.1 tile 重扫 guard 用）。
- **`_is_baseline`** — 基线候选（参照物，不是"改动"）。纪律 1/4/§10.5 对基线不适用。
- **`_change_scope_parts`** — 按业主规格数 `change_scope` 声明的改动个数（唯一实现处）。
- **`_is_forge`** — 机器生成的 sweep 变体（advance.forge_next 的产物）。
- **`_auto_cost_account`** — 机器派生的成本账：`_auto: true` + `verdict` 只能是 unknown。
- **`_derive_generic_disciplines`** — 手工候选的纪律字段派生：**只写形态，不下判断**。
- **`_effective_cand`** — (候选对象, 派生说明)。forge 变体在缺失处补派生字段；fusion 派生直接报错。
- **`_jsonl_evidence`** — 读 `<卡>/runs/<sub>/` 下的 append-only 证据流，返回 [(path, rec), ...]。
- **`_card_of_record`** — 为一条记录定位卡目录；定位不到返回 None（不猜、不扫全盘）。
- **`_significant_fn`** — 取 3×MAD 判据的唯一实现（`loop._significant`）。
- **`_sig`** — (significant, why)。复用 loop._significant（3×max(MAD) 的唯一实现）。
- **`_json_flag`** — loop.py 的 --json 用 dest=json_out；独立 CLI 用 json。两者都认。
- **`_emit_contract`** — 把契约行写到**真正的 stdout**（loop.main() 在 json 模式下把 stdout 换成 stderr）。

## `signals.py`

- **`_claimable_mode`** — 口径能不能 claim —— 调 `scripts/tools/measure_mode.py::claimable`（唯一真源）。
- **`_rec_shape_name`** — 记录属于哪个形状（`pub-2048` 这种档位名）。**与 `nextstep.rec_shape_name`
- **`_floors_from_roof`** — derive 产物里**没有 `floors_us`** 时，从它自己的数里拼出四条地板。
- **`_lds_ratio_from_roof`** — `context.launch.lds_per_cta_kb` ÷ constants.yaml 的每 CU LDS（KB）。
- **`_constant`** — 读 `op-roofline/constants.yaml` 的一个数；读不到返回 None（不猜）。

## `stage_prompt.py`

- **`_num`** — 真数字（排除 bool：`isinstance(True, int)` 是 True，会骗过数值判断）。
- **`_gpu_window`** — 加载 engine/gpu_window.py（FIX10）；失败返回 None（不许让任务卡崩）。
- **`_roofline_view`** — `perf_targets.roofline_view(card)` —— gap/可及率的**唯一口径**（ADR-001）。
- **`_v2_enabled`** — 只有 ``OPS_V2=prompt`` 才开启；env 读不到/取值非法一律视为未开启。
- **`_render_v2_segment`** — v2 附加段：Blackboard → ``compose.plan_next`` → 整轮 prompt（≤max_lines 行）。

## `strategy.py`

- **`_impl_chain`** — baseline 的实现链：`baselines/<tag>.py` 以及它 import/load 的 .py（最多 depth 跳）。
- **`_backend_of`** — 按**代码证据强度**判后端（避免 docstring 里提到 lightop/库名就误判）。
- **`_roofline_view`** — `perf_targets.roofline_view(card)`（ADR-001 唯一口径）；失败 → None。

## `strategy_memory.py`

- **`_now`** — 带时区的本地时间（与卡内其它记录同口径）。
- **`_key`** — 去重键。对残缺条目也容忍（不抛），否则一条脏数据会让整张卡写不进去。
- **`_norm_entry`** — 校验并补齐一条记忆。`base` 是同键旧条目（更新时沿用缺省字段）。
- **`_write`** — 原子写回（先写 `.tmp` 再 replace，防中途崩出半个 JSON）。

## `tool_evidence.py`

- **`_render_module`** — 按路径加载 `instrument/render.py`（严格模板渲染器）。

## `toolbox.py`

- **`_registry`** — 按路径加载 `Plugins/ops/tools/registry.py`（本文件不 import engine 兄弟模块）。
- **`_disp_width`** — 终端显示宽度：CJK 宽字符算 2 列（对齐用）。
- **`_stages_text`** — `--all` / `--show` 的「适用状态」列。
- **`_instrument`** — 加载 `Plugins/ops/instrument/__init__.py`（playbook 渲染器）；失败返回 None。
- **`_tpl_render`** — 严格模板渲染（`instrument/render.py`，按路径加载，见 `_instrument`）。
- **`_playbook_context`** — 给 playbook 模板的上下文：脚本绝对路径 + 卡绝对路径 + repo 根。
- **`_card_arg`** — 把卡目录换成命令里可复制的绝对路径。

## `v2_shadow.py`

- **`_pipeline`** — 惰性 import `pipeline.shadow` / `pipeline.compose`；失败抛出（调用方降级）。
- **`_rule_ids`** — 阻塞项 → ``rule_id`` 列表（dict / 对象两种形态都收；保持原顺序）。
- **`_blocked_brief`** — 阻塞项 → 短摘要（robot 消费只需要 rule_id / 满足方式 / 可重试）。
- **`_summarize`** — ``ComposeResult`` → v2 块（JSON 安全；不嵌 prompt 正文）。

## `plan/actions.py`

- **`_instrument_command`** — 走 `instrument/prompts/commands.yaml` playbook 渲染命令。
- **`_has_instrument_command`** — playbook 里有没有这条模板（没有就退回字面量，不抛异常）。
- **`_known_best_variant`** — `knowledge/best_known.json` 里记录的当前最强变体名（没有就 None）。
- **`_route_perf_view`** — A4 路线门用的**冻结口径**（`perf_targets.roofline_view`）。
- **`_route_eval_hint`** — A4（2026-12-03）· **路线分流门** —— achieved/achievable 太低时必须先做路线评估。
- **`_tool_registry`** — 按路径加载 `Plugins/ops/tools/registry.py`（单一真源；缺了返回 None）。
- **`_tools_hint`** — 渲染「本步该用的工具」。空字符串 = 本步没有对应工具。
- **`_tool_cmd`** — 按 `toolbox.TOOLS` 渲染一条工具的**可复制命令**（绝对路径、{card} 已换）。
- **`_pending_segment_tag`** — 已登记的 pending 分段 HIP 候选（impl-hip-gemm1/2）→ id；没有则空串。
- **`_remeasure_actions`** — 账本里**可疑 INCONCLUSIVE** → `{"kind":"remeasure"...}` 动作（最多 3 条）。

## `plan/blocked.py`

- **`_clean`** — 把任意值收敛成单行短文本（JSON 快照稳定，不塞超长 reason）。
- **`_detail_entries`** — `detail` 里的兼容字段（ablate/promote/champ blocked_by / perf_gate / language）。

## `plan/common.py`

- **`_load`** — 加载 engine/ 下的兄弟模块（key `_ns_<name>`；失败不留缓存）。
- **`_failclosed_warn`** — 开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。
- **`_load_candidates`** — `candidates.yaml` → candidate dict 列表（P0-B 回归修复）。
- **`_decisions`** — 判定字符串的唯一解释处（`engine/decisions.py`）。
- **`_slug`** — 把库名/候选 id 变成可做文件名的片段（`aiter-ck-moe` → `aiter_ck_moe`）。
- **`_q`** — shell 转义（命令要能直接复制执行 -> 含空格的卡路径必须引起来）。
- **`_loop_cmd`** — 生成一条 `python3 -I <loop.py> -C <卡> <args...>` 命令。
- **`_rel`** — 卡相对产物名（`<卡>/roofline.json` 口径，给 upstream/downstream 用）。
- **`_need`** — `detail.need` —— **我拿不到**的东西（题面/数据/字段），得由人/外部提供。
- **`_manual`** — `detail.manual_steps` —— **要你动手**的事（写代码/填 YAML/改配置）。
- **`_fix_steps`** — 预检问题 → 「要你动手」的具体步骤（只分类，不改问题本身）。
- **`_jsonl_records`** — 读 `<卡>/runs/<sub>/*.jsonl`（ablate/paired/isa 这类旁路证据）。
- **`_num`** — 真数字（排除 bool：`isinstance(True, int)` 是 True，会骗过数值判断）。

## `plan/context.py`

- **`_PlanCtx`** — 一次 `plan_next()` 判定的上下文（原 `_plan_next_impl` 的前置计算 + 共享状态）。
- **`_prepare_candidates`** — 原 L3406–3436：已封方向过滤 + 硬前提预筛 + 已完成变体集合（可能有 stderr 诊断）。
- **`_prepare_budget`** — 原 L3440–3487 的预算计算段（只算 `_budget_low/_left_s/_budget_critical`）。
- **`_prepare_champion`** — 原 L4216–4221：冠军链头部变量（tag/cand/c_ms/_head/last_round）。
- **`_prepare_closing`** — 原 L4764–4769：收尾三分支的 `_queue_empty` / `_has_run`。
- **`_route_done`** — 该层是否走完（新判据，card-aware）—— 每个 level 每次只算一次。
- **`_perf_gate_plan`** — 性能目标门的**唯一出口**：未达标 → 「继续优化」的 implement；否则 None。

## `plan/decisions.py`

- **`_plan_next_impl`** — 算出下一步（12 类 task_type 判定器，ARCH-COORDINATOR §3）。

## `plan/plans.py`

- **`_knowledge_note`** — 「本轮 vs 卡内已知」的一句话。只进 why，不改变任何判定（原逻辑搬过来）。
- **`_run_key`** — ab_test 排序：低于路由层最后 → 走完的最后 → **=req 最高优先级**

## `plan/preflight.py`

- **`_load_common_module`** — 加载卡的 `_common.py`（带缓存）。返回 (module, problems)。
- **`_preflight_fingerprint`** — preflight 依赖的全部输入文件的指纹。

## `plan/roofline.py`

- **`_pmc_num`** — PMC 计数字段 → 数值；缺失/布尔/非数 → None（**不是 0**）。
- **`_show_num`** — 数值 → 文案写法；缺字段写 `?`（未知不是 0）。
- **`_norm_resource`** — 资源名归一：`LDS` / `lds_bytes_pmc` / `shared` → `lds`。
- **`_narrated_resources`** — 叙述句里说的 limiter 资源（按出现顺序去重）。
- **`_pmc_real_limiter`** — PMC 判的真实 limiter → (短名|None, 依据|"", 驻留数 dict, 备注)。
- **`_first_shape`** — 给 derive 用的档位名。没有就返回 ""。
- **`_derive_model`** — 卡该用哪个 derive 模型。
- **`_model_needs_card_inputs`** — 这个模型是不是必读逐卡 `roofline_inputs.json`（读模型自己的 MODEL_SPEC）。
- **`_card_roofline_inputs`** — `<卡>/roofline_inputs.json` 读得出 dict 就返回；没有/读不出返回空 dict。
- **`_needs_missing_card_inputs`** — 这张卡**确定**会用逐卡模型、但缺 `roofline_inputs.json` 吗？
- **`_has_floor_source`** — 这张卡**有没有** explore 能用的地板来源（derive 模型 / atlas 卡）。
- **`_pmc_reading_present`** — 这张卡**现在**有没有可用的 PMC 读数（`_stage_evidence_present(card,"pmc")` 的别名）。
- **`_stage_evidence_present`** — 这个**阶段**有没有留下物证。返回 `{ok, reason, source, stage}`。

## `plan/route.py`

- **`_level_of`** — 候选的优化层。**没标就返回 ""**，绝不猜。
- **`_level_rank`** — P0=0 < P1=1 … < P4=4；**没标层排最后**（不是排最前）。委托 escalation。
- **`_level_nogain_streak`** — 委托 escalation。
- **`_level_exhausted`** — 该层是否已判走完（**旧判据**：同层连续 2 次 NO_GAIN）。
- **`_level_done`** — 该层是否**已经没得做**（card-aware，**新判据**）—— 委托 `level_spent`。
- **`_route_snapshot`** — 当前卡的瓶颈路由结论（`escalation.route_level` 的薄包装）。
- **`_route_detail`** — 进 `plan.detail.route` 的**稳定快照**（只有对外承诺的五个字段）。
- **`_route_kind`** — 瓶颈种类（`unknown` = 没有可核信号 → **必须完全退化旧行为**）。
- **`_route_level`** — 路由要求的**最低可做层**（空串 = 没有路由结论，走旧语义）。
- **`_below_route`** — 候选层**低于**路由层 `req` → `run` 的强制晋升门一定拒。
- **`_is_p0_swap_cand`** — P0 换库候选（换实现栈）—— 不按层阶梯/层走完判据过滤。
- **`_hip_scaffold`** — 这张卡**实际**有哪些 HIP 脚手架。缺失的键不返回（不编造路径）。
- **`_hip_delivered`** — 卡里是否已有**真 HIP 产物**（HIP 本体源或 impl-hip-native 有效记录）。
- **`_candidate_sort_key`** — 挑候选的排序键：**低于路由层的排最后** → 该层是否走完 → 层级 → priority。
- **`_skip_level_note`** — 选了高层候选时，显式说明**跳过了哪些低层、为什么**（业主 B3 判据）。
- **`_other_workable`** — 池子里还有没有**没被前提否决**的候选。

## `plan/state.py`

- **`_jsonl_in`** — 读一个目录下所有 `.jsonl`。坏行跳过，不抛。
- **`_run_ledger_dir`** — 本轮**真账本**的目录（`.artifacts/<arm>/<卡>_<run>/runs/loop`）。
- **`_claimable_mode`** — 调 `scripts/tools/measure_mode.py::claimable`（唯一真源）。
- **`_smallest_shape`** — 取 shapes.yaml 里元素数最小的那档，smoke 用（不碰大形状）。
- **`_bench_std_belongs`** — `bench_std.json` 是不是**这张卡**的交付物（防读到别人的 results/）。

## `plan/tasks.py`

- **`_task_def_files`** — 目录里有哪些题面文件（固定顺序 `definition.json`, `workload.jsonl`）。
- **`_norm_task_name`** — 名字归一：小写、`_`→`-`、去掉 `op-` 前缀（卡名常带、题名不带）。
- **`_name_hits_card`** — 题名与卡名是否**互含**（容忍 `op-` 前缀 / 档位后缀差异）。
- **`_task_dirs_under`** — `<root>/tasks/*/` 里**能当题面输入**的子目录（跳过噪声，**不递归**）。
- **`_pick_task_dir`** — 多个 `tasks/*/` 命中时的取舍（**先名字，后 mtime**）：
- **`_candidate_of`** — 按候选 id 找候选；找不到再按**变体名**找一次（不猜，只做反查）。
- **`_methods_trace_hint`** — 给 ablate 的 implement 提示：方法名在源码里找不到痕迹时提一句。
- **`_perf_gate`** — 收工门：`(blocked, why, ev)`。blocked=True ⇒ **不许 stop**。
- **`_r4`** — 比例 → 4 位小数（进 plan detail；None 原样，不把未知写成 0）。
- **`_pdump`** — 性能目标的**紧凑快照**（进 `plan["detail"]` / `--json`，不塞整个 metrics）。
- **`_perf_steps`** — 「继续压」要动手做什么 —— 全部来自卡片自己的数据，不写通用鸡汤。
- **`_perf_need`** — 目标不可判定的项 → 「需要你提供」的东西（补数据，不是补一句话）。
- **`_variant_of`** — 候选 id → variant；已经是变体名就原样返回。

## `templates/ab_generic.py`

- **`_make_launcher`** — 把 (fn, inp) 解析成零参可调用：参数拼装只在建一次时发生。
- **`_measure`** — 返回 (median_ms, mad_ms, min_ms)。inp 的最后一项是输出/占位，不传进 fn。

## `templates/acc_probe_generic.py`

- **`_ulp_worst`** — 最差 ULP。多输出取最差那份 —— 一份合格掩盖不了另一份不合格。
- **`_stats`** — max_abs / mean_abs / cosine，多输出取最差。
- **`_call_ref`** — 调本卡的参考实现。

## `persist/assets.py`

- **`_validate_contract`** — `contract.yaml` 结构校验：与 `scripts/opcheck.py::load_card` 同口径。
- **`_validate_python`** — adapter 语法校验：能 `compile()`；失败就是写进去也 import 不了。
- **`_asset_relpaths`** — 卡根下要写回的资产相对路径（固定名 + `*_adapter.py`，不递归）。
- **`_step_card_assets`** — 把 attempt 卡根下本轮新增/改动的契约与 adapter 写回仓库卡。

## `persist/attempt.py`

- **`_run_step`** — 跑一步：失败**显式**记入 errors（继续跑其它步，尽量把能写的写掉）。

## `persist/base.py`

- **`_history_key`** — 历史去重键：`ts + base + ms`（同一次晋升只留一行；缺 ts 时取空串）。
- **`_step_base`** — base：晋升基线 → `<卡>/baselines/base.json` + 追加 `baseline_history.jsonl`。
- **`_attempt_ledger_records`** — 读 attempt 的账本记录（`.artifacts/*/<卡>_*/runs/loop` + 卡内镜像），去重。
- **`_card_has_variant`** — 仓库卡 `_common.py` 里是否已经注册了这个变体（幂等快判，读文本不执行）。
- **`_repo_variant_sha`** — 仓库卡 `variants/<tag>.json` 里记录的 sha256（没有返回 None）。
- **`_attempt_impl_sha`** — attempt 里该变体**被测量源码**的 sha256（找不到返回 None）。
- **`_step_accepted_variants`** — 把**非冠军但已被判 ACCEPTED** 的实现也持久化（源码 + 注册 + 候选条目）。
- **`_rec_shape_name`** — 记录的形状名（`shape._name` / `shape` 字符串；没有返回空）。
- **`_current_base_tag`** — 仓库当前冠军基线 tag（`baselines/base.json::base`；没有返回空）。
- **`_record_certifiable`** — 记录级审计（与 `loop.claim_gate` 同判据，单一概念两处实现需同步）。
- **`_step_promote_accepted`** — 把本轮**记录级审计通过、且比仓库基线更快**的 ACCEPTED 实现晋升为仓库基线。

## `persist/brief.py`

- **`_load_brief_script`** — 按路径加载 `scripts/brief.py`（不 import 包：scripts/ 不是包）。
- **`_render_faststart`** — 从 `nextstep.plan_next` 生成「本轮第一件事」块（失败返回空串，不阻塞）。
- **`_inject_faststart`** — 把 faststart 块插到简报最顶部（标题之后）；已有则替换。
- **`_apply_faststart`** — 把「本轮第一件事」块写进简报（**独立于 update_card**：brief 的 80 行 上限会拒绝重渲染，但顶部行动块必须能更新）。返回是否真的改了文件。
- **`_step_brief`** — brief：用**卡里已有的数据**重新派生 `knowledge/brief.md` 的 auto 区。

## `persist/candidates.py`

- **`_infer_action_class`** — 从变体实现源码推断 `action_class`（persist 自动条目用）。
- **`_ensure_candidate_entry`** — 在 `<卡>/candidates.yaml` 补一条 calibration 候选（幂等、只追加）。
- **`_set_refutes_text`** — 把文本里 direction 的 refutes 设为 target_n（内联/块式两种写法）。
- **`_step_direction_counts`** — 把 attempt 卡的 `direction.refutes/status` 合并回**仓库卡**（只增不减）。
- **`_yaml_list_item_lines`** — 把一个 dict 序列化成 YAML 列表项（块式，键顺序保持 dict 顺序）。
- **`_append_to_section`** — 在 `section:` 段首插入 YAML 列表项（文本级，保留注释与其它段）。
- **`_step_candidates_merge`** — 把 attempt 卡**新增的候选 / 方向 / 证伪条目**合并回仓库卡（只追加）。
- **`_step_overlay`** — overlay：整体替换，**保留 `updated_at` 最晚的那份**（内容按原字节保真）。
- **`_ts_at_least`** — `actual` 是否**不早于** `expected`（ISO 字符串比较；解析失败按严格相等）。

## `persist/champion.py`

- **`_impl_scan_dirs`** — 可能放实现源码的目录（**只列目录本身，不递归** —— 防泄漏底线）。
- **`_ledger_impl_sha`** — 账本里冠军 tag **真正被测源码**的 sha256（`five_tuple.impl_sha256` /
- **`_resolve_impl_rel`** — 把 `_common.py` 里声明的相对路径解析成 attempt 内真实 `.py`；找不到 None。
- **`_declared_impl_candidates`** — 从 attempt 卡 `_common.py::_load_<tag>()` 的函数体里解析源码路径。
- **`_named_impl_candidates`** — 按 tag 命名找实现文件：`scripts/<tag>.py` / `baselines/<tag>.py` / `<tag>.py`。
- **`_sha_scan_candidates`** — 按账本 sha 反查实现文件（只扫明确目录顶层的 impl*/moe*/kernels*/<tag>）。
- **`_entry_of_source`** — 从源码 AST 取入口函数名：优先 `moe_layer`，否则第一个 ≥4 参数的顶层函数。
- **`_src_label`** — 源码来源的相对标签（证据用；落不进 attempt/skill 时退回绝对路径）。
- **`_resolve_delivery_shim`** — 交付 shim → 真实实现体：`scripts/moe_layer_impl.py` 只是 exec 另一个文件。
- **`_find_champion_source`** — 定位冠军变体在 attempt 里的源码：账本 sha 命中 > loader 声明 > tag 命名。
- **`_validate_python_text`** — 语法校验（不执行）：`_common.py` 改完先过这关，过不了就不写。
- **`_validate_python_file`** — 落盘后再用 `python3 -m py_compile` 验一次。
- **`_common_registration_state`** — `_common.py` 里变体注册的三件事是否就位。
- **`_loader_source`** — 生成 `_load_<tag>()` 追加块（照现有 `_load_impl_a` 的写法）。
- **`_edit_common_text`** — **只追加**地改 `_common.py`：VARIANTS 条目 + get_runner 分支 + `_load_<tag>`。
- **`_register_champion_in_common`** — 在卡内 `_common.py` 注册冠军变体（幂等、备份、py_compile；只追加）。
- **`_champion_pipeline`** — B4 主体：定位源码 → 复制进卡 → 写注册文件 → 注册 `_common.py`。
- **`_persist_champion_variant`** — B4：晋升成功时把冠军变体**源码**持久化进卡（幂等；找不到源码只 skipped）。

## `persist/io.py`

- **`_repo_root`** — 仓库根：向上找到 `.git` 为止（与 loop.py / toolbox.py 同一策略）。
- **`_safe_name`** — 把 attempt 目录名变成可做文件名的安全串（读回证据用）。
- **`_ensure_regular`** — 源文件必须是普通文件；拒绝符号链接（防读出沙箱外的运行态）。
- **`_write_bytes`** — 原子写：同目录临时文件 + fsync + os.replace。
- **`_ts_is_newer`** — `new` 是否**严格晚于** `old`；任一缺失返回 None（无法比较）。
- **`_is_newer`** — attempt 侧是否严格新于仓库侧。
- **`_record_impl_sha`** — 记录里的 `code.impl_sha256`（没有就是 None）。
- **`_card_dir_matches`** — `.artifacts/<arm>/<op>_<run>` 的目录名匹配：`<卡>` 或 `<卡>_<cwd名>`。
- **`_artifact_card_dirs`** — attempt 内所有属于这张卡的运行态目录（**按 cwd 名分开的各批都收**）。
- **`_tag_suffix`** — 变体 tag → 合法标识符后缀：`impl-b` → `impl_b`（`_load_<suffix>` 用）。
- **`_tag_file`** — 变体 tag → 安全文件名主干（防 `../` 路径穿越；`impl-b` 原样保留）。

## `persist/readback.py`

- **`_expected_from_detail`** — 从各步结果算出「新 attempt 应该能读到」的期望（给 verify_readback 用）。

## `persist/steps_basic.py`

- **`_step_ledger`** — 账本：`.artifacts/*/<卡>_*/runs/loop/*.jsonl` + 卡内镜像 → 仓库卡，合并去重。
- **`_step_receipts`** — receipts：按文件名复制，同名同内容即跳过；同名不同内容显式失败。
- **`_step_sediment`** — 把 attempt 里新增/更新的机制沉淀文档回写仓库卡。
- **`_step_knowledge`** — knowledge：**只在 attempt 的 `updated` 严格更新时**才覆盖仓库那份。
- **`_step_roofline`** — 把账本最快成绩同步进 roofline.achieved_tf（修「判据永远 short」）。
