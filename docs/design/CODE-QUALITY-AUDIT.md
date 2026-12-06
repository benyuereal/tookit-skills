# 代码质量审计（P0-E 轨）· 2026-12-06

> 范围：`/workspace/tookit-skills`（容器 `qwen38-yuebin-dflash2`）
> 审计快照：HEAD `641e811`（2026-12-06 00:56）；修复后快照：HEAD `cd00f10`（01:24）
> 规模：**811 个 .py / 220,658 行**（`Plugins/`+`scripts/`+`Plugins/ops/tests/`；其中 `engine/` 43 文件 33,447 行、`scripts/` 110 文件 35,309 行）
> 方法：**只读**审计；环境无 ruff / vulture / radon / pyflakes（pip 无外网），因此自研一次性 AST 分析器（不进仓库）+ 现有 `scripts/doc_cmd_check.py` / `test_doc_links.py` 交叉验证。
> 口径：CC = 近似 McCabe（`1 + 决策点`：if/elif、for、while、except、assert、and/or、推导式、三元）；长函数 = 行数 > 80；"未测试" = 全仓测试文件按模块名零引用（无 coverage 工具，近似口径）。
> 纪律：未修改任何 attempt 目录、未 kill harness/claude 进程；所有修复与他人 P0 轨零文件重叠。

---

## 0. 结论摘要

仓库功能密度高、纪律测试多（2344 例），但**结构性债集中在 5 个点**。P0-A/B/C/D 解决的是"口径/工具/体积/骨架"，E 轨发现的是**口径下面的常量散落、异常静默、复制粘贴**——它们不修改也能跑，但每次"数字为什么变了"都能追到这几处。

| # | 质量风险 | 量化证据 | 为什么重要 | 优先级 |
|---|---|---|---|---|
| 1 | **单函数巨型化**：`nextstep._plan_next_impl` 1951 行 / CC 491；`loop.cmd_run` 942 行 / 279 | 全仓 >80 行函数 **169 个**（60 个 >120 行）、CC>30 **107 个** | 引擎所有判定/门/提示都穿过这两个函数；任何小改动都是全引擎回归面，且无法单测 | **P1**（P3 计划已列拆 loop/nextstep） |
| 2 | **分母/配置常量多源且互相冲突** | `CU_COUNT=64` 散在 **12 个文件**（`constants.yaml` 有单源却没被消费）；`BW_PEAK/PEAK_BW_GBS` **1680 vs 1730**；`VGPR_PER_CU` **196608 vs 262144**；`UTIL_CEILING` **0.95 vs 0.96**；`TOLERANCE_PCT` **2.0 vs 5.0** | 这正是 `achieved_tf` 三次跳变（89.67→102.49→54.73）的同源病灶；A 轨冻结了 `roofline_view()`，但消费方仍自带常量 | **P0**（A 轨已有 ADR-001；残余需 P1 收口） |
| 3 | **异常静默吞没** | engine+scripts 有 **67 处 `except Exception: pass/continue`**、**322 个 `# noqa: BLE001`**、`except ... as e` 未用 e **0 处**（有进步）、无 bare except | 引擎"取不到就静默降级"，会产出**看起来有效、实际缺证据**的数字；与 L1/L2 可问责边界直接冲突 | **P1** |
| 4 | **复制粘贴的实现** | `_engine()` 加载器 **10 份**（收 4 后仍 6 份）；19 张卡 `_common.py` 同名函数（`load_shape`/`get_runner`/`build_inputs` 各 17–19 份）；`bench/ab.py::main` 5 份 ×80 行完全同体 | 修一处口径要改 N 份 → 卡之间行为静默漂移；`_loader.py` 已写"唯一实现"却没接线 | **P1**（_engine 已收 4 处，卡内副本 P2） |
| 5 | **测试/门禁盲区** | **34 个模块零测试引用**（`innovate.py` 811 行、`check_data_contract.py` 756 行、`tool_probe.py` 588 行…）；文档 `-I` 死链门在 main 上**原本已是红的**（59 dead / 35 new） | 门禁红了没人看 = 没门禁；agent 面向工具没有测试，行为漂移无人发现 | **P1**（死链门本轮已修） |

> 补充风险 6：**分层不清**——`loop.py` 7191 行含 266 处 `print`，`nextstep.py` 5129、`persist.py` 2888；engine 20/43 个模块共 421 处 `print`，"库层"与"CLI 层"混在一起（CODE_MAP 的分层约定已被违反）。

---

## 1. 问题总览（9 类，逐条见 §2）

| 类别 | 计数（快照） | 本轮修复 | 优先级 |
|---|---|---|---|
| A. 死代码 | 25 个零引用 + ~35 个仅测试引用；真死代码 ≥8 处 | 删 4 处（engine 3 + scripts 1） | P2 |
| B. 未用 import / 未引用模块 | 65 条 / 41 文件；无真正无引用模块 | 删 20 条（19 文件），scripts/ 与根文件清零 | P1→已修 |
| C. 重复函数 / helper | `_engine`×10、`_load_yaml`×10（10 种实现）、`_num`×13、`which`×3（2 同体）、卡内 `_common.py`×17–19 | `_engine` 收 4 处（10→6） | P1/P2 |
| D. 重复常量 / 配置散落 | 47 组同值异名常量、18 组同名异值常量、5 个跨文件 env 变量、55 处硬编码 `/workspace` 路径 | 只审计，不动口径（A 轨 scope） | **P0** |
| E. 长函数与圈复杂度 | >80 行 169 个；>120 行 60 个；CC>30 107 个；最大 1951 行/CC491 | 只审计（P3 scope） | P1 |
| F. 过期文档链接 | `-I` 门 59 死链（35 新增）→ 修复后 1（基线内）；markdown 真死链 2 条 | 修 2 条 + 归档冻结 + selftest 第 5 变异 | **P0→已修** |
| G. 异常处理反模式 | bare except 0（好）；broad 364；pass/continue 278；broad-pass 67；`shell=True` 7；`eval` 1 | 只审计（需逐个判断语义） | P1 |
| H. 测试覆盖薄弱 | 2344 例收集；34 模块零测试引用；engine 仅 `yaml_edit`/`stage_prompt` 无人测 | 只审计 | P1/P2 |
| I. 分层/体积 | engine 43 文件 33,447 行；单文件最大 7191 行；engine 421 处 print | 只审计（P3 scope） | P2/P3 |

---

## 2. 逐类清单

### 2.1 A · 死代码（文件:行 / 影响 / 修复成本 / 风险 / 优先级）

判定：全仓（排除 `updates/` 历史归档、`runs/`）按词边界引用计数；`own<=1` 且无生产引用才算死。**已删 4 处**（见 §3 commit 3），下列为**残留**：

| 位置 | 内容 | 影响 | 修复成本 | 风险 | 优先级 |
|---|---|---|---|---|---|
| `engine/nextstep.py:536` | `_cands_mtime()` 零引用 | 死代码误导读者以为有 mtime 守卫 | 5 min | 低（nextstep 属其他轨 scope，未动） | P2 |
| `engine/perf_targets.py:504` | `_ceiling_tf()` 零引用（P0-A 新代码） | 口径模块里的孤儿函数 | 5 min | 低（A 轨 scope） | P2 |
| `engine/persist.py:1964` | `_card_has_variant()` 零引用 | 与 `loop._card_has_variant` 语义重复 | 10 min | 低（persist 属其他轨 scope） | P2 |
| `hooks/ops_stop.py:412` | `_load_receipts()` 零引用 | Stop hook 里的死路径 | 5 min | 低（hooks 禁改） | P2 |
| `engine/instrument/render.py:277` | `_parse()` 仅测试调用一次 | 模板渲染器死入口 | 5 min | 中（test_prompt_templates 引用） | P2 |
| `scripts/advance.py:179` | `_sweep_key()` 仅测试引用 | 观测键逻辑不在生产路径 | 10 min | 低 | P2 |
| `scripts/pmc_tools.py:734` | `require_xcompute()` 仅测试引用 | "工具不可用要明确报错"的入口没人用 | 10 min | 低 | P2 |
| `skills/op-moe-align-permute/_common.py:205` | `sentinel_positions_are_tail_only()` 零引用 | 卡内死辅助 | 5 min | 低（本轨不改卡） | P2 |

> 已验证**不是**死代码的：`scripts/hygon-upstream-sync.py`（`scripts/README.md`/`docs/CODE_MAP.md` 引用，独立 CLI）；`engine/driver.py`（兼容 shim，`test_driver_fake.py` 26 用例）；`engine/mcp_tool_owners.py::evidence_tools`（test 覆盖，B 轨决定去留）。

### 2.2 B · 未用 import / 未引用模块

审计快照 **65 条 / 41 文件**。剔除"故意 re-export（`# noqa: F401`）/ 其他轨 scope / 卡内实现"后，**可安全删除 20 条（19 文件）已全部删除**（commit 2）。修复后快照剩 46 条，构成：

| 文件:行 | 名称 | 性质 | 处理 |
|---|---|---|---|
| `engine/driver.py:13`（16 条） | orchestrator 的 16 个 re-export | **故意**（`# noqa: E402,F401`，兼容 shim） | 保留 |
| `engine/backends.py:22` | `Backend` / `NOISE_FLOOR` | **故意**（`# noqa: F401`，门面 re-export） | 保留 |
| `hooks/ops_stop.py:53`、`hooks/test_hook_*.py`（4 条） | `re` / `sys` 等 | hooks 属其他轨 scope | 留报告 |
| `skills/**`（24 条） | `torch`/`triton`/`ctypes`/`time` 等 | 卡内实现（GPU 相关 import 可能为注册副作用） | P2 由卡主确认 |

**未引用模块：0 个真孤儿**（唯一候选 `hygon-upstream-sync.py` 实为文档引用的独立 CLI）。`Plugins/ops/tools/` 是本轮 B 轨新增（审计时未入库，不算孤儿）。

### 2.3 C · 重复函数 / helper 合并

| 重复项 | 规模 | 影响 | 修复成本 | 风险 | 优先级 |
|---|---|---|---|---|---|
| `_engine()` 按路径加载器（键 `_ops_engine_<name>`） | 审计时 **10 份 / 9 种实现**；`_loader.py` 自称"唯一实现"却没接线 | 拷贝版**失败时不清理 `sys.modules`**（_loader 修过），第二次调用拿到半成品模块 | 4 处已收（→6 份，均为别名） | 低（有测试，已绿） | P1→已修 4/10 |
| 卡内 `_common.py` 同名函数 | `load_shape`/`get_runner`/`build_inputs`/`reference`/`runner_kwargs` **各 17–19 份**；`_measure` 19 份 | 卡之间口径/接口漂移，修复要改 N 份；但每卡独立是可读性设计，合并需谨慎 | 高（17+ 文件） | 中（改卡=改数据契约） | P2 |
| `bench/ab.py::main` 完全同体 | 5 份 ×80 行；`_measure` 58/53 行 ×2 组 | 卡的 bench 模板（`engine/templates/ab_generic.py` 已有模板）被复制而非引用 | 中 | 中（bench 协议是测量口径） | P2 |
| 通用小 helper | `_load_yaml`×10（**10 种不同实现**）、`_num`×13（12 种）、`_median`×7、`_ulp_worst`×10、`_stats`×9、`which`×3（2 同体）、`_sha256`×3（2 同体） | 同名不同语义比"重复"更危险（`_load_yaml` 边界处理各不相同） | 中 | 中 | P2 |
| `add_subparsers`/`_engine` 启动样板 | iterate/advance/floor/check_expect/explore **~40 行 ×5 完全相同** | CLI 只要加一个参数就要改 5 处 | 中 | 低 | P1 |

### 2.4 D · 重复常量 / 配置散落（**P0，与 A 轨口径冻结直接冲突**）

| 位置 | 问题 | 影响 | 修复成本 | 风险 | 优先级 |
|---|---|---|---|---|---|
| `op-roofline/models/*.py` + `skills/**` + `scripts/results_schema.py` | **`CU_COUNT=64` 在 12 个文件里各写一遍**；而 `op-roofline/constants.yaml` 的 `compute.cu_count` 才是单源 | 硬件参数改一次要改 12 处；漏改=分母错 | 中（模型层统一从 constants.yaml 读） | 中（模型输出会变，需 A 轨一致性断言兜底） | **P0** |
| `op-roofline/models/attention_decode.py` ×4 等 | `BW_PEAK`/`PEAK_BW_GBS` **1680.0 vs 1730.0** 两个值并存 | 带宽分母差 3%，足够把"到顶/没到顶"判反 | 低（挑一个 + 写来源） | 中 | **P0** |
| `op-roofline/models/{elementwise,matmul}.py` | `VGPR_PER_CU` **196608 vs 262144**；`UTIL_CEILING` **0.95 vs 0.96**；`H_EXP` **0.03 vs 0.05**；`TOLERANCE_PCT` **2.0 vs 5.0** | 同模型家族内口径不一致，模型之间不可比 | 低 | 中 | P1 |
| `engine/contract.py` vs `engine/{escalation,loop,nextstep,ablate}.py` | `MAX_NOOP`/`MAX_PLATEAU`/`MAX_CONSECUTIVE_REFUTED`/`NOISE_FLOOR` 等在同一值上重复定义（2–3 份） | contract.py 自称"契约层"，但消费方没引用 | 中 | 低 | P2 |
| `engine/{iterate,nextstep,loop}` + `hooks/ops_gate.py` | `OPBENCH_DEADLINE_TS`/`OPBENCH_BUDGET_S` 在 **3 个文件各自解析** | 时间进度门三处独立实现 → 同一时刻可能给出不同"剩余预算"（L4 门刚加，正是高危期） | 中 | 中 | P1 |
| `engine/iterate.py` vs `scripts/mcp_toolbox_server.py` | `DEFAULT_TIMEOUT` **180 vs 1800**（同名不同义） | 读代码的人会以为同一个超时 | 低 | 低 | P2 |
| `engine/perf_targets.py` vs `scripts/check_s_direction.py` | `TOL` **0.005 vs 0.98**（同名不同义） | 同上 | 低 | 低 | P2 |
| 全仓 | 硬编码 `/workspace/...` 55 处（多为测试/卡脚本）；内网 IP/容器名 **0**（脱敏干净） | 换机器/换路径会静默失效 | — | — | P2 |

### 2.5 E · 长函数与圈复杂度

分布（快照）：**>80 行 169 个**（engine 57 / scripts 62 / skills 43 / hooks 6）、**>120 行 60 个**、**CC>30 107 个**（engine 45 / scripts 48 / skills 11 / hooks 2）、CC>20 223 个。

Top 20（行数 / CC）：

| 位置 | 函数 | 行数 | CC | 说明 |
|---|---|---|---|---|
| `engine/nextstep.py:2832` | `_plan_next_impl` | **1951** | **491** | 全仓最复杂函数，"下一步"决策全在这里；P3 已列入拆分 |
| `engine/loop.py:4818` | `cmd_run` | **942** | **279** | 六道门 + 测量 + 记账；任何门改动都碰它 |
| `engine/loop.py:3450` | `cmd_status` | 329 | 112 | 状态渲染又做判定 |
| `engine/loop.py:6887` | `main` | 301 | 10 | CLI 分发 |
| `scripts/advance.py:736` | `advance` | 285 | 62 | 多轮编排主循环 |
| `engine/perf_targets.py:1035` | `evaluate` | 240 | 93 | P0-A 新口径入口（A 轨，故只报告不改） |
| `scripts/brief.py:1243` | `render_summary` | 228 | 99 | 渲染里混判定（A 轨在改） |
| `engine/persist.py:2436` | `verify_readback` | 207 | 72 | 持久化回读校验 |
| `engine/propose.py:91` | `propose` | 199 | 53 | 候选规则 |
| `engine/perf_targets.py:834` | `roofline_view` | 196 | 79 | 同 A 轨 |
| `scripts/results_schema.py:146` | `validate_record` | 196 | 52 | 记录 schema |
| `scripts/tools/isa_probe.py:1128` | `main` | 191 | 44 | ISA 工具 CLI |
| `scripts/pmc_tools.py:540` | `collect_pmc` | 189 | 41 | PMC 采集 |
| `scripts/op_bootstrap.py:1271` | `generate` | 181 | 32 | 建卡 |
| `scripts/innovate.py:413` | `build_signals` | 180 | 85 | 创新信号（无测试） |
| `engine/persist.py:2719` | `persist_attempt` | 170 | 25 | 落盘 |
| `scripts/opcheck.py:442` | `cmd_robustness` | 168 | 38 | 鲁棒性门 |
| `scripts/analyze_transcript.py:107` | `analyze` | 165 | 99 | transcript 分析（无单测？有 test_transcript_analyzer） |
| `engine/loop.py:4227` | `write_report` | 162 | 47 | 报告写盘 |
| `engine/orchestrator.py:104` | `iterate` | 151 | 53 | 旧编排器 |

建议：**先测量后拆**——用现成的 `tests/_case_matrix.py` 把 Top5 函数每个分支补 1 个 case 再动手；P3 拆 `loop/nextstep/persist` 时把 `_plan_next_impl` 的 7 个候选分支各自提成函数（它是 1951 行里大量 `if`/`elif` 链的集合）。

### 2.6 F · 过期文档链接（**P0，本轮已修**）

| 位置 | 问题 | 影响 | 修复成本 | 风险 | 优先级 |
|---|---|---|---|---|---|
| `scripts/doc_cmd_check.py`（门禁） | main 上 `-I` 路径门**已是红的**：59 死链 / 35 新增（CI `.github/workflows/ci.yml` 会失败） | 门禁红→被忽略→真正的死链漏过（"门禁被忽略=没有门禁"） | 低 | 低 | **P0→已修** |
| `skills/op-roofline/hardware/README.md:10-11` | `.../hw_card.py` 简写被当成真路径（2 条新增死链） | 文档命令照抄会 404 | 5 min | 低 | P0→已修 |
| `references/method_catalog.md:172` | 相对链接少了 `skills/` 一层（`../auto-iteration/...`） | 分析方法文档死链 | 5 min | 低 | P1→已修 |
| `skills/op-flash-mla/references/fp8-kv-direct-read.md:63` | 少了 `../`（`../op-source-patch/...`） | 抄实现时找不到 engine-recipes | 5 min | 低 | P1→已修 |
| `docs/**` 的 markdown 相对链接 | **无门禁**（`test_doc_links.py` 只覆盖 skills + `python3 -I` 命令路径，`docs/` 的 `[x](path)` 没人验） | docs 腐烂静默 | 中（加一个 markdown link 检查进 CI） | 低 | P1 |
| `docs/README.md:135`、`op-bench/SKILL.md:33` 等 | 3 条"死链"实为占位符（`path`、`...`），**假阳性** | 若加 markdown 门禁需要占位符白名单 | — | — | 记录 |

### 2.7 G · 异常处理反模式（engine+scripts 口径）

| 反模式 | 数量 | 代表位置 | 影响 | 修复成本 | 风险 | 优先级 |
|---|---|---|---|---|---|---|
| `except Exception: pass/continue`（无日志、无 missing 记录） | **67**（另有 skills 19 处） | `loop.py` 17、`nextstep.py` 6、`perf_targets.py` 6、`ops_gate.py` 6、`escalation.py` 4、`check_reachability.py` 4 | 「取不到就静默降级」→ 账本/报告出现**无证据数字**；排查时只能加 print 复现 | 中（67 处逐个判断是否该记 `missing`/警告） | 中（有的是故意的 best-effort） | P1 |
| `# noqa: BLE001`（明知故犯的宽异常） | 322 | 同上 | 同上，注释承认了但无替代 | 同上 | 同上 | P1 |
| bare except | **0** | — | — | — | — | ✅ |
| `except ... as e` 未使用 e | **0** | — | — | — | — | ✅ |
| `subprocess(..., shell=True)` | 7（engine 4 / scripts 3；另有 skill 1） | `loop.py:3231/6648/6693`、`backends.py:185`、`advance.py:324`、`coordinate.py:283`、`minimal_repro.py:73` | 命令注入面（参数多来自路径/配置） | 低（列表参数化） | 中（改坏会影响跑批） | P2 |
| `eval(...)` | 1 | `scripts/op_bootstrap.py:145`（生成/解析表达式） | 同上 | 低 | 中 | P2 |
| 只有注释没有记录的 `except OSError: pass` 大量存在 | 278 处 pass | 读卡/读账本 best-effort | 设计取舍（`resolve_*` 不抛、写 `missing`），但**没把 missing 汇总** | 中 | 低 | P2 |

> 说明：本仓库的"不抛异常、把缺什么写进 missing"是**明文设计**（`resolve_*` 纪律）。真正的反模式是 **broad + pass 且 missing 无声**——建议加一个 `OPS_DEBUG_STRICT=1`：宽异常吞没时写 stderr，不改变生产行为。

### 2.8 H · 测试覆盖薄弱

| 层面 | 证据 | 影响 | 修复成本 | 风险 | 优先级 |
|---|---|---|---|---|---|
| 模块零测试引用 | **34 个**（口径：测试文件按模块名零引用，无 coverage 工具） | 行为漂移不报警 | 高（逐个补） | — | P1/P2 |
| 其中最大 | `scripts/innovate.py` 811 行、`check_data_contract.py` 756、`tool_probe.py` 588、`tools/rocprof_trace.py` 451、`acceptance_gate.py` 398、`coordinate.py` 361、`bw_calibrate.py` 288、`rank_impls.py` 269、`segment_profile.py` 235、`gpu_guard.py` 175 | 都是 agent 可见工具；`acceptance_gate` 是开 C 臂的闸（M1–M4），没测试=闸可能假绿 | 高 | — | P1 |
| engine 层 | 43 个模块里只有 **2 个**零测试：`yaml_edit.py`(240 行)、`stage_prompt.py`(196 行) | 其余均有契约测试（本仓"每条测试对应一条纪律"） | 低 | — | P2 |
| 断言型测试 vs 变异 | 多数测试是"断言返回值"，负例/变异集中在 hooks 与新增门 | 不能证明"检查器会红" | — | — | P2 |
| 基线与并行 WIP | 审计时 `pytest Plugins/ops` 收集 **2344 例**；目标子集 254 例中 7 失败**全部来自并行轨 WIP**（见 §3 备注） | 集成时需重跑全量 | — | — | 提醒 |

> 注意：`.py` 模板 `scripts/templates/adapter.py` 的"语法错误"是**假阳性**——文件里是 `{{entry}}` 占位符，不是可导入模块。

### 2.9 I · 分层 / 体积（架构清晰度）

| 问题 | 证据 | 影响 | 修复成本 | 风险 | 优先级 |
|---|---|---|---|---|---|
| 单文件过大 | `loop.py` 7191 行（有效 5591）、`nextstep.py` 5129、`persist.py` 2888、`escalation.py` 2061、`selfdev.py` 1526、`deliverable.py` 1079；`scripts/brief.py` 1888、`op_bootstrap.py` 1818、`pmc_tools.py` 1037 | 加载/阅读/评审成本；git 冲突面大 | 高（P3 拆） | 高（纯搬运也要回归） | P3 |
| 库层混 CLI | engine **421 处 print / 20 文件**（loop 266、iterate 40、selfdev 21、cli 19、orchestrator 17、paired 14）；CODE_MAP 写明 engine 是库、scripts 是 CLI | 被 import 时不可控输出；日志/退出码分散 | 中 | 中（输出是给 agent 的契约，不能随便改） | P2 |
| 编排器并存 | `orchestrator.py`（Backend 抽象）与 `iterate.py`（工作流反转）两套多轮控制流；`driver.py` 仅兼容转发 | 连引擎自己都没定谁说了算（历史 CLEANUP-INVENTORY 已承认） | 高 | 高 | P3 |
| 6 份 `_engine` 拷贝 | `engine/{cli,floor,loop}.py`、`scripts/{advance,roofline_inputs,tools/check_expect}.py` | 与 `_loader.py` 的单源注释矛盾 | 低（每处 10 行） | 低 | P2 |
| TODO/FIXME | engine+scripts 仅 **12 处 / 8 文件**（nextstep 3） | 失控 TODO 风险低 | — | — | ✅ |

---

## 3. 本轮修复记录（4 个 commit + 本报告）

| # | commit | 内容 | 文件 | 验证 |
|---|---|---|---|---|
| 1 | `dbdd7f1` | **文档死链门恢复绿色**：冻结历史归档（`archive`/`roadmap-history`）不参与 `-I` 门禁；修 2 条现行死链（hw_card 简写、method_catalog、fp8-kv 相对链接）；`--selftest` 加第 5 个变异（归档目录死链必须被跳过） | `scripts/doc_cmd_check.py`、`skills/op-roofline/hardware/README.md`、`references/method_catalog.md`、`skills/op-flash-mla/references/fp8-kv-direct-read.md` | 门禁 **修前 exit=1（59 dead / 35 new）→ 修后 exit=0（1 dead / 0 new）**；`--selftest` 5/5 OK；`pytest test_doc_links.py -q` → 8 passed |
| 2 | `5e22a17` | **删 20 条未用 import**（19 文件；scripts/ 与根文件清零） | `engine/strategy.py`、`sanitize.py`、17 个 `scripts/*.py` | 19 文件 `py_compile` 全过；`python3 sanitize.py --selftest` OK；13 个相关测试文件 **94 passed**（唯一红 `test_code_map` 是并行轨留下的 `scripts/._brief.py` AppleDouble，非本改动） |
| 3 | `d2b61a7` | **删 4 处全仓零引用死代码** | `engine/ledger.py::track_spend`、`engine/strategy.py::force_hip`、`engine/guard.py::GuardViolation`、`scripts/roofline_inputs.py::_pattern_from_contract` | 4 文件 `py_compile`；`pytest test_ledger_{types,rounds} test_strategy test_force_hip test_guard test_accountability test_missing_data_blocks test_engine_credibility` → **77 passed** |
| 4 | `cd00f10` | **`_engine()` 加载器收口到 `engine/_loader.py`**（10→6 份；4 处改为 `_loader.sibling` 别名，键不变） | `engine/signals.py`、`engine/iterate.py`、`scripts/floor.py`、`scripts/tools/explore.py` | `py_compile`；3 个入口 `--help` rc=0（`-I` 裸跑仍通）；`pytest test_iterate_fixes test_driver_fake test_floor_block test_floor_caliber test_missing_data_blocks test_explore_and_hint test_instrument_commands test_advance` → **73 passed** |
| 5 | （本报告） | 审计报告 + E 轨交接说明 | `docs/design/CODE-QUALITY-AUDIT.md`、`updates/handoff/archive/2026-12/REFACTOR-P0E-QUALITY.md` | 只加文档 |

**未修（明确说明）**：
- 分母/常量散落（P0）——`op-roofline/models/` 与 A 轨 ADR-001 口径强相关，**主动让给 A 轨**，只在报告里给清单；
- `nextstep/loop/persist/hooks/brief/toolbox/perf_targets` 内的长函数、异常、死代码——**其他 P0 轨正在改**，避免冲突；
- 卡内 `_common.py` 复制合并——改卡=改数据契约，需要卡主确认，P2。

---

## 4. P0/P1/P2 优先级总表（建议接手顺序）

**P0（本轮必须清零）**
1. ✅ 文档 `-I` 死链门恢复绿色（commit 1）；
2. ⬜ 分母常量单源化（`CU_COUNT`×12 → `constants.yaml`、`BW_PEAK` 1680/1730 二选一、`VGPR_PER_CU`/`UTIL_CEILING` 统一）——A 轨 ADR-001 之后由 A/P1 收口；**当前仍是最大"数字不可复现"风险**。

**P1（下轮迭代）**
3. `nextstep._plan_next_impl`（1951 行/CC491）+ `loop.cmd_run`（942/279）拆分准备：先补 case 再拆；P3 目标。
4. 67 处 `except Exception: pass/continue` → 至少写 `missing`/stderr；加 `OPS_DEBUG_STRICT`。
5. L4 时间门 env（`OPBENCH_DEADLINE_TS`/`OPBENCH_BUDGET_S`）从 3 处解析收成 1 个 helper。
6. 34 个无测试模块中 pick 5 个 agent 工具补契约测试（`acceptance_gate` 优先——它是开 C 臂的闸）。
7. `docs/**` markdown 链接检查进 CI（带占位符白名单）。
8. CLI bootstrap ~40 行 ×5 的样板合并（`_engine` 已收 4 处，剩 6 处）。

**P2（清理）**
9. 剩余 8 处死代码 / 仅测试引用代码；skills 24 条未用 import 由卡主确认。
10. `_load_yaml`×10 不同实现、`_num`×13、`which`×3 收敛成 1–2 个 helper（同名不同语义的先改名）。
11. engine 421 处 print 分类（保留 CLI 模块，库模块改 logger/返回值）。
12. 类型注解 32.8% / docstring 61.6%（public funcs）逐步补；`shell=True` 6 处列表参数化。
13. `contract.py` 常量被消费方重复定义（`MAX_NOOP`/`MAX_PLATEAU`/`NOISE_FLOOR`）→ 引 contract 而不是重写。

**P3（已在计划）**
14. 拆 `loop.py`/`nextstep.py`/`persist.py`（目标 engine ≤20k 行）；埋 `print`；编排器收口。

---

## 5. 方法与局限（诚实声明）

1. **工具不可用**：容器内无 ruff/vulture/radon/pyflakes，pip 无外网（`pip install` 静默失败已实测）→ 用自研 AST 分析器（未入库，放在 `/tmp/p0e-audit/`，可复现）。CC 为近似 McCabe，与 radon 数值可能有 ±10–20% 差异，**排序意义大于绝对值**。
2. **"测试覆盖"是引用近似**：无 coverage 工具；"模块零测试"= 测试源码里没有该模块名/路径引用（可能漏 getattr/子进程调用）。
3. **快照含并行轨 WIP**：审计时 HEAD `641e811`，修复后 `cd00f10`；P0-A/B/D 的未提交改动会改变个别行号（如 `perf_targets.evaluate` 已从 226 行涨到 240 行）。
4. **未做**：没跑全量 `pytest Plugins/ops`（并行轨正在改文件，结果会混入他人 WIP；目标子集与全量基线由 lead 在 P0.5 集成后统一跑）。审计时基线子集 254 例中 7 失败，均为并行轨 WIP（`test_code_map` 见 `scripts/._brief.py`、`test_prompt_templates` 的 toolbox 快照、`test_entry_contract` 的 nextstep WIP），E 轨修复前后该 7 失败不变。
5. **没改**：attempt 目录、`runs/`、卡数据、hooks、`loop/nextstep/persist/brief/perf_targets/toolbox/registry/pipeline`。
