# 静默宽异常审计（P1-E）

> 日期：2026-12-06 · 审计基线：`dfbae18`（P1-E 起始 HEAD） · 执行：P1-E 轨
> 关联：P0-E `docs/design/CODE-QUALITY-AUDIT.md` §2.7「异常处理反模式」、`docs/design/2026-12-06-pipeline-blackboard-design.md` 附录 E
> 结论：**engine+scripts 69 处、hooks 5 处（合计 74）**；本轮低风险修复 **13 处**（4 个 commit，仅加 stderr 警告）；剩余静默 **56 处**（已全部带 `# noqa: BLE001` 意图标记）；C 类 **10 处本轮不改**（改判据=改行为，交 P2 评审）。

<!-- p1e-silent-except-baseline: silent=56 audited=69 fixed=13 audit_commit=dfbae18 date=2026-12-06 -->

## 1. 口径（可复现）

| 项 | 定义 |
|---|---|
| 扫描对象 | `ExceptHandler`，`type` 恰为 `Exception`，且 handler body **只有一条** `pass` 或 `continue`（即无日志、无 missing 记录） |
| 范围 | `Plugins/ops/engine/**/*.py` + `scripts/**/*.py`（不含 `tests/`、不含 `scripts/templates/adapter.py` 占位模板）；`hooks/` 单列：本轮约束禁止改 `ops_gate.py`，只审计不修 |
| 行号口径 | 审计时点（`dfbae18`）行号；修复后行号会漂 +2~+8，定位以「文件 + 函数名」为主 |
| 与 P0-E「67 处」的差异 | P0-E 是 grep 快照、且把 `hooks/ops_gate.py` 的 6 处混进 engine+scripts 口径；本次 AST 复核 engine+scripts=69、hooks=5。**两个数不可直接相减**，以本次可复现口径为准 |
| 回归护栏 | `Plugins/ops/tests/test_silent_except_policy.py`：静默计数 ≤ 本文 marker 冻结值（56），且每处静默必须带 `noqa` |

扫描脚本（与护栏测试同一 AST 定义，可粘贴到容器内执行）：

```python
import ast, os
ROOT = "/workspace/tookit-skills"
for d in ("Plugins/ops/engine", "scripts"):
    for dp, dns, fns in os.walk(os.path.join(ROOT, d)):
        dns[:] = [x for x in dns if x != "__pycache__"]
        for fn in fns:
            if not fn.endswith(".py"):
                continue
            p = os.path.join(dp, fn)
            try:
                tree = ast.parse(open(p, encoding="utf-8").read())
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                if (isinstance(n, ast.ExceptHandler) and n.type is not None
                        and ast.unparse(n.type) == "Exception" and len(n.body) == 1
                        and isinstance(n.body[0], (ast.Pass, ast.Continue))):
                    print("%s:%d" % (p, n.lineno))
```

## 2. 分类定义

| 类 | 判据 | 本轮动作 |
|---|---|---|
| **A 可删（多余防御）** | try 包裹的路径不可能失败，或删掉后异常会落到同一安全边界（即"except 没有改变任何结果"） | **0 处**：本次复核没有一处满足。69 处都对应真实可失败的 IO/解析/动态导入/子进程路径；能真正消掉的只能是"改成显式契约"（P2/P3） |
| **B 应加日志/警告** | 失败 = 证据/配置/环境缺失，静默降级会让下游产出**看起来有效、实际缺依据**的结果 | **16 处：13 已修**（`print(..., file=sys.stderr)` + `as e`，不改控制流/返回值），**3 处未修**（落在 P1-D scope：`brief.py` / `perf_targets.py`） |
| **C 应 re-raise / fail-closed** | 失败发生在**证据/验证/账本**关键路径，吞掉会产生错误结论或状态腐化（如"自检失败当成通过""证据扫描失败退回旧证据"） | **10 处：本轮不改**。改判据会改变运行时行为，且部分会 fail-closed 拦死真臂，需单独评审（P2） |
| **D 保持** | best-effort 可选路径 / 回退链 / 展示增强 / 环境探测；失败可安全忽略 | **48 处：保持**；其中 5 处原先连 `noqa` 都没有（"无声的明知故犯"），本轮补了 `# noqa: BLE001` 意图说明 |

## 3. 统计

| 目录 | 处数 | A | B 已修 | B 未修 | C | D |
|---|---|---|---|---|---|---|
| `Plugins/ops/engine/` | 48 | 0 | 10 | 2 | 10 | 26 |
| `scripts/` | 21 | 0 | 3 | 1 | 0 | 17 |
| `hooks/`（约束内不修） | 5 | 0 | 0 | 0 | 0 | 5 |
| **合计** | **74** | **0** | **13** | **3** | **10** | **48** |

按文件（engine+scripts，审计时点）：

```
17 loop.py        7 nextstep.py    6 perf_targets.py   4 escalation.py
 4 check_reachability.py           3 persist.py        3 mcp_toolbox_server.py
 2 card.py        2 scorecard.py   2 bw_calibrate.py   2 self_iteration.py
 1 ablate.py / backends.py / ctx.py / deliverable.py / judge.py / opt_matrix.py /
   perf_evidence.py / stage_prompt.py / task_split.py / brief.py / atlas_query.py /
   gen_level_candidates.py / hygon-upstream-sync.py / opgate_checks.py /
   send_report_email.py / tools/card_doctor.py / tools/method_options.py
```

## 4. 明细（74 条，行号=审计时点 `dfbae18`）

### 4.1 engine（48）

| # | 文件:行 | 函数 | 异常场景与影响 | 类 | 处理 |
|---|---|---|---|---|---|
| 1 | `engine/ablate.py:256` | `_claimable_modes` | 动态加载 `measure_mode.py` 失败→退回内置可 claim 模式 | D | 保持 |
| 2 | `engine/backends.py:325` | `evaluate` | 候选表读不到→变体名静默为空（仅标签缺失） | D | 保持 |
| 3 | `engine/card.py:311` | `e2e_cmd` | contract 无 e2e→读 candidates（第一级回退） | D | 保持 |
| 4 | `engine/card.py:319` | `e2e_cmd` | 同上第二级回退 | D | 保持 |
| 5 | `engine/ctx.py:469` | `derive_phase` | 候选读失败→ANALYZING 按「无方向」→阶段判据偏保守 | **B** | **已修** `f331443` |
| 6 | `engine/deliverable.py:304` | `_impl_from_variant_runner` | 反射取不到 runner→静默跳过该变体（交付路径应记 missing） | **C** | 未修（P1-C scope） |
| 7 | `engine/escalation.py:662` | `_utilization` | `utilizations()` 失败→利用率字段空，升级判据少一维 | **C** | 未修 |
| 8 | `engine/escalation.py:753` | `_bottleneck` | 物理天花板判据失败→按「未触顶」继续升级 | **C** | 未修 |
| 9 | `engine/escalation.py:1101` | `escalation_reasons` | `pool_reasons()` 失败→"为什么升不上去"理由静默缺失 | **B** | **已修** `78ec6cd` |
| 10 | `engine/escalation.py:2059` | `escalation_report` | 物理触顶判定失败→静默按未触顶（该停不停） | **B** | **已修** `78ec6cd` |
| 11 | `engine/judge.py:145` | `generate` | `shapes.yaml` 参数读不到→`params={}` 继续生成 | D | 保持 |
| 12 | `engine/loop.py:448` | `_class_of` | `surfaces.yaml` 分类查不到→None（仅归类缺失） | D | 保持 |
| 13 | `engine/loop.py:714` | `load_tolerance_json` | `evidence_kind` 判据快照失败→记录缺来源（历史重判风险） | **B** | **已修** `b406074` |
| 14 | `engine/loop.py:1353` | `_least_loaded_gpu` | `hy-smi` 不可用→不指定 GPU（走默认卡） | D | 保持 |
| 15 | `engine/loop.py:1616` | `_read_best_known` | nextstep 读知识失败→回退直读 JSON（有两级真回退） | D | 保持 |
| 16 | `engine/loop.py:2049` | `_card_variant_names` | 候选变体名读不到→名字集合不全 | D | 保持 |
| 17 | `engine/loop.py:3445` | `_status_records` | `nextstep.read_records` 失败→回退旧 `read_records` | D | 保持 |
| 18 | `engine/loop.py:3721` | `cmd_status` | roofline 口径块渲染失败→少一行展示（不阻断） | D | 保持 |
| 19 | `engine/loop.py:4196` | `_base_health` | `definition.json` 的 `must_beat` 读失败→基准水位退回账本 | **B** | **已修** `b406074` |
| 20 | `engine/loop.py:4222` | `_base_health` | 健康度检查整体异常→**fail-open 判「健康」**（坏分母被判可用） | **B** | **已修** `b406074` |
| 21 | `engine/loop.py:4330` | `write_report` | `tool_evidence` 填证据段失败→报告退回占位语（可能判 invalid） | **B** | **已修** `b406074` |
| 22 | `engine/loop.py:4448` | `_latest_record_for` | 候选变体名读不到→只按候选 id 找记录（可能找不到） | D | 保持 |
| 23 | `engine/loop.py:4825` | `cmd_run` | `bump_iteration` 失败→轮次不累积（入口，影响 phase/失败上限） | **B** | **已修** `b406074` |
| 24 | `engine/loop.py:5756` | `cmd_run` | 失败门槛记账失败→阶段失败数不累积（状态腐化） | **B** | **已修** `b406074` |
| 25 | `engine/loop.py:5846` | `_env_fingerprint` | `hy-smi` 指纹缺失（指纹不完整） | D | 保持 |
| 26 | `engine/loop.py:1932` | `_bump_direction_refutes` | yaml 重解析/增量校验失败→跳过校验继续写（记账可能没生效） | **C** | 未修 |
| 27 | `engine/loop.py:3517` | `cmd_status` | stage 块渲染失败→少展示（不阻断） | D | 保持 |
| 28 | `engine/loop.py:4164` | `_base_health` | `artifact_dir` 解析失败→少一根账本根（其余根仍在） | D | 保持 |
| 29 | `engine/nextstep.py:108` | `_load_candidates` | 回退加载候选失败→返回空列表（**引擎瞎了**的直接来源） | **B** | **已修** `f331443` |
| 30 | `engine/nextstep.py:690` | `preflight` | 单项自检函数抛错→跳过该项，自检仍报「通过」 | **C** | 未修 |
| 31 | `engine/nextstep.py:1031` | `_real_hip_candidates` | `mismatch()` 检查异常→当作「没有 mismatch」放行 | **C** | 未修 |
| 32 | `engine/nextstep.py:1653` | `_derive_model` | contract/floor 读不到→无模型（提示降级） | D | 保持 |
| 33 | `engine/nextstep.py:1694` | `_model_needs_card_inputs` | 模型文件探测失败→按「不需要卡输入」 | D | 保持 |
| 34 | `engine/nextstep.py:1867` | `_has_floor_source` | 判据读失败→按「无 floor 源」 | D | 保持 |
| 35 | `engine/nextstep.py:2608` | `_perf_steps` | 传统矩阵建议读失败→少一条提示 | D | 保持 |
| 36 | `engine/opt_matrix.py:78` | `_load_bw_tiers` | 带宽档位文件读/解析失败→用内置默认档位 | D | 保持 |
| 37 | `engine/perf_evidence.py:268` | `isa_status` | sidecar 扫描异常→退回 mtime 旧路径（**可能读旧 ISA**，证据门） | **C** | 未修 |
| 38 | `engine/perf_targets.py:267` | `_leb_bw_from_ledger` | `import loop` 失败→账本目录候选缺失（分母少账本来源） | **C** | 未修（P1-D scope） |
| 39 | `engine/perf_targets.py:338` | `hardware_context` | 单份上下文 json 坏→跳过该份 | D | 保持 |
| 40 | `engine/perf_targets.py:403` | `_ledger_best_us` | 同 #38（账本 best 缺失） | **C** | 未修（P1-D scope） |
| 41 | `engine/perf_targets.py:563` | `_den_quality` | 质量判据函数抛错→`"unknown"`（分母质量静默未知） | **B** | 未修（P1-D scope） |
| 42 | `engine/perf_targets.py:1373` | `notes` | roofline/PMC 不一致提示读失败→少一条警告（报告可信度） | **B** | 未修（P1-D scope） |
| 43 | `engine/perf_targets.py:1608` | `gate` | `achieved_tf` 从账本同步失败→仍用旧值放行（数字口径） | **C** | 未修（P1-D scope） |
| 44 | `engine/persist.py:1655` | `_render_faststart` | `escalation_report` 注入失败→faststart 少「硬约束」段 | D | 保持 |
| 45 | `engine/persist.py:1676` | `_render_faststart` | `candidates.yaml` 读失败→无「已证伪」段（内层已显式回退 None） | D | 保持 |
| 46 | `engine/persist.py:1690` | `_render_faststart` | `strategy.detect` 失败→无策略段 | D | 保持 |
| 47 | `engine/stage_prompt.py:174` | `build_fields` | best-known 回填失败→字段空（展示） | D | 保持（P1-D scope） |
| 48 | `engine/task_split.py:168` | `_family_of` | atlas 查族失败→返回空（拆分提示降级） | D | 保持 |

### 4.2 scripts（21）

| # | 文件:行 | 函数 | 异常场景与影响 | 类 | 处理 |
|---|---|---|---|---|---|
| 49 | `scripts/atlas_query.py:108` | `_perf_records` | 单份 perf json 坏→跳过该份 | D | 保持 |
| 50 | `scripts/brief.py:342` | `_load_yaml` | card yaml 读失败→brief 字段静默空 | **B** | 未修（P1-D scope） |
| 51 | `scripts/bw_calibrate.py:126` | `_sweep` | 某 tile 配置编不过/跑不了→跳过该配置 | D | 保持（补 noqa） |
| 52 | `scripts/bw_calibrate.py:248` | `build` | 上一版 ladder 读失败→无对比 note | D | 保持 |
| 53 | `scripts/check_reachability.py:209` | `build_cases` | 造测例时 yaml 重写失败→该例跳过 | D | 保持 |
| 54 | `scripts/check_reachability.py:233` | `build_cases` | 同上 | D | 保持 |
| 55 | `scripts/check_reachability.py:245` | `build_cases` | 同上 | D | 保持 |
| 56 | `scripts/check_reachability.py:261` | `build_cases` | 同上（坏测例） | D | 保持 |
| 57 | `scripts/gen_level_candidates.py:185` | `_load_card_op` | 单卡 yaml 读失败→跳过该卡 | D | 保持 |
| 58 | `scripts/hygon-upstream-sync.py:126` | `fetch_readme` | main→master 回退链（网络分支探测） | D | 保持（补 noqa） |
| 59 | `scripts/mcp_toolbox_server.py:125` | `_isa_text_from_tool_out` | ISA 工具 JSON 解析失败→退回原始文本（**可能把 JSON 当汇编**，attempt-62 同类） | **B** | **已修** `c2f0c5f` |
| 60 | `scripts/mcp_toolbox_server.py:249` | `_land_evidence` | 工具证据落盘失败→报告证据段缺失（静默） | **B** | **已修** `c2f0c5f` |
| 61 | `scripts/mcp_toolbox_server.py:474` | `isa_probe` | ISA sidecar 落盘失败→证据门看不到本轮 ISA（静默） | **B** | **已修** `c2f0c5f` |
| 62 | `scripts/opgate_checks.py:393` | `newest_manifest` | manifest 读失败→跳过（按「没有」处理） | D | 保持（补 noqa） |
| 63 | `scripts/scorecard.py:200` | `longest_function` | 源文件语法错→跳过 | D | 保持（补 noqa） |
| 64 | `scripts/scorecard.py:215` | `except_exception_count` | 读不了的文件→跳过 | D | 保持（补 noqa） |
| 65 | `scripts/self_iteration.py:329` | `_records` | 账本文件读失败→跳过 | D | 保持 |
| 66 | `scripts/self_iteration.py:337` | `_records` | 单行 json 坏→跳过 | D | 保持 |
| 67 | `scripts/send_report_email.py:83` | `send` | SMTP `quit()` 失败（清理动作） | D | 保持 |
| 68 | `scripts/tools/card_doctor.py:189` | `check_card` | workload uuid 行坏→跳过该行 | D | 保持 |
| 69 | `scripts/tools/method_options.py:241` | `known_refuted_from_card` | 记忆读取失败→不并入 refuted（注释已写明「坏记忆不拖垮 CLI」） | D | 保持 |

### 4.3 hooks（5，本轮约束内不改）

| # | 文件:行 | 函数 | 异常场景与影响 | 类 | 处理 |
|---|---|---|---|---|---|
| 70 | `hooks/ops_gate.py:892` | `_repeat_run_gate` | 门内部读状态失败→放行 | D | 保持（交 gates 分层迁移时处理） |
| 71 | `hooks/ops_gate.py:1230` | `_log` | 门决策日志写失败→不影响判定 | D | 保持 |
| 72 | `hooks/ops_gate.py:1257` | `_emit_decision` | 决策输出写失败→不影响判定 | D | 保持 |
| 73 | `hooks/ops_gate.py:1325` | `_reusable_trace_reason` | 复用 trace 判据读失败→不拦 | D | 保持 |
| 74 | `hooks/ops_gate.py:1349` | `_cand_direction` | 候选方向查失败→不拦 | D | 保持 |

## 5. 修复记录（4 批，均"只加 stderr 警告，不改控制流"）

| 批 | commit | 处数 | 位置 | 验证 |
|---|---|---|---|---|
| 1 | `b406074` | 6 | `loop.py`：`load_tolerance_json`、`_base_health`(must_beat/外层)、`write_report`、`cmd_run`×2 | `pytest test_loop test_loop_uniqueness test_dirty_base_circuit_breaker test_allowed_actions test_broken_chains test_workflow_chain` → 34 passed |
| 2 | `f331443` | 2 | `nextstep._load_candidates`、`ctx.derive_phase` | `pytest test_nextstep* test_required_actions test_route_wiring test_p0_lightop_route` → 110 passed |
| 3 | `78ec6cd` | 2 | `escalation.escalation_reasons`、`escalation_report`（+`import sys`） | `pytest test_escalation` → 38 passed |
| 4 | `c2f0c5f` | 3+5 | `mcp_toolbox_server` ISA 解析/证据落盘/sidecar；另给 5 处 D 类补 `# noqa: BLE001`（opgate_checks、hygon-upstream-sync、scorecard×2、bw_calibrate） | `pytest test_mcp_isa_record test_mcp_tool_owners test_calibrate` → 10 passed；`hooks/test_ops_gate_rules + test_ops_gate` → 105 passed |

写法（统一）：

```python
    except Exception as e:                    # noqa: BLE001
        print("[warn] <位置>: <缺什么>：%s: %s" % (type(e).__name__, e),
              file=sys.stderr)
```

> 为什么用 `print(stderr)`：项目 CLI 风格（engine 421 处 print）；`warnings.warn` 在多处被过滤、在真臂 transcript 里更难定位。P2 把 engine 库层 print 收敛 logger 时，这 13 条一并迁移。

## 6. 未修清单与理由

**C 类 10 处（应 fail-closed / 记 missing，本轮不改）**：
- 证据路径：`perf_evidence.isa_status`（旧 ISA 风险）、`perf_targets._leb_bw_from_ledger/_ledger_best_us/gate`（分母与 achieved 口径）
- 验证路径：`nextstep.preflight`（自检失败当通过）、`nextstep._real_hip_candidates`（mismatch 失败当匹配）、`loop._bump_direction_refutes`（改 yaml 后校验失败仍继续）
- 判据路径：`escalation._utilization/_bottleneck`（升级判据少维度）、`deliverable._impl_from_variant_runner`（交付路径静默跳变体）
- 建议：统一改法 = 「catch 后记 `missing`、并让消费方 fail-closed」，但要逐条评估误拦（真臂会被拦死），P2 单独排期。

**B 类未修 3 处**：`perf_targets.notes:1373`、`perf_targets._den_quality:563`、`brief._load_yaml:342` —— 全在 P1-D scope（`perf_targets.py` / `brief.py`），P1-E 不越界改，交 P1-D 或 P2 补 warn。

**hooks 5 处**：本轮约束禁止改 `ops_gate.py`；在 `GATES-LAYERING.md` 的 safety 层迁移时按同一规范处理。

**A 类 0 处**：见 §2 说明。

## 7. 回归护栏（`Plugins/ops/tests/test_silent_except_policy.py`）

5 个用例：静默计数 ≤ marker 基线、每处静默必须带 `noqa`、静默集里不许出现日志、文档 marker 自洽、扫描范围不失效。**注意：计数护栏按「新增静默=红」设计**（即使新加了 noqa 也会红——`noqa` 只表示"承认了"，不表示"数量可以不涨"）。

变异验证（在 `/tmp` 造独立小仓，不碰真仓；脚本：临时把测试文件 + marker + 1 个干净 handler 放进去，再逐个注入）：

| 变异 | 预期 | 实测 |
|---|---|---|
| M0 干净基线 | 绿 | 3 passed |
| M1 新增 1 处无 `noqa` 静默 | 意图标记用例红 | 1 failed（`test_every_silent_except_has_intent_marker`） |
| M2 把 marker 基线偷偷调大 56→60 | 文档自洽用例红 | 1 failed（`test_audit_doc_marker_is_self_consistent`） |
| M3 57 处均带 `noqa`（只看计数） | 计数用例红 | 1 failed（`test_silent_except_count_does_not_increase`） |
| M4 复原 | 绿 | 3 passed |

## 8. 后续建议（P2）

1. **`OPS_DEBUG_STRICT=1`**（P0-E 建议）：宽异常吞没时额外 stderr + traceback，生产默认关。本轮只做固定 warn，未做开关（避免新增环境矩阵）。
2. C 类 10 处逐条改「记 missing / fail-closed」，每处配变异测试（证明会红）。
3. 把 `hooks/` 纳入扫描口径，并在 gates 分层迁移（`GATES-LAYERING.md`）时清零或标 noqa。
4. engine 库层 print → logger 时，迁移 §5 的 13 条 warn。
5. 并发提醒：`test_silent_except_policy.py` 基线是**静默数 56**；任何 P1 轨在 `engine/` 或 `scripts/` 新增 `except Exception: pass/continue` 会让护栏变红——正确做法是加日志（不计入静默）或 `# noqa: BLE001`；若确属新设计，需同步改本文 marker（评审后）。
