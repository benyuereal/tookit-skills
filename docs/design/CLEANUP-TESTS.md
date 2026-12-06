# 单元测试清理（C2）：1640 → 1626，删 19 条重复用例、合并 1 处模型契约、1 处文件级合并

> 2026-12-06 · 分支 `wip/clean-tests`（base `main@41ca65b`，容器 `qwen38-yuebin-dflash2`）
> 范围：`Plugins/ops/tests/`、`Plugins/ops/hooks/test_*.py`、根 `tests/`。
> 不跑 GPU/真臂；不改业务代码；**单元测试全部在容器内跑**（Mac 本地结果不作为依据）。

## 0. 结论（TL;DR）

| 指标 | before（main@41ca65b） | after（wip/clean-tests） | 变化 |
|---|---|---|---|
| `pytest Plugins/ops/tests Plugins/ops/hooks tests` collected | **1640** | **1626** | **-14（-0.9%）** |
| 测试文件数 | 202 | 202 | 删 1（`test_verdict_semantics.py`）+ 增 1（`test_roofline_models_contract.py`） |
| 全量 result | 8 failed / 1623 passed / 9 skipped / **743.84s（12:23）** | 8 failed / 1609 passed / 9 skipped / **749.43s（12:29）** | **红数与基线逐条一致（0 新红）**；时长持平（+0.75%，并发负载波动）；passed −14 = 删除的 item 数 |
| 删除的重复用例 | — | **19 条**（7+3+9，逐条映射见 §2） | 每条都有「更强/等价覆盖」指向 |
| 参数化合并 | — | **4 份 `TestModelSpec`（9 条用例、4 个模型）→ 1 个表驱动 item（7 个模型）** | 覆盖 4→7 个模型，**扩了 3 个** |
| 文件级合并 | — | `test_verdict_semantics.py` → `test_verdict_and_report.py`（唯一覆盖迁移，删旧文件） | 断言重复 −3 条 |
| 永久 skip | 0（见 §1.3） | 0 | — |

**为什么没有「大批删除」**：P0-F 已经把 2198 → 1371（表驱动合并，DELETE=0）；本轮用
AST/动态加载扫描复核后确认 **0 个测试 import 已删除模块、0 个测试引用已删函数、0 个永久 skip**
（§1）。剩下的弃用形态只有「同一函数被多个文件镜像测试」和「模型契约复制」两类，因此
本轮的删除都是**逐条可映射的重复覆盖**，不是为减数而删。

## 1. 扫描证据（怎么找的「弃用」）

扫描对象：`Plugins/ops/tests/*.py`（199）+ `Plugins/ops/hooks/test_*.py`（3）+ 根 `tests/`（2）
= 202 个测试文件 / 1640 collected item。

### 1.1 import 已不存在模块 / 引用已删函数 —— **0 命中**

- AST 扫全部 `import X` / `from X import Y`（本地模块：`engine.*`/`pipeline.*`/`tools.*`/
  `hooks.*`/`_loader`/`_case_matrix`），用 `importlib.util.find_spec` + `hasattr` 解析：
  **0 个缺失模块、0 个缺失符号**。
- 仓库内 148 个测试文件用 `spec_from_file_location(...)` **动态加载** 211 个模块（P3 拆分后
  的常见形态）。逐条解析加载路径 + `module.attr` / `getattr(module, "...")` 引用：
  **0 个路径不存在、0 个属性不存在**。
- `pytest --collect-only`：**0 collection error**（P3 拆分后 compatibility shim 全部在位）。
- 结论：所谓「测试指向被搬走/删除的函数」在当前 main 上**不存在**；P3 的 9769f03 已适配过
  两处，其余测试走 shim 全部有效。故本类**删除 0 条**。

### 1.2 永久 skip —— **0 命中**

- 无条件 `@pytest.mark.skip` / 模块级 `pytest.skip(...)`：**0 个**。
- 带条件的 4 个：`test_forge_step.py`（2×`skipif(not ...)`）、`test_opbench.py`（`skipUnless(_cuda_available)`）、
  `test_probe_cli.py`（`skipUnless(真实卡)`）——全部是**环境声明式**，无 GPU/DTK 时跳过、有环境时真跑，不属于永久 skip。
- `setUpClass` 里的 `SkipTest` 条件全部是「PyYAML 未安装」或「数据文件应存在」；容器内
  `data/ops/isa-surfaces.yaml`、`auto-iteration/references/dominant-to-surface.yaml`、
  `auto-iteration/cases/008-*/results/paged-decode.json` 均存在 → 这些用例**实际都会跑**。
- 全量 9 skipped = GPU/L3/DTK 声明式 skip（与基线一致，after 见 §6）。

### 1.3 重复覆盖 —— 用两种判据找

1. **调用场景判据**：AST 提取每个用例的「被调函数名 + 字面量参数」，跨文件分组；
   同一 `(函数, 字面量参数)` 出现在 ≥2 个文件 → 候选。
2. **类/方法名判据**：同名的 `Test*` 类、同名非聚合 `test_*` 方法跨文件出现 → 候选。

人工复核后确认 **3 组真重复**（其余是不同模块同名 helper 或共享 fixture 写法，见 §7）：

| 组 | 重复内容 | 处理 |
|---|---|---|
| A | `test_accountability.py::TestL1WriteBoundary` 的 7 条**纯模块层**断言 | 删除（映射见 §2.1） |
| B | `test_downgrade_genuine_win.py` 中 3 条 `_should_downgrade` 语义用例 | 删除（映射见 §2.2） |
| C | 4 个模型测试文件里复制的 `TestModelSpec`（9 条用例） | 合并为 `test_roofline_models_contract.py`（§3.1） |

## 2. 删除清单（逐条映射：被谁更强/等价覆盖）

### 2.1 `Plugins/ops/tests/test_accountability.py`（−7 条）

L1 原本把 `engine/guard.py` 的写权边界断言**原样复制**了一份；`test_guard.py` 是这条语义的
专属文件且覆盖更全（多：baseline/knowledge、symlink 绕过、ArtifactWriteViolation 契约）。
L1 保留 **2 条 hook 接线用例**（`test_hook_blocks_artifact_write` / `test_hook_allows_probe_write`），
这才是本文件不可替代的部分（真 hook 路径）。

| 删除（test_accountability.py，原 L83–105） | 等价/更强覆盖（Plugins/ops/tests/test_guard.py） |
|---|---|
| `TestL1WriteBoundary::test_blocks_ledger_write` | `test_blocks_ledger_write` L61（同函数同断言） |
| `TestL1WriteBoundary::test_blocks_deliverable_write` | `test_blocks_deliverable_write` L67 |
| `TestL1WriteBoundary::test_blocks_receipt_write` | `test_blocks_receipt_write` L72 |
| `TestL1WriteBoundary::test_allows_own_script_write` | `test_allows_own_probe_script_write` L83（多断言 `report.md`/`runs/probe.json`） |
| `TestL1WriteBoundary::test_allows_running_probe_script` | `test_execution_is_no_longer_blocked` L116（4 种命令 vs 2 种） |
| `TestL1WriteBoundary::test_no_exec_blacklist` | `test_no_exec_blacklist_left` L128 |
| `TestL1WriteBoundary::test_normalization_blocks_bypass` | `test_normalization_blocks_dotdot_bypass` L90 |

### 2.2 `Plugins/ops/tests/test_downgrade_genuine_win.py`（−3 条 case，item 数不变）

| 删除（`_case_*`，已从聚合表移除） | 等价/更强覆盖 |
|---|---|
| `_case_test_base_is_best_never_downgrades` | `test_dirty_base_circuit_breaker.py::_case_test_base_is_best_never_downgrades` L45（同函数同参数同断言） |
| `_case_test_non_accepted_never_downgraded` | 同上文件 `_case_test_non_accepted_never_downgraded` L51 |
| `_case_test_non_promoted_base_does_not_supersede` | `test_engine_credibility.py::test_base_override_marks_provenance` L177（真卡 fixture，断言 L194 `base_is_best is False` 等价） |

保留下来的 5 条是本文件独有的 attempt-22 回归：`genuine_win_not_downgraded`（0.15712 vs
known 0.1824）、`slower_than_known_still_downgraded`、promoted-base 压过 stale knowledge 的三条
（`supersedes`/`worse_than_known`）与 `no_known_best_still_downgrades`。

### 2.3 模型测试文件（−9 条用例，见 §3.1 合并）

`test_attention_decode_model.py`、`test_matmul_model.py`、`test_reduce_lastdim_model.py`、
`test_sparse_mla_model.py` 各删 `TestModelSpec` 整个类：
- `test_model_spec_contract`（4 份）、`test_args_match_signature`（4 份，reduce 为 `_case_` 聚合形态）
- `test_reduce_lastdim_model.py::TestModelSpec::_case_test_callable_with_positional_args`（1 条）
  → 由新文件 `_case_args_accept_positional_arguments` 对**全部 7 个模型**统一覆盖（更强）。

### 2.4 `test_verdict_semantics.py`（文件级合并，−3 条重复断言）

该文件 3 条 `_case_*` 中的 `contract.decide_verdict` 场景（FAIL:evidence→NEUTRAL、
FAIL:accuracy→REVERT、PASS→KEEP）与 `test_verdict_and_report.py` 的 §2 用例**逐条重复**。
唯一独有覆盖 2 条，已迁入 `test_verdict_and_report.py`：
- `test_hip_variant_requires_built_so`（HIP_VARIANTS 注册 ≠ 实现，`_implemented_variants()` 只认
  `.so` 存在）→ 原样迁移；
- `iterate.decide_verdict`（旧 API）三条语义 → 新 `_case_test_legacy_iterate_decide_verdict_keeps_semantics`
  并注册进 `test_module_cases` 聚合。
删旧文件后断言一条不少，重复的 `contract.decide_verdict` 3 条不再两处维护。

## 3. 合并清单（优先合并，不是只删）

### 3.1 模型 `MODEL_SPEC` 契约：4 份复制 → 1 张表，覆盖模型 4 → 7

新文件 `Plugins/ops/tests/test_roofline_models_contract.py`（1 个 collected item，表驱动 aggregate）：

- 每模型 3 条断言：`MODEL_SPEC` 字段齐全（fn/args/peak/bound）；`fn` 可调用且 `args` 按
  **derive.py 自己的** `_norm_param_name`（小写+去尾 `_`）落到签名形参；`args` 可全部按位置
  bind（derive 动态调用前提）。
- 全表断言：`peak/bound` 合法枚举；`models/` 下每个公开模型都必须进表（防新模型漏检）。
- 覆盖表：`matmul / reduce_lastdim / attention_decode / sparse_mla / elementwise / mqa_logits / grouped_gemm`。
  其中 **elementwise / mqa_logits / grouped_gemm 此前完全没有 MODEL_SPEC 契约守卫**。
- 为什么不用 `pytest.mark.parametrize`：按仓库 P0-F 既有约定（`_case_matrix.py` 顶注），
  parametrize 每个参数仍生成独立 item、不减少 collected；表驱动 aggregate 是仓库内的
  参数化形态，7×3 条 case 失败时逐条报模型名。

### 3.2 verdict 两个文件合并（−1 文件）

见 §2.4。`test_verdict_semantics.py` 删除，`test_verdict_and_report.py` 6 → 7 items
（+`test_hip_variant_requires_built_so`；旧 API case 并入既有聚合 item）。

## 4. 保留清单（本轮零改动，逐项说明）

| 文件 | 为什么不能动 |
|---|---|
| `test_characterization.py`（29） | P3 拆分逐字节快照守卫；删=重构不可验证 |
| `test_loop.py`（48）、`test_loop_uniqueness.py` | 引擎主路径 + 判据唯一性 |
| `test_ops_gate.py`（48）、`hooks/test_ops_gate_rules.py`（57）、`hooks/test_hook_protocol.py` | 门禁 L0/L1 分层，两文件面向不同层**不是重复**（rules=判定逻辑，ops_gate=opverify/manifest 验收） |
| `test_perf_evidence*.py`、`test_perf_targets.py`、`test_route_wiring.py`（6） | 五元组/可及率/路由口径 |
| `test_required_actions.py`、`test_task_registry.py` | 12 task 契约 |
| `test_blackboard*.py`（fields/render/shadow） | Blackboard 字段/渲染/对账 |
| `test_*registry*.py`、`tests/test_tool_registry.py` | 注册表单源 |
| `test_verdict_and_report.py`（合并后 7） | DISPATCH-9 判定 + report 硬交付 |
| `test_guard.py`（10） | 写权边界唯一权威（本轮反而**加强**：7 条重复断言归口到这里） |
| `test_dirty_base_circuit_breaker.py`（4） | 脏分母/known-best 降级权威（本轮吸收 2 条重复 case） |

## 5. 只列清单、未删除（P5-C 会统一处理 / 本轮不碰）

stage / scheduler 相关（`pipeline/stage_registry.py`、`pipeline/scheduler.py` 是 P5 设计里
要移除的层，测试留给 P5-C 统一删，本轮**一条不删**）：

| 文件 | 现状 | 说明 |
|---|---|---|
| `Plugins/ops/tests/test_stage_registry.py` | 3 items，**基线 1 红**（`test_gate_s0_scenarios`） | stage 注册表将被 P5 移除 |
| `Plugins/ops/tests/test_scheduler_shadow.py` | 3 items，**基线 2 红**（task_type 映射 / S1 fallback） | scheduler 影子将被 P5 移除 |
| `Plugins/ops/tests/test_level_scheduler.py` | 14 items | 测 `nextstep` 的 P 层调度，P5 层级重构会重新定义 |
| `test_blackboard_fields.py`、`test_bottleneck_gate.py`、`test_method_registry.py` | 引用 stage_registry/stage 别名 | 关键文件（blackboard 在保留清单），只记录牵涉面 |

## 6. 基线红 / ENV 对比（before → after）

命令（容器内，独立 clone `/workspace/clean2`，base `main@41ca65b`）：

```sh
python3 -m pytest Plugins/ops/tests Plugins/ops/hooks tests -q --continue-on-collection-errors
```

| | collected | passed | failed | skipped | 时长 |
|---|---|---|---|---|---|
| before | 1640 | 1623 | 8 | 9 | 743.84s（12:23） |
| after | **1626** | **1609** | **8（逐条同基线）** | **9** | **749.43s（12:29）** |

**基线 8 红逐条归因（after 必须逐条一致 = 0 新红）：**

| # | 失败测试 | 归因 | 与 C2 关系 |
|---|---|---|---|
| 1 | `test_baseline_ref.py::TestBaselineRef::test_cases_matrix` | **ENV**：clean clone 缺 `.artifacts/local/op-moe-gating-curated_local/runs/loop/_ab.json`（gitignored 的本地产物），`opverify validate` 报 1 error | 与本轮无关 |
| 2 | `test_depth_rules.py::TestDepthRules::test_cases_matrix` | 同上（同一 E25 错误） | 无关 |
| 3 | `test_evidence.py::TestEvidence::test_cases_matrix` | 同上 + `gaps.md` 与卡片不同步（生成物需重跑 `scripts/gen_gaps.py`） | 无关 |
| 4 | `test_ingest_check.py::TestSchemaContract::test_cases_matrix` | ENV：`field_mapping` 引用的数据文件在 clean clone 缺失 | 无关 |
| 5 | `test_card_index.py::TestReferencePathsExist::test_repo_paths_in_reference_section_exist` | **数据陈旧**：3 处卡内引用仍指向 `Plugins/ops/auto-iteration/SKILL.md`（P3.5 已把 skills 移到 `Plugins/ops/skills/auto-iteration/`）→ 应改引用，不改测试 | 只报告，留给 P3.5/lead |
| 6 | `test_stage_registry.py::test_gate_s0_scenarios` | P5 层重构，见 §5 | 不碰 |
| 7 | `test_scheduler_shadow.py::test_scheduler_task_type_matches_decided_stage` | 同上 | 不碰 |
| 8 | `test_scheduler_shadow.py::test_s1_caliber_conflict_falls_back_to_s0` | 同上 | 不碰 |

> 说明：1–5 的根因是 **clean clone 无本地生成物 / P3.5 移动后引用未更新**，属仓库既有
> ENV/数据问题；本轮不修测试也不改数据（C2 只清测试），在报告中移交 lead。

## 7. 复核过但**不删**的「疑似重复」（残差清单）

| 候选 | 为什么不是重复 |
|---|---|
| `test_isa_expect.py` ↔ `test_isa_mmac.py` | 前者测 `check_isa_expect` 文本判据；后者测 `record_isa` 写 sidecar + v_mmac 被计入 mfma 的**集成链路**（P3 门禁修复回归），断言机制不同 |
| `test_pmc_staleness.py` ↔ `test_sediment_gate_and_ledger.py` | 前者=源码指纹失效；后者=台账轮次/valid_until 语义，函数同 fixtures 不同 |
| `test_nextstep.py` / `test_nextstep_12.py` / `test_nextstep_tdir.py` / `test_plan_cmd_contract.py` | 判定顺序 / 12 类产物链 / 题面定位 / cmd 可执行契约，四个维度互补 |
| `test_advance.py` ↔ `test_ledger_types.py` | `Cand(...)` 字面量相同，但前者测 advance 判据、后者测 ledger 类型/序列化 |
| `_case_test_selftest_passes`（16 个文件） | 每个跑**不同脚本**的 `--selftest`，不是同一断言 |
| `test_persist*.py`（12 个） | P3.4 拆包后按 write-step 一一对应，dry-run/idempotent 同名但对象不同 |
| `test_accountability.py` L2/L3/L4 | 收据/三出口预算门，独有 |
| 模型文件里的 `TestLegality._case_test_illegal_has_no_prediction` 等 | 各模型非法配置不同（LDS/tile/block_rows 各一套），不是同一场景 |

## 8. 复现 / 验收命令

```sh
# 容器内（唯一有效口径）
ssh root@10.20.100.15 "docker exec -i qwen38-yuebin-dflash2 sh -c '
  cd /workspace/clean2 && git checkout wip/clean-tests && \
  python3 -m pytest Plugins/ops/tests Plugins/ops/hooks tests -q --continue-on-collection-errors'"

# 只跑本轮改动的文件（≈15s）
python3 -m pytest Plugins/ops/tests/test_roofline_models_contract.py \
  Plugins/ops/tests/test_accountability.py Plugins/ops/tests/test_guard.py \
  Plugins/ops/tests/test_downgrade_genuine_win.py Plugins/ops/tests/test_dirty_base_circuit_breaker.py \
  Plugins/ops/tests/test_verdict_and_report.py Plugins/ops/tests/test_{attention_decode,matmul,reduce_lastdim,sparse_mla}_model.py \
  -q      # 期望 80 passed
```

分支：`wip/clean-tests`（不推 main）。改动文件：
`test_accountability.py`、`test_downgrade_genuine_win.py`、`test_attention_decode_model.py`、
`test_matmul_model.py`、`test_reduce_lastdim_model.py`、`test_sparse_mla_model.py`、
`test_verdict_and_report.py`、删除 `test_verdict_semantics.py`、新增 `test_roofline_models_contract.py`。
