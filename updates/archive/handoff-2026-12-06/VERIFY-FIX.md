# VERIFY-FIX：3 个 NEW 红修复（收集错误 / CODE_MAP / purpose 文案）

> 轨：VERIFY-FIX（task-111）｜时间：2026-12-06 13:31–14:0x（Asia/Shanghai）
> 环境：容器 `qwen38-yuebin-dflash2`（node3 `10.20.100.15`）
> 独立 clone：`/workspace/verifyfix`（`git clone -q --branch main /workspace/tookit-skills`）
> 分支：**`wip/verify-fixes`**（base = 本地 main `b6f61b7`；**未推 main**）
> 性质：**只改测试/生成器/文案**。不改产品运行时逻辑、不动 char 快照、不跑 GPU/真臂/L3。

## 0. TL;DR

三个 NEW 红（verifymain 报告 §3.2）全部修复，均属测试隔离/生成物/文案，**无产品回归**：

| # | NEW 红 | 修法 | 验证 |
|---|---|---|---|
| 1 | 2 个 collection error（`test_design_consistency` / `test_evidence_producers`）| 同名 `tools` 包冲突 → 改按路径 importlib 加载 + `_fix4_helpers` 无条件抢 `Plugins/ops` 到 sys.path 最前 + 新增回归守卫 | 单独/全量/污染顺序/反序 collect 全 0 error；变异验证守卫会红 |
| 2 | `test_code_map::test_module_cases` | `scripts/gen_code_map.py` GROUPS 补 11 个新模块（purpose_policy / v2_shadow / design_metrics + 8 个 pipeline P5/FIX4 模块）后重生成 | 生成器 rc=0（180 文件/292 行，幂等）；`test_code_map` 绿 |
| 3 | `test_purpose_exemption::test_off_hint_removed_from_prompts_and_errors` | 改**文案**：`CLAUDE-HARD-RULES.md:23` 删掉后门字面量 `OPS_GATE_PERF_EVIDENCE=off`，保留「反门禁考古」语义 | 全树零出现；`test_purpose_exemption` 绿；**未放宽断言**、未改 FIX5 懒提示语义 |

- **全量（修复后，容器默认环境）**：`2273 tests collected` → **0 collection errors**；**14 failed / 2247 passed / 10 skipped / 2 xfailed / 2 warnings，993.81s（16:33）**。
  剩余红 = **6 CHAR（待 regen，本轨不动）+ 8 ENV（7 基线 + `test_p4c_blocked`，与 clean-main 同口径）**，**0 NEW**。
- 目标组（必须绿）：`test_code_map.py` / `test_decision_table.py` / `test_purpose_exemption.py`（+ `test_purpose_decision.py`）= **90 passed**。
- 原始日志：容器内 `/tmp/vf-full.log`（可用 `docker exec -i qwen38-yuebin-dflash2 tail -40 /tmp/vf-full.log` 复核）。

## 1. 收集错误（2 errors）：同名 `tools` 包 + 模块导入期 sys.path 抢占

### 1.1 复现（修复前，HEAD `b6f61b7`）

```sh
cd /workspace/verifyfix
python3 -m pytest --collect-only -q --continue-on-collection-errors 2>&1 | tail -4
# 2258 tests collected, 2 errors in 21.80s
# ERROR Plugins/ops/tests/test_design_consistency.py
# ERROR Plugins/ops/tests/test_evidence_producers.py
# E   ImportError: cannot import name 'registry' from 'tools'
#     (/workspace/verifyfix/scripts/tools/__init__.py)
```

最短复现（真实收集顺序，污染文件在前）：

```sh
python3 -m pytest -q Plugins/ops/tests/test_bench_std_contract.py \
  Plugins/ops/tests/test_design_consistency.py \
  Plugins/ops/tests/test_evidence_producers.py --collect-only
# → 2 errors（单独跑这两个受害文件：14 tests collected，绿）
```

### 1.2 根因（sys.path 顺序污染）

仓库里有**两个同名顶层包**：

- `Plugins/ops/tools/` —— ToolRegistry 单一真源（`registry.py`）；
- `scripts/tools/` —— 工具实现脚本（`compare_bench` / `isa_probe` / ...）。

`test_bench_std_contract.py`（文件名 `b` 开头，收集顺序早于 `d`/`e`）在**模块导入期**执行
`sys.path.insert(0, REPO/"scripts")`（该文件 line 30-32），把 `scripts/` 顶到 sys.path[0]；
后两个文件在导入期执行 `from tools import registry` → 解析到 `scripts/tools`（没有
`registry.py`）→ `ImportError`。`_fix4_helpers` 原来的
`if str(OPS) not in sys.path: insert(0)` 因为 `Plugins/ops` 已在 sys.path（只是不在最前）
而不生效，抢不回来。

**不是代码 bug，是测试隔离 bug**：单独跑绿、全量 collect 直接报错（比 fail 更糟：测试根本没跑）。

### 1.3 修法（只动测试，不动运行时）

1. `Plugins/ops/tests/_fix4_helpers.py`
   - 新增 `load_tool_registry()`：`importlib.util.spec_from_file_location` 按路径加载
     `Plugins/ops/tools/registry.py`（与仓库既有约定一致：`Plugins/ops/tools/__init__.py`
     写明「仓库统一按路径加载」；`tests/test_tool_registry.py` 同做法）。**与 sys.path 顺序无关。**
   - `Plugins/ops` 改为**无条件**插到 `sys.path[0]`（先 remove 旧位置），保证 `pipeline` 等
     本目录模块解析稳定。
2. `test_design_consistency.py` / `test_evidence_producers.py`：
   `from tools import registry as TOOL_REG` → `TOOL_REG = load_tool_registry()`。
3. 新增 `Plugins/ops/tests/test_collection_isolation.py`：**子进程**按真实顺序
   （污染文件在前 + 两个受害文件在后）跑 `--collect-only`，把「单独跑绿、全量报错」
   变成可执行回归守卫。

### 1.4 验证

| 验证 | 结果 |
|---|---|
| 三文件按污染顺序 `--collect-only`（修复前） | **2 errors** |
| 三文件按污染顺序 `--collect-only`（修复后） | **34 tests collected, 0 error** |
| 默认全量 `--collect-only` | **2273 collected, 0 errors** |
| 反序 `pytest --collect-only tests Plugins/ops` | **2273 collected, 0 errors**（不依赖目录顺序） |
| 两个受害文件单独跑 | **14 passed** |
| 变异验证 ①：守卫 vs HEAD 原始三文件（helper 条件插入 + `from tools import registry`） | **guard 1 failed**（能抓住原 bug） |
| 变异验证 ②：恢复修复版 | **15 passed**（guard + 两个受害文件） |

## 2. CODE_MAP 重生成

- `scripts/gen_code_map.py` 的 `GROUPS` 补 **11 行**：
  - `Plugins/ops/engine/purpose_policy.py`（P4-B）、`Plugins/ops/engine/v2_shadow.py`（W1）、
    `scripts/design_metrics.py`（METRIC-FIX）；
  - `Plugins/ops/pipeline/` 的 8 个 P5-A~F / FIX4 模块：`task_registry` / `command` /
    `rules` / `producers` / `decision` / `executor` / `compose` / `render`
    （⑩ 组标题同步补 P5/FIX4）。
- 重生成：`python3 -I scripts/gen_code_map.py` → `rc=0`，**180 个文件 / 292 行**；
  再跑一次 md5 不变（幂等）。
- `test_code_map.py` → **绿**（1 passed）。

## 3. purpose 文案冲突（不放宽断言，改文案）

- 冲突：`test_purpose_exemption.py::test_off_hint_removed_from_prompts_and_errors` 要求
  `Plugins/ops/prompts`、`instrument/prompts`、`skills` 全树**零出现**
  `OPS_GATE_PERF_EVIDENCE=off`；而 P4-C 新增的 `Plugins/ops/prompts/CLAUDE-HARD-RULES.md:23`
  把它当**反面例子**写成了字面量（「最后拿读到的『例外条款』（…、`OPS_GATE_PERF_EVIDENCE=off`）去绕门」）。
- 选择**改文案**（verifymain 推荐项）：删掉该字面量，保留「反门禁考古」的论点与
  `purpose: ablation/calibration` 例子。**不改测试断言**（保留「零出现」严格安全闸），
  **不改产品运行时**（不碰 FIX5 的「读卡层只登记 / 真实运行路径 flush / 纯函数不 print」语义）。
- 验证：三处目录 `grep OPS_GATE_PERF_EVIDENCE=off` = **0 命中**；
  `test_purpose_exemption` + `test_purpose_decision` 全绿。

## 4. 全量测试（修复后）

```sh
cd /workspace/verifyfix
python3 -m pytest -q --continue-on-collection-errors     # 默认环境，未加 -m 过滤
# 14 failed, 2247 passed, 10 skipped, 2 xfailed, 2 warnings in 993.81s (0:16:33)
```

| 项 | 数值（修复后） | 参考：修复前（verifymain @86cd14a） |
|---|---|---|
| collected | **2273**（+15：2 个修复文件 14 条 + 1 条新守卫） | 2258 + 2 collection errors |
| collection errors | **0** | 2 |
| failed / passed / skipped / xfailed | **14 / 2247 / 10 / 2** | 16 / 2230 / 10 / 2 |
| 耗时 | **993.81s（16:33）** | 1014.42s（当时并发 2 个全量） |

### 4.1 剩余红分类（= 8 ENV + 6 CHAR，无 NEW）

| 类别 | 条数 | 明细 | 是否本轨处理 |
|---|---|---|---|
| CHAR（有意变更待 regen） | **6** | 4×`__next_json`（W1 新增 `v2` 块）+ 2×`__status_json`（P4-B brief 172→178 行） | ❌ 任务明确留待 regen（本轨不改快照） |
| ENV（基线/既有环境差） | **8** | 7 条 clean-main 基线 ENV（`test_baseline_ref` / `test_depth_rules` / `test_evidence` / `test_ingest_check` / `test_scheduler_shadow`×2 / `test_stage_registry`）+ `test_p4c_blocked::test_status_json_blocked_snapshot`（PM/ISA 顺序漂移，W1-NOTES §6 已记录） | ❌ 与 clean-main 同口径，不阻塞 |

> 与 verifymain §2.2/§3.1/§3.3 逐条对齐，**没有新增失败**（16→14：2 个 collection error 消失、
> code_map/purpose 两条转绿；CHAR/ENV 原样保留）。`test_card_index` 仍绿（基线 8 红里已修复项）。

### 4.2 全量 FAILED 清单（修复后，14 条）

```
FAILED Plugins/ops/tests/test_baseline_ref.py::TestBaselineRef::test_cases_matrix                    # ENV 基线
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[history_moe__next_json]            # CHAR
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[history_moe__status_json]          # CHAR
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[op-flash-mla__next_json]           # CHAR
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[op-moe-layer-l1__next_json]        # CHAR
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[op-moe-layer-l1__status_json]      # CHAR
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[op-silu-mul__next_json]            # CHAR
FAILED Plugins/ops/tests/test_depth_rules.py::TestDepthRules::test_cases_matrix                     # ENV 基线
FAILED Plugins/ops/tests/test_evidence.py::TestEvidence::test_cases_matrix                          # ENV 基线
FAILED Plugins/ops/tests/test_ingest_check.py::TestSchemaContract::test_cases_matrix                # ENV 基线
FAILED Plugins/ops/tests/test_p4c_blocked.py::test_status_json_blocked_snapshot                     # ENV 既有
FAILED Plugins/ops/tests/test_scheduler_shadow.py::test_scheduler_task_type_matches_decided_stage   # ENV 基线
FAILED Plugins/ops/tests/test_scheduler_shadow.py::test_s1_caliber_conflict_falls_back_to_s0        # ENV 基线
FAILED Plugins/ops/tests/test_stage_registry.py::test_gate_s0_scenarios                             # ENV 基线
```

## 5. 目标组复跑（必须绿）

```sh
python3 -m pytest -q Plugins/ops/tests/test_code_map.py \
  Plugins/ops/tests/test_decision_table.py \
  Plugins/ops/tests/test_purpose_exemption.py \
  Plugins/ops/tests/test_purpose_decision.py
# 90 passed in 38.20s
```

## 6. 边界 / 未做

- **不改 char 快照**：6 条 CHAR 红留给 regen 轨（`OPS_CHAR_REGEN=1`）单独做。
- **不改产品逻辑**：diff 仅 `Plugins/ops/tests/*`（3 改 1 新）、`scripts/gen_code_map.py`、
  `docs/CODE_MAP.md`、`Plugins/ops/prompts/CLAUDE-HARD-RULES.md`、本报告。
- 未跑 GPU/真臂/L3；未碰 `runs/`、候选、账本。
- ENV 8 条沿用 verifymain 的基线分类（不属本轨引入）。

## 7. 提交与分支

- 分支 **`wip/verify-fixes`**（base `b6f61b7`），4 个 commit（显式路径 add，未用 `-A`）：
  - `1a927c0` test(verify-fix): 修 2 个收集错误（同名 tools 包 sys.path 抢占）+ 收集隔离回归守卫
  - `b6cb2d8` docs(code_map): 补 P4-B/W1/METRIC 与 pipeline P5/FIX4 模块组并重生成
  - `ff0225c` docs(purpose): CLAUDE-HARD-RULES 去后门字面量（测试「零出现」闸保持）
  - `docs(handoff): VERIFY-FIX 报告`（本文件）
- **已 push 分支 `wip/verify-fixes`（不推 main）**：origin（`/workspace/tookit-skills`）
  与 GitHub（`git@github.com:benyuereal/tookit-skills.git`）各一份，见 `git log --oneline -4`。
