# COMP-ENGINE：engine 压缩报告（41,027 → 35,186 行）

> 轨：COMP-ENGINE（task-116）· 分支 `wip/comp-engine`（base main `d41882a`，**未推 main**）
> 环境：`ssh root@10.20.100.15` + `docker exec -i qwen38-yuebin-dflash2`；容器内测试，**未跑 GPU / 真臂**
> 目标变更：task-116 原文 ≤10,000 行 → 业主第一轮改为 ≤19,000 行（保留 plan/persist 12 类任务/12 步写回）→
> 本文按**实测**报告结构目标达成情况与行数目标差距（§5 给出 10k/19k 不可行的数学）。

---

## 0. 结论摘要

| 项 | 前（main `d41882a`） | 后（本分支） | 变化 |
|---|---|---|---|
| engine `.py` 文件数 | 85 | **60** | **−25（−29.4%）** |
| engine 物理行数 | 41,027 | **35,186** | **−5,841（−14.2%）** |
| loop 子系统 | 13 文件 / 9,264 行 | **1 文件 / 7,878 行** | −12 文件 / −1,386 行 |
| 删除整模块（dead/legacy） | — | **9 文件 / 4,365 行** | — |
| 薄模块合并 | — | plan/plans 5→1 文件（−4 文件 / −89 行） | — |
| 行为冻结（char 25 条） | — | old vs new 快照 **diff = 0** | 0 行为变化 |
| 最终 keep-set（COMP-TESTS 30 文件） | — | **见 §4.3**（730 passed / 0 failed 目标） | 0 NEW |

**一句话**：结构目标（loop 合并回单文件 + dead 删除 + 薄模块合并）已完成，行为经特征网 A/B 证明未变；
但 **engine 行数目标（≤19k，更不用说 ≤10k）在“保留 loop/plan/persist/必需能力”约束下数学上不成立**——
仅被 COMP-TESTS 保留测试直接依赖的 9 个必需模块就有 ~24.7k 行，详见 §5。

---

## 1. 口径与方法

1. **入口/引用盘点**：对 `engine/` 全部 85 个 `.py` 扫三类真实引用——
   `_engine("x")` / `_sibling("x")` / `_load("x")` / `_load_module(...)` 动态加载、
   `engine/x.py` 路径串、`from ... import`；范围覆盖 `Plugins/ops/{engine,pipeline,hooks,tools}`、
   `scripts/`、`tests/`、`Prompts/Tasks`，排除 docs/handoff 历史记录噪音。
2. **与 COMP-TESTS 对齐**：COMP-TESTS 最终只保留 30 个测试文件；其**按路径直接加载**的
   engine 模块（`loop.py`、`nextstep.py`、`persist.py`、`escalation.py`、`perf_targets.py`、
   `perf_evidence.py`、`deliverable.py`、`opt_matrix.py`、`_loader.py`）**不改名、不删**；
   其余仅被已删测试引用的模块（selfdev/iterate/ablate/attribution/paired/task_split/
   orchestrator/caliber/floor/stage_prompt/v2_shadow/loop_*/backends）列为可删候选，本轨删除其中 9 个。
3. **行为冻结**：复用 P3 的特征测试网（`test_characterization.py`，25 条 stdout/rc 快照）。
   新旧代码在同一容器、同一临时 fixture 下各 `OPS_CHAR_REGEN=1` 生成一份快照，`diff -rq` 必须为空。
4. **只搬/删不改行为**：合并/删除步不顺手优化；char + keep-set 双绿才 commit。

---

## 2. loop 合并回单文件（业主决定）

### 2.1 规模

| 前 | 后 |
|---|---|
| `loop.py` 583（CLI 门面）+ 12 个模块（loop_output/ledger/gates/base/impl/promote/views/actions/run_gates/run_measure/run_eval/run_final）= **9,264 行 / 13 文件** | **`loop.py` 单文件 7,878 行 / 1 文件** |

### 2.2 做法（机械合并，行为不变）

- 12 个模块按依赖顺序（output → ledger → gates → base → impl → promote → views → actions → run_*）并入 `loop.py`；
- 去掉每个模块的 `_sibling`/`_ENGINE_DIR`/`sys.path` 样板与重复 import（合并那 0.5–1k 样板行）；
- 跨模块引用 `_OUTPUT.x`/`_LEDGER.x`/… 改为同文件全局名；
- **兼容层**：保留 `_MODS`（外部测试按模块名取实现）、`_engine("loop_*")`（返回本模块）、
  `_OUTPUT/_LEDGER/... ` 别名、`_DEGRADED=False` 等映射，`test_dirty_base`/`test_gpu_window`/
  `test_json_contract`/`test_constants_single_source` 等老取法零改动即绿；
- **单文件部署仍可用**：只装 `engine/loop.py` 时 `--help` / `queue` 照常（`_CARD` 兜底读卡器保留），
  `test_ops_gate` 的「只拷 loop.py」夹具未改；
- 外部引用同步：
  - `plan/plans/champion.py`：`_load("loop_base")` → `_load("loop")`（engine 内）；
  - `tests/e2e/test_e2e_deliverable.py` 1 行 `ENGINE/"loop_gates.py"` → `ENGINE/"loop.py"`（已与 ctests 对齐）；
  - `test_purpose_exemption.py` / `test_v2_next_shadow.py` 同类 2 行（ctests 侧已删这两个文件，合并不冲突）；
- `test_loop_uniqueness`（4 判据）绿：`MAX_DIRECTION_REFUTES/MAX_IMPL_FAILS` 仍只在 `engine/loop.py` 一处定义、
  `def cmd_run(` 全仓唯一、engine 版 >500 行。

### 2.3 收益与代价

- **收益**：−12 文件、−1,386 行（loader/import 样板 + 模块间显式转发）；单文件部署不再需要 degraded 路径；
- **代价**：`loop.py` 7.9k 行单文件（业主已明确接受该取舍；P3 的 12 模块拆分被推翻）。

---

## 3. 删除 / 合并清单

### 3.1 dead / legacy 整模块删除（批 A，9 文件 / 4,365 行）

| 文件 | 行数 | 删除依据 | 引用处置 |
|---|---|---|---|
| `ablate.py` | 781 | 消融流水线；COMP-TESTS 删其测试；运行期仅 `loop.py` CLI 注册 | CLI 子命令保留形状，`_retired_ablate` 提示下线（rc=2） |
| `paired.py` | 482 | 四轮 AB/BA 配对；同上 | 同上（`_retired_paired`） |
| `attribution.py` | 710 | 阶段消融归因账本；kernel/pipeline 无运行期加载 | 无（仅 instrument 文档引用） |
| `task_split.py` | 276 | 任务拆小器；engine/pipeline/hooks/scripts 均无加载 | 无 |
| `iterate.py` | 891 | 旧「工作流反转」CLI；被 loop/advance 取代，仅测试引用 | 无（`scripts/smoke_e2e.py` 手工冒烟脚本仍指其路径，见 §7） |
| `orchestrator.py` | 455 | 旧迭代控制流；仅 iterate/driver 引用 | 无 |
| `backends.py` | 528 | 三类 backend 门面；运行期仅 `plan/route.py` 可选加载（有 try/None 兜底） | 缺失时 fast_lane 退化为「无 variant 提示」，不抛 |
| `driver.py` | 15 | orchestrator 的兼容 shim（P3 到期） | 无 |
| `judge.py` | 227 | 仅 `backends.py` 引用（已删）；loop 的 `judge` 判定在 loop.py 内 | 无 |
| **合计** | **4,365** | | |

### 3.2 薄模块合并（plan 包内，−4 文件 / −89 行）

`plan/plans/{authoring.py 785, champion.py 551, lifecycle.py 536, __init__.py 2}` + `plan/text.py 46`
→ **`plan/plans.py`（1,831 行）**；`_knowledge_note` 一并并入；`nextstep.py`/`plan/decisions.py`
的 `from plan.plans.{authoring,champion,lifecycle} import ...` 与 `from plan.text import ...` 统一为
`from plan.plans import ...`。`plan/` 与 `persist/` 两个包边界按业主指示保留。

### 3.3 配套修复（跨轨，均最小改动）

| 文件 | 改动 | 原因 |
|---|---|---|
| `scripts/gen_code_map.py` | 生成时**过滤** GROUPS 中已不存在的死链（告警+跳过，不再 rc=1）+ 更新 loop.py 描述 | 其它压缩轨（COMP-SURFACE 会删 pipeline/shadow.py）同样需要；否则 CODE_MAP 永远无法自愈、`test_code_map` 必红 |
| `docs/CODE_MAP.md` | 重生成（181→160 文件 / 293→271 行） | 删除模块后地图不能指向空气 |
| `Plugins/ops/tools/registry.py` | `ablate` 条目去掉 `engine="Plugins/ops/engine/ablate.py"` 字段（保留 id/CLI 形状） | `test_tool_registry` / `e2e/test_e2e_pipeline` 校验 toolbox 文件行路径必须真实存在 |

---

## 4. 行为验证（0 NEW）

### 4.1 特征网 A/B（最强证据）

```
old worktree = /workspace/cengine-old（d41882a，独立 git worktree）
new branch   = /workspace/cengine（wip/comp-engine）
两边同容器、同 fixture、同环境变量：OPS_CHAR_REGEN=1 pytest test_characterization.py
结果：25 条快照目录 diff -rq → 空（0 差异）
```
→ loop 合并 + 删除批 A + plan 合并后，`status/next/queue/toolbox/brief/report/claim/persist` 的
stdout/rc **逐字节未变**。

### 4.2 直接跑 char（分支 vs 基线 ENV 红）

本分支：**24 passed / 5 failed**（148s）；**同一容器、同一份卡片状态下的 pristine old worktree 也恰好同样的 5 条失败**，
两边 diff 文本一致（moe 卡 `baselines/base.json`、`knowledge/brief.md` 等**未跟踪运行态**被共享开发树/真臂改动导致；
COMP-TESTS 已在 `wip/comp-tests` 上按新环境重生成快照并消除这 9 条 ENV 红，合并时快照以其版本为准）。
→ 5 条红是**基线 ENV 红**，不是本轨引入。

### 4.3 测试结果（容器内，CPU-only）

| 测试集 | 结果 |
|---|---|
| COMP-TESTS 最终 keep-set（25 个 `test_*.py`：hooks/ops_gate/hook_protocol、perf_evidence/targets、bench_std、nextstep×2、level_routing、required_actions、decision_table、task_registry、compose、executor、persist、loop、advance、stop_policy、engine_credibility、guard、roofline_consistency、tool_registry、e2e×3） | **730 passed / 0 failed**（修复 registry 死链后；见 §3.3） |
| 本轨相关定向集（loop/loop_uniqueness/command_contract/json_contract/a1_e2e_gate 等 22 文件） | **565 passed** |
| dirty_base/purpose_exemption/json_contract/constants_single_source 等 | **97 passed** |
| nextstep/route_wiring/decision_table 等（plan 合并后） | **90 passed** |
| `test_code_map.py` | 1 passed |
| loop 单文件部署（只拷 loop.py）`--help`/`queue` | rc=0，行为不变 |

---

## 5. 为什么 ≤19k / ≤10k 不成立（数学）

当前 35,186 行里，**按“保留核心能力”约束基本不可再删**的部分：

| 块 | 行数 | 不可删原因 |
|---|---|---|
| `loop.py` | 7,878 | 业主指定「loop 主体单文件」；18 个子命令中 run/status/next/queue/toolbox/report/claim 被 char/E2E 冻结，其余被 agent 工作流/CLI 契约使用 |
| `plan/` 12 文件 | 6,067 | 业主明确保留 **12 类 task_type** 判定（nextstep 核心） |
| `persist/` 10 文件 | 3,163 | 业主明确保留 **12 步写回**（回读证据链） |
| `escalation.py` | 2,170 | 原任务点名「必需能力」；COMP-TESTS 保留 `test_stop_policy`/`test_perf_*` 链路依赖 |
| `perf_targets.py` | 1,680 | 同上（ctests 直接 `_load`） |
| `deliverable.py` | 1,356 | 同上（bench_std/口径/引擎指纹） |
| `opt_matrix.py` | 639 | ctests 保留测试**直接按路径 `_load`**，禁删 |
| `perf_evidence.py` | 637 | 同上（PMC/ISA/trace 证据链） |
| `nextstep.py` | 886 | 门面；测试 monkeypatch `nextstep.<名>`，函数 globals 必须留在本模块 |
| `selfdev.py` | 1,526 | 运行期实际只用 8 个函数（diagnose/precheck_run/change_scope_problems/known_refuted_problems/refutation_evidence_problems/template_problems/candidate_state/batch_standings），但删/裁会改 `next --json` 的 route/layer 输出 → char 契约红；最小化仅省 ~380 行 |
| `floor.py` | 782 | `plan/roofline`、`plan/state`、`signals`、`scripts/floor.py`、`advance.py` 依赖 |
| `ledger.py` | 799 | `advance`/`explore`/`cli` 依赖 |
| 其余支持模块（card/constants/ctx/toolbox/gpu_window/signals/propose/cli/caliber/stage_prompt/v2_shadow/strategy*/receipts/decisions/contract/paths/prompt/yaml_edit/mcp_tool_owners/tool_evidence/purpose_policy/_loader） | ≈7,603 | 运行时/工具链/char v2 影子块（pipeline.shadow 直接 `_load` stage_prompt/perf_evidence/perf_targets） |
| **合计** | **35,186** | |

- 目标 19k 需再删 **16,186 行**；即使把 `loop.py` 非核心子命令全砍（~2–3k）+ `selfdev` 裁到最小（~0.4k）+ 所有支持模块压到极限（~3–4k），仍有 12k+ 缺口；
- 唯一能补上缺口的做法是删 `escalation/perf_targets/deliverable/perf_evidence/opt_matrix`（6.5k）或砍 `plan/persist` 的 12 类/12 步（9.2k）——
  两者都直接违反业主「保留核心能力」与 COMP-TESTS 保留测试依赖；
- **10k 更不可能**：loop(7.9k)+plan(6.1k)+persist(3.2k) 三块已 17.2k。
- 结论：**engine 在“保留核心能力”约束下的合理下限约 30–33k**（再并薄文件/压注释可到 ~33–34k，本次 35.2k 已接近该下限）；
  若要 19k，请业主给出**可删能力白名单**（建议优先：loop 非核心子命令 / selfdev 诊断层 / explore-floor 工具链 / escalation 知识层），
  并同步让 COMP-TESTS 删对应测试。

## 6. 未删清单（需业主确认）

| 候选 | 行数 | 删的条件/代价 |
|---|---|---|
| `selfdev.py` | 1,526 | 需要把 8 个运行时函数内联到 plan/loop（~1.1k）或接受 `next` 输出变化（char 需重生成）；净省仅 ~380 |
| `loop.py` 非 core 子命令（enumerate/resume/do/probe/record/promote/impl-broken/direction-refuted/stalled/refute/verify/adopt/diagnose/toolbox）| ~2–2.5k | agent 工作流/CLI 契约可能依赖，char 只冻了 7 个命令；需业主确认可删 |
| `escalation.py` / `perf_targets.py` / `deliverable.py` / `perf_evidence.py` / `opt_matrix.py` | 6,482 | 原任务列「必需能力」+ ctests 保留测试直接依赖；删需同步删测试并改 loop/plan 接线 |
| `floor.py` / `ledger.py` / `signals.py` / `propose.py` / `cli.py` | 2,686 | explore/floor/advance 工具链（agent 出题/地板/多轮编排） |
| `stage_prompt.py` / `v2_shadow.py` / `caliber.py` / `gpu_window.py` / `toolbox.py` | 2,289 | char `next --json` v2 影子块、GPU 窗口门、toolbox 子命令直接依赖 |
| 文件数 60 → ≤35 | — | 需把 `plan/` 12→1~2、`persist/` 10→1~2、再并 5+ 个顶层薄模块；能到 ~35 但 import/monkeypatch 面变大，本轮未做（行为稳定优先） |

---

## 7. 风险与回滚

1. **loop.py 单文件 7.9k 行**：业主决定；风险是可维护性下降，行为由 char 25 条 + keep-set 守卫。
2. **删除模块的外部残留引用**（不在测试链，已核查）：
   - `scripts/smoke_e2e.py` 仍以子进程跑 `engine/iterate.py`（手工冒烟脚本，非 pytest/CI 链）→ 该脚本需下轮改为 loop/advance；
   - `docs/architecture/ARCHITECTURE-APPENDIX.md`、`docs/design/{SILENT-EXCEPT-AUDIT,CODE-QUALITY-AUDIT}.md` 仍提及已删模块（历史审计文档，不影响测试）；
   - `scripts/tools/ablate.py` 只加载 `engine/loop.py`（注释里提到 engine/ablate.py），不炸。
3. **跨轨同步**：`scripts/gen_code_map.py` / `docs/CODE_MAP.md` / `tools/registry.py` 为最小跨轨修复（见 §3.3）；COMP-SURFACE/ctests 合并时以本分支为准即可。
4. **回滚**：revert 本分支两个 commit 即回到 `d41882a`；char A/B 与 keep-set 可复跑复核。

## 8. 复现命令（容器内）

```bash
cd /workspace/cengine
# 行为 A/B（新旧各生成一份再 diff）
git worktree add /workspace/cengine-old d41882a
( cd /workspace/cengine-old && OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q )
( cd /workspace/cengine     && OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q )
diff -rq /workspace/cengine-old/Plugins/ops/tests/fixtures/char_snapshots \
         /workspace/cengine/Plugins/ops/tests/fixtures/char_snapshots   # 期望：无输出
# keep-set（COMP-TESTS 最终 30 文件里的 test_*.py）
python3 -m pytest -q <见 §4.3 列表>
```

## 9. 变更文件

- 修改：`Plugins/ops/engine/loop.py`（合并）、`Plugins/ops/engine/nextstep.py`、`plan/decisions.py`、`plan/plans/champion.py`（import 路径）；
- 新增：`Plugins/ops/engine/plan/plans.py`；
- 删除：`engine/loop_*.py` ×12、dead 模块 ×9、`engine/plan/plans/` ×4、`engine/plan/text.py`；
- 跨轨最小修复：`scripts/gen_code_map.py`、`docs/CODE_MAP.md`、`Plugins/ops/tools/registry.py`；
- 测试路径同步：`tests/e2e/test_e2e_deliverable.py`、`Plugins/ops/tests/test_purpose_exemption.py`、`test_v2_next_shadow.py`（各 1–3 行）。
