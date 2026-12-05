# P0 重构并行轨 · 交接与越界记录

> 各轨只写自己的小节；跨 scope 需求写这里交给 lead 裁决，不要越界改别人的文件。

## C 轨（P0-C 仓库卫生/体积）· 完成 / 未完成项

**已完成（本轨 commit：`2ba397d` 主体 + `b8b886c` / 后续 docs 修订「记录措辞/口径校正」）**

- `hbird-gemm` 参考去重：`Plugins/ops/skills/op-moe-layer-l1/kernels/reference/`（目录内为 `hbird-gemm/`）
  → `docs/reference/hbird-gemm/`（`git mv`，73 文件 / 1.3M，内容不变；旧路径删除）。
  引用同步 4 处：卡片 `kernels/README.md`、`kernels/QUICKSTART.md`、`docs/reference/hbird-gemm/NOTICE.md`、
  `updates/design/2026-12-06-PIPELINE-BLACKBOARD-REFACTOR.md`。
  断链：`git grep -nE 'kernels/reference/hbird-?gemm'` = **0 匹配**（清理前 3）。
- 删卡内 `candidates.yaml.bak-persist-*` 2 个（52K）。注意：它们是**未跟踪**文件
  （`git ls-files` 无记录、被旧 `*.bak-persist-*` 忽略），**`git rm` 不适用，改用 `rm`**。
- 清 `Plugins/` + `scripts/` 下 142 个 `__pycache__` / 859 个 `.pyc`（11M，全部未跟踪）；
  AppleDouble `._*` 全仓 0 个（`e00f712` 已清过，本次 `find -delete` 兜底）。
- `.gitignore` 新增 `*.bak-*`（`._*` / `__pycache__/` / `*.pyc` 原已有）；
  `git check-ignore` 4 项命中，`git ls-files` 误伤 = 0。
- 新增 `docs/design/REPO-SIZE-BEFORE-AFTER.md`：工作区 152M → 141M（−11M）、
  非 `.git` 84M → 72M、文件数 4926 → 4072；含未跟踪大目录清单与回滚方式。

**未完成（留 P1）**

- 卡内 `runs/` 27M（`op-moe-layer-l1` 25M）未动：attempt-61 正在跑，且需同步改 harness 拷贝逻辑。
  该项是 P1「runs 出卡」的主收益，本轮 C 轨按任务约定不碰。
- `.git` 69M 未做 `git gc` / `filter-repo`：其他 agent 正在并行 commit/push，gc 需独立窗口；
  设计 §11 目标 ≤25M，建议 P1 由 lead 统一做（先备份）。
- 其余 `_common.py.bak-persist-*` 6 个（`op-moe-layer-l1` 5 个 64K + `op-moe-layer-l1-opt-nofeed` 1 个 8K）
  未删：task-30 只点名 `candidates.yaml.bak-*`；它们已被新 `*.bak-*` 忽略，P1 可随手清。

**并发风险（他人操作痕迹，已处理但需知会）**

- 2026-12-06 00:51 前后，仓库里出现另一 agent 的 `git stash`（`stash@{0}: On main: verify2`）操作，
  曾把卡内旧 `kernels/reference/` 下的 hbird-gemm NOTICE 恢复成**未跟踪**文件（已删除）。
  若后续有人 `git stash` / `pop`，请确认不会把旧 reference 路径复活。
- 并行 `pytest` 会立即重建 `__pycache__`（已 gitignore，不影响提交）；清理后的「0」是瞬时值。

## A 轨（P0-A roofline/denominator 冻结）· 完成 / 交接

**已完成（本轨 commit 见 `git log --grep 'P0-A'`）**

- `Plugins/ops/engine/perf_targets.py`：
  - 新增唯一入口 `roofline_view(card)` + 策略声明 `denominator_policy()`：
    分母优先级 `roofline_inputs.same_shape_measured(rank1) > achievable_tf_dense_reference(rank2)
    > 旧 schema achievable_tf(rank3) > achievable_tf_pure_compute(rank4) > unknown`；
    achieved 只认「FLOPs 与 measured_us 同范围」的三个来源，账本整层耗时不再当段分母；
    输出 `achieved/achievable/ceiling/binding/util/gap + denominator{source,path,quality,policy_rank}
    + checks[] + consistent + status + unknown/warnings`。
  - `evaluate()` 改为只从 `roofline_view` 取数（物理触顶判定也用冻结后的 achieved/achievable），
    `denominator_quality`/`achievable_basis` 随分母来源走。
  - 新增一致性断言：`achieved ≤ ceiling.max_tf ≤ achievable`、`0 ≤ util ≤ 1`、
    `binding ∈ BINDING_VALUES`、分母可追溯；缺数据 → `unknown`，**拒绝 fallback**
    到不一致历史值（点名 54.73 这类值）。
  - `sync_achieved_from_ledger` 范围守卫：卡声明了 measured_us 而账本耗时差 >10% →
    `scope-mismatch` 不写盘（从源头不再生产 54.73）。
  - 新导出：`DENOMINATOR_POLICY/DENOMINATOR_FALLBACK/BINDING_VALUES/VIEW_TOL/denominator_policy/roofline_view`。
- `scripts/brief.py`：summary 新增「可及率/差距」行（+口径告警），数字**只**来自
  `perf_targets.roofline_view`；`build_ctx` 增 `perf`；`--json` 增 `roofline_view` 快照。
  注意：该文件同时有 B 轨（p0b）的「工具读数行」WIP，本轨**基于当时工作树版本合并**，
  未改动 B 轨逻辑/函数（`_tool_registry/_registry_reading_line` 原样保留）。
- 新增 `tests/test_roofline_consistency.py`（仓库根，16 passed）：分母优先级逐档、断言、
  真卡冻结数（89.67/213.9/90/41.9%/2.39）、不 fallback、sync 范围守卫、brief 同源渲染。
- 新增 `docs/adr/ADR-001-roofline-denominator.md`（决策/公式/示例/回滚/未迁移清单）。
- `Plugins/ops/engine/perf_evidence.py`：**未改**（lead 的 `fd4a48b` ISA 修复在内；
  该文件没有 roofline 算术，按任务约定只做只读消费者）。

**跨 scope 待办（P0.5 集成，需 lead 拍板）**

1. 旧口径残留消费方仍各算一套，建议统一改为 `perf_targets.roofline_view(card)`：
   - `Plugins/ops/engine/nextstep.py::_perf_snapshot`（`achieved/achievable/gap` 直读）
     与 `_route_eval_hint`（ratio/gap 直读，路线分流门 A4）；
   - `Plugins/ops/engine/strategy.py::evaluate` 的 `performance.util`；
   - `Plugins/ops/engine/escalation.py::_bottleneck` 的 `achieved_ratio`；
   - `Plugins/ops/engine/persist.py::_render_faststart` 的 `util=`（卡 brief 顶部「优化策略」）。
   不改的后果：卡 brief 顶部仍可能显示 0.256（54.73/213.9），而 summary/status 显示 0.419。
2. 工作树里 `Plugins/ops/skills/op-moe-layer-l1/roofline.json` 的 `achieved_tf` 被某次工具运行
   改成了 54.73（相对于 HEAD 的 102.49）。本轨**不修数据**（任务约束），`roofline_view` 已拒绝
   它并走同范围实测（89.67）。建议 P0.5 由卡主走引擎重 derive/重写一致值（不许手改），
   并在 commit 前确认 `git diff` 不含这个未授权数据变更。
3. 仓库根 `tests/` 不在 `pytest.ini::testpaths`（当前 `testpaths = Plugins/ops`）：
   p0f 已答应加根 `tests`，P0.5 全量验收时请确认 `pytest -q` 能收集到
   `tests/test_roofline_consistency.py`（本轨验收命令是显式路径 `pytest tests/...`，已绿）。

## B 轨（P0-B ToolRegistry 单源：20 工具 / 5 消费点）· 完成 / 交接

**完成（commit `ce02f02`；补丁文件清单见 commit）**

- 新增 `Plugins/ops/tools/registry.py`：**20 条 ToolSpec**（id / mcp_name / mcp_aliases /
  stages / collects / freshness / cost / prompt / owner_gate + toolbox 展示字段）。
  组成：17 条性能工具 + `toolbox_list` / `engine_status`（meta，`stages=()` 不参与 stage 强制）
  + `derive_hip_plan`（卡内脚本，`mcp_name=None`，设计 §7.2 S3 明确「脚本，非 MCP」）。
- 归并规则生效：`measure_mode_help`→`measure_mode`、`ablate_help`→`ablate`、
  `explore_surfaces`→`explore`（canonical id 不再单独占 id；help 由 `toolbox --show` 渲染）。
  **兼容**：三个旧 MCP 名保留为 `mcp_name`/`mcp_aliases`，MCP 注册集合仍**逐名 = 旧 20 个**
  （harness `arms/c.py` 的 CLAUDE.md 表写死旧名，P0 不改 harness 仓库）。
- 5 个消费点全部由 registry 生成/校验：
  1. `scripts/mcp_toolbox_server.py`：`@mcp.tool()` → `@_tool()`（注册名必须先在 registry 登记，
     import 时断言「已注册 == registry.mcp_names()」，fail-closed）+ `toolbox_list` 改读 registry。
  2. `Plugins/ops/engine/toolbox.py`：`TOOLS`/`STAGE_ORDER` 从 registry 生成（不再手写 17 条）。
  3. `Plugins/ops/engine/nextstep.py`：`_TOOLS_OF_TASK` 从 registry 生成（历史 7 类 task_type
     提示逐字保留；新增 profile/route/implement/verify/sediment 等 stage 别名）。
  4. `scripts/brief.py`：③e「工具读数来源」行按 `registry.brief_readings()` 渲染
     （p0a 的 A 轨提交里一起提交该文件；B 轨只加了这 49 行 + 一行渲染）。
  5. gates：`registry.gate_artifacts()['perf_evidence'] == ("pmc","isa","trace")`，
     `tests/test_tool_registry.py` 对着 `perf_evidence.COLLECT_HINT`/`DIRECTION_EVIDENCE` 校验
     （**不改门逻辑**，perf_evidence.py 归 A 轨 scope，本轨未动）。
- `engine/mcp_tool_owners.py` 改为**只读兼容 shim**（TOOLS/owners_of/orphans/... 从 registry 生成），
  `Plugins/ops/tests/test_mcp_tool_owners.py` 同步为守 registry。
- 新增 `tests/test_tool_registry.py`（root，任务指定路径）：47 条，含「20 条
  `loop.py toolbox --show <id>` rc=0」「服务端 20 个注册名 == registry」「归并规则」
  「5 消费点同源」「brief/gates 一致性」。注：`pytest.ini` 的 `testpaths=Plugins/ops` 目前
  **不会自动收集根 `tests/`**，P0.5 集成时请把 `tests` 加进 testpaths 或迁到
  `Plugins/ops/tests/`（A/D 轨的根 tests 同样受影响）。
- prompt 快照重新生成 4 个（`fixtures/prompt_snapshots/toolbox_*.txt`）：唯一差异是
  `--all` 清单 17→20 条、render 的「另有 N 个」12→15；17 条旧工具的 what/when/cmd 文案
  **逐字未动**（`what` 从 registry 的 `what` 字段出，历史文案原样保留）。
- 全量回归：`pytest Plugins/ops tests` = **2303 passed / 1 failed**，失败仅
  `test_code_map` 由并行 agent 产生的 AppleDouble `scripts/._brief.py` 引起，删该噪音文件后
  `test_code_map` 绿（本轨未改 code map 生成器）。

**跨 scope 需求（交 P0.5）**

- `pytest.ini`：加 `tests` 到 testpaths（A/B/D 轨的新测试都在根 `tests/`）。
- `docs/CODE_MAP.md` / `scripts/gen_code_map.py`：补 `Plugins/ops/tools/registry.py` 与
  `engine/mcp_tool_owners.py` 的新描述（code_map 测试只覆盖 scripts/ 与 engine/，不红但地图会旧）。
- `loop.py` 的 `_stage_tool` / `_stg_map`（toolbox_list/kernel_trace/pmc_counters）仍是手写；
  这些名字在 registry 里存在，但下一阶段应改成 `registry.toolbox_stage_ids(stage)[0]` 同源。
- harness 侧（另一个仓库）`arms/c.py` 的 CLAUDE.md 工具表：等 P1 把 MCP 注册名从旧 help 名
  切到 canonical（measure_mode/ablate）后一并更新；切换前不要改注册名。
