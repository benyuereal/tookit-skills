# P0 重构并行轨 · 交接与越界记录

> 各轨只写自己的小节；跨 scope 需求写这里交给 lead 裁决，不要越界改别人的文件。

## C 轨（P0-C 仓库卫生/体积）· 完成 / 未完成项

**已完成（本轨 commit：`chore(p0-c): 仓库卫生/体积清理`）**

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

## D 轨（P0-D pipeline/contracts + blackboard 骨架）· 完成

- **commit `8bf1bcd`（已 push main）**，纯新增 6 文件、3837 行，与 A/B/C 轨零文件重叠：
  - `Plugins/ops/pipeline/__init__.py`、`contracts.py`（ArtifactKind/ArtifactRef/Freshness/
    ToolSpec/Fallback/StageSpec/Action/StageId/BlackboardView；全部 `to_dict/from_dict`，JSON 往返）、
    `blackboard.py`（Blackboard 12 字段 + `validate()` + `render(brief/status/stage)` 纯函数）
  - `Plugins/ops/tests/test_pipeline_contracts.py`、`tests/test_blackboard_render.py`
  - `docs/design/BLACKBOARD-SCHEMA.md`（字段表 + 可解析示例 JSON，文档漂移即测试红）
- **测试**：两个新文件 **101 passed**（Python 3.10.12）；`pytest Plugins/ops --collect-only -q`
  → 2344 collected 无 collection error；变异验证：去掉 clip 截断 → 2 红、未知枚举被吞 → 8 红，还原全绿。
- **给 P1 / A 轨的接口约定**：
  - `render()` 只消费传入 Blackboard，不读盘/不 print；行数上限 `brief≤60 / status≤40 / stage≤60`
    （`MAX_STAGE_CONTEXT_LINES=60`），数据再多也走 `clip_lines()`，不要靠模型自觉。
  - `StageSpec.gate` 目前是**字符串 id**（P0 不存 callable，否则不可 JSON 化）；P1/P2 由 gate
    注册表解析，别把 `Callable` 塞回 dataclass。
  - roofline 的 `achieved/achievable/binding/denominator` 只承载字段、**不重算不 fallback**；
    `achieved ≤ ceiling ≤ achievable` 一致性断言仍归 P0-A（ADR-001 + `perf_targets`），D 轨不重复判。
  - `budget` 不在 Blackboard v0：渲染显示「由 harness 环境提供」，P1 的 stop_policy 再决定是否入 schema。
- **下一步建议（P1）**：`brief.py` 先做影子接入——同一 attempt 新旧渲染 diff=0 对账，
  `OPS_BB=0` 回旧路；再依次替换 `loop.py status`、`stage_prompt.py`。尚未接 CLI，无运行时风险。
