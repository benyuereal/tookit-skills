# Pipeline + Blackboard 重构 · 执行计划（2026-12-06）

> 设计依据：`docs/design/2026-12-06-pipeline-blackboard-design.md`
> 原则：小步、并行、**每个任务独立 scope + 独立测试 + 可回滚**；先 P0 并行 4 轨，再集成，再 P1/P2/P3。
> 工作区：`/workspace/tookit-skills`（容器 `qwen38-yuebin-dflash2`）；harness 仓库不动。
> 硬约束：不 `git add -A`；只提交显式路径；不 kill 无关进程；所有新逻辑必须有测试。

## 总目标（验收）

1. **语义冻结**：roofline/denominator 口径唯一；brief/status/roofline 数字同源；一致性断言测试通过。
2. **工具单源**：20 个工具一份 `ToolRegistry`，自动生成 MCP/toolbox/提示/brief/gate；CI 一致性测试。
3. **体积下降**：workspace 中 `runs/` 与重复 reference 移出/去重；`.bak`/pycache/AppleDouble 清零；给出可量化前后对比。
4. **骨架就位**：`pipeline/contracts.py` + `pipeline/blackboard.py` 可 import、有 schema/渲染函数/单测，**不接入运行时**（影子只读）。
5. **不回退**：全量测试保持 ≥ 当前基线（2064 passed / 0 非环境失败）；真臂 attempt-61 不受影响。

## Phase P0（4 轨并行，各自独立提交）

| 轨道 | 任务 | 主要文件（只动这些） | 验收 |
|---|---|---|---|
| **A. 语义/口径** | 冻结 roofline denominator + 一致性断言 + 统一渲染入口 | `engine/perf_targets.py`、`engine/perf_evidence.py`、`scripts/brief.py`、新增 `tests/test_roofline_consistency.py`、`docs/adr/ADR-001-roofline-denominator.md` | 断言 `achieved ≤ ceiling ≤ achievable`、binding 合法、util 可复算；brief/status 走同一 `roofline_view()`；测试绿 |
| **B. 工具单源** | `tools/registry.py`（20 条）；生成 MCP/toolbox/提示/brief/gate；删手写归属表 | `tools/registry.py`(新)、`engine/toolbox.py`、`engine/mcp_tool_owners.py`(删除/兼容 shim)、`scripts/mcp_toolbox_server.py`、`engine/nextstep.py`(仅 `_TOOLS_OF_TASK` 段)、`tests/test_tool_registry.py`(新) | 5 个消费点由 registry 生成；`pytest tests/test_tool_registry.py` 绿；`--show`/MCP 20 工具回归 |
| **C. 仓库卫生/体积** | 删 `.bak`、pycache、AppleDouble；hbird reference 去重到共享目录；记录前后体积 | `docs/reference/hbird-gemm/`(新)、卡片 README/QUICKSTART 引用、`.gitignore`、删除 `*.bak-*`；**不改 engine 代码** | `git status` 干净范围的差异；体积对比表；无断链（grep 引用） |
| **D. Pipeline 骨架** | `pipeline/contracts.py` + `pipeline/blackboard.py` 新文件：dataclass/schema/`render()` 纯函数；**不接运行时** | `Plugins/ops/pipeline/`(新目录)、`tests/test_pipeline_contracts.py`、`tests/test_blackboard_render.py` | 可 import；schema 校验；渲染快照测试；不修改任何现有模块 |

**并行冲突规则**：A 不碰 hooks；B 只碰列出的文件（`nextstep.py` 仅 tool hint 段）；C 只碰 docs/cards/引用；D 只加新目录。**任何跨 scope 需求写进 `updates/handoff/REFACTOR-P0-NOTES.md` 交给 lead 合并，不要越界改。**

## Phase P0.5 · 集成分支（lead + E 代码质量 agent）

- 合并 A/B/C/D 的提交（各自已 push 到 main 的按 commit 顺序保留）；
- 修复交叉引用（例如 B 的 registry 与 D 的 render 对接由 lead 决定是否接）；
- 全量测试 ≥ 基线；`docs/CODE_MAP.md` 重生成；两个仓库 push；
- **E 轨（代码质量，可与 P0.5 并行）**：死代码/重复代码审计（vulture/ruff/grep 重复函数）、无引用模块清单、低风险清理（未用 import/重复 helper/过期文档链接）→ 产出报告 + 安全修复；**不动 A/B/C/D 的 scope**。

## Phase P1（P0 合并后）

1. `pipeline/stop_policy.py` 单源（阈值表+动作矩阵），先**影子模式**：只读输出与现有 4 处判停对账（同输入 diff=0），不改行为。
2. Blackboard 只读渲染接入 `brief/status/stage_prompt`（双渲染 diff=0 测试；`OPS_BB=0` 可回旧路）。
3. `gates/` 分层起步：把 `ops_gate` 的 14 门按性质归类到 `gates/safety.py` 与 `gates/evidence.py`（先 shim 兼容，行为不变）。

## Phase P2（真臂验证后）

- `StageSpec` + `scheduler` 影子执行（profile/route 先行 → implement/verify），旧路径保留；
- 每 stage 渲染唯一性/60 行上限测试；真臂 A/B（工具覆盖、误拦率、性能不降）。

## Phase P3（收尾）

- 拆 `loop.py`/`nextstep.py`/`persist.py`（CLI/编排/持久化分层）；旧 14 门删减到 ≤6；
- skills 合并为 3 知识域；卡只留题面数据；删旧模板/旧文档；
- 体积目标：workspace <80M、skills md ≤40/≤4k 行、engine ≤20k、hooks ≤0.9k。

## 任务板/协作

- 所有并行任务在 Team 任务板领取（`team_task_list`），**claim → 执行 → complete**；
- 每个任务：显式路径提交（禁止 `-A`）、跑本任务测试、push、在最终回复给 200 字结论 + 变更文件清单；
- 口头/文件交接只写入 `updates/handoff/REFACTOR-*.md`；
- attempt-61 正在跑：**不要 kill claude/harness 进程**，不要修改 attempt 目录；卡内 `runs/` 暂不动（C 只做可逆去重，不碰运行态）。
