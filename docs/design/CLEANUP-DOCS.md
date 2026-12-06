# 文档收敛报告（C3，2026-12-06）

> 任务：仓库 963 个 `.md`（工作树 `find` 口径）→ 收敛 + 建索引。分支 `wip/clean-docs`（base `main@41ca65b`），**纯文档改动，不推 main**。
> 产出：本报告 + 全仓文档地图 [`../INDEX.md`](../INDEX.md)；总设计文档新增附录 D/E/F。
> 约束遵守：卡内 `candidates/knowledge/references/runs` 数据零改动；未动 P4/P5 正在写的 handoff；未改任何代码。

---

## 1. 前后数字

### 1.1 总账（tracked md，`git ls-files '*.md'` / `git ls-tree`）

| 口径 | 前（`main@41ca65b`） | 后（本分支） | Δ |
|---|---|---|---|
| **tracked md 总数** | **934** | **933** | −1 |
| 总行数 | 176,833 | 176,970 | +137（新增 2 份索引/报告共 300 行；3 份合并源 381 行 → 附录 124 行） |
| docs/ 文件数 | 61 | 59 | −2（合并删 2、归位 2、新增索引/报告 2） |
| docs/ 非 archive | 54 | 52 | −2 |
| updates/handoff **顶层** | 35 | 17 | **−18（−51%）** |
| updates/handoff 归档 | 139 | 160 | +21 |
| 根目录 md | 8 | 7 | −1 |
| Plugins/（卡片/技能） | 605 | 605 | 0（**禁改**） |
| 活跃 md（排除所有 `archive/` 目录） | 765 | 743 | **−22** |

> 说明：任务书里的「963」是**工作树 `find` 口径**（含未跟踪 WIP 文件，如根 `report.md` 与 3 份 12-05 未跟踪 handoff）；本分支基于 `main@41ca65b` 的**已跟踪**文件，基线 934。
> 总数只降 1 的原因见 §5「为什么 md 总数降不动」：65% 的 md 在 `Plugins/**`（卡数据/技能 references，本任务明令不动），另有 ~20% 在各类 `archive/`（保留历史）。

### 1.2 活跃文档收敛（真正可收敛的部分）

| 口径 | 前 | 后 | 变化 |
|---|---|---|---|
| `docs/`（非 archive） | 54 | 52 | −3.7% |
| `updates/handoff/` 顶层快照 | 35 | 17 | **−51%** |
| 根目录散落 md | 8 | 7 | −12.5% |
| **合计活跃文档** | **97** | **76** | **−21.6%** |

---

## 2. 盘点分类（前，934 份 tracked md）

| 区域 | 份数 | 行数级 | 本轮处置 |
|---|---|---|---|
| `Plugins/**` | 605 | ~125.5k | **0 改动**：17 张算子卡 + 支撑 skill 的 `SKILL.md`/`references`/`knowledge`。卡数据禁改；文档收敛归 P3.5（见 `P3-SKILLS-CONSOLIDATION.md`） |
| `updates/**` | 215 | ~35.5k | 收敛：handoff 顶层 35→17；18 份旧快照 + 2 篇 docs 一次性报告归档；合并 1 份设计（`updates/design/` 目录清空） |
| `docs/**` | 61 | ~12.4k | 收敛：2 份重复计划并入总设计；2 篇一次性报告归位 `updates/`；新增 `INDEX.md` + 本报告 |
| `scripts/**` | 16 | ~0.5k | 不动（模板/说明，均是活文档） |
| `hw_kb/**` | 13 | ~1.5k | 不动（硬件知识条目，真正源） |
| 根目录 | 8 | 840 | 根 `HANDOFF.md`（2026-10-30 旧交接）归档；余 7 份为入口/规范/变更记录，保留 |
| `data/`、`references/`、`perf/`、`suggest/`、`memory/` | 16 | ~0.6k | 不动（KB 模板/上游索引/性能档案；`memory/` 类文档不属文档站） |

**重复主题盘点**（本轮处理）：
1. **同一套 P0–P5 设计的多个版本**：`updates/design/2026-12-06-PIPELINE-BLACKBOARD-REFACTOR.md`（v1，Stage 架构）与 `docs/design/2026-12-06-pipeline-blackboard-design.md`（v2）重复约 70%；v1 已被 v2 取代 → 合并。
2. **执行计划三份递进**：`REFACTOR-EXECUTION-PLAN.md`（P0–P3 全景）、`P3-EXECUTION-PLAN.md`（P3 细则）、`P3-BRANCH-VERIFY-PLAN.md`（P3 分支验证）→ 前两份重复总设计的迁移章节；分支验证计划已执行完 → 合并。
3. **handoff 顶层堆了 35 份**：README 规定「顶层只留在用交接」，实际堆到 35 份，含 12-04/12-05 的过状态快照与协调记录 → 归档 18 份。
4. **根目录 `HANDOFF.md`** 是 2026-10-30 评测线交接，与现行 pipeline 工作无关 → 归位归档。
5. **docs/judgment 里混入一次性报告**（`HANDOFF-2026-12-05-workflow.md`、`ATTRIBUTION-2026-12-05.md`）→ 按 docs/README「一次性报告进 updates/」归位。

---

## 3. 合并映射（3 份 → 总设计文档附录）

| 原文件 | 行数 | 并入 | 说明 |
|---|---|---|---|
| `updates/design/2026-12-06-PIPELINE-BLACKBOARD-REFACTOR.md` | 276 | `docs/design/2026-12-06-pipeline-blackboard-design.md` **附录 D** | 保留 v1 的评审结论（现状 4 维评审）、6 条已核实问题、工具植入盘点结论、v1 架构/迁移历史、仍适用的 6 条风险/反模式；Stage 层设计本身已被 v2 取代（差异见原附录 B） |
| `docs/design/REFACTOR-EXECUTION-PLAN.md` | 56 | 同上 **附录 E** | 保留 P0 四轨（+E 质量轨）/P0.5/P1/P2/P3 目标与验收、协作纪律，并补 **E.4 落地状态**（P0–P3 实际完成情况，指向 P0/P1/P2-ACCEPTANCE） |
| `docs/design/P3-BRANCH-VERIFY-PLAN.md` | 49 | 同上 **附录 F** | 保留三分支清单（含本地证据）、"一次验证一次合并"顺序、回滚与风险，并补当前状态（已合 main `8377a64`） |
| **合计** | **381 行 → 124 行（附录 D+E+F）** | 净 −257 行 | 原文全文在 git 历史中；总设计文档 `main` 已引用「附录 D」但当时缺失，本次补齐 |

**引用同步**（7 处）：`docs/adr/ADR-001-roofline-denominator.md`、`docs/design/BLACKBOARD-SCHEMA.md`、`docs/design/GATES-LAYERING.md`、`docs/design/P0-ACCEPTANCE.md`、`docs/design/SILENT-EXCEPT-AUDIT.md`、`docs/design/REPO-SIZE-BEFORE-AFTER.md`、`updates/handoff/REFACTOR-P0-NOTES.md`（已归档，文内路径改到总设计附录）。

---

## 4. 归档清单（21 份，`git mv` 不删历史）

### 4.1 `updates/handoff/` 顶层 → `updates/handoff/archive/2026-12/`（18 份）

| 文件 | 为什么归档 |
|---|---|
| `AUDIT-FINDINGS-2026-12-04.md` | 只读审计的实测发现；对应问题已被 P0-E/P1 修复吸收 |
| `CLAUDE-LIVE-STATUS.md` | 12-04 实时状态页；已被后续交接取代 |
| `HANDOFF-CLAUDE-2026-12-04.md` | 工作流改造交接（13 项）；后续 P0–P3 已完成 |
| `JUDGMENT-TABLE-STATUS-2026-12-04.md` | 判定表 19 行核对快照；结论已进 `docs/judgment/JUDGMENT-TABLE.md` |
| `RESUME-AND-CHAIN-VERIFICATION-2026-12-04.md` | 断点续作实测快照，一次性 |
| `REAL-ARM-ESCALATION-2026-12-04.md` | 真臂晋升门实测（第二轮），结论已被 P4 门禁改造取代 |
| `REAL-ARM-HIP-ESCALATION-2026-12-04.md` | 真臂语言晋升实测（attempt-7），一次性 |
| `STAGED-ATTEMPT-FEASIBILITY.md` | 分段 attempt 可行性评估，结论"现在不该实现"，已定论 |
| `WORKFLOW-DATA-PLACEMENT-2026-12-04.md` | 数据落位全清单，已被 P0-C/P3 路径收敛吸收 |
| `2026-12-05-AGENT-REPLY.md` / `AGENT-REPLY2.md` / `LEAD-COORDINATION.md` / `LEAD-REPLY2.md` | 12-05 协作来往（纯过程记录，任务已结束） |
| `P1-E-NOTES.md` | P1-E 完成交接（静默异常审计已进 `SILENT-EXCEPT-AUDIT.md`，代码零引用） |
| `P2-C-NOTES.md` | P2-C 完成交接（fail-closed 已实现并有测试，代码零引用） |
| `P2-D-NOTES.md` | P2-D 完成交接（模型常量化已实现，代码零引用） |
| `REFACTOR-P0-NOTES.md` | P0 四轨并行期的跨 scope 便签；P0 已验收 |
| `REFACTOR-P0E-QUALITY.md` | P0-E 质量轨跨 scope 交接；已汇总进 `CODE-QUALITY-AUDIT.md` |

### 4.2 `docs/judgment/` 一次性报告 → `updates/handoff/archive/2026-12/`（2 份）

| 文件 | 为什么 |
|---|---|
| `HANDOFF-2026-12-05-workflow.md` | 它是"交接"不是"判据规格"，按 docs/README 规则进 `updates/` |
| `ATTRIBUTION-2026-12-05.md` | 2026-12-05 的一次性归因/消融数据报告，不是常驻判据 |

### 4.3 根目录 → `updates/handoff/archive/2026-11/`（1 份）

| 文件 | 为什么 |
|---|---|
| `HANDOFF.md` → `HANDOFF-2026-10-30.md` | 2026-10-30 评测线交接；仓库 root 只保留入口/规范/变更记录。根 `README.md` 的入口链接已改指 `updates/handoff/` |

### 4.4 保留原因（顶层 17 份为什么不动）

| 类别 | 文件 | 原因 |
|---|---|---|
| P3 未收尾 | `P3-A/B-NOTES`、`P3.2/3.3/3.3b/3.4/3.5-WIP-NOTES`、`P3-INTEGRATION-NOTES` | P3 集成/Phase C 仍在推进；`P3.3b-WIP-NOTES` 被 `engine/loop.py` 注释引用 |
| P1/P2 已完成但被代码引用 | `P1-A/B/C/D-NOTES`、`P2-A/B-NOTES` | `pipeline/stop_policy.py`、`pipeline/shadow.py`、`engine/constants.py`、`loop_run_final.py` 等按其路径引用；本任务禁改代码，先保留 |
| 被现行文档当证据 | `IMPL-STATUS-2026-12-04.md`、`REAL-ARM-P-LEVEL-2026-12-04.md` | `docs/workflow/OPTIMIZATION-SOP.md`、`docs/ladder/ESCALATION.md` 按路径引用 |
| 报告目录 | `moe-layer-l1-opt-opt/REPORT.md` | 被 `op-atlas` / `auto-iteration/references` 按 `路径:行号` 引用为证据 |
| 规则 | `README.md` | 交接区入口（已重写为在用交接索引） |

> 归档目录：`archive/2026-12/` 现 94 份、`archive/2026-11/` 现 66 份，共 160 份（归档不维护、只追溯；`index.html` 内 9 条旧链接已改到归档路径）。

---

## 5. 删除清单与「总数降不动」说明

**删除：0 份**。3 份合并源文件用 `git rm` 删除（内容已进总设计附录 D/E/F，全文保留在 git 历史），按任务口径计入「合并」而非「删除」。无任何文档被直接丢弃。

**为什么 tracked md 总数只降 1（934→933）**：

1. 605/934（65%）在 `Plugins/**`：17 张卡的 `references/knowledge` 与支撑 skill 文档，任务明令不动（P3.5 收敛另轨）。若 P3.5 按 `P3-SKILLS-CONSOLIDATION.md` 目标执行（skills md 126→≤40），总数可再降约 80+。
2. 169/934（18%）已在各类 `archive/`（`docs/archive` 7 + `updates/archive` 23 + `updates/handoff/archive` 139）：历史文档，按约定 `git mv` 保留，不计入删除。
3. 剩余 ~160 份（17%）是可收敛面，其中 97 份为「docs 非 archive + handoff 顶层 + 根 md」的活跃文档——本轮把它压到 **76 份（−21.6%）**，handoff 顶层腰斩（−51%）。
4. 本轮新增 2 份交付物（`docs/INDEX.md`、本报告），抵消了 2 份合并删除的净减少。

**未纳入本轮、建议后续处理**：
- `updates/engineering-iteration/roadmap-history/` 9 个路线图版本（v5.1→v8，约 4.3k 行）：README 明确为"版本留存"，若确认无引用可合并为「v8 + 变更摘要」；
- `docs/design/2026-12-06-pipeline-blackboard-design.md` 现 589 行，超出 docs/README「单篇 ≤400 行」规则（合并前已 465 行超限；按规则应"按章节边界拆"——建议 P5 定稿后拆出「附录卷」）；
- 工作树未跟踪文件（未进本分支）：根 `report.md`（op-silu-mul 旧实测报告，`git grep` 0 引用，建议 lead 直接删除）、`updates/handoff/2026-12-05-*.md` 3 份未跟踪协调记录（可归入 archival 或丢弃）。

---

## 6. 验证（纯静态，无容器测试）

本任务为纯文档改动，按任务要求**不跑容器测试**；做如下静态验证：

| 检查 | 命令 | 结果 |
|---|---|---|
| 无代码改动 | `git diff --stat HEAD -- Plugins scripts tests` 为空；`git status` 仅 `*.md`/`*.html` | **PASS**（无代码/数据改动） |
| 合并源 0 残留引用 | `git grep -n --fixed-strings '<原路径>'` | 仅总设计附录 D/E/F 的来源说明（“已并入本附录后删除”） | **PASS** |
| 归档文件 0 活跃引用 | 逐个 `git grep 'updates/handoff/<归档文件名>'`（排除 archive/ 与本报告） | 0 条残留 | **PASS** |
| 内部相对链接可解析 | 自写脚本遍历 16 份触碰文档 + `updates/handoff/index.html` 的 `](path)`，排除外链/锚点 | 0 真实断链（4 处命中均为示例语法 `](path)`，非真实链接）| **PASS** |
| HTML 索引 | `updates/handoff/index.html` 9 条旧 href → `archive/2026-12/` | **PASS**（脚本校验存在） |
| git 历史完整 | `git status --porcelain -M` | **PASS**：21 R（19 handoff + 2 docs）、3 D（合并源）、13 M、2 新增；无未跟踪丢失 |
| 显式路径提交 | `git add -- <显式文件列表>`，禁 `-A` | **PASS**（见 `wip/clean-docs` 提交记录） |

---

## 7. 变更文件清单（本分支）

- **新增**：`docs/INDEX.md`、`docs/design/CLEANUP-DOCS.md`
- **修改**：`docs/design/2026-12-06-pipeline-blackboard-design.md`（+附录 D/E/F）、`docs/README.md`、`docs/adr/ADR-001-roofline-denominator.md`、`docs/design/BLACKBOARD-SCHEMA.md`、`docs/design/GATES-LAYERING.md`、`docs/design/P0-ACCEPTANCE.md`、`docs/design/SILENT-EXCEPT-AUDIT.md`、`docs/design/REPO-SIZE-BEFORE-AFTER.md`、`docs/design/CODE-QUALITY-AUDIT.md`、`updates/README.md`、`updates/handoff/README.md`、`updates/handoff/index.html`、`README.md`、`updates/handoff/archive/2026-12/CLAUDE-LIVE-STATUS.md`（文内路径）、`updates/handoff/archive/2026-12/REFACTOR-P0-NOTES.md`（文内路径）
- **删除（合并后）**：`updates/design/2026-12-06-PIPELINE-BLACKBOARD-REFACTOR.md`、`docs/design/REFACTOR-EXECUTION-PLAN.md`、`docs/design/P3-BRANCH-VERIFY-PLAN.md`
- **移动（归档）**：§4 的 21 份
- **代码/数据**：0 改动（`Plugins/**`、`scripts/**`、`tests/**` 全部未动）
