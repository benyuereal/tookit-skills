# 文档地图（INDEX）

> **定位**：全仓 `.md` 的**分层地图** —— 放哪、该读谁、历史在哪、哪些已归档/合并。
> **三种找法**：按「我要干什么」→ [README.md](README.md)；按「文件/概念」→ 本页；按「代码文件」→ [CODE_MAP.md](CODE_MAP.md)（机器生成）。
> **口径（2026-12-06 文档收敛后）**：tracked md **933** 份。本页覆盖 `docs/`、`updates/` 与仓库根入口；`Plugins/**` 的卡片/技能 references 不在此维护（P3.5 skills 收敛另轨，卡数据禁改）。
> **本轮收敛的合并/归档/删除映射** → [`design/CLEANUP-DOCS.md`](design/CLEANUP-DOCS.md)。

**目录**

- [一、根入口](#一根入口)
- [二、docs/ 分区](#二docs-分区)
- [三、P0–P5 重构设计 / 验收 / 审计（design/）](#三p0p5-重构设计--验收--审计design)
- [四、交接与历史（updates/）](#四交接与历史updates)
- [五、知识卡与 skills（不在本次收敛范围）](#五知识卡与-skills不在本次收敛范围)
- [六、本次收敛：合并 / 归档 / 删除](#六本次收敛合并--归档--删除)
- [七、维护规则](#七维护规则)

---

## 一、根入口

| 文件 | 给谁 | 说明 |
|---|---|---|
| [`../README.md`](../README.md) | 所有人 | 仓库首页：这是什么、怎么装 |
| [`../SKILL.md`](../SKILL.md) | 用户 | 包级总入口 / 路由表 / 安装与使用 |
| [`../AGENTS.md`](../AGENTS.md) | 跨 Agent | 跨 Agent 通用入口与领域路由 |
| [`../CLAUDE.md`](../CLAUDE.md) | 算子优化 agent | 三条硬规矩 + 目录导航 |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | 贡献者 | 脱敏规程（开源分支） |
| [`../CHANGELOG.md`](../CHANGELOG.md) | 所有人 | 版本变更记录（含历史口径更正） |
| [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) | 法务/分发 | 第三方声明 |

> 旧根目录 `HANDOFF.md`（2026-10-30 评测线交接）已于 2026-12-06 归位到 [`../updates/handoff/archive/2026-11/HANDOFF-2026-10-30.md`](../updates/handoff/archive/2026-11/HANDOFF-2026-10-30.md)。

## 二、docs/ 分区

### 2.1 入口与生成物

| 文件 | 说明 |
|---|---|
| [`README.md`](README.md) | 文档站唯一入口：按「我要干什么」导航 + 写作规范 |
| [`INDEX.md`](INDEX.md) | **本页**：全仓文档地图 + 合并/归档映射 |
| [`CODE_MAP.md`](CODE_MAP.md) | 代码地图（`scripts/gen_code_map.py` 生成，勿手改） |
| [`STATE.md`](STATE.md) | 阶段看板（`scripts/state.py --write` 生成，勿手改） |

### 2.2 分区速查

| 分区 | 收什么 | 入口 |
|---|---|---|
| [`architecture/`](architecture/README.md) | 系统长什么样：分层、边界、数据流、上游实现 | `ARCHITECTURE.md`、`ENGINE.md`、`ARCH-COORDINATOR.md` |
| [`workflow/`](workflow/README.md) | 从需求到交付的标准动作与规格 | `WORKFLOW.md`（鸟瞰）、`OPTIMIZATION-SOP.md`（规格）、`BRIEF.md`（简报契约）、`STAGED-ATTEMPT.md` |
| [`ladder/`](ladder/README.md) | 还能往哪压：P0–P4 × 语言轴 | `TRADITIONAL-MATRIX.md`、`ESCALATION.md`、`PERF-TARGETS.md`、`P4-ALGORITHMS.md` |
| [`judgment/`](judgment/README.md) | 什么算过：判定表、契约、测试、规范、债 | `JUDGMENT-TABLE.md`、`DATA-CONTRACT-AUDIT.md`、`TESTING.md`、`STANDARDS.md`、`EVALS.md`、`DEBT.md`、`ABLATION-BY-STAGE.md` |
| [`operations/`](operations/README.md) | 怎么跑起来、怎么交付、怎么发版 | `HOW-TO-USE.md`、`OPBENCH-USAGE.md`、`TMP-DIRS.md`、`RELEASE-CHECKLIST.md` |
| [`adr/`](adr/ADR-001-roofline-denominator.md) | 已冻结的架构决策 | `ADR-001-roofline-denominator.md`（roofline 分母口径） |
| [`reference/hbird-gemm/`](reference/hbird-gemm/NOTICE.md) | 上游实现参考（共享，不随卡复制） | `NOTICE.md` |
| [`archive/`](archive/README.md) | 已冻结的一次性盘点 / 修复计划 / 旧口径 / 设计演示页（7 份，不维护） | `README.md` |

## 三、P0–P5 重构设计 / 验收 / 审计（design/）

> 2026-12-06 的 pipeline + Blackboard 重构（P0→P5）全部文档在此。**总设计**已把所有重复设计/计划并入附录（见 §六）。

| 文件 | 用途 | 状态 |
|---|---|---|
| [`design/2026-12-06-pipeline-blackboard-design.md`](design/2026-12-06-pipeline-blackboard-design.md) | **v2 总设计**：State/Task/Phase、12 TaskSpec、Blackboard、门禁、prompt/instrument、迁移计划；附录 A–C 表/差异/红线，附录 D–F 为已合并的 v1 评审、P0–P3 执行计划、P3 分支验证计划 | 现行（P4/P5 依据） |
| [`design/BLACKBOARD-SCHEMA.md`](design/BLACKBOARD-SCHEMA.md) | P0-D 契约 skeleton：Blackboard/契约对象字段、枚举、渲染视图、JSON 示例 | 参考（`pipeline/__init__.py` 引用） |
| [`design/GATES-LAYERING.md`](design/GATES-LAYERING.md) | P1-E：14 门分三层（safety/evidence/stage）设计 + 迁移/回滚 | 设计（P4 落地参考） |
| [`design/P3-SPLIT-PLAN.md`](design/P3-SPLIT-PLAN.md) | P3：loop/nextstep/persist 拆分边界、顺序、char 用法 | 现行（P3 待收尾） |
| [`design/P3-SKILLS-CONSOLIDATION.md`](design/P3-SKILLS-CONSOLIDATION.md) | P3-B：26 目录 → 3 知识域映射、卡数据保留清单、体积目标 | 现行（P3.5 依据） |
| [`design/P3-EXECUTION-PLAN.md`](design/P3-EXECUTION-PLAN.md) | P3 阶段/顺序/红线/风险/分工 | 现行（P3 待收尾） |
| [`design/P3.5-REFERENCE-MAP.md`](design/P3.5-REFERENCE-MAP.md) | P3.5 Phase B 预演：旧 skill 引用图（可改/必须保留/仓外 harness 契约） | 现行（Phase C 依据） |
| [`design/P5-TASK-PROMPTS.md`](design/P5-TASK-PROMPTS.md) | P5：12 task 的 instrument/prompt/命令模板 | 现行（P5 依据） |
| [`design/P0-ACCEPTANCE.md`](design/P0-ACCEPTANCE.md) | P0 验收（口径冻结/ToolRegistry/体积/骨架/质量） | 验收记录 |
| [`design/P1-ACCEPTANCE.md`](design/P1-ACCEPTANCE.md) | P1 验收（StopPolicy/Blackboard/gates 分层） | 验收记录 |
| [`design/P2-ACCEPTANCE.md`](design/P2-ACCEPTANCE.md) | P2 验收（字段/枚举/影子/fail-closed/常量化） | 验收记录 |
| [`design/CODE-QUALITY-AUDIT.md`](design/CODE-QUALITY-AUDIT.md) | P0-E 代码质量审计（9 类问题 + P0/P1/P2 优先级） | 审计记录 |
| [`design/SILENT-EXCEPT-AUDIT.md`](design/SILENT-EXCEPT-AUDIT.md) | P1-E 静默异常审计（74 条分类 + 修复批次） | 审计记录 |
| [`design/TEST-CLEANUP.md`](design/TEST-CLEANUP.md) | P0-F 测试清理（2198 → 1371，合并而非删除） | 清理记录 |
| [`design/REPO-SIZE-BEFORE-AFTER.md`](design/REPO-SIZE-BEFORE-AFTER.md) | P0-C 仓库体积清理前后对比 | 清理记录 |
| [`design/CLEANUP-DOCS.md`](design/CLEANUP-DOCS.md) | **C3 文档收敛报告**：前后数字、合并映射、归档/删除清单、保留原因 | 本次交付 |

## 四、交接与历史（updates/）

| 入口 | 内容 | 量 |
|---|---|---|
| [`../updates/handoff/README.md`](../updates/handoff/README.md) | **交接区入口**：顶层在用交接（17 个 md = 16 份交接 + README，按 P3/P1-P2/真臂证据分组）+ 归档规则 + 写法 | 17 顶层 / 160 归档 |
| [`../updates/handoff/index.html`](../updates/handoff/index.html) | 交接 HTML 索引（按时间倒序，含归档） | — |
| [`../updates/handoff/archive/2026-12/`](../updates/handoff/archive/2026-12/) | 2026-12 归档（含本次收敛归档的 12-04/05 快照、P1-E/P2-C/P2-D、REFACTOR-P0 交接、2 篇 docs 一次性报告） | 94 份 |
| [`../updates/handoff/archive/2026-11/`](../updates/handoff/archive/2026-11/) | 2026-11 归档（含根目录旧 `HANDOFF.md`） | 66 份 |
| [`../updates/engineering-iteration/`](../updates/engineering-iteration/README.md) | 工程迭代复盘（一 sprint 一篇）+ `roadmap-history/` 路线图版本留存 | 3 + 11 |
| [`../updates/archive/`](../updates/archive/README.md) | 2026-12-02 之前的整体归档（旧 docs / 旧 handoff） | 16 + README |

## 五、知识卡与 skills（不在本次收敛范围）

- `Plugins/ops/skills/` 下有 **17 张算子卡 + 支撑知识域**；卡内 `candidates.yaml` / `knowledge/` / `references/` / `runs/` 是**数据**，文档收敛不动它们（P3.5 收敛方案见 [`design/P3-SKILLS-CONSOLIDATION.md`](design/P3-SKILLS-CONSOLIDATION.md)）。
- `Plugins/**` 的 605 份 md 是仓库最大头（卡 references、支撑 skill 文档、其余插件域），由各卡作者/P3.5 轨道维护；本页不逐条列举。
- 校验入口：`Plugins/ops/tests/test_doc_links.py`（skill 路径真值门）、`skill_lint.py`（命名/lint）。

## 六、本次收敛：合并 / 归档 / 删除

### 6.1 合并（3 份 → 总设计附录，净 −257 行）

| 原文件 | 行数 | 并入位置 |
|---|---|---|
| `updates/design/2026-12-06-PIPELINE-BLACKBOARD-REFACTOR.md` | 276 | 总设计 **附录 D**（v1 评审要点/问题/风险） |
| `docs/design/REFACTOR-EXECUTION-PLAN.md` | 56 | 总设计 **附录 E**（P0–P3 执行计划 + 落地状态） |
| `docs/design/P3-BRANCH-VERIFY-PLAN.md` | 49 | 总设计 **附录 F**（P3 WIP 分支验证/合并/回滚） |

原文件已 `git rm`（全文在 git 历史中）；其余文档对它们的 7 处引用已改指附录。

### 6.2 归档（21 份，`git mv` 不删历史）

- `updates/handoff/` 顶层 → `archive/2026-12/`（18 份）：2026-12-04/05 状态快照与协调记录 13 份、`P1-E-NOTES`/`P2-C-NOTES`/`P2-D-NOTES`、`REFACTOR-P0-NOTES`/`REFACTOR-P0E-QUALITY`。
- `docs/judgment/` 一次性报告 → `updates/handoff/archive/2026-12/`（2 份）：`HANDOFF-2026-12-05-workflow.md`、`ATTRIBUTION-2026-12-05.md`（按「一次性报告进 updates/」归位）。
- 根 `HANDOFF.md` → `updates/handoff/archive/2026-11/HANDOFF-2026-10-30.md`（1 份）。

### 6.3 删除

**0 份**：本轮所有处置都是合并（内容进总设计附录）或 `git mv` 归档；无文档被直接丢弃（git 历史完整保留）。

### 6.4 前后数字

| 口径 | 前 | 后 |
|---|---|---|
| tracked md 总数 | 934 | 933 |
| docs/（非 archive） | 54 | 52 |
| updates/handoff 顶层 | 35 | 17 |
| 根目录 md | 8 | 7 |
| 活跃 md（排除全部 `archive/` 目录） | 765 | 743 |

详细口径、保留原因、验证命令见 [`design/CLEANUP-DOCS.md`](design/CLEANUP-DOCS.md)。

## 七、维护规则

1. **往哪放**：规格/指南按语义进 `docs/<分区>/`；一次性报告/交接进 `updates/`；卡数据留在卡目录。
2. **一个概念一份**：出现两份讲同一件事 → 合并到主文档并把映射写进 `design/CLEANUP-*.md`；旧文件 `git mv` 归档。
3. **做完就归档**：计划/审计类任务结束 `git mv` 到对应 `archive/`；交接任务结束归档到 `updates/handoff/archive/<YYYY-MM>/`。
4. **改名/移动后**：同步本页 + 分区 README + `updates/handoff/README.md`，并 `git grep <旧路径>` 确认 0 断链（含 `Plugins/ops/engine/*.py` 的注释引用）。
5. **别手改生成物**：`CODE_MAP.md`（`scripts/gen_code_map.py`）、`STATE.md`（`scripts/state.py`）只改生成器。
