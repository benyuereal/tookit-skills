# docs/ 索引 —— 想了解什么，读哪一份

> **2026-12-04 结构化**：docs/ 顶层收敛到 **22 份核心**；
> 「优化手段阶梯」单独成子树 [`ladder/`](ladder/README.md)（3 份规格）；
> 一次性报告/过期文档进 [`archive/`](archive/)（**不再维护，只留追溯**）。
>
> 找**文件**（不是概念）→ 用 [`CODE_MAP.md`](CODE_MAP.md)（自动生成）。

---

## 一、按「我要干什么」找文档

### 1.1 优化手段（最常用）

| 我要… | 读这份 | 一句话 |
|---|---|---|
| **知道某层该做什么、何时必须停** | [`ladder/TRADITIONAL-MATRIX.md`](ladder/TRADITIONAL-MATRIX.md) | P0–P3 传统矩阵；打满即停；带宽按 M 分档 |
| **知道何时该晋级 / 换语言** | [`ladder/ESCALATION.md`](ladder/ESCALATION.md) | 7 硬标准 + 3 强制门；语言四档非串行 |
| **做 P4 创新算法** | [`ladder/P4-ALGORITHMS.md`](ladder/P4-ALGORITHMS.md) | 重定义物化边界；L1–L5；推导四角色 |
| **看阶梯总纲** | [`ladder/README.md`](ladder/README.md) | 两条独立轴 + 三份规格分流 |
| **跑完整优化流程** | [`OPTIMIZATION-SOP.md`](OPTIMIZATION-SOP.md) | 8 步闭环 + 每步规格 + 实现状态 |
| **看 14 步工作流图（配色规范）** | [`WORKFLOW-STANDARD.md`](WORKFLOW-STANDARD.md) | 图 + 7 类语义色（取自参考图）+ 每步引擎落点 |
| **查状态→action 判定** | [`JUDGMENT-TABLE.md`](JUDGMENT-TABLE.md) | 17 行目标契约（行号被可达性用例引用）|

### 1.2 系统与实现

| 我要… | 读这份 | 一句话 |
|---|---|---|
| **搞清系统长什么样** | [`ARCHITECTURE.md`](ARCHITECTURE.md) | 唯一架构入口：三层 / 组件图 / 数据流 / 约束 |
| **知道一个需求进来怎么走** | [`FLOW.md`](FLOW.md) | 需求→交付 12 步 + 12 类 task_type + 产物链 |
| **知道下一步该干什么** | [`ARCH-COORDINATOR.md`](ARCH-COORDINATOR.md) | coordinator 12 类规格与实现状态 |
| **改引擎代码前查边界规则** | [`ENGINE.md`](ENGINE.md) | 谁能依赖谁、模块表、迁移教训 |
| **读数据契约 / 验收判据** | [`DATA-CONTRACT-AUDIT.md`](DATA-CONTRACT-AUDIT.md) | 7 打架 / 6 缺失 / 5 不良 + §五 可执行检查 |
| **写/改 Skill** | [`SKILL-DESIGN.md`](SKILL-DESIGN.md) | 三层分离、frontmatter 硬要求 |
| **写测试 / 跑测试** | [`TESTING.md`](TESTING.md) | L0–L3 四层、CI 顺序、变异验证 |
| **找某个文件在哪** | [`CODE_MAP.md`](CODE_MAP.md) | 自动生成 |
| **看阶段分布** | [`STATE.md`](STATE.md) | 自动生成（`scripts/state.py --write`）|

### 1.3 实操与运维

| 我要… | 读这份 | 一句话 |
|---|---|---|
| **从零用起来** | [`HOW-TO-USE.md`](HOW-TO-USE.md) | 三种驱动方式、常见坑 |
| **交给评测方怎么测** | [`OPBENCH-USAGE.md`](OPBENCH-USAGE.md) | 三臂对照怎么跑 |
| **临时文件放哪（必读）** | [`TMP-DIRS.md`](TMP-DIRS.md) | 跑批/归档/agent 脚本落点；`/tmp` 是根盘 |
| **发版前检查** | [`RELEASE-CHECKLIST.md`](RELEASE-CHECKLIST.md) | 发布清单 |
| **标准与规范** | [`STANDARDS.md`](STANDARDS.md) | 命名/结构/证据标准 |
| **评测集** | [`EVALS.md`](EVALS.md) | 评测设计 |
| **HBIRD GEMM 流水线** | [`HBIRD-GEMM-PIPELINE.md`](HBIRD-GEMM-PIPELINE.md) | 上游仓流水线参考（被 `acceptance_gate.py` 引用）|
| **技术债清单** | [`DEBT.md`](DEBT.md) | D1–D24（每条都要能被机器发现）|
| **分阶段实施（S0-S3）** | [`STAGED-ATTEMPT.md`](STAGED-ATTEMPT.md) | 分段 attempt 设计 |

---

## 二、目录约定

```
docs/
  README.md          ← 本文件（唯一索引）
  ladder/            ← 优化手段阶梯（3 份规格 + 总纲）★ 最常用
  archive/           ← 一次性报告 / 过期文档（不维护，只追溯）
  *.md               ← 22 份核心文档（上面表格列出的）
```

**放文档的规则**（避免再涨回去）：

1. **能进 `ladder/` 的进 `ladder/`** —— 凡是讲「优化手段/判据」的，都属于阶梯
2. **一次性报告进 `updates/handoff/`**，不进 `docs/`（那是交接记录，不是规格）
3. **做完就归档** —— 计划/审计类文档在任务结束后 `git mv` 到 `archive/`
4. **一个概念只留一份** —— 发现两份讲同一件事，合并或删掉旧的

---

## 三、归档区（`archive/`）

| 文档 | 为什么归档 |
|---|---|
| `DEAD-CODE-AUDIT-2026-12-04.md` | 一次性盘点（已执行完：删了 5715 行 + 释放 4.9GB）|
| `WORKFLOW-FIX-PLAN.md` | 一次性修复计划（已落地）|
| `BASELINE-AND-CEILING.md` | 2026-11-27 旧口径（已被 `ladder/` 取代）|
| `PARALLEL.md` | 2026-11-27 并行编排（已被 `ARCH-COORDINATOR.md` 取代）|

---

## 四、文档规范（强制，2026-12-04 定）

| 规则 | 内容 | 怎么核 |
|---|---|---|
| **命名** | 统一 **`UPPER-KEBAB.md`**（`ARCHITECTURE.md` / `TRADITIONAL-MATRIX.md`）| `find docs -name '*.md'` 里不许有小写开头（`README.md` 除外）|
| **长度** | 单文档 **≤ 400 行** | `wc -l docs/**/*.md` |
| **图片/图表例外** | 工作流图、架构图等**图片不受行数限制** | — |
| **archive 例外** | `archive/` 下是历史记录，不维护、不限行数 | — |
| **登记册例外** | `DEBT.md`（逐条带机器判据，压缩会丢判据）| 文件头已注明 |
| **一个概念一份** | 两份讲同一件事 → 合并或删旧的 | 合并时 `git mv` 保留历史 |

**超标了怎么办**：按**章节边界**拆（`ARCHITECTURE.md` 574 → 309 + `ARCHITECTURE-APPENDIX.md` 276），
不要按行数硬切；拆出的从属文档在主体里留一行链接。

