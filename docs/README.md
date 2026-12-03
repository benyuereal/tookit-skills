# docs/ 索引 —— 想了解什么，读哪一份

> **2026-12-02 整合**：原来有 8 份都在讲架构/流程的文档（合计 2104 行），
> 内容互相重叠且开始矛盾。现在收敛成 **7 份核心 + 归档**。
>
> 找文件（不是找概念）→ 用 [`CODE_MAP.md`](CODE_MAP.md)（自动生成）。

---

## 一、按「我要干什么」找文档

| 我要… | 读这份 | 一句话 |
|---|---|---|
| **搞清系统长什么样** | [`ARCHITECTURE.md`](ARCHITECTURE.md) | 唯一架构入口：三层 / 组件图 / 数据流 / 约束 / 资产清单 |
| **知道一个需求进来怎么走** | [`FLOW.md`](FLOW.md) | 需求→交付 12 步 + 12 类 task_type + 产物链 |
| **知道下一步该干什么** | [`ARCH-COORDINATOR.md`](ARCH-COORDINATOR.md) | coordinator 的 12 类规格与实现状态（含"为什么不能交给 Claude"）|
| **改引擎代码前查边界规则** | [`ENGINE.md`](ENGINE.md) | 谁能依赖谁、模块表、迁移教训 |
| **写/改 Skill** | [`SKILL-DESIGN.md`](SKILL-DESIGN.md) | 三层分离、frontmatter 硬要求、编号工作流 |
| **写测试 / 跑测试** | [`TESTING.md`](TESTING.md) | L0-L3 四层、CI 顺序、变异验证 |
| **找某个文件在哪** | [`CODE_MAP.md`](CODE_MAP.md) | 自动生成，按「我要干什么」组织 |
| **看阶段分布** | [`STATE.md`](STATE.md) | **自动生成**（`scripts/state.py --write`）S0-S7 卡分布 |
| **实操：从零用起来** | [`HOW-TO-USE.md`](HOW-TO-USE.md) | 三种驱动方式、常见坑 |
| **交给评测方怎么测** | [`OPBENCH-USAGE.md`](OPBENCH-USAGE.md) | 三臂对照怎么跑 |
| **技术债清单** | [`DEBT.md`](DEBT.md) | D1-D24 |
| **临时文件放哪（必读）** | [`TMP-DIRS.md`](TMP-DIRS.md) | 跑批/归档/agent 临时脚本落点；`/tmp` 是根盘，2026-12-03 满了 98% |

---

## 二、七份核心文档的职责边界（不重叠）

```
                    ┌─────────────────────────────┐
   "长什么样"  ───► │ ARCHITECTURE.md             │  静态结构
                    │   三层 / 组件 / 资产 / 约束  │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
   "怎么走"    ───► │ FLOW.md                     │  动态流程
                    │   12 步 / 12 类 / 产物链     │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
   "谁决定"    ───► │ ARCH-COORDINATOR.md         │  决策层规格
                    │   12 类 task_type 判定       │
                    └──────────────┬──────────────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
┌───────────────┐        ┌─────────────────┐        ┌─────────────────┐
│ ENGINE.md     │        │ SKILL-DESIGN.md │        │ TESTING.md      │
│ 引擎边界规则  │        │ Skill 设计规格  │        │ L0-L3 测试分层  │
│ (改代码前读)  │        │ (写 skill 前读) │        │ (写测试前读)    │
└───────────────┘        └─────────────────┘        └─────────────────┘
```

**判断规则**：
- 讲**静态结构**（有什么、谁依赖谁）→ `ARCHITECTURE.md`
- 讲**动态顺序**（先做什么再做什么）→ `FLOW.md`
- 讲**决策规则**（什么条件下选哪条路）→ `ARCH-COORDINATOR.md`
- 讲**约束**（不许怎么做）→ 对应那层的文档（ENGINE / SKILL-DESIGN / TESTING）

---

## 三、归档说明

以下文档**已归档**到 [`../updates/archive/docs-2026-12-02/`](../updates/archive/docs-2026-12-02/)，
不再维护，只留作历史：

| 归档文档 | 原内容 | 为什么归档 |
|---|---|---|
| `map.md`（288 行）| 11-23 现状地图：8 插件 / 159 SKILL / 46 卡 / 分层 mermaid | 结构已变（现 1917 文件 / 169 SKILL / 26 个 op-* skill）；其中的「verified vs unverified」概念已并入 `ARCHITECTURE.md` 附录 A |
| `ARCH-SUMMARY.md`（211 行）| 「我们的架构 vs 三层分离方案」逐层对照 | 一次性决策记录；其中的三层映射表已压缩并入 `ARCHITECTURE.md` §0 |
| `OPS-CARD-DESIGN.md`（400 行）| 算子卡域设计（11-23）| **活引用 0**；卡片设计已由 `ARCHITECTURE.md` 附录 A + `SKILL-DESIGN.md` 取代 |
| `MHC-CORPUS-ASSESS.md`（107 行）| mHC 语料能否吸纳的评估（11-24）| 一次性评估，结论已落地成卡 |
| `SKILL-COMPARISON-SCORE.md`（186 行）| 两个 agent skill 对比评分（11-25）| 一次性评分记录 |
| `scorecard-stalls.md`（13 行）| 11-29 停滞记录 | 时效性记录 |
| `WEEKLY-2026-11-13.md`（112 行）| 周报 | 周报应在 `updates/`，不该进 `docs/` |

**移到 `updates/handoff/`（研读记录，不是当前真相）**：
`HYGON-SKILL-MAP` / `FORGEKERNEL-ABSORB` / `FORGEKERNEL-VS-US`

**归档不等于删除** —— 它们还在 git 历史里，也还在这两个目录下，只是不再作为「当前真相」。

---

## 四、写文档的规矩（避免再次重复）

1. **一份文档只回答一类问题**。写之前先查上面的表：这个问题有没有归属文档？
2. **数字要能复算**。写「169 个 SKILL.md」时，把命令附上：`git ls-files | grep -c SKILL.md`。
3. **快照标明时间**。凡是「当前状态」类的数字，开头写「采集于 YYYY-MM-DD」，并且在结构变化时归档而不是续写。
4. **自动生成的不要手写**。`CODE_MAP.md` / `STATE.md` 这类，只提交生成器与产物，不手改。
5. **一次性分析放 `updates/handoff/`**，不进 `docs/`。`docs/` 只放**长期有效**的东西。

---

## 五、`updates/` 与 `docs/` 的分工

| 目录 | 放什么 | 生命周期 |
|---|---|---|
| `docs/` | 长期有效、人人该读的 | 持续维护 |
| `updates/handoff/` | 一次性分析、决策记录、review 报告 | 归档后不维护 |
| `updates/engineering-iteration/` | 工程迭代历史 | 只追加 |
| `updates/archive/` | 明确过时的 | 只读，留证 |

目前 `updates/handoff/` 有 **135 份** —— 这是历史债，正在按
`CLEANUP-INVENTORY-2026-12-02.md` 归档。
