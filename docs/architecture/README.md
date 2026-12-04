# 架构与实现

> **系统长什么样、边界划在哪。** 只写**在仓库里核实过**的事实：文件存在、函数存在、调用关系存在。
> 不看这一区就改代码，最常见的后果是把算子知识塞进引擎、或让 `scripts/` 反向依赖 `engine/`。

← [文档站首页](../README.md) · 浏览器版：[index.html](index.html) · 全局索引：[../INDEX.html](../INDEX.html)

**目录**

- [本区收什么](#本区收什么)
- [三张图（HTML，双击即开）](#三张图html双击即开)
- [本区规矩](#本区规矩)

## 本区收什么

| 文档 | 回答的问题 | 什么时候读 |
|---|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 三层怎么分、组件有哪些、数据怎么流、约束是什么 | **改任何代码之前** |
| [`ARCHITECTURE-APPENDIX.md`](ARCHITECTURE-APPENDIX.md) | 24 个引擎模块的完整清单（主机只列 11 个） | 找不到某个模块属于哪层时 |
| [`ENGINE.md`](ENGINE.md) | 哪些代码算引擎、谁能依赖谁 | 想把代码放进 `engine/` 时 |
| [`ARCH-COORDINATOR.md`](ARCH-COORDINATOR.md) | 12 类 task_type 各自要什么上游产物 | 加 / 改 task_type 时 |
| [`SKILL-DESIGN.md`](SKILL-DESIGN.md) | Skill 三层分离与 frontmatter 硬要求 | 新写 / 重构 skill 时 |
| [`HBIRD-GEMM-PIPELINE.md`](HBIRD-GEMM-PIPELINE.md) | 上游 hbird-gemm 的四层流水怎么跑到 ~1030 TF/s | 找 GEMM 差距的着力点时 |

## 三张图（HTML，双击即开）

| 图 | 对应文档 |
|---|---|
| [`../arch-html/architecture.html`](../arch-html/architecture.html) | `ARCHITECTURE.md` 的可视化版（单文件、内联 SVG） |
| [`../arch-html/index.html`](../arch-html/index.html) | 14 步工作流图，与 `../workflow/WORKFLOW.md` 的配色规范一一对应 |
| [`../arch-html/escalation.html`](../arch-html/escalation.html) | 两条晋升轴（P 层 / 语言）的决策子流程 |

## 本区规矩

1. **本文档只写核实过的事实**：写「`engine/floor.py` 有 `remaining()`」前先 `grep` 一遍。
2. **拆分不硬切**：超过 400 行按章节边界拆，拆出的从属文档在主体留一行链接（`ARCHITECTURE-APPENDIX.md` 就是这么来的）。
3. **合成一张图**：新的结构图放 `../arch-html/`，单文件自包含、零外链，和已有两张图同一套配色。
