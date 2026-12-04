# 工程迭代记录 · engineering-iteration/

> 按时间段的复盘：**当时以为的问题 vs 实际的问题**。一个 sprint 一篇。
> `roadmap-history/` 是路线图演进留存（v5.1 → v8），被推翻的版本也留着 —— 那是决策轨迹。

← [文档站首页](../../docs/README.md) · [updates 总览](../README.md) · 浏览器版：[index.html](index.html)

**目录**

- [本目录](#本目录)
- [和 handoff 的区别](#和-handoff-的区别)
- [写法](#写法)

## 本目录

| 文件 | 时间段 | 主题 |
|---|---|---|
| [`2026-11-24-25-engine-sprint.md`](2026-11-24-25-engine-sprint.md) | 11-24 → 11-25 | 让「优化一个算子」从「跑一次攒经验」变成可复现、可中断、能自己写实现的闭环 |
| [`FLASH-MLA-PLAN.md`](FLASH-MLA-PLAN.md) | 11-25 起 | FlashMLA 深度优化执行计划（flash MLA → DeepGEMM → flash attention） |
| [`roadmap-history/`](roadmap-history/README.md) | 11-2x | 路线图 v5.1 → v8 共 11 份，含被推翻的版本 |

## 和 handoff 的区别

| | `handoff/` | `engineering-iteration/` |
|---|---|---|
| 粒度 | 一次交接 | 一个 sprint |
| 触发 | 换人 / 换会话 | 一个阶段做完 |
| 重点 | 下一步做什么 | 当时判断错在哪 |

## 写法

1. 标题带时间段（`2026-MM-DD-DD-主题.md`）。
2. 必须写**当时的假设**与**后来的实测结果**，只写结论的复盘没有价值。
3. 数字带口径与来源；推翻的结论保留，不要改写成「我们一直知道」。
