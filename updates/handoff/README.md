# 交接记录 · handoff/

> 一次交接一份快照。**顶层只留最近 10 份**，更早的按月归档在 `archive/` 下（共 139 份，只统计不逐篇处理）。

← [文档站首页](../../docs/README.md) · [updates 总览](../README.md) · 浏览器版：[index.html](index.html)

**目录**

- [最近 10 份（按时间倒序）](#最近-10-份按时间倒序)
- [归档](#归档)
- [写法](#写法)

## 最近 10 份（按时间倒序）

| 日期 | 文件 | 一句话 |
|---|---|---|
| 2026-12-04 | [`WORKFLOW-DATA-PLACEMENT-2026-12-04.md`](WORKFLOW-DATA-PLACEMENT-2026-12-04.md) | 工作流「数据落错位置」全清单：生产者与消费者用了不同路径 |
| 2026-12-04 | [`CLAUDE-LIVE-STATUS.md`](CLAUDE-LIVE-STATUS.md) | 给 DSH 的实时状态页（有实质进展就更新，不要等结束） |
| 2026-12-04 | [`HANDOFF-CLAUDE-2026-12-04.md`](HANDOFF-CLAUDE-2026-12-04.md) | 主流交接：工作流改造的目标、已完成项、13 项后续 |
| 2026-12-04 | [`RESUME-AND-CHAIN-VERIFICATION-2026-12-04.md`](RESUME-AND-CHAIN-VERIFICATION-2026-12-04.md) | 断点续作 + 后半段工作流的实测验证 |
| 2026-12-04 | [`REAL-ARM-P-LEVEL-2026-12-04.md`](REAL-ARM-P-LEVEL-2026-12-04.md) | 真 Claude 在真卡上的 P 层合规性实测（臂总账） |
| 2026-12-04 | [`REAL-ARM-ESCALATION-2026-12-04.md`](REAL-ARM-ESCALATION-2026-12-04.md) | 强制晋升门在真 Claude 上是否生效（第二轮） |
| 2026-12-04 | [`REAL-ARM-HIP-ESCALATION-2026-12-04.md`](REAL-ARM-HIP-ESCALATION-2026-12-04.md) | 语言晋升门生效实测（attempt-7，被推向 HIP） |
| 2026-12-04 | [`JUDGMENT-TABLE-STATUS-2026-12-04.md`](JUDGMENT-TABLE-STATUS-2026-12-04.md) | 判定表 19 行逐行核对与实测结果 |
| 2026-12-04 | [`AUDIT-FINDINGS-2026-12-04.md`](AUDIT-FINDINGS-2026-12-04.md) | 只读审计 agent 的实测发现（每条带复现命令） |
| 2026-12-04 | [`STAGED-ATTEMPT-FEASIBILITY.md`](STAGED-ATTEMPT-FEASIBILITY.md) | 分段 attempt 的可行性评估：结论是「现在不该实现」 |

## 归档

`archive/2026-11/` 与 `archive/2026-12/` 下是更早的 139 份记录，**不维护、只追溯**。
完整清单见 [index.html](index.html) 里折叠的归档区。

## 写法

1. 文件名 `TOPIC-YYYY-MM-DD.md`（全大写 kebab，日期后缀）。
2. 开头三行内说清：**给谁、什么事、结论是什么**。
3. 结论之后才写过程；未验证的推测要显式标注「未验证」。
