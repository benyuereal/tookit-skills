# 流程与标准作业

> **从需求到交付，人和 agent 各该做什么。** 流程文档的共同要求是：每一步都能对到真实命令，每个结论都带证据。

← [文档站首页](../README.md) · 浏览器版：[index.html](index.html) · 全局索引：[../INDEX.html](../INDEX.html)

**目录**

- [本区收什么](#本区收什么)
- [和别区的分工](#和别区的分工)
- [本区规矩](#本区规矩)

## 本区收什么

| 文档 | 回答的问题 | 一句话 |
|---|---|---|
| [`OPTIMIZATION-SOP.md`](OPTIMIZATION-SOP.md) | 一次算子优化按什么顺序做 | 8 步闭环：**先定位、再换库、后改码**；没证据的数不进结论 |
| [`WORKFLOW.md`](WORKFLOW.md) | 14 步工作流图长什么样、每步落在哪个引擎组件 | 图 + 7 类语义配色（取自参考图像素采样）+ 每步落点 |
| [`STAGED-ATTEMPT.md`](STAGED-ATTEMPT.md) | 900s 跑不完整个流程怎么办 | 三段接力：每一段有独立的进入条件与产物 |
| [`BRIEF.md`](BRIEF.md) | 卡的 `knowledge/brief.md` 怎么沉淀 | 人工区写死、机器区每次重算、**同状态两次逐字节相同** |

## 和别区的分工

| 你可能以为在这 | 其实在 |
|---|---|
| 「具体能用哪些优化手法」 | [`../ladder/README.md`](../ladder/README.md) —— 阶梯是「每一步里面能用的手段」 |
| 「这个状态该返回哪个 action」 | [`../judgment/JUDGMENT-TABLE.md`](../judgment/JUDGMENT-TABLE.md) —— 流程管顺序，判定表管分支 |
| 「交接记录 / 谁在什么时候干了什么」 | [`../../updates/handoff/README.md`](../../updates/handoff/README.md) |

## 本区规矩

1. **流程文档不许只有形容词**：每一步要么给出命令，要么给出产物路径。
2. **数字必须带口径**（`event_isolated` / `back_to_back`）和来源（`results/*.json`）。
3. **预算类设计要写清降级路径**：跑不完时先保哪些产物（见 `STAGED-ATTEMPT.md`）。
