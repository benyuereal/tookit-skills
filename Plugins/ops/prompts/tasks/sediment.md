---
objective: 把本轮结论变成可用知识：mechanism/refuted/brief 更新，方向计数回写
steps:
- 确认冠军与 refuted 记录齐备
- 用 distill_knowledge 生成 knowledge/best_known.json 更新
- 用 check_closed_loop/check_diagnosis 复核沉淀结论与账本一致
acceptance:
- knowledge/best_known.json 含本轮 best
- 新 refute 带 mechanism/PMC 引用
prohibited:
- 只写「试过，慢」不写机制
- knowledge 与账本分叉
- 沉淀失败后静默丢
output_contract: knowledge/best_known.json + refuted 计数 + brief 更新
---

# sediment —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。

## 动作指南

1. 确认冠军与 refuted 记录齐备
2. 用 distill_knowledge 生成 knowledge/best_known.json 更新
3. 用 check_closed_loop/check_diagnosis 复核沉淀结论与账本一致

## 示例命令

```bash
MCP `distill_knowledge(card=<card>)`
```

## 反模式（不要这样做）

- 只写「试过，慢」不写机制
- knowledge 与账本分叉
- 沉淀失败后静默丢

## 输出契约

knowledge/best_known.json + refuted 计数 + brief 更新
