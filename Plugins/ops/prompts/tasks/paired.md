---
objective: 冠军与上代差异落在噪声内时，用四轮配对复测确认是否真差异
steps:
- 确认最近记录 significant=false 或 decision=INCONCLUSIVE
- 用 compare_bench/pmc_counters 固定口径并确认 GPU 独占窗口
- '`loop.py -C <card> paired` 跑四轮配对复测'
acceptance:
- runs/paired/*.jsonl 有该候选四轮记录
- 结论可复核：显著/不显著 + 口径一致
prohibited:
- 在 GPU 争用窗口跑配对
- 只跑一两轮就下结论
- 改上代基线值
output_contract: runs/paired/*.jsonl（候选/四轮读数/显著性结论）
---

# paired —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。

## 动作指南

1. 确认最近记录 significant=false 或 decision=INCONCLUSIVE
2. 用 compare_bench/pmc_counters 固定口径并确认 GPU 独占窗口
3. `loop.py -C <card> paired` 跑四轮配对复测

## 示例命令

```bash
python3 -I Plugins/ops/engine/loop.py -C <card> paired
```

## 反模式（不要这样做）

- 在 GPU 争用窗口跑配对
- 只跑一两轮就下结论
- 改上代基线值

## 输出契约

runs/paired/*.jsonl（候选/四轮读数/显著性结论）
