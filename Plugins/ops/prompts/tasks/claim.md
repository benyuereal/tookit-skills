---
objective: 用五元组与闭环检查裁决冠军是否可 claim（PASS/FAIL）
steps:
- 确认冠军记录与 runs/loop 账本齐备
- 用 check_means/check_expect 复核精度，check_diagnosis/check_closed_loop 复核证据链
- '`loop.py -C <card> claim` 生成五项审计结果'
acceptance:
- claim 记录为 PASS 或 FAIL（不允许空）
- 五项审计每项有证据引用
prohibited:
- 缺证据仍 claim PASS
- 改 claim 记录或伪造 claim 结论
- 把任务基线胜利当冠军胜利
output_contract: 冠军记录的 claim 字段（PASS/FAIL + 五项证据引用）
---

# claim —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。

## 动作指南

1. 确认冠军记录与 runs/loop 账本齐备
2. 用 check_means/check_expect 复核精度，check_diagnosis/check_closed_loop 复核证据链
3. `loop.py -C <card> claim` 生成五项审计结果

## 示例命令

```bash
python3 -I Plugins/ops/engine/loop.py -C <card> claim
```

## 反模式（不要这样做）

- 缺证据仍 claim PASS
- 改 claim 记录或伪造 claim 结论
- 把任务基线胜利当冠军胜利

## 输出契约

冠军记录的 claim 字段（PASS/FAIL + 五项证据引用）
