---
objective: 把已验证冠军写回 base：base.json / baseline_history / defaults.base 三处一致
steps:
- 确认 claim PASS 且冠军比当前 base 快
- 用 compare_bench 复核新 base 与旧 base 的对照
- '`loop.py -C <card> promote` 更新 base.json 与 baseline_history'
acceptance:
- 三处 base 指向同一冠军 tag
- BASELINE_RECEIPT 可追溯（sha/口径/记录）
prohibited:
- claim 未 PASS 就 promote
- 只改 base.json 不改 baseline_history
- 手改基线历史
output_contract: runs/loop/base.json + candidates defaults.base + baseline_history 末条
---

# promote —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。

## 动作指南

1. 确认 claim PASS 且冠军比当前 base 快
2. 用 compare_bench 复核新 base 与旧 base 的对照
3. `loop.py -C <card> promote` 更新 base.json 与 baseline_history

## 示例命令

```bash
python3 -I Plugins/ops/engine/loop.py -C <card> promote
```

## 反模式（不要这样做）

- claim 未 PASS 就 promote
- 只改 base.json 不改 baseline_history
- 手改基线历史

## 输出契约

runs/loop/base.json + candidates defaults.base + baseline_history 末条
