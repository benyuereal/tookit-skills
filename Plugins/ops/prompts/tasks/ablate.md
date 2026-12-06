---
objective: 回答「冠军的哪个改动真有效」：逐项消融并落 runs/ablate 记录
steps:
- 先读 docs/design/OPTIMIZATION-PLAYBOOK.md 的消融/配对判据（§4.3–4.4）与反模式（§5）；再确认冠军已定（ACCEPTED 记录）
- 用 ablate 为每个方法生成一个变体（只删这一项）并注册
- '`loop.py -C <card> ablate` 逐项测量'
- 用 att_trace 复核关键差异的指令级证据
acceptance:
- runs/ablate/*.jsonl 覆盖冠军各方法
- 每个消融变体的 Δ 与冠军同口径、可复核
prohibited:
- 一次删多项当消融
- 改冠军实现本身
- 没有冠军记录时先跑 ablate
output_contract: runs/ablate/*.jsonl（method/tag/cand_ms/Δ/decision）
---

# ablate —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。
> **优化知识指针**：先读 `docs/design/OPTIMIZATION-PLAYBOOK.md` §4.3–4.4（消融/配对）与 §5（反模式）。

## 动作指南

1. 确认冠军已定（ACCEPTED 记录）
2. 用 ablate 为每个方法生成一个变体（只删这一项）并注册
3. `loop.py -C <card> ablate` 逐项测量
4. 用 att_trace 复核关键差异的指令级证据

## 示例命令

```bash
python3 -I Plugins/ops/engine/loop.py -C <card> ablate
```

## 反模式（不要这样做）

- 一次删多项当消融
- 改冠军实现本身
- 没有冠军记录时先跑 ablate

## 输出契约

runs/ablate/*.jsonl（method/tag/cand_ms/Δ/decision）
