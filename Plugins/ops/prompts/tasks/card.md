---
objective: 建/修复卡面（SPEC），使 contract/shapes/bench/baselines 可复核并产出可 claim 基线
steps:
- 用 `python3 -I scripts/op_bootstrap.py -C <card> --from-task <task>` 生成 6 件套骨架
- 用 card_doctor 核对卡面/环境/依赖（`loop.py toolbox --show card_doctor` 抄命令）
- 用 measure_mode 冻结唯一口径（event_batched），用 check_expect 校验数值期望
- 跑基线：`loop.py run <baseline-tag>` 落首条可 claim 记录
acceptance:
- SPEC 六件套齐全且 CardSpec.validate() 无问题
- 存在 BASELINE_RECEIPT 或账本首条可 claim 基线记录
prohibited:
- 手写 bench 数字或伪造基线收据
- 同一张卡混用两套测量口径
- 在 GPU 争用窗口跑基线后当 claim 证据
output_contract: 卡目录 6 件套 + 首条 baseline 记录（runs/loop/*.jsonl）
---

# card —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。

## 动作指南

1. 用 `python3 -I scripts/op_bootstrap.py -C <card> --from-task <task>` 生成 6 件套骨架
2. 用 card_doctor 核对卡面/环境/依赖（`loop.py toolbox --show card_doctor` 抄命令）
3. 用 measure_mode 冻结唯一口径（event_batched），用 check_expect 校验数值期望
4. 跑基线：`loop.py run <baseline-tag>` 落首条可 claim 记录

## 示例命令

```bash
python3 -I scripts/op_bootstrap.py -C <card> --from-task <task>
```

## 反模式（不要这样做）

- 手写 bench 数字或伪造基线收据
- 同一张卡混用两套测量口径
- 在 GPU 争用窗口跑基线后当 claim 证据

## 输出契约

卡目录 6 件套 + 首条 baseline 记录（runs/loop/*.jsonl）
