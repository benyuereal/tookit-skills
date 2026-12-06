---
objective: 用引擎口径测出可 claim 的数字并落账本（对照基线，不重复跑同一命令）
steps:
- 确认 variant 已注册、IMPL_CODE 与 plan 就绪
- 用 measure_mode/compare_bench 核对测量口径与对照对象
- '`loop.py -C <card> run <tag>` 跑实验并落 runs/loop 记录'
- 用 kernel_trace 复核异常耗时的 kernel，必要时补测
acceptance:
- runs/loop 存在该 tag 的可 claim 记录
- 记录带 base_ms/cand_ms/decision 且 bench_std 口径五元组齐全
prohibited:
- 自写 probe 替代引擎口径
- 重复跑同一命令刷记录
- 拿脏分母当对照
output_contract: runs/loop/*.jsonl 记录（tag/decision/cand_ms/base_ms/bench_std）
---

# ab_test —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。

## 动作指南

1. 确认 variant 已注册、IMPL_CODE 与 plan 就绪
2. 用 measure_mode/compare_bench 核对测量口径与对照对象
3. `loop.py -C <card> run <tag>` 跑实验并落 runs/loop 记录
4. 用 kernel_trace 复核异常耗时的 kernel，必要时补测

## 示例命令

```bash
python3 -I Plugins/ops/engine/loop.py -C <card> run <tag>
```

## 反模式（不要这样做）

- 自写 probe 替代引擎口径
- 重复跑同一命令刷记录
- 拿脏分母当对照

## 输出契约

runs/loop/*.jsonl 记录（tag/decision/cand_ms/base_ms/bench_std）
