---
objective: 产出可复现、可 claim 的交付物（bench_std + report）
steps:
- 确认冠军已定且 claim PASS
- '`loop.py run <tag> --bench-std --report` 生成标准基准与报告'
- 用 compare_bench/measure_mode 复核 bench_std 归属本卡
acceptance:
- results/bench_std.json 属于本卡且 claimable
- report.md 引用证据（工具输出）
prohibited:
- 手写 bench_std 或 report 数字
- 拿别的卡的 bench_std 充数
- 用重定向隐藏失败输出
output_contract: results/bench_std.json + report.md（含证据引用段）
---

# deliver —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。

## 动作指南

1. 确认冠军已定且 claim PASS
2. `loop.py run <tag> --bench-std --report` 生成标准基准与报告
3. 用 compare_bench/measure_mode 复核 bench_std 归属本卡

## 示例命令

```bash
`loop.py run <tag> --bench-std --report`
```

## 反模式（不要这样做）

- 手写 bench_std 或 report 数字
- 拿别的卡的 bench_std 充数
- 用重定向隐藏失败输出

## 输出契约

results/bench_std.json + report.md（含证据引用段）
