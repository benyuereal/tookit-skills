---
objective: 把「为什么慢」变成可复核画像：roofline 三数 + binding + PMC/ISA/TRACE 证据
steps:
- 确认 SPEC/BASELINE_RECEIPT 已就绪，缺则先回 card
- 用 pmc_counters 取瓶颈轴读数，用 kernel_trace 取 per-kernel 耗时占比
- 用 isa_probe 落 ISA sidecar（带被测源码 sha256）
- '`derive.py <model> -C <card> --shape <shape>` 冻结 roofline.json 三数'
acceptance:
- ROOFLINE_SNAPSHOT 存在且 achieved/achievable/binding 可判
- PMC/TRACE/ISA 至少一类证据新鲜且与源码指纹一致
prohibited:
- 拿旧 PMC 归因新代码
- 缺 achieved/achievable 时用别的数凑分母
- 把 layer=unknown/measured 当结论继续往下走
output_contract: roofline.json（binding/achieved_tf/achievable_tf/ceiling_tf/denominator_policy）+ evidence[pmc|trace|isa]
---

# analyze —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。

## 动作指南

1. 确认 SPEC/BASELINE_RECEIPT 已就绪，缺则先回 card
2. 用 pmc_counters 取瓶颈轴读数，用 kernel_trace 取 per-kernel 耗时占比
3. 用 isa_probe 落 ISA sidecar（带被测源码 sha256）
4. `derive.py <model> -C <card> --shape <shape>` 冻结 roofline.json 三数

## 示例命令

```bash
python3 -I Plugins/ops/skills/op-roofline/derive.py <model> -C <card> --shape <shape>
```

## 反模式（不要这样做）

- 拿旧 PMC 归因新代码
- 缺 achieved/achievable 时用别的数凑分母
- 把 layer=unknown/measured 当结论继续往下走

## 输出契约

roofline.json（binding/achieved_tf/achievable_tf/ceiling_tf/denominator_policy）+ evidence[pmc|trace|isa]
