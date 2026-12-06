---
objective: 证明声明的 low-level 优化真的进了指令流（ISA 对账）
steps:
- 确认冠军/候选声明了 isa_expect
- 用 isa_probe 反汇编被测 so：MCP `isa_probe(so_path, kernel)`
- 对账 isa_expect（如 mfma>=1 / v_fmfa==0），不符则回 implement 修
acceptance:
- ISA_SIDECAR 存在且带被测源码 sha256
- isa_expect 逐条对账通过
prohibited:
- 用旧 ISA 证据对账新源码
- isa_expect 未满足仍往 ab_test 走
- 手工编辑 sidecar
output_contract: runs/isa/ sidecar（src_sha256 + 指令计数/断言结果）
---

# isa —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。

## 动作指南

1. 确认冠军/候选声明了 isa_expect
2. 用 isa_probe 反汇编被测 so：MCP `isa_probe(so_path, kernel)`
3. 对账 isa_expect（如 mfma>=1 / v_fmfa==0），不符则回 implement 修

## 示例命令

```bash
MCP `isa_probe(so_path, kernel)`
```

## 反模式（不要这样做）

- 用旧 ISA 证据对账新源码
- isa_expect 未满足仍往 ab_test 走
- 手工编辑 sidecar

## 输出契约

runs/isa/ sidecar（src_sha256 + 指令计数/断言结果）
