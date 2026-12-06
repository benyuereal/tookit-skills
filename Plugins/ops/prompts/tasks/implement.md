---
objective: 按 plan 落地最小改动实现，注册 variant，并自证 isa_expect 真的出现
steps:
- 先读 docs/design/OPTIMIZATION-PLAYBOOK.md 的 P0–P4 策略树（§2）与微基准门（§4.1）；再读选中候选的 plan/isa_expect，确认语言与实现形态
- 写实现并注册到 _common.py 的 VARIANTS/HIP_VARIANTS
- 用 isa_probe 对账 isa_expect（如 mfma>=1），未出现则修实现
- 构建：`bash kernels/build.sh`；多改动时用 ablate 拆归因
acceptance:
- IMPL_CODE/BUILD 产物存在且可编译
- ISA_SIDECAR 与源码指纹一致且满足 isa_expect
prohibited:
- 整层换库/多趟 HBM 等禁用模式
- 用 SIMT FMA 冒充 MFMA（v_mfma=0）
- 改卡外文件或与他人共享的文件
output_contract: kernels/ 实现文件 + _common.py 变体注册 + build 产物 + ISA sidecar
---

# implement —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。
> **优化知识指针**：先读 `docs/design/OPTIMIZATION-PLAYBOOK.md` §2（P0–P4 / DCU 特化）与 §4.1（微基准门）。

## 动作指南

1. 读选中候选的 plan/isa_expect，确认语言与实现形态
2. 写实现并注册到 _common.py 的 VARIANTS/HIP_VARIANTS
3. 用 isa_probe 对账 isa_expect（如 mfma>=1），未出现则修实现
4. 构建：`bash kernels/build.sh`；多改动时用 ablate 拆归因

## 示例命令

```bash
写 impl/注册 variant → `bash kernels/build.sh` → `loop.py run <tag>`
```

## 反模式（不要这样做）

- 整层换库/多趟 HBM 等禁用模式
- 用 SIMT FMA 冒充 MFMA（v_mfma=0）
- 改卡外文件或与他人共享的文件

## 输出契约

kernels/ 实现文件 + _common.py 变体注册 + build 产物 + ISA sidecar
