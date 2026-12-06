# op-silu-mul/_common.py 的注释段（迁出 .py，COMP-SKILLS）

### line 1

#!/usr/bin/env python3

### line 2

# -*- coding: utf-8 -*-

### line 5

# ---- 公共 helper（P2/COMP-SKILLS）：17 卡共享一份，见 skills/_shared/card.py

### line 13

# TODO(必填)：填真实实现名

### line 14

#: 2026-12-04：把**真跑过的** triton 变体登记成可跑实现。

### line 15

#:

### line 16

#: 它们写在同目录的 `_variants.py`，是 2026-12-04 消融实验的四个对照刀

### line 17

#: （vec4/vec2/vec0 三个向量宽度 + split-2 两趟融合边界）。当时两窗口实测：

### line 18

#:   ref-heavy 926.6us / vec0 224.6us / split-2 319.2us，max_ulp 0.5-1.1

### line 19

#: 归因记录在 `runs/attribution/2026-12-04.json`。

### line 20

#:

### line 21

#: 登记它们的目的是让引擎能自己走 run → ablate → claim 的后段链路；

### line 22

#: 三个 HIP 变体（silu-vec4/lds/approx）仍是**未实现**状态，`kernels/*.so`

### line 23

#: 不存在时引擎会判「不可跑」。

### line 26

#: 已**登记**、尚未实现的 HIP 变体（DISPATCH-9 §1.3）。

### line 27

#: 注册 ≠ 实现：`kernels/<so>` 不存在时引擎认为还没实现，候选仍可派；

### line 28

#: agent 每轮挑一条去写 kernel 并把它接进 `get_runner`。

### line 29

#: name → (so 文件名, 入口符号)

### line 63

#: `_variants.py` 里的 triton 变体（按需 import：没装 triton 时只有 ref-heavy）

### line 86

# 独立核验者：框架原生算子组合，与 reference() 的手写 sigmoid 不同源。

