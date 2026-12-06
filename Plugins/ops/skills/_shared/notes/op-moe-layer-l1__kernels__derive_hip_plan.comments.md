# op-moe-layer-l1/kernels/derive_hip_plan.py 的注释段（迁出 .py，COMP-SKILLS）

### line 1

#!/usr/bin/env python3

### line 2

# -*- coding: utf-8 -*-

### line 10

# 硬件常量（可被 constants.yaml 覆盖；数值来自本机 DCU 文档/常量表）

### line 55

# ① 驻留 → 每线程 VGPR 上限（寄存器预算公式）

### line 71

# ② 理论时间/加速（占用率模型）

### line 84

# ③ tile / warps 可行组合（资源约束，不是调参答案）

### line 91

# 粗估：累加器 fp32 VGPR + 操作数/地址开销 ~ 1.5x acc

