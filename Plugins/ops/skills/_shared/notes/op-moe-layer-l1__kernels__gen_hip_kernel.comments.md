# op-moe-layer-l1/kernels/gen_hip_kernel.py 的注释段（迁出 .py，COMP-SKILLS）

### line 1

#!/usr/bin/env python3

### line 2

# -*- coding: utf-8 -*-

### line 78

# 没有可行组合 → 取最保守几何（公式兜底）

### line 81

# 规则：优先保持当前计算强度（BM*BN 最大）且 warps 最小（VGPR 余量大）

