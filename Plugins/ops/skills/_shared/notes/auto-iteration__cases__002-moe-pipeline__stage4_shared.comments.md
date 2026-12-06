# auto-iteration/cases/002-moe-pipeline/stage4_shared.py 的注释段（迁出 .py，COMP-SKILLS）

### line 1

#!/usr/bin/env python3

### line 2

# -*- coding: utf-8 -*-

### line 22

# ---- 重叠结论准入条件（见 auto-iteration/references/overlap-admissibility.md）----

### line 62

# routed: grouped GEMM

### line 72

# shared: 单个 GEMM（所有 token 都走）

### line 93

# 对照：真 DMA（证明测量方法有效）

### line 94

#

### line 95

# **窗口纪律**（阶段 3 的教训）：D2H 与 GEMM 的耗时必须同量级，

### line 96

# 否则小的一侧被噪声淹没。上一版用 512MB D2H(17.4ms) 配 routed(0.31ms)，

### line 97

# 窗口只占 1.8%，测出 18.4% —— 那是噪声，不是重叠度。

### line 98

# 这里把 D2H 缩到与 routed 可比（~0.3ms）。

