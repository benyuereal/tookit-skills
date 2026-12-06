# op-roofline/templates.py 的注释段（迁出 .py，COMP-SKILLS）

### line 1

#!/usr/bin/env python3

### line 2

# -*- coding: utf-8 -*-

### line 11

# 每个模板：name -> (fn(params) -> dict, 覆盖的算子示例, 说明)

### line 15

# 读 N 个元素，写 N 个

### line 26

# 读 x（H）+ 写 y（H）；归约本身 FLOPs 约 3N 但相对带宽可忽略

### line 50

# causal 实际 FLOPs 约满阵一半；这里给满阵（保守，且与卡片 ratio 同口径）

### line 58

# decode：1 个 query 读全部 KV

### line 125

# 1) reduce-lastdim：rmsnorm prefill-8k 应算出 2读2写 = 268.4MB

### line 130

# 2) matmul 8192³，两种精度 AI 不同——这本身就是个判据：

### line 131

#    bf16: AI = 2·N³ / (3·N²·2) = N/3 = 2730

### line 132

#    fp8 : AI = 2·N³ / (3·N²·1) = 2N/3 = 5461

### line 133

#    两者都 ≫ ridge(161)，都判 compute。但**绝对值不同**，

### line 134

#    引用 AI 时必须说明精度，否则「AI=4096」这种数是哪个口径都说不清。

### line 143

# 3) 缺参数 → 报错，不猜

### line 148

# 4) 未知模板

### line 153

# 5) 全部 10 个模板齐全

### line 157

# 6) 每个模板都至少覆盖 1 个算子

