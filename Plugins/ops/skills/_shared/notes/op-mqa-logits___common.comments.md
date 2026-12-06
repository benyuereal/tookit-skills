# op-mqa-logits/_common.py 的注释段（迁出 .py，COMP-SKILLS）

### line 36

# W 是 per-(b,l,h) 的标量，正数（打分权重）

### line 43

# 读 q + k + w，写 logits(fp32)

### line 61

# 逐头算，避免 [B,h,H,S] 大中间量同时驻留

