# op-fusion-add-rmsnorm-quant/_common.py 的注释段（迁出 .py，COMP-SKILLS）

### line 41

# 融合：读 x + r + w，写 y(int8) + y_scale + res_out(bf16)

### line 43

# 未融合：norm 输出先写 bf16 再读回来量化

### line 54

# per-row 对称量化：scale = max|y| / QMAX

### line 57

# **先 clamp 再 round 再 cast**：反过来在 bf16 下会先溢出

