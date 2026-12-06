# op-moe-layer-l1/baselines/kernels.py 的注释段（迁出 .py，COMP-SKILLS）

### line 6

# --------------------------------------------------------------------------- #

### line 7

# 1. gate + softmax + top2 + routing

### line 8

# --------------------------------------------------------------------------- #

### line 21

# logits[m, e] = x[m, :] . gw[e, :]   (gw padded to EP columns)

### line 54

# --------------------------------------------------------------------------- #

### line 55

# block -> expert mapping, recomputed cheaply in every program (E is tiny)

### line 56

# --------------------------------------------------------------------------- #

### line 72

# --------------------------------------------------------------------------- #

### line 73

# 2. grouped gate/up GEMM with fused SwiGLU

### line 74

# --------------------------------------------------------------------------- #

### line 104

# unmasked: every row of the block is a real row of x (the buffers are

### line 105

# tail-padded, and sorted ids always point inside the region)

### line 118

# --------------------------------------------------------------------------- #

### line 119

# 3. grouped down GEMM, weight epilogue, scatter back to token-major

### line 120

# --------------------------------------------------------------------------- #

### line 160

# --------------------------------------------------------------------------- #

### line 161

# 4. combine the TOPK contributions (+ reset routing counters for next call)

### line 162

# --------------------------------------------------------------------------- #

