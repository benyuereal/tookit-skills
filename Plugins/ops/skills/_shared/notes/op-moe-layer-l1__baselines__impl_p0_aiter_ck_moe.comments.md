# op-moe-layer-l1/baselines/impl_p0_aiter_ck_moe.py 的注释段（迁出 .py，COMP-SKILLS）

### line 41

# ① gate 段：与 impl.py 完全相同

### line 52

# 每 expert 的 A 切片；空专家给 1 行零（CK 要求 M>=1，结果丢弃）。

### line 53

# 注意 sorted_tok 里存的是 **tid = m*TOPK + k**（见 kernels._gate_route），

### line 54

# 不是 token 下标 —— A 的行是 x[m]，所以 src = tid // TOPK。

### line 55

# wts 按 tid 索引（第 k 路的权重存在 tid 处），不是按 m。

### line 70

# ② gemm1：x_e @ [w1_e; w3_e]^T -> [n, 2I]（行按 (gate_j, up_j) 交错）

### line 80

# ③ gemm2：h_e @ w2_e^T -> [n, H]

### line 83

# ④ 加权写回 token-major 的 c3 缓冲，再走原 combine

