# op-rmsnorm-fused/_common.py 的注释段（迁出 .py，COMP-SKILLS）

### line 53

# **必须返回两份**：semantics.outputs = ['out (M,H)', 'residual_out (M,H)']。

### line 54

# 原先只返回 y，导致 opcheck 报「输出份数不一致 2 vs 1」——

### line 55

# 这是当初「我们只写一份输出、拿 201MB 比 lightop 的 268MB」同一个错，

### line 56

# 只是发生在 reference 侧。参考实现少一份输出，等于基线少干 1/3 的活。

### line 57

# 返回与候选**同 dtype**：参考内部用 fp32 算，但输出必须 bf16。

### line 58

# 第一版直接返回 fp32 的 xf，导致 max_abs 1.7e-2（正好是 bf16 量化量级），

### line 59

# lightop 和 triton 双双"精度不合格"——那是参考的错，不是实现的错。

