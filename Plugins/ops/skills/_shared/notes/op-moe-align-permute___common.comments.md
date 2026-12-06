# op-moe-align-permute/_common.py 的注释段（迁出 .py，COMP-SKILLS）

### line 66

# **E 必须从输入推导，不能用默认值**。实测踩过：默认 E=8 而实际 E=128，

### line 67

# `cursor[e]` 直接 IndexError。E 是 topk_idx 的取值域（max+1），

### line 68

# K 是它的列数 —— 这两者输入里都有，没有任何理由去猜。

