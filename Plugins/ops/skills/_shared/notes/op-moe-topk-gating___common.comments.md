# op-moe-topk-gating/_common.py 的注释段（迁出 .py，COMP-SKILLS）

### line 42

# 稳定 top-k：按 -probs 稳定排序（相等时保持原列序 ⇒ 较小索引优先）。

### line 43

# 旧实现用单键复合 `key*(E+1) + idx/(E+1)`：softmax 在 E=128 上概率量级

### line 44

# ~1/128，相邻概率差常小于 1/(E+1)，主键被次键淹没 ⇒ 退化成「按索引排序」

### line 45

# （实测 row0 返回 [116,0,1,2,3,4,5,6]，权重 [1,0,...]）。

