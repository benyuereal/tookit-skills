# op-moe-layer-l1/baselines/impl.py 的注释段（迁出 .py，COMP-SKILLS）

### line 13

# Tuned on this machine (see NOTES.md); all configs respect the 64 KB LDS limit.

### line 33

# ------------------------------------------------------------------ #

### line 45

# Worst case (every assignment to a single expert) so the routing

### line 46

# can never run past a region.  Costs memory only: each GEMM walks

### line 47

# the compact ceil(count/BM) block range of its expert.

### line 62

# ------------------------------------------------------------------ #

### line 98

# ------------------------------------------------------------------ #

### line 112

# ------------------------------------------------------------------ #

### line 139

# capture straight onto the caller's x: no staging copy

### line 144

# new input buffer: copy into a staging buffer and replay a

### line 145

# graph that reads from there (same weights)

### line 156

# the graph writes into a private buffer; hand back a private copy so

### line 157

# the caller never aliases a tensor the next call will overwrite

