# op-roofline/models/reduce_lastdim.py 的注释段（迁出 .py，COMP-SKILLS）

### line 5

# ---- 机器常数单源（P2-D，2026-12-06）：带宽档 / LDS 预算 / wave 宽度 只在

### line 6

# `Plugins/ops/engine/constants.py` 定义（它从 op-roofline/constants.yaml、

### line 7

# op-atlas/bw-ladder.yaml、op-hip-compile/inspect_so.py 读权威值）。

### line 8

# models/ 以文件路径被 derive.py 加载（不是包），所以按路径把 engine/ 挂上

### line 9

# sys.path 后按仓库约定导入；本文件不再写第二份字面量。

### line 29

# ---- 三个实测锚点（同形状 M=8192 H=4096 bf16，见文件头）

### line 30

# 键是规范化后的 reduce_impl；值 = (达成率, 归约是否走 LDS, 依据)

### line 40

# reduce_impl 的别名 → 规范键

### line 47

# 锚点形状（修正因子在此处必须严格为 1.0，回测才等于实测）

### line 52

# 修正因子的指数（都很小——锚点已经吸收了主要差异，修正只做外推）

### line 71

# 未知实现按最保守的 lds 估资源（_legality 会先报 illegal，这里只为不让

### line 72

# 资源计算抛异常；预测分支不会走到）

### line 77

# 每个线程要持有的行内元素数（vec 化后的向量个数），用于说明占用

### line 121

# 1. H：锚点处为 1

### line 125

# 2. warps

### line 129

# 3. vec_width：2 → 4 上升，超过 4 封顶

### line 134

# 4. block_rows：只惩罚走 LDS 的实现

### line 153

# 流量：2 读 2 写时 outputs=4；否则 1 读 1 写

### line 189

# confidence：锚点形状附近给 high，区间内 medium，外推 low

