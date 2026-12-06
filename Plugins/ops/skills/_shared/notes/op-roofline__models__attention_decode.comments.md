# op-roofline/models/attention_decode.py 的注释段（迁出 .py，COMP-SKILLS）

### line 7

# ---- 机器常数单源（P2-D，2026-12-06）：CU 数 / 带宽档 只在

### line 8

# `Plugins/ops/engine/constants.py` 定义（它从 op-roofline/constants.yaml、

### line 9

# op-atlas/bw-ladder.yaml、op-hip-compile/inspect_so.py 读权威值）。

### line 10

# models/ 以文件路径被 derive.py 加载（不是包），所以按路径把 engine/ 挂上

### line 11

# sys.path 后按仓库约定导入；本文件不再写第二份字面量。

### line 31

# ---- 经验式锚点（见文件头「预测公式从哪来」）

### line 38

# 反推来源，写进输出，让调用方能复查

### line 91

# 合法性必须先于 grid：block_size=0 会让 _grid 除零，而不是「报错」。

### line 95

# ---- 流量（与 templates.py 的 attention-decode 同口径：2·B·S·h·d·bytes）

### line 113

# 从哪几个点反推的——直接写进输出，调用方不必翻源码

### line 141

# ---- 并行度硬提示：CU 都填不满是另一种坏法，与饱和度分开报

### line 154

# confidence：落在 anchor 的 heads/head_dim/block 组合里给 medium，其余 low

