# op-roofline/models/mqa_logits.py 的注释段（迁出 .py，COMP-SKILLS）

### line 5

# ---- 机器常数单源（P2-D，2026-12-06）：CU 数 只在

### line 6

# `Plugins/ops/engine/constants.py` 定义（它从 op-roofline/constants.yaml、

### line 7

# op-atlas/bw-ladder.yaml、op-hip-compile/inspect_so.py 读权威值）。

### line 8

# models/ 以文件路径被 derive.py 加载（不是包），所以按路径把 engine/ 挂上

### line 9

# sys.path 后按仓库约定导入；本文件不再写第二份字面量。

### line 18

# derive.py 的动态分发契约：模型声明自己需要什么输入、用哪个精度峰值。

### line 60

# K 被整份流式读几遍 —— 只由「多少 query 共享一份 K」决定

### line 115

# 判据只基于「实测 vs 地板」。结构与实测不一致时，那种 disagreement 本身才是信息。

