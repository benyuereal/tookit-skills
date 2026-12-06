# op-roofline/models/matmul.py 的注释段（迁出 .py，COMP-SKILLS）

### line 5

# ---- 机器常数单源（P2-D，2026-12-06）：CU 数 / 带宽档 / VGPR·LDS 预算 只在

### line 6

# `Plugins/ops/engine/constants.py` 定义（它从 op-roofline/constants.yaml、

### line 7

# op-atlas/bw-ladder.yaml、op-hip-compile/inspect_so.py 读权威值）。

### line 8

# models/ 以文件路径被 derive.py 加载（不是包），所以按路径把 engine/ 挂上

### line 9

# sys.path 后按仓库约定导入；本文件不再写第二份字面量。

### line 32

# ---- 经验式用的锚点（见文件头「三个实测点」）

### line 61

# 只 A 走 LDS。**这是上界**：hbird 实测 256×256×64 只用 32KB/CTA，

### line 62

# 而本式给 (256*64*2*2)=64KB —— 因为它按 32-row 子块分步搬，

### line 63

# 单 stage 只 16KB（Phase 2 "32-row sub-quarter, 3 buffers"）。

### line 64

# lds_sub_rows 让调用方按实际子块高度收窄；默认按整块算（保守上界）。

### line 69

# 累加器：每个输出元素一个 fp32 累加器，分摊到 threads 个线程上

### line 71

# 其余开销（A/B 片段、地址计算、循环变量）。保守取值，宁可高估。

### line 106

# **split_k 的作用是补并行度**，只在 grid 不足以填满 CU 时才有意义。

### line 107

# grid 已经够（>= CU×4，能形成多波）时，split_k 只增加归约开销，不改预测。

### line 108

# 实测依据：hbird 的 M=192 档 "low S is the worst thing to do, S=6 is the fill optimum"

### line 109

# —— 说明 split 是补 fill，不是越多越好。

### line 111

# 段 2：驻留 1 且 tile 不大 → 下限档

### line 118

# 段 3：驻留 >=2 → 常规区间

### line 123

# 段 4：大 tile 才谈得上逼近 ISA floor

### line 143

# **split_k 不改变总 FLOPs**——它只是把 K 维切给多个 CTA 并行算，

### line 144

# 每个 CTA 算 k/split_k，总量不变。第一版乘了 split_k，

### line 145

# 导致 floor 随 split_k 线性增大（k1=3941 / k2=7882 / k4=15764），那是错的。

### line 175

# **grid 缺口是独立于 tile 的约束**：块数填不满 CU 时，再多驻留也没用。

### line 176

# hbird 实测支持这条：M=192 档 "low S is the worst thing to do"，

### line 177

# 因为小 segment 的 grid 填不满。这里统一乘一个折扣，

### line 178

# 而不是在某个档位分支里局部处理（第一版就是那样，导致只有 c==1 时生效）。

### line 188

# confidence：有大 tile 实测支撑的高一点，其余都是 low

