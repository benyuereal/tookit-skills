# op-roofline/models/elementwise.py 的注释段（迁出 .py，COMP-SKILLS）

### line 5

# ---- 机器常数单源（P2-D，2026-12-06）：CU 数 / 带宽档 / 每 CU 寄存器预算 只在

### line 6

# `Plugins/ops/engine/constants.py` 定义（它从 op-roofline/constants.yaml、

### line 7

# op-atlas/bw-ladder.yaml、op-hip-compile/inspect_so.py 读权威值）。

### line 8

# models/ 以文件路径被 derive.py 加载（不是包），所以按路径把 engine/ 挂上

### line 9

# sys.path 后按仓库约定导入；本文件不再写第二份字面量。

### line 22

#: 这两个来自卡片形状，不是调优旋钮 —— 不许被 argparse 默认值盖掉

### line 32

# ---- 实测锚点（op-silu-mul，2026-12-04，triton，GPU0）

### line 35

#: 固定项 = 拟合截距。拆成两块，来源不同、可分别验证。

### line 40

#: 边际带宽（GB/s），由斜率反算：0.0246 MB/行 ÷ 0.016835 us/行

### line 43

#: 多趟（融合边界消融）的实测惩罚：split-2 比单趟多 96.5 us

### line 44

#: 机制是中间张量多 2 趟 HBM 往返，所以按「多出来的读写趟数」线性估

### line 47

# 修正指数（都很小，锚点已吸收主要差异）

### line 72

# 边际时间：按锚点带宽折到本形状

### line 74

# H 偏离锚点的修正（小幅）

### line 80

# 每多/少一趟读，固定段的斜坡也略有变化（保守按 5% 计）

### line 88

# 两条判据

### line 101

# ---- launch 几何：**由规则算出，不靠实测** --------------------------

### line 102

# grid 就是 ceil(线程数 / block)。CUDA/triton 的 block 是常量，

### line 103

# 所以 launch_ctas 是可推导量；waves 是它和 CU 数的比值。

### line 104

# derived_layer 需要这三个字段，缺一个就只能落「measured」→ 断流

### line 105

# （2026-12-04 实测：context 写 null 导致 layer_not_explorable）。

### line 112

# ---- resident：纯资源算式（与 matmul.py 同一口径，不实测） ----------

### line 113

# elementwise 不用 LDS，常住只受寄存器与线程数限制。

### line 114

# 每线程 ~40 个 VGPR（8 个 bf16 输入 2 路 + 8 个中间量 + 地址/循环），

### line 115

# 这是编译产物的常见量级，**取整到 8 的倍数**避免伪精度。

### line 117

# 预算必须用 constants.VGPR_BUDGET（768-VGPR 模式 = 196608 = 4 SIMD×64 lane×768）。

### line 118

# 2026-12-06 P2-D 更正：旧值 262144 是「64 CU × 65536 × 4 lane」的错误推导 ——

### line 119

# 把 CU 数乘进了**每 CU** 的寄存器堆，不是任何模式的预算。本形状下 resident

### line 120

# 仍由线程上限（2048/BLOCK=8）封顶，所以 cta_per_cu 预测不变；只有诊断量

### line 121

# resources.by_vgpr 由 25 纠正为 19。

### line 123

# 硬件每 CU 最多 2048 线程（gfx9 的 wave 上限），也算一道约束

### line 145

# launch 几何（规则算出）。键名按 derive.py::emit_json 的口径：

### line 146

#   grid = 真实 CTA 数；waves_per_cu = grid / CU。

### line 147

# 缺这三个键 → selfdev.derive_layer 判 measured → analyze 永远没做完。

