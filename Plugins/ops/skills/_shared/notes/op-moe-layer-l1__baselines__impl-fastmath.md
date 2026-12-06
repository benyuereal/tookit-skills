# op-moe-layer-l1/baselines/impl-fastmath.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/baselines/impl-fastmath.py:1

impl-fastmath：impl-hip + SwiGLU 的 sigmoid 除法走硬件近似（fdiv fast）。

## 依据（ISA 实测，不是猜）

`runs/isa/gemm1_swiglu.ISA`（gemm1_swiglu，占整层 42.5% 的那个 kernel，792 条指令）：

    v_div_scale_f32     32 条   (4.0%)
    v_div_fmas_f32      16 条   (2.0%)
    v_div_fixup_f32     16 条   (2.0%)
    v_rcp_f32_e32       16 条   (2.0%)
    ------------------------------------
    合计 80 条 ≈ 10% 的指令，全部来自 **SwiGLU 的 1/(1+exp(-x))**

而 MMA 只有 96 条 —— 「算 sigmoid 的除法」与「做矩阵乘」在同一量级。
这是 gemm1 跑 105 µs（42.5%）而 gemm2 只要 61 µs 的直接原因之一：gemm2 没有 sigmoid。

## 改法（最小面）

`h = g * tl.sigmoid(g) * u`  →  `h = g * fast_sigmoid(g) * u`，
其中 fast_sigmoid 用 `tl.fdiv(1, 1+exp(-g), ieee_rounding=False)`：
IEEE 舍入档会展开成 `v_div_scale + v_div_fmas + v_div_fixup` 多条指令，
快速档只要一条 `v_rcp`。

## 代价与判据（如实写）

· **非逐位一致**（determinism 不变量要求同输入重复 5 次一致 —— 这是满足的，
  因为近似是确定性的；不满足的是与 impl-hip 的逐位相同）。
· 契约：`vs_fp32_ref` rtol 0.02 / max_abs 0.05 / cosine 0.999。
  快速除法的相对误差 ~2^-14 量级，远小于 2% —— **但必须由 `loop.py run`
  的精度门裁决，不许口述**。
· 若精度门不过，按 impl-broken 记账，不做数值软化。

