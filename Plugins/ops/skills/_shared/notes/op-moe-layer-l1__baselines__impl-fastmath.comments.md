# op-moe-layer-l1/baselines/impl-fastmath.py 的注释段（迁出 .py，COMP-SKILLS）

### line 12

# 注意：Triton 在本后端**忽略 ieee_rounding=False**（实测：sigmoid / fdiv_fast /

### line 13

# exp2_div 三种写法编译成**完全相同的** 64 条 IEEE 除法序，输出 maxdiff=0）。

### line 14

# 所以必须落到 inline asm 才真的换指令：

### line 15

#   grep ISA 实测 —— 原版 v_div_scale×32 + v_div_fmas×16 + v_div_fixup×16

### line 16

#   inline v_rcp_f32 版只剩 16 条 v_rcp_f32，数值 maxdiff 2.4e-7。

### line 45

# 先把 impl-hip 的依赖树加载好，然后**把 kernels 换成改过的版本**。

### line 46

# sys.modules 的替换必须发生在 impl.py 执行前 —— impl.py 里是 `import kernels as K`。

