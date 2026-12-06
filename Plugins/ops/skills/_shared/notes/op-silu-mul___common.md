# op-silu-mul/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-silu-mul/_common.py:3

op-silu-mul 的 adapter（bootstrap 生成，**需要人工补齐 reference 的数学**）。

生成时间：2026-11-25
生成器：scripts/op_bootstrap.py

## 必须补的地方（否则正确性门跑不了）

1. `reference()` 里的数学 —— 现在只有形状占位，没有真实计算
2. `VARIANTS` —— 至少要有一个真实实现（库调用或手写）
3. `build_inputs()` 的数值分布 —— 要覆盖真实场景的取值范围

## 为什么 reference 不自动生成

参考实现是**正确性的唯一锚**。猜一个参考等于让整个门禁失去意义 ——
它会「通过」一个算错的实现，因为两边都错。
所以这里留占位符 + 让门禁拦住，而不是写一个能跑但不可信的版本。


### Plugins/ops/skills/op-silu-mul/_common.py:57

构造输入。

    silu-mul 是逐元素算子，**输入分布不改变语义**（不像 softmax / quant 那样
    决定命中率或量化误差），所以这里可以真的生成，而不是留 stub。
    x2 用 randn 而非全 1：全 1 会让 `silu(x1)*x2 == silu(x1)`，
    等于把乘法那一路的访存从测量里抹掉。
    

### Plugins/ops/skills/op-silu-mul/_common.py:78

fp32 参考：y[i,j] = silu(x1[i,j]) * x2[i,j]

    三条纪律（与 op-gated-add 同一套）：
      * fp32 计算，**最后不转回 bf16** —— 参考是真值，转回去等于自己抬高容差；
      * 不 in-place 改输入 —— 否则基准和变体共享内存，测出来的差是脏的；
      * sigmoid 用 torch 的稳定实现，不手写 1/(1+exp(-x))（大负数会溢出）。
    
