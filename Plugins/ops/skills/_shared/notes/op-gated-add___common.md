# op-gated-add/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-gated-add/_common.py:1

op-gated-add 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-gated-add/_common.py:19

造输入。**elementwise 类与数值分布无关**，所以这里可以真的生成。

    reduce / softmax / quant 这些**不行**：分布直接决定命中率和量化误差，
    必须由算子作者按真实场景写（bootstrap 对它们保留 NotImplementedError）。
    

### Plugins/ops/skills/op-gated-add/_common.py:38

fp32 参考。数学：y = x + gate * s

    三条纪律（别省）：
      * 用 fp32 算，最后不转回 bf16 —— 参考是"真值"，转回去等于自己抬高容差；
      * 不 in-place 改输入 —— 否则基准与变体共享同一块内存，测出来的差是脏的；
      * s 从 params 取，取不到用 1.0 并**在报告里可见**（ab.py 会打印 params）。
    

### Plugins/ops/skills/op-gated-add/_common.py:67

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    
