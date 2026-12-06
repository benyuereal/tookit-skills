# op-silu-mul/_variants.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-silu-mul/_variants.py:3

elementwise 族的消融变体（vector-width / fusion-boundary 两条轴）。

每个变体只改一条轴，其余逐字节相同。用 triton 写：本卡只用 torch 参考
实现时连一个 kernel 都没有，量出来的 217 GB/s 是 torch 的 elementwise
派发开销，不是访存上限 —— 这正是 elementwise 族要归因的第一件事。

axis=vector-width：每个 program 一次处理 BLOCK 个元素，宽度 = BLOCK*2 字节
axis=fusion-boundary：拆成两趟（silu 一趟、乘一趟），复现「拆出第一刀」的损失

