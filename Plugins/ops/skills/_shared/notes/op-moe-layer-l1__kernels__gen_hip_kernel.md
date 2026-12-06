# op-moe-layer-l1/kernels/gen_hip_kernel.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/kernels/gen_hip_kernel.py:3

gen_hip_kernel —— 从**公式推导**生成 HIP kernel 框架代码（业主 2026-12-05 批准）。

原则（业主原话）：
  「不要预置答案，但符合流程的是可以的 —— 有一套 hip 模板，
    或者根据公式推导出来一个 hip 代码；现实场景没有一套完整的」

本脚本只生成**框架**：tile/loop/LDS/launch 几何由 `derive_hip_plan.py` 的公式
推导结果填入；矩阵乘的 compute 部分（MMA 指令、swizzle、寄存器复用）留 TODO。
它不产出「优化好的实现」，产出的是**按公式搭好骨架、可编译、可迭代**的起点。

用法：
    python3 -I kernels/gen_hip_kernel.py --card <卡>         --out kernels/gen/moe_ops_gen.cpp [--tile BM,BN,BK,warps]
    bash kernels/build.sh SRC=kernels/gen/moe_ops_gen.cpp OUT=kernels/gen/libmoe_gen.so

