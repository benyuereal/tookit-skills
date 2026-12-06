# op-moe-layer-l1/baselines/impl-kpack.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/baselines/impl-kpack.py:1

impl-kpack: impl-fastmath + HIP 后端 dot 布局 kpack=2（gemm1/gemm2）。

## 依据（diagnostic 屏幕，未过噪声门，交给 loop.py run 裁决）

同口径 event_batched（50 iters）单次屏幕，M=2048：
  none       0.15904 ms
  kpack=2    0.15760 ms   (-0.9%)
  nonkdim=16 0.15784 ms
  opt_epi    0.16408 ms
kpack 是 gfx9 的 LDS/MFMA 打包宽度选项（bf16 dot 的 B 操作数按 2 个 k 打包），
不改算法；数值是否仍过契约由引擎精度门判。

## 实现

在 impl-fastmath（已把 kernels 换成 v_rcp 版）之上，把 `_gemm1_swiglu` / `_gemm2`
的 launch 包一层，注入 `kpack=2`。其余（gate/combine/HIP/CUDA graph）完全不变。

