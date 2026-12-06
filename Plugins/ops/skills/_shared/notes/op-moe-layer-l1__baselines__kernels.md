# op-moe-layer-l1/baselines/kernels.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/baselines/kernels.py:1

Fast MoE layer kernels (Triton) for gfx938 / BW1100.

Layout convention
-----------------
Routing produces, for each of the M*TOPK (token, k) assignments, an expert id
and a slot inside that expert's region.  Assignments are stored
"expert-major with per-expert stride CAP":

    pos = expert * CAP + slot        slot in [0, counts[expert])

CAP is a generous host-side constant, so the layout needs no prefix sum and no
device->host sync.  Every GEMM kernel walks the compact ceil(count/BM) blocks
of each expert, so the unused tail of a region costs nothing.

pipeline:
  gate_route   : logits -> softmax -> top2 -> weights, per-expert compaction
  gemm1_swiglu : grouped  x @ [w1;w3]  +  silu(gate)*up   -> h  (expert-major)
  gemm2        : grouped  h @ w2  * weight                -> c3 (token-major)
  combine      : y = c3[2m] + c3[2m+1]                    (weights pre-applied)


### Plugins/ops/skills/op-moe-layer-l1/baselines/kernels.py:105

Grouped gate/up GEMM with fused SwiGLU.

    W13 is [E, 2I, H] with rows interleaved as (gate_j, up_j, gate_j+1, ...),
    so one accumulator tile holds both operands of the product and the swiglu
    needs no second pass over the intermediate.
    
