# op-moe-layer-l1/baselines/impl.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/baselines/impl.py:1

Fastest MoE layer forward for gfx938 (BW1100).

Pipeline (4 kernels):

  gate_route   logits = x @ gw.T  -> softmax -> top-2  ->  per-expert compaction
  gemm1_swiglu grouped x @ [w1;w3] with fused SwiGLU        -> h   (expert-major)
  gemm2        grouped h @ w2, router weight in the epilogue -> c3  (token-major)
  combine      y = c3[2m] + c3[2m+1]   (+ resets the routing counters)

The four launches are captured into one CUDA graph and replayed.  At M=2048 the
Triton/Python launch path alone costs ~100 us -- more than the GPU work -- so
the graph is worth ~1.6x there; at M=4096 the launches hide behind the GPU and
the graph is neutral.

Everything that is not part of a steady-state call (Triton JIT, the interleaved
w1/w3 repack, buffer allocation, graph capture) happens on the first call.


### Plugins/ops/skills/op-moe-layer-l1/baselines/impl.py:188

One full MoE layer forward.

    x:[M,1024] bf16, gate_w:[8,1024], w1/w3:[8,512,1024], w2:[8,1024,512] -> y:[M,1024] bf16
    

### Plugins/ops/skills/op-moe-layer-l1/baselines/impl.py:53

Interleave gate/up rows: output row 2j = w1[j], row 2j+1 = w3[j].

        This is what lets one [BM,BN] accumulator hold both SwiGLU operands,
        so the activation costs no extra pass and needs no wider tile.
        
