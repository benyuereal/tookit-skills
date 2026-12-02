"""Fastest MoE layer forward for gfx938 (BW1100).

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
"""

import os
import sys

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernels as K

E, H, I, TOPK = 8, 1024, 512, 2

# Tuned on this machine (see NOTES.md); all configs respect the 64 KB LDS limit.
CFG = dict(
    gate=dict(BM=32, BK=128, EP=16, num_warps=2, num_stages=2),
    g1=dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=2),
    g2=dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=2),
    comb=dict(BM=32, BN=128, num_warps=4),
)

MAX_GRAPHS = 4          # distinct (input, weights) pointer sets kept captured


class MoELayer:
    def __init__(self, cfg=None):
        self.cfg = cfg or CFG
        self.buf = {}
        self.graphs = {}
        self._w13 = None
        self._w13_key = None
        self._fast = None          # (x, gw, w1, w3, w2, graph, ybuf)
        self._stage = None         # (wkey, xs, graph) -- fallback for a new x

    # ------------------------------------------------------------------ #
    def pack_w13(self, w1, w3):
        """Interleave gate/up rows: output row 2j = w1[j], row 2j+1 = w3[j].

        This is what lets one [BM,BN] accumulator hold both SwiGLU operands,
        so the activation costs no extra pass and needs no wider tile.
        """
        key = (w1.data_ptr(), w3.data_ptr(), w1.device)
        if self._w13_key != key:
            self._w13 = torch.stack([w1, w3], dim=2).reshape(
                E, 2 * I, H).contiguous()
            self._w13_key = key
        return self._w13

    def _get(self, M, dev):
        b = self.buf.get((M, dev))
        if b is None:
            # Worst case (every assignment to a single expert) so the routing
            # can never run past a region.  Costs memory only: each GEMM walks
            # the compact ceil(count/BM) block range of its expert.
            cap = max(64, M * TOPK)
            pad = 128       # lets the GEMM kernels load A tiles unmasked
            b = dict(
                cap=cap,
                sorted_tok=torch.empty(E * cap + pad, dtype=torch.int32, device=dev),
                counts=torch.zeros(E, dtype=torch.int32, device=dev),
                wts=torch.empty(M * TOPK, dtype=torch.float32, device=dev),
                h=torch.empty(E * cap + pad, I, dtype=torch.bfloat16, device=dev),
                c3=torch.empty(M * TOPK, H, dtype=torch.bfloat16, device=dev),
                y=torch.empty(M, H, dtype=torch.bfloat16, device=dev),
            )
            self.buf[(M, dev)] = b
        return b

    # ------------------------------------------------------------------ #
    def _eager(self, x, gw, w13, w2, M, b, out):
        cap = b["cap"]
        c = self.cfg

        g = c["gate"]
        K._gate_route[(triton.cdiv(M, g["BM"]),)](
            x, gw, b["wts"], b["sorted_tok"], b["counts"],
            M, cap, H=H, E=E, TOPK=TOPK, BM=g["BM"], BK=g["BK"], EP=g["EP"],
            num_warps=g["num_warps"], num_stages=g["num_stages"],
        )

        g1 = c["g1"]
        nbm1 = triton.cdiv(M * TOPK, g1["BM"]) + E
        K._gemm1_swiglu[(nbm1 * ((2 * I) // g1["BN"]),)](
            x, w13, b["h"], b["sorted_tok"], b["counts"],
            cap, H=H, I=I, E=E, TOPK=TOPK,
            BM=g1["BM"], BN=g1["BN"], BK=g1["BK"],
            num_warps=g1["num_warps"], num_stages=g1["num_stages"],
        )

        g2 = c["g2"]
        nbm2 = triton.cdiv(M * TOPK, g2["BM"]) + E
        K._gemm2[(nbm2 * (H // g2["BN"]),)](
            b["h"], w2, b["c3"], b["wts"], b["sorted_tok"], b["counts"],
            cap, H=H, I=I, E=E, TOPK=TOPK,
            BM=g2["BM"], BN=g2["BN"], BK=g2["BK"],
            num_warps=g2["num_warps"], num_stages=g2["num_stages"],
        )

        cb = c["comb"]
        K._combine[(triton.cdiv(M, cb["BM"]) * (H // cb["BN"]),)](
            b["c3"], out, b["counts"], M, H=H, TOPK=TOPK, E=E,
            BM=cb["BM"], BN=cb["BN"], num_warps=cb["num_warps"],
        )

    # ------------------------------------------------------------------ #
    def _capture(self, x, gw, w13, w2, M, b):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._eager(x, gw, w13, w2, M, b, b["y"])
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._eager(x, gw, w13, w2, M, b, b["y"])
        return graph

    # ------------------------------------------------------------------ #
    def run(self, x, gw, w1, w3, w2, y=None):
        f = self._fast
        if (y is None and f is not None and x is f[0] and gw is f[1]
                and w1 is f[2] and w3 is f[3] and w2 is f[4]):
            f[5].replay()
            return f[6].clone()

        if not x.is_contiguous():
            x = x.contiguous()
        if not gw.is_contiguous():
            gw = gw.contiguous()
        M = x.shape[0]
        dev = x.device
        b = self._get(M, dev)
        w13 = self.pack_w13(w1, w3)

        if y is not None:
            self._eager(x, gw, w13, w2, M, b, y)
            return y

        wkey = (gw.data_ptr(), w1.data_ptr(), w3.data_ptr(), w2.data_ptr(),
                M, dev.index)
        key = (x.data_ptr(),) + wkey
        graph = self.graphs.get(key)
        if graph is None:
            if len(self.graphs) < MAX_GRAPHS:
                # capture straight onto the caller's x: no staging copy
                graph = self._capture(x, gw, w13, w2, M, b)
                self.graphs[key] = graph
                self._fast = (x, gw, w1, w3, w2, graph, b["y"])
            else:
                # new input buffer: copy into a staging buffer and replay a
                # graph that reads from there (same weights)
                st = self._stage
                if st is None or st[0] != wkey:
                    xs = torch.empty_like(x)
                    xs.copy_(x)
                    g2 = self._capture(xs, gw, w13, w2, M, b)
                    self._stage = st = (wkey, xs, g2)
                st[1].copy_(x)
                st[2].replay()
                return b["y"].clone()
        graph.replay()
        # the graph writes into a private buffer; hand back a private copy so
        # the caller never aliases a tensor the next call will overwrite
        return b["y"].clone()


_LAYER = None


def moe_layer(x, gate_w, w1, w3, w2, y=None):
    """One full MoE layer forward.

    x:[M,1024] bf16, gate_w:[8,1024], w1/w3:[8,512,1024], w2:[8,1024,512] -> y:[M,1024] bf16
    """
    global _LAYER
    if _LAYER is None:
        _LAYER = MoELayer()
    return _LAYER.run(x, gate_w, w1, w3, w2, y=y)
