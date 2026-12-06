import os
import sys

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib.util as _ilu
_B = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    sp = _ilu.spec_from_file_location("_p0_" + name, os.path.join(_B, name + ".py"))
    m = _ilu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m
A = _load("impl")          # 复用 gate_route / combine 两段（P0 不动它们）
K = A.K
LIB = "aiter-ck-moe"
VARIANT = "aiter-ck-moe"
E, H, I, TOPK = A.E, A.H, A.I, A.TOPK
class _CkMoELayer(A.MoELayer):
    """impl.py 的四段流水线，只把两段 grouped GEMM 换成 aiter CK。"""
    def __init__(self, cfg=None):
        super().__init__(cfg)
        import aiter
        self._aiter = aiter
    def _eager(self, x, gw, w13, w2, M, b, out):
        c = self.cfg
        aiter = self._aiter
        cap = b["cap"]
        dev = x.device
        g = c["gate"]
        K._gate_route[(A.triton.cdiv(M, g["BM"]),)](
            x, gw, b["wts"], b["sorted_tok"], b["counts"],
            M, cap, H=H, E=E, TOPK=TOPK, BM=g["BM"], BK=g["BK"], EP=g["EP"],
            num_warps=g["num_warps"], num_stages=g["num_stages"],
        )
        counts = b["counts"].tolist()          # D2H 一次（换库的固有成本）
        sorted_tok = b["sorted_tok"]
        xs, toks, srcs = [], [], []
        for e in range(E):
            n = int(counts[e])
            if n <= 0:
                xs.append(torch.zeros(1, H, dtype=x.dtype, device=dev))
                toks.append(None)
                srcs.append(None)
                continue
            tok = sorted_tok[e * cap: e * cap + n].long()
            src = tok // TOPK
            xs.append(x.index_select(0, src))
            toks.append(tok)
            srcs.append(src)
        h2_list = aiter.ck_grouped_gemm_moe(xs, [w13[e] for e in range(E)])
        hs = []
        for h2 in h2_list:
            n = h2.shape[0]
            pair = h2.reshape(n, I, 2)
            gate, up = pair[:, :, 0], pair[:, :, 1]
            hs.append((gate * torch.sigmoid(gate) * up).to(torch.bfloat16))
        c3_list = aiter.ck_grouped_gemm_moe(hs, [w2[e] for e in range(E)])
        c3b = b["c3"]
        for e in range(E):
            tok = toks[e]
            if tok is None:
                continue
            n = tok.numel()
            w = b["wts"][tok].unsqueeze(1)          # 第 k 路的权重在 tid 处
            c3b.index_copy_(0, tok, (c3_list[e][:n].float() * w).to(c3b.dtype))
        cb = c["comb"]
        K._combine[(A.triton.cdiv(M, cb["BM"]) * (H // cb["BN"]),)](
            b["c3"], out, b["counts"], M, H=H, TOPK=TOPK, E=E,
            BM=cb["BM"], BN=cb["BN"], num_warps=cb["num_warps"],
        )
_LAYER = None
def moe_layer(x, gate_w, w1, w3, w2, y=None):
    """One full MoE layer forward（aiter CK grouped GEMM + 卡内 gate/combine）。"""
    global _LAYER
    if _LAYER is None:
        _LAYER = _CkMoELayer()
    return _LAYER.run(x, gate_w, w1, w3, w2, y=y)