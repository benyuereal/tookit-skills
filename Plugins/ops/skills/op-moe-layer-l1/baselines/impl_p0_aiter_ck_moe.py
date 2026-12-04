"""P0 换库适配器：aiter-ck-moe

候选：`p0-swap-aiter-ck-moe`（level=P0，direction=swap-library）
预期：-3%

## 换的是什么（不是改 kernel）

原实现（`impl.py` / `impl-hip.py`）的两段 grouped GEMM 是**自己写的 Triton kernel**：
每个 CTA 先用 `_block_map` 把 block 映射到 (expert, 行区间)，再按 counts 逐块搬 A。
库版本（`aiter.ck_grouped_gemm_moe`）把这一层交给 CK：每 expert 一个 [M_i, K] 张量，
M_i 动态，内部对齐到 64 行后发 grouped launch，输出切回逻辑行数。
⇒ 比的是**库的 grouped-GEMM 调度** vs 我们的 Triton 调度，不是 tile 参数（P2 才是调参）。

## 保留什么（数值契约不能变）

· gate 段（`_gate_route`）与 combine 段仍用卡内实现 —— P0 只换 GEMM 库，
  不越权改别的段；
· w2 之后按路由权重加权、再两路相加的语义与 `impl.py` 一致；
· 输出 y[M,1024] bf16，容差见 contract.yaml。

## 已知边界（换库的固有成本，记进账）

· `ck_grouped_gemm_moe` 收「每 expert 一个张量」，所以要先按 counts 切 x
  （一次 index_select ×E）与把结果 scatter 回 token-major（index_copy_ ×E）。
· counts 要从 device 取一次到 host（.tolist()）。
这三点都是换库换来「一次 grouped launch」的代价；P0 判据就是
「若总收益 <3%，说明瓶颈不在实现栈」。
"""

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

        # ① gate 段：与 impl.py 完全相同
        g = c["gate"]
        K._gate_route[(A.triton.cdiv(M, g["BM"]),)](
            x, gw, b["wts"], b["sorted_tok"], b["counts"],
            M, cap, H=H, E=E, TOPK=TOPK, BM=g["BM"], BK=g["BK"], EP=g["EP"],
            num_warps=g["num_warps"], num_stages=g["num_stages"],
        )

        counts = b["counts"].tolist()          # D2H 一次（换库的固有成本）
        sorted_tok = b["sorted_tok"]

        # 每 expert 的 A 切片；空专家给 1 行零（CK 要求 M>=1，结果丢弃）。
        # 注意 sorted_tok 里存的是 **tid = m*TOPK + k**（见 kernels._gate_route），
        # 不是 token 下标 —— A 的行是 x[m]，所以 src = tid // TOPK。
        # wts 按 tid 索引（第 k 路的权重存在 tid 处），不是按 m。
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

        # ② gemm1：x_e @ [w1_e; w3_e]^T -> [n, 2I]（行按 (gate_j, up_j) 交错）
        h2_list = aiter.ck_grouped_gemm_moe(xs, [w13[e] for e in range(E)])

        hs = []
        for h2 in h2_list:
            n = h2.shape[0]
            pair = h2.reshape(n, I, 2)
            gate, up = pair[:, :, 0], pair[:, :, 1]
            hs.append((gate * torch.sigmoid(gate) * up).to(torch.bfloat16))

        # ③ gemm2：h_e @ w2_e^T -> [n, H]
        c3_list = aiter.ck_grouped_gemm_moe(hs, [w2[e] for e in range(E)])

        # ④ 加权写回 token-major 的 c3 缓冲，再走原 combine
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
