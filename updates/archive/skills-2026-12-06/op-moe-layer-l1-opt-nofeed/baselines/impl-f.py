"""impl-f: gate BM16（impl-e）+ 去掉 run() 末尾每次调用的 y.clone()（8MB 纯搬运）。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import impl as A

CFG_F = dict(
    gate=dict(BM=16, BK=128, EP=16, num_warps=2, num_stages=2),
    g1=dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=2),
    g2=dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=2),
    comb=dict(BM=32, BN=128, num_warps=4),
)

class L(A.MoELayer):
    def run(self, x, gw, w1, w3, w2, y=None):
        f = self._fast
        if (y is None and f is not None and x is f[0] and gw is f[1]
                and w1 is f[2] and w3 is f[3] and w2 is f[4]):
            f[5].replay()
            return f[6]          # 不 clone：复用私有输出 buffer
        return A.MoELayer.run(self, x, gw, w1, w3, w2, y=y).clone() if y is None else y

_L = None

def moe_layer(x, gate_w, w1, w3, w2, y=None):
    global _L
    if _L is None:
        _L = L(cfg=CFG_F)
    return _L.run(x, gate_w, w1, w3, w2, y=y)
