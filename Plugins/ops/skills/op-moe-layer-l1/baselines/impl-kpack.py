import os
import sys
import importlib.util as _ilu
_B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _B)
_spec = _ilu.spec_from_file_location("_kpack_fastmath",
                                     os.path.join(_B, "impl-fastmath.py"))
FM = _ilu.module_from_spec(_spec)
sys.modules["_kpack_fastmath"] = FM
_spec.loader.exec_module(FM)
K = sys.modules["kernels"]
class _W:
    """给 triton JITFunction 的 launch 注入后端选项。"""
    def __init__(self, fn, extra):
        self.fn, self.extra = fn, dict(extra)
    def __getitem__(self, grid):
        def launch(*a, **kw):
            kw.update(self.extra)
            return self.fn[grid](*a, **kw)
        return launch
K._gemm1_swiglu = _W(K._gemm1_swiglu, {"kpack": 2})
K._gemm2 = _W(K._gemm2, {"kpack": 2})
def moe_layer(x, gate_w, w1, w3, w2, y=None):
    return FM.moe_layer(x, gate_w, w1, w3, w2, y=y)