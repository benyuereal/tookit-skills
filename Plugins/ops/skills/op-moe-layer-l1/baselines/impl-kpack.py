"""impl-kpack: impl-fastmath + HIP 后端 dot 布局 kpack=2（gemm1/gemm2）。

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
"""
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
