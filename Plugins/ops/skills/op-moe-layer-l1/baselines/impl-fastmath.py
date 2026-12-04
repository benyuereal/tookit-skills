"""impl-fastmath：impl-hip + SwiGLU 的 sigmoid 除法走硬件近似（fdiv fast）。

## 依据（ISA 实测，不是猜）

`runs/isa/gemm1_swiglu.ISA`（gemm1_swiglu，占整层 42.5% 的那个 kernel，792 条指令）：

    v_div_scale_f32     32 条   (4.0%)
    v_div_fmas_f32      16 条   (2.0%)
    v_div_fixup_f32     16 条   (2.0%)
    v_rcp_f32_e32       16 条   (2.0%)
    ------------------------------------
    合计 80 条 ≈ 10% 的指令，全部来自 **SwiGLU 的 1/(1+exp(-x))**

而 MMA 只有 96 条 —— 「算 sigmoid 的除法」与「做矩阵乘」在同一量级。
这是 gemm1 跑 105 µs（42.5%）而 gemm2 只要 61 µs 的直接原因之一：gemm2 没有 sigmoid。

## 改法（最小面）

`h = g * tl.sigmoid(g) * u`  →  `h = g * fast_sigmoid(g) * u`，
其中 fast_sigmoid 用 `tl.fdiv(1, 1+exp(-g), ieee_rounding=False)`：
IEEE 舍入档会展开成 `v_div_scale + v_div_fmas + v_div_fixup` 多条指令，
快速档只要一条 `v_rcp`。

## 代价与判据（如实写）

· **非逐位一致**（determinism 不变量要求同输入重复 5 次一致 —— 这是满足的，
  因为近似是确定性的；不满足的是与 impl-hip 的逐位相同）。
· 契约：`vs_fp32_ref` rtol 0.02 / max_abs 0.05 / cosine 0.999。
  快速除法的相对误差 ~2^-14 量级，远小于 2% —— **但必须由 `loop.py run`
  的精度门裁决，不许口述**。
· 若精度门不过，按 impl-broken 记账，不做数值软化。
"""

import importlib.util as _ilu
import os
import sys
import tempfile
from pathlib import Path

_B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _B)

_OLD = "h = g * tl.sigmoid(g) * u"
# 注意：Triton 在本后端**忽略 ieee_rounding=False**（实测：sigmoid / fdiv_fast /
# exp2_div 三种写法编译成**完全相同的** 64 条 IEEE 除法序，输出 maxdiff=0）。
# 所以必须落到 inline asm 才真的换指令：
#   grep ISA 实测 —— 原版 v_div_scale×32 + v_div_fmas×16 + v_div_fixup×16
#   inline v_rcp_f32 版只剩 16 条 v_rcp_f32，数值 maxdiff 2.4e-7。
_NEW = ("_den = 1.0 + tl.exp(-g)\n"
        "    _sig = tl.inline_asm_elementwise(\n"
        "        \"v_rcp_f32 $0, $1\", \"=v,v\", [_den],\n"
        "        dtype=tl.float32, is_pure=True, pack=1)\n"
        "    h = g * _sig * u")

_MODNAME = "_kernels_fastmath"
_MOD = None


def _kernels():
    """把 kernels.py 的 sigmoid 换成快速除法后当模块加载（同进程只做一次）。"""
    global _MOD
    if _MOD is not None:
        return _MOD
    src = Path(_B, "kernels.py").read_text(encoding="utf-8")
    if _OLD not in src:
        raise SystemExit("impl-fastmath: kernels.py 里没找到 sigmoid 写法（%r）—— "
                         "厂商/本卡实现已变，先核对再改" % _OLD)
    patched = src.replace(_OLD, _NEW)
    d = Path(tempfile.mkdtemp(prefix="moe_fastmath_"))
    p = d / "kernels_fastmath.py"
    p.write_text(patched, encoding="utf-8")
    spec = _ilu.spec_from_file_location(_MODNAME, p)
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    _MOD = m
    return m


# 先把 impl-hip 的依赖树加载好，然后**把 kernels 换成改过的版本**。
# sys.modules 的替换必须发生在 impl.py 执行前 —— impl.py 里是 `import kernels as K`。
KF = _kernels()
sys.modules["kernels"] = KF

_H = _ilu.spec_from_file_location("_fastmath_impl_hip",
                                  os.path.join(_B, "impl-hip.py"))
H = _ilu.module_from_spec(_H)
_H.loader.exec_module(H)


def moe_layer(x, gate_w, w1, w3, w2, y=None):
    return H.moe_layer(x, gate_w, w1, w3, w2, y=y)
