import importlib.util as _ilu
import os
import sys
import tempfile
from pathlib import Path
_B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _B)
_OLD = "h = g * tl.sigmoid(g) * u"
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
KF = _kernels()
sys.modules["kernels"] = KF
_H = _ilu.spec_from_file_location("_fastmath_impl_hip",
                                  os.path.join(_B, "impl-hip.py"))
H = _ilu.module_from_spec(_H)
_H.loader.exec_module(H)
def moe_layer(x, gate_w, w1, w3, w2, y=None):
    return H.moe_layer(x, gate_w, w1, w3, w2, y=y)