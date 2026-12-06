import torch

import sys as _sys
from pathlib import Path as _Path
_SHARED = _Path(__file__).resolve().parents[1] / "_shared"
if str(_SHARED) not in _sys.path:
    _sys.path.insert(0, str(_SHARED))
try:
    from cardkit import (load_shape_for, compare, _compare,
                         _run_isolated, _run_isolated_impl)
except ImportError:  # 单卡拷贝（没有 skills/_shared/）兜底：卡必须仍能独立 bootstrap
    import os as _os
    from pathlib import Path as _P
    def load_shape_for(_f, arg=None):
        p = _P(_f).resolve().parent
        for q in (p,) + tuple(p.parents):
            sp = q / "scripts"
            if _os.path.isfile(str(sp / "opverify.py")):
                if str(sp) not in _sys.path: _sys.path.insert(0, str(sp))
                break
        from opverify import parse_yaml
        t = (p / arg) if (arg and (p / arg).is_file()) else (p / "shapes.yaml")
        d = parse_yaml(t.read_text(encoding="utf-8")); k = arg if arg in d else next(iter(d))
        n = dict(d[k]); n.setdefault("_name", k); return n
    def compare(a, b):
        import torch
        if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
            if len(a) != len(b): raise ValueError("输出份数不一致：%d vs %d" % (len(a), len(b)))
            ms = [compare(x, y) for x, y in zip(a, b)]
            return {"max_abs": max(m["max_abs"] for m in ms), "mean_abs": max(m["mean_abs"] for m in ms), "cosine": min(m["cosine"] for m in ms)}
        af, bf = a.float(), b.float(); d = (af - bf).abs(); den = af.norm() * bf.norm()
        return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "cosine": float((af.flatten() @ bf.flatten()) / den) if den > 0 else 1.0}
    _compare = compare
    def _run_isolated_impl(fn, inputs, names):
        import torch
        cs = [t.clone() if torch.is_tensor(t) else t for t in inputs]
        out = fn(*cs)
        _cl = lambda v: v.clone() if torch.is_tensor(v) else (type(v)(_cl(x) for x in v) if isinstance(v, (tuple, list)) else v)
        return _cl(out), [n for n, b, a in zip(names, inputs, cs) if torch.is_tensor(b) and torch.is_tensor(a) and not torch.equal(b, a)]
    _run_isolated = _run_isolated_impl
VARIANTS = ("ref-heavy", "torch-native", "vec0", "vec4", "vec2", "split-2")
HIP_VARIANTS = {
    "silu-vec4": ("vec4.so", "silu_vec4_launch"),
    "silu-lds": ("lds.so", "silu_lds_launch"),
    "silu-approx": ("approx.so", "silu_approx_launch"),
}
INPUT_NAMES = ("x1", "x2",)
def build_inputs(params, seed=0, device=None):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    def _num(v):
        return int(v) if not isinstance(v, float) else v
    M = _num(params.get("M", 8192))
    H = _num(params.get("H", 4096))
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x1 = torch.randn((M, H), generator=g, dtype=torch.float32).to(dev).to(torch.bfloat16)
    x2 = torch.randn((M, H), generator=g, dtype=torch.float32).to(dev).to(torch.bfloat16)
    return (x1, x2)
def reference(x1, x2, params=None):
    x1f = x1.to(torch.float32)
    x2f = x2.to(torch.float32)
    return (x1f * torch.sigmoid(x1f)) * x2f
def load_shape(arg=None):
    """本卡 shapes.yaml 的档位（实现见 `skills/_shared/cardkit.py`：原来 17 份拷贝）。"""
    return load_shape_for(__file__, arg)
def runner_kwargs(params):
    return dict(params)
_TRITON_VARIANTS = ("vec0", "vec4", "vec2", "split-2")
def _triton_runner(name):
    import importlib.util
    import sys as _sys
    from pathlib import Path as _P
    mod_name = "_silu_variants"
    if mod_name not in _sys.modules:
        p = _P(__file__).resolve().parent / "_variants.py"
        spec = importlib.util.spec_from_file_location(mod_name, str(p))
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    mod = _sys.modules[mod_name]
    return lambda x1, x2, **kw: mod.run(name, x1, x2, kw)
def get_runner(name, **kwargs):
    if name not in VARIANTS:
        raise ValueError("未知变体 %r（可选 %s）" % (name, " / ".join(VARIANTS)))
    if name == "ref-heavy":
        return lambda *a, **kw: reference(*a, params=kw)
    if name == "torch-native":
        def _torch_native(x1, x2, **kw):
            import torch
            import torch.nn.functional as F
            return F.silu(x1.float()).to(x1.dtype) * x2
        return _torch_native
    if name in _TRITON_VARIANTS:
        return _triton_runner(name)
    raise RuntimeError("变体 %r 的 adapter 尚未实现" % name)



def run_isolated(fn, *inp):
    """可信调用（输入副本 + 输出 clone + 原地改写检测）；实现在 `_shared/cardkit.py`。"""
    return _run_isolated_impl(fn, inp, INPUT_NAMES)