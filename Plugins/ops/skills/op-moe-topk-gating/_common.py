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
VARIANTS = ("ref-heavy", "fused-gate-topk", "aiter-topk", "skillhub-gating",
            "skillhub-bf16", "skillhub-fp32c")
INPUT_NAMES = ("x", "W_gate")
def _dims(params):
    return (int(params["M"]), int(params["H"]), int(params["E"]), int(params["K"]))
def load_shape(arg=None):
    """本卡 shapes.yaml 的档位（实现见 `skills/_shared/cardkit.py`：原来 17 份拷贝）。"""
    return load_shape_for(__file__, arg)
def build_inputs(params, seed=0, device=None):
    """构造 gating 输入。返回 (x, W_gate, meta)。"""
    M, H, E, K = _dims(params)
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(M, H, generator=g, dtype=torch.float32) * 0.05
    W = torch.randn(E, H, generator=g, dtype=torch.float32) * 0.05
    meta = {"M": M, "H": H, "E": E, "K": K, "shape": params.get("_name", "")}
    return x.to(torch.bfloat16).to(dev), W.to(torch.bfloat16).to(dev), meta
def _stable_topk(probs, K):
    order = torch.argsort(-probs, dim=1, stable=True)
    sel = order[:, :K]
    vals = torch.gather(probs, 1, sel)
    return vals, sel.to(torch.int32)
def reference(x, W_gate, params=None, chunk=None):
    xf, Wf = x.float(), W_gate.float()
    K = int((params or {}).get("K", 2))
    logits = xf @ Wf.t()                    # [M, E]
    probs = torch.softmax(logits, dim=-1)   # softmax 在全分布上做
    vals, idx = _stable_topk(probs, K)
    w = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return w, idx
def runner_kwargs(params):
    M, H, E, K = _dims(params)
    return {"M": M, "H": H, "E": E, "K": K}
_OUT_CACHE = {}
_LOGIT_CACHE = {}
_BF16_CACHE = {}
_WF_CACHE = {}
_XF_CACHE = {}
def get_runner(name, **kwargs):
    """本卡非活跃：变体实现代码已归档（updates/archive/skills-2026-12-06/）。
    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某变体，从归档区取回对应实现并在这里加回分支。
    """
    if name == "ref-heavy":
        return lambda *a, **kw: reference(*a, params=kw)
    raise RuntimeError("变体 %r 的实现已归档（本卡非活跃）；当前只有 ref-heavy" % (name,))



def run_isolated(fn, *inp):
    """可信调用（输入副本 + 输出 clone + 原地改写检测）；实现在 `_shared/cardkit.py`。"""
    return _run_isolated_impl(fn, inp, INPUT_NAMES)