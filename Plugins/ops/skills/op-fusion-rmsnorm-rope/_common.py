import math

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
VARIANTS = ("ref-heavy", "torch-unfused", "lightop-fused")
INPUT_NAMES = ("q", "k", "w_q", "w_k", "cos_sin_cache", "positions")
EPS = 1e-6
def _dims(params):
    return int(params["B"]), int(params["S"])
def load_shape(arg=None):
    """本卡 shapes.yaml 的档位（实现见 `skills/_shared/cardkit.py`：原来 17 份拷贝）。"""
    return load_shape_for(__file__, arg)
def build_inputs(params, seed=0, device=None):
    B, S = _dims(params)
    H = int(params.get("H", 32))
    H_kv = int(params.get("H_kv", 8))
    D = int(params.get("D", 128))
    max_pos = int(params.get("max_pos", 4096))
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    q = torch.randn(B, S, H, D, generator=g, dtype=torch.float32)
    k = torch.randn(B, S, H_kv, D, generator=g, dtype=torch.float32)
    w_q = torch.randn(D, generator=g, dtype=torch.float32) * 0.1 + 1.0
    w_k = torch.randn(D, generator=g, dtype=torch.float32) * 0.1 + 1.0
    t = torch.arange(max_pos, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    freqs = torch.outer(t, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    cache = torch.cat([emb.cos(), emb.sin()], dim=-1)
    pos = torch.randint(0, max_pos, (B, S), generator=g)
    bf = lambda x: x.to(torch.bfloat16).to(dev)
    meta = {
        "B": B, "S": S, "H": H, "H_kv": H_kv, "D": D,
        "shape": params.get("_name", ""),
        "bytes_fused": 2 * (B * S * (H + H_kv) * D * 2),
        "bytes_unfused": 3 * (B * S * (H + H_kv) * D * 2),
    }
    return (bf(q), bf(k), bf(w_q), bf(w_k), cache.to(dev), pos.to(dev), meta)
def _rope(x, cos, sin):
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos[..., 0::2]
    s = sin[..., 0::2]
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    out = torch.empty_like(x)
    out[..., 0::2] = o1
    out[..., 1::2] = o2
    return out
def reference(q, k, w_q, w_k, cos_sin_cache, positions, params=None, chunk=None):
    D = q.shape[-1]
    cache = cos_sin_cache.float()
    idx = positions.reshape(-1)
    row = cache.index_select(0, idx).reshape(*positions.shape, 2 * D)
    cos = row[..., :D].unsqueeze(2)
    sin = row[..., D:].unsqueeze(2)
    def _norm_rope(x, w):
        xf = x.float()
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
        return _rope((xf / rms) * w.float(), cos, sin)
    return _norm_rope(q, w_q), _norm_rope(k, w_k)
_LOP_CACHE = {}
def runner_kwargs(params):
    B, S = _dims(params)
    return {"B": B, "S": S}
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