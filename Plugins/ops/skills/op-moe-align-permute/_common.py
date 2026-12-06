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
VARIANTS = ("ref-heavy", "lightop-align", "aiter-permute")
INPUT_NAMES = ("x", "topk_idx")
SENTINEL = -1
def _dims(params):
    return (int(params["M"]), int(params["H"]), int(params["E"]),
            int(params["K"]), int(params.get("align", 128)))
def load_shape(arg=None):
    """本卡 shapes.yaml 的档位（实现见 `skills/_shared/cardkit.py`：原来 17 份拷贝）。"""
    return load_shape_for(__file__, arg)
def build_inputs(params, seed=0, device=None):
    M, H, E, K, align = _dims(params)
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(M, H, generator=g, dtype=torch.float32).to(torch.bfloat16)
    logits = torch.randn(M, E, generator=g)
    topk_idx = logits.topk(K, dim=-1).indices.to(torch.int32)
    meta = {"M": M, "H": H, "E": E, "K": K, "align": align,
            "shape": params.get("_name", "")}
    return x.to(dev), topk_idx.to(dev), meta
def _slot_map(topk_idx, E, K, align, pad=True):
    M = topk_idx.shape[0]
    dev = topk_idx.device
    counts = torch.zeros(E, dtype=torch.int64, device=dev)
    for e in range(E):
        counts[e] = int((topk_idx == e).sum())
    padded = (((counts + align - 1) // align) * align) if pad else counts
    block_start = torch.zeros(E, dtype=torch.int64, device=dev)
    if E > 1:
        block_start[1:] = torch.cumsum(padded[:-1], 0)
    cursor = block_start.clone()
    slot_map = torch.zeros(M, K, dtype=torch.int64, device=dev)
    for m in range(M):
        for k in range(K):
            e = int(topk_idx[m, k])
            slot_map[m, k] = cursor[e]
            cursor[e] += 1
    return slot_map, block_start, counts
def reference(x, topk_idx, params=None, chunk=None, pad=True):
    p = params or {}
    K = int(topk_idx.shape[1]) if "K" not in p else int(p["K"])
    E = int(p.get("E") or (int(topk_idx.max()) + 1 if topk_idx.numel() else 1))
    align = int(p.get("align", 128))
    slot_map, block_start, counts = _slot_map(topk_idx, E, K, align, pad=pad)
    total = int(((((counts + align - 1) // align) * align) if pad else counts).sum())
    H = x.shape[1]
    permuted = torch.zeros(total, H, dtype=x.dtype, device=x.device)
    M = x.shape[0]
    for m in range(M):
        for k in range(K):
            permuted[int(slot_map[m, k])] = x[m]
    return permuted, slot_map.to(torch.int32)
def runner_kwargs(params):
    M, H, E, K, align = _dims(params)
    return {"M": M, "H": H, "E": E, "K": K, "align": align}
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