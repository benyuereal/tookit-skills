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
VARIANTS = ("lightop-4stage", "aiter-moe", "triton-shared", "tilelang")
INPUT_NAMES = ("x", "w1", "w2", "topk_ids", "gates")
def _dims(params):
    return (int(params["M"]), int(params["H"]), int(params["I"]),
            int(params["E"]), int(params["K"]))
def load_shape(arg=None):
    """本卡 shapes.yaml 的档位（实现见 `skills/_shared/cardkit.py`：原来 17 份拷贝）。"""
    return load_shape_for(__file__, arg)
def build_inputs(params, seed=0, device=None):
    """构造一份可复现的 MoE W8A8 输入。返回 (inp..., meta)。"""
    M, H, I, E, K = _dims(params)
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(M, H, generator=g, dtype=torch.float32)
    w1 = torch.randn(E, 2 * I, H, generator=g, dtype=torch.float32) * 0.02
    w2 = torch.randn(E, H, I, generator=g, dtype=torch.float32) * 0.02
    def _fp8_sim(t):
        amax = t.abs().max().clamp_min(1e-8)
        scale = amax / 448.0
        return ((t / scale).clamp(-448, 448).round() * scale).to(torch.bfloat16)
    logits = torch.randn(M, E, generator=g)
    topk_ids = logits.topk(K, dim=-1).indices.to(torch.int32)
    gates = torch.softmax(logits.gather(1, topk_ids.long()), dim=-1).to(torch.float32)
    inp = (x.to(torch.bfloat16).to(dev), _fp8_sim(w1).to(dev), _fp8_sim(w2).to(dev),
           topk_ids.to(dev), gates.to(dev))
    meta = {"M": M, "H": H, "I": I, "E": E, "K": K,
            "shape": params.get("_name", "")}
    return inp + (meta,)
def reference(x, w1, w2, topk_ids, gates, params=None, chunk=None):
    xf, w1f, w2f = x.float(), w1.float(), w2.float()
    M, H = xf.shape
    K = topk_ids.shape[1]
    out = torch.zeros(M, H, dtype=torch.float32, device=xf.device)
    for k in range(K):
        for m in range(M):
            e = int(topk_ids[m, k])
            g = float(gates[m, k])
            gate_up = w1f[e] @ xf[m]
            half = gate_up.shape[0] // 2
            act = torch.nn.functional.silu(gate_up[:half]) * gate_up[half:]
            out[m] += g * (w2f[e] @ act)
    return out
def runner_kwargs(params):
    """传给 get_runner 的形状参数。"""
    M, H, I, E, K = _dims(params)
    return {"M": M, "H": H, "I": I, "E": E, "K": K}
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