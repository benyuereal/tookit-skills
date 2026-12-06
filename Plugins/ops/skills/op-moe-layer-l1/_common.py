import torch
import os

import lightop
from lightop import op as _op
from lightop import fuse_silu_and_mul, moe_sum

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
INPUT_NAMES = ("x", "gate_w", "w1", "w3", "w2")
TOP_K = 2
VARIANTS = (
    "impl-kpack",
    "lightop-moe-chain",
    "impl-hip-native",
    "impl-hip",
    "impl-fastmath",
    "impl-q",
    "ref-heavy",
    "impl-a",
    "lightop-1000-128",
    "lightop-577-64",
    "lightop-568-32",
    "lightop-500-16",
    "lightop-persist",
    "fused-gate",
)
def build_inputs(params, seed=0, device=None):
    p = dict(params or {})
    M, H, I, E = int(p["M"]), int(p["H"]), int(p["I"]), int(p["E"])
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    def rnd(shape, scale):
        return (torch.randn(*shape, device=dev) * scale).to(torch.bfloat16)
    return [
        rnd((M, H), 1.0),
        rnd((E, H), 0.02),
        rnd((E, I, H), 0.05),
        rnd((E, I, H), 0.05),
        rnd((E, H, I), 0.05),
    ]
def reference(x, gate_w, w1, w3, w2, params=None):
    """fp32 参考：逐专家 + fp32 累加，输出 bf16。"""
    import torch.nn.functional as F
    E = gate_w.shape[0]
    xf = x.float()
    p = torch.softmax(xf @ gate_w.float().t(), dim=-1)
    w, idx = torch.topk(p, TOP_K, dim=-1)
    y = torch.zeros_like(xf)
    for e in range(E):
        sel = idx == e
        rows = sel.any(dim=1)
        if not bool(rows.any()):
            continue
        xe = xf[rows]
        h = F.silu(xe @ w1[e].float().t()) * (xe @ w3[e].float().t())
        coef = (w * sel.float()).sum(dim=1)[rows].unsqueeze(1)
        y[rows] += coef * (h @ w2[e].float().t())
    return y.to(torch.bfloat16)
class LightopMoE:
    """同一条 lightop 链，config / buffer 策略 / gate 实现可换。"""
    def __init__(self, params, mode=1000, block_m=128, persist=False,
                 fused_gate=False):
        p = dict(params or {})
        self.H = int(p["H"])
        self.I = int(p["I"])
        self.E = int(p["E"])
        self.mode = int(mode)
        self.block_m = int(block_m)
        self.persist = bool(persist)
        self.fused_gate = bool(fused_gate)
        self._bufs = {}
        self._w13 = None
    def _cfg(self):
        return {"MODE": self.mode, "BLOCK_SIZE_M": self.block_m, "DELTA": 1}
    def _buffers(self, x, M):
        key = (M, x.dtype)
        if self.persist:
            got = self._bufs.get(key)
            if got is not None:
                return got
        bs = self.block_m
        nslot = M * TOP_K
        max_pad = (nslot + self.E * (bs - 1) + bs - 1) // bs * bs
        bufs = {
            "ids": torch.empty((M, TOP_K), dtype=torch.int32, device=x.device),
            "wts": torch.empty((M, TOP_K), dtype=torch.float32, device=x.device),
            "st": torch.full((max_pad,), nslot, dtype=torch.int32, device=x.device),
            "et": torch.full((max_pad // bs,), -1, dtype=torch.int32, device=x.device),
            "npp": torch.zeros((1,), dtype=torch.int32, device=x.device),
            "o1": torch.empty((nslot, 2 * self.I), dtype=x.dtype, device=x.device),
            "act": torch.empty((nslot, self.I), dtype=x.dtype, device=x.device),
            "o2": torch.empty((nslot, self.H), dtype=x.dtype, device=x.device),
            "y": torch.empty((M, self.H), dtype=x.dtype, device=x.device),
        }
        if self.persist:
            self._bufs[key] = bufs
        return bufs
    def _gate(self, x, gate_w, bufs):
        if self.fused_gate:
            _fused_gate(x, gate_w, bufs["ids"], bufs["wts"], TOP_K)
            return
        p = torch.softmax(x.float() @ gate_w.float().t(), dim=-1)
        w, idx = torch.topk(p, TOP_K, dim=-1)
        bufs["wts"].copy_(w)
        bufs["ids"].copy_(idx.to(torch.int32))
    def _weights(self, w1, w3):
        key = (w1.data_ptr(), w3.data_ptr())
        if self._w13 is None or self._w13[0] != key:
            self._w13 = (key, torch.cat([w1, w3], dim=1).contiguous())
        return self._w13[1]
    def __call__(self, x, gate_w, w1, w3, w2):
        M = x.shape[0]
        bufs = self._buffers(x, M)
        self._gate(x, gate_w, bufs)
        _op.moe_align_block_size(bufs["ids"], self.E, self.block_m,
                                 bufs["st"], bufs["et"], bufs["npp"])
        cfg = self._cfg()
        lightop.moe_gemm_w16a16(x, self._weights(w1, w3), bufs["o1"], None,
                                bufs["st"], bufs["et"], bufs["npp"], TOP_K, cfg)
        fuse_silu_and_mul(bufs["o1"], bufs["act"])
        lightop.moe_gemm_w16a16(bufs["act"], w2, bufs["o2"],
                                bufs["wts"].reshape(-1),
                                bufs["st"], bufs["et"], bufs["npp"], 1, cfg)
        moe_sum(bufs["o2"].view(M, TOP_K, self.H), bufs["y"],
                None, None, None, 1.0, M)
        return bufs["y"]
def _fused_gate(x, gate_w, ids_out, wts_out, topk):
    """单 kernel：logits + softmax + top-k（原始概率，不归一化）。"""
    import triton
    import triton.language as tl
    M, H = x.shape
    E = gate_w.shape[0]
    @triton.jit
    def _k(x_ptr, gw_ptr, ids_ptr, wts_ptr,
           H: tl.constexpr, E: tl.constexpr, K: tl.constexpr,
           BLOCK_H: tl.constexpr, BLOCK_E: tl.constexpr):
        row = tl.program_id(0)
        offs_h = tl.arange(0, BLOCK_H)
        offs_e = tl.arange(0, BLOCK_E)
        xr = tl.load(x_ptr + row * H + offs_h,
                     mask=offs_h < H, other=0.0).to(tl.float32)
        gw = tl.load(gw_ptr + offs_e[:, None] * H + offs_h[None, :],
                     mask=(offs_e[:, None] < E) & (offs_h[None, :] < H),
                     other=0.0).to(tl.float32)
        logits = tl.sum(gw * xr[None, :], axis=1)
        logits = tl.where(offs_e < E, logits, -float("inf"))
        mx = tl.max(logits, 0)
        ex = tl.exp(logits - mx)
        p = ex / tl.sum(ex, 0)
        for k in range(K):
            v = tl.max(p, 0)
            e_idx = tl.min(tl.where(p == v, offs_e, E), 0)
            p = tl.where(offs_e == e_idx, -1.0, p)
            tl.store(ids_ptr + row * K + k, e_idx)
            tl.store(wts_ptr + row * K + k, v)
    _k[(M,)](x, gate_w, ids_out, wts_out, H, E, topk,
             triton.next_power_of_2(H), triton.next_power_of_2(E),
             num_warps=4)
def runner_kwargs(params):
    return dict(params)
def get_runner(name, **kwargs):
    if name not in VARIANTS:
        raise ValueError("未知变体 %r（可选 %s）" % (name, " / ".join(VARIANTS)))
    p = dict(kwargs or {})
    if name == "impl-kpack":
        return _load_impl_kpack()
    if name == "lightop-moe-chain":
        return _load_lightop_moe_chain()
    if name == "impl-hip-native":
        return _load_impl_hip_native()
    if name == "impl-hip":
        return _load_impl_hip()
    if name == "impl-fastmath":
        return _load_impl_fastmath()
    if name == "impl-q":
        return _load_impl_q()
    if name == "ref-heavy":
        return lambda *a, **kw: reference(*a, params=p)
    if name == "impl-a":
        return _load_impl_a()
    if name == "lightop-1000-128":
        impl = LightopMoE(p, mode=1000, block_m=128)
    elif name == "lightop-577-64":
        impl = LightopMoE(p, mode=577, block_m=64)
    elif name == "lightop-568-32":
        impl = LightopMoE(p, mode=568, block_m=32)
    elif name == "lightop-500-16":
        impl = LightopMoE(p, mode=500, block_m=16)
    elif name == "lightop-persist":
        impl = LightopMoE(p, mode=1000, block_m=128, persist=True)
    elif name == "fused-gate":
        impl = LightopMoE(p, mode=1000, block_m=128, persist=True,
                          fused_gate=True)
    else:
        raise RuntimeError("变体 %r 的 adapter 尚未实现" % name)
    return lambda *a, **kw: impl(*a)
def load_shape(arg=None):
    """本卡 shapes.yaml 的档位（实现见 `skills/_shared/cardkit.py`：原来 17 份拷贝）。"""
    return load_shape_for(__file__, arg)
def load_shapes(arg=None):
    import sys as _sys
    from pathlib import Path as _P
    _root = next((q for q in _P(__file__).resolve().parents
                  if os.path.isfile(os.path.join(str(q), "scripts", "opverify.py"))),
                 _P(__file__).resolve().parents[4])
    _sys.path.insert(0, str(_root / "scripts"))
    from opverify import parse_yaml
    p = _P(__file__).resolve().parent
    target = (p / str(arg)) if (arg and (p / str(arg)).is_file()) else (p / "shapes.yaml")
    data = parse_yaml(target.read_text(encoding="utf-8"))
    out = []
    for k, v in data.items():
        node = dict(v)
        node.setdefault("_name", k)
        out.append(node)
    return out
def _load_impl_a():
    """加载 baselines/impl.py（A 臂交付的实现，仅用于验管道是否通）。"""
    import importlib.util as _ilu
    import sys as _s
    from pathlib import Path as _P
    base = _P(__file__).resolve().parent / "baselines"
    if str(base) not in _s.path:
        _s.path.insert(0, str(base))          # impl.py 里有 `import kernels`
    spec = _ilu.spec_from_file_location("_impl_a", base / "impl.py")
    m = _ilu.module_from_spec(spec)
    _s.modules["_impl_a"] = m
    spec.loader.exec_module(m)
    return lambda *a, **kw: m.moe_layer(*a)
def _load_impl_hip():
    """冠军变体 impl-hip：由 persist 从 attempt 源码持久化（baselines/impl-hip.py）。"""
    import importlib.util as _ilu
    import sys as _s
    from pathlib import Path as _P
    base = _P(__file__).resolve().parent / "baselines"
    if str(base) not in _s.path:
        _s.path.insert(0, str(base))      # 实现可能依赖同目录的 kernels.py
    spec = _ilu.spec_from_file_location("_impl_hip", base / "impl-hip.py")
    m = _ilu.module_from_spec(spec)
    _s.modules["_impl_hip"] = m
    spec.loader.exec_module(m)
    return lambda *a, **kw: m.moe_layer(*a)
def _load_impl_fastmath():
    """impl-fastmath：impl-hip + SwiGLU 分母走 inline v_rcp_f32（ISA 依据见该文件头）。"""
    import importlib.util as _ilu
    import sys as _s
    from pathlib import Path as _P
    base = _P(__file__).resolve().parent / "baselines"
    if str(base) not in _s.path:
        _s.path.insert(0, str(base))
    spec = _ilu.spec_from_file_location("_impl_fastmath", base / "impl-fastmath.py")
    m = _ilu.module_from_spec(spec)
    _s.modules["_impl_fastmath"] = m
    spec.loader.exec_module(m)
    return lambda *a, **kw: m.moe_layer(*a)
def _load_impl_q():
    """冠军前身变体 impl-q：由 persist 从 attempt 源码持久化（baselines/impl-q.py）。"""
    import importlib.util as _ilu
    import sys as _s
    from pathlib import Path as _P
    base = _P(__file__).resolve().parent / "baselines"
    if str(base) not in _s.path:
        _s.path.insert(0, str(base))
    spec = _ilu.spec_from_file_location("_impl_q", base / "impl-q.py")
    m = _ilu.module_from_spec(spec)
    _s.modules["_impl_q"] = m
    spec.loader.exec_module(m)
    return lambda *a, **kw: m.moe_layer(*a)
def _load_impl_kpack():
    """冠军变体 impl-kpack：由 persist 从 attempt 源码持久化（baselines/impl-kpack.py）。"""
    import importlib.util as _ilu
    import sys as _s
    from pathlib import Path as _P
    base = _P(__file__).resolve().parent / "baselines"
    if str(base) not in _s.path:
        _s.path.insert(0, str(base))      # 实现可能依赖同目录的 kernels.py
    spec = _ilu.spec_from_file_location("_impl_kpack", base / "impl-kpack.py")
    m = _ilu.module_from_spec(spec)
    _s.modules["_impl_kpack"] = m
    spec.loader.exec_module(m)
    return lambda *a, **kw: m.moe_layer(*a)
def _load_impl_hip_native():
    """impl-hip-native：HIP 原生实现（kernels/libmoe_ops.so，ctypes）。"""
    import importlib.util as _ilu
    import sys as _s
    from pathlib import Path as _P
    base = _P(__file__).resolve().parent / "baselines"
    if str(base) not in _s.path:
        _s.path.insert(0, str(base))
    spec = _ilu.spec_from_file_location("_impl_hip_native",
                                        base / "impl-hip-native.py")
    m = _ilu.module_from_spec(spec)
    _s.modules["_impl_hip_native"] = m
    spec.loader.exec_module(m)
    return lambda *a, **kw: m.moe_layer(*a)
def _load_lightop_moe_chain():
    """lightop-moe-chain：P0 换库适配器（baselines/impl_p0_lightop_moe_chain.py）。"""
    import importlib.util as _ilu
    import sys as _s
    from pathlib import Path as _P
    base = _P(__file__).resolve().parent / "baselines"
    if str(base) not in _s.path:
        _s.path.insert(0, str(base))
    spec = _ilu.spec_from_file_location("_p0_lightop_moe_chain",
                                        base / "impl_p0_lightop_moe_chain.py")
    m = _ilu.module_from_spec(spec)
    _s.modules["_p0_lightop_moe_chain"] = m
    spec.loader.exec_module(m)
    return lambda *a, **kw: m.moe_layer(*a)



def run_isolated(fn, *inp):
    """可信调用（输入副本 + 输出 clone + 原地改写检测）；实现在 `_shared/cardkit.py`。"""
    return _run_isolated_impl(fn, inp, INPUT_NAMES)