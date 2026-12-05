#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-moe-layer-l1 的 adapter：lightop 原生链 + 可调 config 的变体。

## 为什么这么写

这张卡是我们自己（不是臂）在跑的对照：先用引擎把 **lightop 自己的旋钮**扫到顶，
再决定要不要往 skill 卡里写别的结构。所以变体全部围绕「同一条链、不同配置」，
一次只动一个旋钮，别的都不许变：

    lightop-1000-128   基线配置（asm kernel，align block 128）
    lightop-577-64     同链路，MODE/BLOCK 换档（必须配套：577→64）
    lightop-568-32     同上（568→32）
    lightop-500-16     lightop 调优表未命中时的回落档（D 臂用的就是它）
    lightop-persist    1000/128 + buffer 常驻（去掉每次调用的分配）
    fused-gate         1000/128 + Triton 单 kernel gate（替掉 torch 的 5 个派发）

## align 必须用安全写法（踩过的坑）

`lightop.moe_align_block_size` 的便利封装用 `torch.empty` 分配 sorted_ids，
初始化被注释掉（`moe_align_sum.py`）；kernel 只写到 npp，block 对齐出来的尾巴
没写。grouped GEMM 按 `ceil(max_pad/BS)` 个 block 全量迭代，会读到尾巴上的野值。
首次分配是新页（全 0）时不崩，遇上缓存分配器复用脏块就 VM fault。
所以这里**直接调底层 op 并预填**：sorted_ids=numel（非法 token 标记）、
expert_ids=-1（跳过的 block）。
"""
import torch
import os

import lightop
from lightop import op as _op
from lightop import fuse_silu_and_mul, moe_sum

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


# ------------------------------------------------------------------ inputs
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


# --------------------------------------------------------------- reference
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


# -------------------------------------------------------- lightop pipeline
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
        # 安全写法：预填过，且 buffer 长度按 block 圆整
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


# ------------------------------------------------------------------ runner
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
    """读本卡 shapes.yaml。ab.py / loop.py 都靠它拿形状。"""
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
    key = arg if arg in data else next(iter(data))
    node = dict(data[key])
    node.setdefault("_name", key)
    return node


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
