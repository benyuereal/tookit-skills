#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-gemm-fp8 卡的 adapter：输入构造 / fp32 参考 / 变体注册表。

契约见 scripts/opcheck.py 的 docstring。

诚实性约定：
  - 没有可用后端时 get_runner() **抛异常**，不返回假实现。
  - reference() 用 fp32 稠密 matmul（torch.mm），是任何变体都能比的 oracle。
  - **不使用 torch._scaled_mm 作为参考**——它本身就是被测对象之一。

inputs 位置参数顺序：(A, B) → out[M, N]
"""
import torch

VARIANTS = ("tilelang", "tilelang-rs", "aiter", "hand-hip",
            "tilelang-preshuffle", "hbird-gemm", "lightop-channelwise-kme",
            "deepgemm")

INPUT_NAMES = ("A", "B")


def _dims(params):
    return int(params["M"]), int(params["N"]), int(params["K"])


def load_shape(arg):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
    from opverify import parse_yaml
    p = Path(__file__).resolve().parent
    if arg and (p / str(arg)).is_file():
        p = p / str(arg)
    else:
        p = p / "shapes.yaml"
    data = parse_yaml(p.read_text(encoding="utf-8"))
    key = arg if arg in data else next(iter(data))
    node = dict(data[key])
    node["_name"] = key
    return node


def build_inputs(params, seed=0, device=None):
    """构造 fp8 GEMM 输入。返回 (A, B, meta)。

    重量级 fp8 模拟：按 e4m3 量化再反量化回 bf16，与真实 kernel 吃到的数值一致。
    标度用 per-tensor。
    """
    M, N, K = _dims(params)
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    A = torch.randn(M, K, generator=g, dtype=torch.float32) * 0.1
    B = torch.randn(K, N, generator=g, dtype=torch.float32) * 0.1

    def _fp8_sim(t):
        amax = t.abs().max().clamp_min(1e-8)
        scale = amax / 448.0
        return ((t / scale).clamp(-448, 448).round() * scale).to(torch.bfloat16)

    meta = {"M": M, "N": N, "K": K, "shape": params.get("_name", "")}
    return _fp8_sim(A).to(dev), _fp8_sim(B).to(dev), meta


def reference(A, B, params=None, chunk=None):
    """fp32 稠密参考。

    **刻意用 torch.mm 而不是 _scaled_mm**：后者是被测对象之一，
    拿它当 oracle 会掩盖它的误差。
    """
    return (A.float() @ B.float()).to(torch.float32)


def runner_kwargs(params):
    M, N, K = _dims(params)
    return {"M": M, "N": N, "K": K}


_TL_PS = {}


def _tilelang_preshuffle_runner(A, B, **kw):
    """TileLang AMD MatrixCorePreshuffle 的 fp8 GEMM（kernels/ 里的实现）。

    签名：`build(M, N, K)` → JIT kernel，调用是 `kern(A[M,K], Bt[N,K]) -> C[M,N] bf16`。
    注意 B 要 **[N, K]** —— 本卡 build_inputs 给的是 [K, N]，转置按 data_ptr 缓存。
    """
    import importlib.util
    from pathlib import Path as _P

    mod = _TL_PS.get("mod")
    if mod is None:
        src = _P(__file__).resolve().parent / "kernels" / "gemm_fp8_tilelang_preshuffle.py"
        spec = importlib.util.spec_from_file_location("_gemm_ps_kern", str(src))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TL_PS["mod"] = mod

    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[1])
    kern = _TL_PS.get((M, N, K))
    if kern is None:
        kern = _TL_PS[(M, N, K)] = mod.build(M, N, K)

    A8 = A if A.dtype == torch.float8_e4m3fn else A.to(torch.float8_e4m3fn)
    B8 = B if B.dtype == torch.float8_e4m3fn else B.to(torch.float8_e4m3fn)
    BT = _bt_cache(_TL_PS, B8)
    return kern(A8, BT)




def _bt_cache(store, src):
    """按「源张量对象 + 形状」缓存 B 的转置副本。

    **不能只用 data_ptr**：前一个形状的 B 被释放后，分配器会把同一地址交给
    下一个形状的 B，于是转置副本是旧数据的（2026-12-01 实测：decode-m32 之后
    再跑 prefill-8k，preshuffle 的 cos 掉到 4e-5，而单独跑又正常）。
    用 weakref 绑住源对象：它一被回收，缓存就失效。
    """
    import weakref
    key = (id(src), tuple(src.shape), src.dtype)
    hit = store.get(key)
    if hit is not None:
        ref, out = hit
        if ref() is src:
            return out
    out = src.to(torch.float8_e4m3fn).t().contiguous()
    store[key] = (weakref.ref(src), out)
    return out



def _lightop_kme_runner(A, B, **kw):
    """lightop 的 hipBLASLt channelwise w8a8 GEMM（`_kme` 后缀必需）。

    实测契约（2026-12-01）：A[M,K] e4m3、B 必须 **[N,K]**、C 返回 bf16；
    scale_a/scale_b 要**列向量** [M,1]/[N,1] fp32（传 [M] 会广播错维度）；
    没有 `_kme` 的那条报 ValueError: Unsupported input dtype。
    """
    from lightop.gemm_ops import native as _N
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[1])
    A8 = A if A.dtype == torch.float8_e4m3fn else A.to(torch.float8_e4m3fn)
    BT = _bt_cache(_LO_KME, B)
    nk = (M, N, K)
    st = _LO_KME.get(nk)
    if st is None:
        st = _LO_KME[nk] = {
            "sa": torch.ones(M, 1, dtype=torch.float32, device=A.device),
            "sb": torch.ones(N, 1, dtype=torch.float32, device=A.device),
        }
    ok, out = _N.hipblaslt_w8a8_channelwise_gemm_kme(
        A8, BT, st["sa"], st["sb"], M, N, K, "NT", torch.bfloat16)
    if not ok:
        raise RuntimeError("lightop channelwise_kme 返回 ok=False（%dx%dx%d）" % (M, N, K))
    return out



_LO_KME = {}

_DG = {}
_DG_BT = {}
_SMM = {}
_SMM_BT = {}


def _deepgemm_runner(A, B, **kw):
    """DeepGEMM 的 gfx938 fp8_e4m3 NT GEMM（`deepgemm.fp8_gemm`）。

    实测本机 2026-12-01：4096³ 0.266 ms = 517 TF、8192x4096x4096 0.525 ms = 524 TF，
    对 fp32 参考 max_abs=7.8e-3、cos=1.0、5 次重复逐位一致。

    API 契约：a=(A[M,K], scale_a[M] f32)、b=(B[N,K], scale_b[N] f32)、d[M,N] bf16。
    题面无 scale ⇒ 传全 1 向量（乘 1 精确）。B 必须 [N,K]：本卡 build_inputs 给
    [K,N]，转置按源张量缓存（入口布局是硬要求，不该每轮重付）。
    输出缓冲按形状预分配并复用 —— caliber 写 alloc=False（kernel-only）。
    """
    import deepgemm
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[1])
    A8 = A if A.dtype == torch.float8_e4m3fn else A.to(torch.float8_e4m3fn)
    BT = _bt_cache(_DG_BT, B)
    key = (M, N, K)
    st = _DG.get(key)
    if st is None:
        dev = A.device
        st = _DG[key] = {
            "sa": torch.ones(M, dtype=torch.float32, device=dev),
            "sb": torch.ones(N, dtype=torch.float32, device=dev),
            "d": torch.empty((M, N), dtype=torch.bfloat16, device=dev),
        }
    deepgemm.fp8_gemm((A8, st["sa"]), (BT, st["sb"]), st["d"])
    return st["d"]


_HB = {}
_HB_REPO = "/workspace/hbird-gemm"
_HB_SO = _HB_REPO + "/tune/ship.so"


def _hbird_mod():
    """按路径加载 hbird-gemm 的 python 前端（仓库不在 sys.path 上）。"""
    import importlib.util
    m = _HB.get("mod")
    if m is None:
        src = _HB_REPO + "/plugins/hbird_ops.py"
        import sys as _sys
        spec = importlib.util.spec_from_file_location("_hbird_ops", src)
        m = importlib.util.module_from_spec(spec)
        # dataclasses 在 exec 时要能在 sys.modules 里找到本模块（否则 __dict__ None）
        _sys.modules["_hbird_ops"] = m
        spec.loader.exec_module(m)
        m.load_library(_HB_SO)
        _HB["mod"] = m
    return m


def _hbird_runner(A, B, **kw):
    """hbird-gemm 的 fp8 GEMM（我们自己的最强实现，作 competitor 基线）。

    契约（plugins/hbird_ops.py::_check_operands）：A[M,K] e4m3、B**[N,K]** e4m3、
    C[M,N] bf16，scale_a[M]/scale_b[N] fp32。本卡 build_inputs 给的是 B[K,N]，
    转置按 data_ptr 缓存（布局是入口的硬要求，不该每轮重付）。
    """
    m = _hbird_mod()
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[1])
    A8 = A if A.dtype == torch.float8_e4m3fn else A.to(torch.float8_e4m3fn)
    BT = _bt_cache(_HB, B)
    nk = (M, N, K)
    st = _HB.get(nk)
    if st is None:
        ws = m.prepare(M, N, K)
        st = _HB[nk] = {
            "C": torch.empty((M, N), dtype=torch.bfloat16, device=A.device),
            "sa": torch.ones(M, dtype=torch.float32, device=A.device),
            "sb": torch.ones(N, dtype=torch.float32, device=A.device),
            "ws": ws,
        }
    m.launch(A8, BT, st["C"], st["sa"], st["sb"],
             st["ws"].wsA, st["ws"].wsB, st["ws"].wsP, M, N, K, 0)
    return st["C"]



_AITER_BT = {}


def _aiter_runner(A, B, **kw):
    """aiter 的 gfx938 opus fp8 GEMM。

    实测 2026-11-23：aiter fp8 47.8 TF vs aiter bf16 24.6 TF（同库同形状）⇒ 1.94x。
    **这条比值证明是原生 fp8 MMA，不是 dequant 回退** —— 若走回退两边都跑 bf16 MMA，
    比值应 ≈1.0。判「是否原生 fp8」必须同库同形状对照，跨库比会得出错误结论。
    """
    import aiter
    # build_inputs 的 _fp8_sim 已做量化模拟但保持 bf16 dtype。真 fp8 kernel 需要
    # float8_e4m3fn：直接用 .to() 转换（数值上等价于再做一次 fp8 舍入，误差 <1 ulp）。
    A8 = A if A.dtype == torch.float8_e4m3fn else A.to(torch.float8_e4m3fn)
    B8 = B if B.dtype == torch.float8_e4m3fn else B.to(torch.float8_e4m3fn)
    # **aiter 的 opus 算的是 A @ B.T**（docstring 原文），B 必须是 [N, K]。
    # 本卡的 build_inputs 给的是 [K, N] —— 直接传进去等于算了 A @ B：
    # 2026-12-01 实测 cos 与 fp32 参考只有 0.001（等于算错），换 B.T 后 0.9993。
    # 转置按 data_ptr 缓存：布局是厂商 API 的硬要求，不该每次调用都付一遍；
    # 预热一次后每轮只是读同一块内存（与 preshuffle 的编译期布局同一性质）。
    BT = _bt_cache(_AITER_BT, B8)
    out = aiter.gemm_a8w8_opus(A8, BT)
    return out.to(torch.bfloat16) if out.dtype != torch.bfloat16 else out


_HIP_LIB = {}


def _hand_hip_runner(A, B, **kw):
    """手写 HIP fp8 GEMM。**当前是朴素 tiled 实现，不是优化版。**

    存在的理由：另外三个变体（tilelang / tilelang-rs / hand-hip 本身）
    的 adapter 都是空的，只有 aiter 能跑，凑不成 A/B 对比，
    导致 B（对比）和 R（轮次）两项无法推进。

    先有一个能跑、能对数的实现，才能谈优化。当前这个必然比 aiter 慢，
    这是预期的 —— 它的价值是给出「朴素实现到厂商库差多少」这个基线。
    """
    import ctypes
    from pathlib import Path
    k = Path(__file__).resolve().parent / "kernels"
    so = k / "gemm_fp8.so"
    if not so.is_file():
        raise RuntimeError(
            "缺 %s —— 先编译：cd %s && hipcc -O3 --offload-arch=gfx938 "
            "-fPIC -shared -o gemm_fp8.so gemm_fp8.hip" % (so, k))
    if "lib" not in _HIP_LIB:
        lib = ctypes.CDLL(str(so))
        fn = lib.gemm_fp8_launch
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
        fn.restype = None
        _HIP_LIB["lib"] = fn
    fn = _HIP_LIB["lib"]

    M, K = A.shape
    N = B.shape[1]
    # kernel 吃 uint8 承载的 fp8、吐 float
    A8 = A.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    B8 = B.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    C = torch.empty((M, N), dtype=torch.float32, device=A.device)
    fn(A8.data_ptr(), B8.data_ptr(), C.data_ptr(), M, N, K)
    return C


def get_runner(name, tilelang_root=None, **kwargs):
    if name not in VARIANTS:
        raise ValueError("未知变体 %r（可选 %s）" % (name, " / ".join(VARIANTS)))
    if name == "aiter":
        return _aiter_runner
    if name == "hand-hip":
        return _hand_hip_runner
    if name == "tilelang-preshuffle":
        return _tilelang_preshuffle_runner
    if name == "hbird-gemm":
        return _hbird_runner
    if name == "lightop-channelwise-kme":
        return _lightop_kme_runner
    if name == "deepgemm":
        return _deepgemm_runner
    raise RuntimeError(
        "变体 %r 的 adapter 尚未实现（**注意：aiter 实际已安装**，此前「需先安装」的措辞是错的）。原措辞：需先安装 TileLang(hcu) / aiter 的 FP8 GEMM 后端"
        "（见 variants.yaml 的 source 字段）。adapter 已就绪，缺的是后端——"
        "不要用假实现绕过。" % name)


def _clone_out(out):
    """保留全部输出，不只第一个（2026-11-23：tuple 输出曾被静默丢弃）。"""
    if torch.is_tensor(out):
        return out.clone()
    if isinstance(out, (tuple, list)):
        return type(out)(_clone_out(x) for x in out)
    return out


def run_isolated(fn, *inp):
    """可信调用：输入副本 + 输出毒化。"""
    copies = [t.clone() if torch.is_tensor(t) else t for t in inp]
    out = fn(*copies)
    poisoned = []
    if torch.is_tensor(out):
        out = out.clone()
    for name, before, after in zip(INPUT_NAMES, inp, copies):
        if torch.is_tensor(before) and torch.is_tensor(after):
            if not torch.equal(before, after):
                poisoned.append(name)
    return out, poisoned


def compare(a, b):
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    denom = af.norm() * bf.norm()
    cos = float((af.flatten() @ bf.flatten()) / denom) if denom > 0 else 1.0
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "cosine": cos}
