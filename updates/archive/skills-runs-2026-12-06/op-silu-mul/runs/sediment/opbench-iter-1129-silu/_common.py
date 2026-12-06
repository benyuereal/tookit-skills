#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-silu-mul 的 adapter。

    y = silu(x1) * x2        silu(v) = v * sigmoid(v)

生成时间：2026-11-25（op_bootstrap），reference 的数学已补齐。

## 变体

* `ref-heavy`        —— fp32 eager 参考，**只做正确性对照**，不用于性能对比
* `silu-single-pass` —— 单趟融合 Triton kernel（候选 fused-single-pass）

## 为什么 reference 不自动生成

参考实现是**正确性的唯一锚**。猜一个参考等于让整个门禁失去意义 ——
它会「通过」一个算错的实现，因为两边都错。
所以 bootstrap 留占位符 + 让门禁拦住，而不是写一个能跑但不可信的版本。
"""
import torch

VARIANTS = ("ref-heavy", "silu-single-pass")

INPUT_NAMES = ("x1", "x2",)

# 单趟融合 kernel 的块大小（元素数/CTA）与 warp 数。
# 33.5M 元素 / 4096 = 8192 个 CTA，64 CU 上约 128 波 —— 足够摊平尾部。
_BLOCK = 4096
_NUM_WARPS = 8


def build_inputs(params, seed=0, device=None):
    """构造输入。

    silu-mul 是逐元素算子，**输入分布不改变语义**（不像 softmax / quant 那样
    决定命中率或量化误差），所以这里可以真的生成，而不是留 stub。
    x2 用 randn 而非全 1：全 1 会让 `silu(x1)*x2 == silu(x1)`，
    等于把乘法那一路的访存从测量里抹掉。
    """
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
    """fp32 参考：y[i,j] = silu(x1[i,j]) * x2[i,j]

    三条纪律（与 op-gated-add 同一套）：
      * fp32 计算，**最后不转回 bf16** —— 参考是真值，转回去等于自己抬高容差；
      * 不 in-place 改输入 —— 否则基准和变体共享内存，测出来的差是脏的；
      * sigmoid 用 torch 的稳定实现，不手写 1/(1+exp(-x))（大负数会溢出）。
    """
    x1f = x1.to(torch.float32)
    x2f = x2.to(torch.float32)
    return (x1f * torch.sigmoid(x1f)) * x2f


def load_shape(arg=None):
    """读本卡 shapes.yaml。ab.py / loop.py 都靠它拿形状。

    bootstrap 以前不生成这个函数，新卡第一次 `loop.py run` 就报
    `module '_common' has no attribute 'load_shape'`（实测 2026-11-27）。
    """
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[3] / "scripts"))
    from opverify import parse_yaml

    p = _P(__file__).resolve().parent
    target = (p / str(arg)) if (arg and (p / str(arg)).is_file()) else (p / "shapes.yaml")
    data = parse_yaml(target.read_text(encoding="utf-8"))
    key = arg if arg in data else next(iter(data))
    node = dict(data[key])
    node.setdefault("_name", key)
    return node


def runner_kwargs(params):
    return dict(params)


# ---------------------------------------------------------------------------
# silu-single-pass —— 单趟融合（候选 fused-single-pass）
#
# 参考实现（eager、无融合）把 `(x1f * sigmoid(x1f)) * x2f` 拆成多个 kernel，
# 每个中间张量都是**fp32**（M*H*4 = 134.2 MB），各带一整趟写 + 一整趟读：
#   x1→fp32(写134) · sigmoid(读134写134) · x1f*sig(读268写134) · *x2f(读268写134)
# 加上 x2→fp32 那趟，往返量是 fused 版的好几倍。
#
# 本实现把整条链压进一个 kernel：读 x1 + 读 x2 → 写 y = 3 趟 = 201.3 MB，
# 中间值全程在寄存器里，sigmoid 用 fp32 算（bf16 算 sigmoid 会掉精度）。
# ---------------------------------------------------------------------------
def _triton_kernel():
    """惰性构造 jit kernel —— 没装 triton 时本卡其它变体照常能用。"""
    import triton
    import triton.language as tl

    @triton.jit
    def _silu_mul_kernel(x1_ptr, x2_ptr, y_ptr, n, BLOCK: tl.constexpr,
                         EVEN: tl.constexpr, I64: tl.constexpr):
        # 32 位下标是默认路径：33.5M 元素远放得下，int64 只白占寄存器 + 多吃
        # 几条地址指令。只有 n ≥ 2^31 才切 int64（那时不切会算错地址）。
        pid = tl.program_id(0)
        if I64:
            pid = pid.to(tl.int64)
        off = pid * BLOCK + tl.arange(0, BLOCK)
        if I64:
            off = off.to(tl.int64)
        if EVEN:
            a = tl.load(x1_ptr + off)
            b = tl.load(x2_ptr + off)
            y = (a.to(tl.float32) * tl.sigmoid(a.to(tl.float32))) * b.to(tl.float32)
            tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty))
        else:
            m = off < n
            a = tl.load(x1_ptr + off, mask=m, other=0.0)
            b = tl.load(x2_ptr + off, mask=m, other=0.0)
            y = (a.to(tl.float32) * tl.sigmoid(a.to(tl.float32))) * b.to(tl.float32)
            tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=m)

    return _silu_mul_kernel


_KERNEL = {}


def _single_pass_runner(x1, x2, **kw):
    """单趟融合：y = silu(x1) * x2。不读写输入以外的任何内存。"""
    import triton

    if x1.shape != x2.shape:
        raise ValueError("x1/x2 形状必须一致：%s vs %s" % (tuple(x1.shape),
                                                          tuple(x2.shape)))
    x1 = x1.contiguous()
    x2 = x2.contiguous()
    y = torch.empty_like(x1)
    n = x1.numel()
    if n == 0:
        return y

    if "k" not in _KERNEL:
        _KERNEL["k"] = _triton_kernel()
    kernel = _KERNEL["k"]

    block = int(kw.get("block", _BLOCK))
    # 整除时走无 mask 分支：逐元素算子省掉 mask 的谓词开销
    # （s0 是 8192*4096=33.5M 元素，正好被 BLOCK 整除，mask 版会白算一遍比较
    #  + 谓词化 load/store）。非整除形状自动落回带 mask 的分支。
    even = (n % block == 0)
    grid = (triton.cdiv(n, block),)
    kernel[grid](x1, x2, y, n, BLOCK=block, EVEN=even, I64=(n >= 2 ** 31),
                 num_warps=int(kw.get("num_warps", _NUM_WARPS)))
    return y


def get_runner(name, **kwargs):
    if name not in VARIANTS:
        raise ValueError("未知变体 %r（可选 %s）" % (name, " / ".join(VARIANTS)))
    if name == "ref-heavy":
        return lambda *a, **kw: reference(*a, params=kw)
    if name == "silu-single-pass":
        return _single_pass_runner
    raise RuntimeError("变体 %r 的 adapter 尚未实现" % name)
