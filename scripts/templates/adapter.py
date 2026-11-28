#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成变体 `{{name}}` —— 由 scripts/forge_step.py 产出，不是手写代码。

模板：{{template}}
参数：{{params}}
来源：{{hip}}

**这个文件是产物**（在 runs/forged/ 下，git 忽略）。
它的成败由 loop.py 的六道门判定，不由写它的人自评。
"""
import ctypes
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SO = HERE / "_kernels" / "{{soname}}"
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(SO))
        lib.{{entry}}.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float]
        lib.{{entry}}.restype = None
        _LIB = lib
    return _LIB


WRITE_RO = {{write_ro}}


def run(x, residual, weight, **kw):
    M, H = x.shape
    want = {{threads}} * 8 * {{vec}}
    if H != want:
        raise ValueError(
            "变体 {{name}} 是按 H=%d 编译的（THREADS*8*VEC），收到 H=%d。"
            "换形状必须重新生成——不提供运行期兜底，兜底会算错。" % (want, H))
    y = torch.empty_like(x)
    ro = torch.empty_like(residual)
    # **C 层参数顺序固定**：fused_rms_k(x, r, w, y, ro, M, H, eps)，语义是
    # 「先 (x+r) 再乘 w」。所以这里必须按语义映射，不能按位置透传 ——
    # 实测踩过：卡的输入顺序是 (x, residual, weight)，直接透传会让
    # w 收到 residual，grid 算错直接 VMFault。
    _lib().{{entry}}(x.data_ptr(), residual.data_ptr(), weight.data_ptr(),
                   y.data_ptr(), ro.data_ptr(), M, H,
                   float(kw.get("eps", 1e-6)))
    # **输出份数必须与卡声明一致**。多返回一份等于多写 25% 流量，
    # 拿它比少写一份的实现就是「比两件不同的活」（本仓踩过两次）。
    return (y, ro) if WRITE_RO else y
