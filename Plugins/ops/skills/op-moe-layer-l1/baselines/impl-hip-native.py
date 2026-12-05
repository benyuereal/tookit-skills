"""impl-hip-native: **HIP 原生**实现入口（ctypes 加载 kernels/libmoe_ops.so）。

业主 2026-12-05 指示：简单调优（融合/旋钮）之后**必须强制 HIP**，
这样才能针对 ISA/PMC 数据优化 kernel。本文件是「已接好的链路」：
agent 只需在 `kernels/moe_ops.cpp` 里实现 `moe_forward()` 并 `bash kernels/build.sh`，
本变体就可以被引擎 run/测/判 —— 不需要再自己接 ctypes / 注册变体。

## 契约（与 kernels/moe_ops.cpp 一致）

    int moe_forward(const void* x, const void* gate_w,
                    const void* w1, const void* w3, const void* w2,
                    void* y, int M, int H, int I, hipStream_t stream)
    返回 0 = 成功；非 0 = 失败（引擎判 impl-broken，**不消耗方向预算**）。

张量布局（bf16 row-major，与 impl-hip 一致）：
    x:[M,H]  gate_w:[H,1]  w1/w3:[H,I]  w2:[I,H]  y:[M,H]
"""
import ctypes
import os
from pathlib import Path

import torch

_CARD = Path(__file__).resolve().parent.parent
_SO = Path(os.environ.get("MOE_HIP_SO")
           or (_CARD / "kernels" / "libmoe_ops.so"))

_FUN = None


def _load():
    global _FUN
    if _FUN is not None:
        return _FUN
    if not _SO.is_file():
        raise RuntimeError(
            "缺少 %s —— 先实现 kernels/moe_ops.cpp 里的 kernel 再 `bash kernels/build.sh`"
            % _SO)
    lib = ctypes.CDLL(str(_SO))
    fn = lib.moe_forward
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    _FUN = fn
    return fn


def _stream_ptr():
    try:
        return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    except Exception:                                    # noqa: BLE001
        return ctypes.c_void_p(0)


def moe_layer(x, gate_w, w1, w3, w2, y=None):
    """与 impl-hip 同签名的入口；kernel 未实现时抛错（引擎判 impl-broken）。"""
    fn = _load()
    M, H = int(x.shape[0]), int(x.shape[1])
    I = int(w1.shape[1])
    if y is None:
        y = torch.empty_like(x)
    rc = fn(x.data_ptr(), gate_w.data_ptr(), w1.data_ptr(), w3.data_ptr(),
            w2.data_ptr(), y.data_ptr(), M, H, I, _stream_ptr())
    if rc != 0:
        raise RuntimeError("moe_forward rc=%d：kernel 未实现（改 kernels/moe_ops.cpp 后重编译）" % rc)
    return y
