"""Delivered entry for fused_add_rmsnorm (H=4096, bf16, gfx938).

Entry point: ``fused_add_rmsnorm(x, residual, weight, eps=1e-6)``
  Signature follows the task's ``inputs`` key order (x, residual, weight);
  ``eps`` is keyword-only-with-default, never positional.

Returns ``(out, residual_out)`` where ``residual_out = x + residual`` is the
tensor the caller must feed to the next layer.

The .so is loaded once at import time (module-level), not per call — a per-call
``ctypes.CDLL`` would add ~60 us of CPU time to a 0.16 ms kernel.
Build with ``scripts/build.sh`` (also invoked lazily once if the .so is absent).
"""
import ctypes
import os
import subprocess

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

# Compiled artifact lives in <repo>/build/. FUSED_RMS_SO lets an out-of-tree
# caller (the engine's card adapter) load the identical .so by absolute path
# instead of rebuilding it next to the card.
_SO = os.environ.get("FUSED_RMS_SO") or os.path.join(_ROOT, "build", "fa_rms_final.so")

_lib = None
_launch = None


def _load():
    global _lib, _launch
    if _launch is not None:
        return _launch
    if not os.path.exists(_SO):
        subprocess.run(["bash", os.path.join(_HERE, "build.sh")], check=True)
    _lib = ctypes.CDLL(_SO)
    fn = _lib.fused_add_rmsnorm_reg_launch
    fn.restype = None
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int, ctypes.c_float]
    _launch = fn
    return _launch


_load()   # resolve at import: the per-call path is just the ctypes call


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    """h = x + residual; y = h * rsqrt(mean(h^2,-1)+eps) * weight.

    Returns (out, residual_out). Inputs are never mutated.
    """
    M, H = x.shape
    out = torch.empty_like(x)
    residual_out = torch.empty_like(residual)
    _launch(x.data_ptr(), residual.data_ptr(), weight.data_ptr(),
            out.data_ptr(), residual_out.data_ptr(), M, H, float(eps))
    return out, residual_out