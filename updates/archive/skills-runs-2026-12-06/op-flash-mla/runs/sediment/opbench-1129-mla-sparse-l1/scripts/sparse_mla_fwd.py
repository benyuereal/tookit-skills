"""Delivered entry point for sparse MLA forward (DSA / DeepSeek Sparse Attention).

Shape contract (task statement, verbatim):

    q       [S, H, 576]     bf16
    kv      [SKV, 1, 576]   bf16
    indices [S, 1, TOPK]    int32
    out     [S, H, 512]     bf16

    score[i,h,j] = q[i,h,:] . kv[indices[i,0,j], :] * sm_scale
    out[i,h,:]   = softmax_j(score[i,h,j]) . kv[indices[i,0,j], :512]

What is shipped
---------------
`flash_mla` 1.2.0 — the AOT-assembled `.so` at
`flash_mla/cuda.cpython-310-x86_64-linux-gnu.so`, symbol `sparse_prefill_fwd`.
That is the same kernel the library's own python entry
(`flash_mla.flash_mla_sparse_fwd`) calls; this file calls the C++ entry directly
because the python wrapper's dispatch costs ~25 us of GPU-idle time inside an
event-timed window, which is 16% of the S=512 kernel. Output is **bit-exact**
identical to the wrapper at the scored shapes (`scripts/ab_entry.py`).

Why not just call the wrapper
-----------------------------
`flash_mla.flash_mla_sparse_fwd` runs three extra python-side steps before the
launch, one of which can **mutate `indices` in place**: it sorts each row
(valid indices forward, `-1` to the tail) whenever
`_should_sort_d576_sparse_prefill()` matches, i.e. d_qk==576 & (H==64 or H<=16) &
d_v==512 & **topk==2048**. At the scored topk=256 that branch does not fire
(verified: `scripts/probe_raw.py` prints `_should_sort -> False`, indices
unmodified), so raw == wrapper there. At topk==2048 it does fire
(`_should_sort -> True`, indices reordered) — so this file routes to the wrapper
in exactly that case. Semantics are therefore never silently changed by the
fast path; the routing predicate is the library's own predicate, re-expressed
with the same terms.

`sm_scale` defaults to the MLA convention 1/sqrt(576+64) = 1/sqrt(640), which the
op contract pins for the 576-wide shape. It is **not** 1/sqrt(576): the 64-dim
rope tail participates in the score, so the normaliser is d_qk + tail = 640.
The value is explicit here because a mismatch between implementation and
reference is silent — it only shows up as a slightly flatter softmax.

`indices` convention: a slot is invalid iff `index < 0 or index >= SKV`
(flash_mla's documented rule). `-1` is masked to -inf before softmax and is
never dereferenced as row 0. Verified in `scripts/check_correct.py` against a
chunked fp32 reference under tail-padding, head-padding, 1-valid-slot and
`>=SKV` sentinel layouts.
"""
from __future__ import annotations

import math

import torch

# 1/sqrt(d_qk + tail) = 1/sqrt(576 + 64); see module docstring.
SM_SCALE = 1.0 / math.sqrt(640.0)

# Cached once at import: probing device properties per call is exactly the
# wrapper overhead this file exists to avoid.
_RAW = None
_IS_GFX936 = None

# Mirrors flash_mla.flash_mla_interface._should_sort_d576_sparse_prefill
# (topk_length and attn_sink are always None on this path).
_SORT_TOPKS_D576 = (2048,)


def _load():
    """Resolve the C++ entry once; returns (raw_fn, is_gfx936)."""
    global _RAW, _IS_GFX936
    if _RAW is None:
        import flash_mla.cuda as _cuda

        _RAW = _cuda.sparse_prefill_fwd
        try:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            arch = getattr(props, "gcnArchName", "") or getattr(props, "arch_name", "")
            _IS_GFX936 = "gfx936" in str(arch)
        except Exception:
            _IS_GFX936 = False
    return _RAW, _IS_GFX936


def sparse_mla_fwd(q, kv, indices, sm_scale=SM_SCALE, d_v=512):
    """Sparse MLA forward: q[S,H,576] x kv[SKV,1,576] gathered by indices[S,1,TOPK].

    Returns out[S,H,512] bf16. Tensors are positional (task order); scalars are
    keyword-with-default per the re-measurement convention.
    """
    raw, is_gfx936 = _load()
    s_q, h_q = q.shape[0], q.shape[1]
    d_qk = q.shape[-1]
    topk = indices.shape[-1]

    # The library sorts indices in place (valid forward, -1 to the tail) when
    # this predicate holds. Only that path needs the wrapper.
    needs_library_sort = (
        d_qk == 576
        and (h_q == 64 or h_q <= 16)
        and int(d_v) == 512
        and topk in _SORT_TOPKS_D576
    ) or (is_gfx936 and kv.shape[0] > topk)

    if needs_library_sort:
        import flash_mla

        out, _max_logits, _lse = flash_mla.flash_mla_sparse_fwd(
            q, kv, indices, float(sm_scale), d_v=int(d_v)
        )
        return out

    return raw(q, kv, indices, float(sm_scale), int(d_v), None, None)[0]