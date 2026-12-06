import torch
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:                                              # noqa: BLE001
    _HAS_TRITON = False
if _HAS_TRITON:
    @triton.jit
    def _silu_mul_kernel(x1, x2, y, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(x1 + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x2 + offs, mask=mask, other=0.0).to(tl.float32)
        out = (a * tl.sigmoid(a)) * b
        tl.store(y + offs, out.to(y.dtype.element_ty), mask=mask)
    @triton.jit
    def _silu_kernel(x, y, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(x + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y + offs, (a * tl.sigmoid(a)).to(y.dtype.element_ty), mask=mask)
    @triton.jit
    def _mul_kernel(x, y, out, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(x + offs, mask=mask, other=0.0)
        b = tl.load(y + offs, mask=mask, other=0.0)
        tl.store(out + offs, a * b, mask=mask)
def _launch_fused(x1, x2, block):
    n = x1.numel()
    y = torch.empty_like(x1)
    grid = (triton.cdiv(n, block),)
    _silu_mul_kernel[grid](x1.view(-1), x2.view(-1), y.view(-1), n, BLOCK=block)
    return y
def run(name, x1, x2, params=None):
    if not _HAS_TRITON:
        raise RuntimeError("triton 不可用，无法跑 elementwise 消融变体")
    if name == "vec4":          # 4 KiB / program
        return _launch_fused(x1, x2, 2048)
    if name == "vec2":          # 8 KiB
        return _launch_fused(x1, x2, 4096)
    if name == "vec0":          # 16 KiB
        return _launch_fused(x1, x2, 8192)
    if name == "split-2":       # 融合边界：拆成两趟，两个中间张量
        n = x1.numel()
        tmp = torch.empty_like(x1)
        y = torch.empty_like(x1)
        g = (triton.cdiv(n, 4096),)
        _silu_kernel[g](x1.view(-1), tmp.view(-1), n, BLOCK=4096)
        _mul_kernel[g](tmp.view(-1), x2.view(-1), y.view(-1), n, BLOCK=4096)
        return y
    raise ValueError("未知变体 %r" % name)
VARIANTS = ("vec4", "vec2", "vec0", "split-2")