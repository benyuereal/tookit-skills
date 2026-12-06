"""Calibrate the PMC sector accounting against a read of known size.

Reads exactly N bytes with a pure streaming triton kernel, so the expected
TCC_HIT+TCC_MISS sector count is known a priori. Run under hipprof.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, triton, triton.language as tl

@triton.jit
def _read_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o = tl.arange(0, BLOCK)
    base = pid * BLOCK
    v = tl.load(x_ptr + base + o, mask=base + o < n, other=0.)
    tl.store(out_ptr + pid, tl.sum(v.to(tl.float32)))

N = 1 << 28          # 256 Mi elements bf16 = 512 MiB, read once
BLOCK = 8192
x = torch.ones(N, dtype=torch.bfloat16, device='cuda')
out = torch.empty(triton.cdiv(N, BLOCK), dtype=torch.float32, device='cuda')
grid = (triton.cdiv(N, BLOCK),)
for _ in range(2):
    _read_kernel[grid](x, out, N, BLOCK)
torch.cuda.synchronize()
for _ in range(3):
    _read_kernel[grid](x, out, N, BLOCK)
torch.cuda.synchronize()
print(f"[calib] read {N*2/2**20:.0f} MiB")
