"""Probe the real hardware ceiling for this op's access pattern.

fused_add_rmsnorm with residual_out is *balanced*: 2 reads (x, residual),
2 writes (out, residual_out).  So the honest denominator is a 1:1 read/write
streaming copy probe measured on this machine, not a generic "copy peak".

Also measures the pure copy peak to establish the top of the ladder.
"""
import ctypes
import torch

M, H = 8192, 4096
EPS = 1e-6
DEV = "cuda"
DT = torch.bfloat16
L2 = 32 * 1024 * 1024


def bench(call, iters=50, warmup=10):
    fb = torch.empty(L2 // 4, dtype=torch.float32, device=DEV)
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        fb.zero_()
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record()
        call()
        e2.record()
        torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))
    ts.sort()
    n = len(ts)
    med = ts[n // 2] if n % 2 else 0.5 * (ts[n // 2 - 1] + ts[n // 2])
    return med, ts[0]


def gbs(nbytes, ms):
    return nbytes / ms * 1e-6


n = M * H
a = torch.randn(n, device=DEV, dtype=DT)
b = torch.randn(n, device=DEV, dtype=DT)
c = torch.empty_like(a)
d = torch.empty_like(a)

print("--- 1R:1W single copy (n=%d bf16, 2*%d B) ---" % (n, n * 2))
med, mn = bench(lambda: c.copy_(a))
print("  copy_ med=%.4f ms min=%.4f -> %.0f / %.0f GB/s" % (med, mn, gbs(2 * n * 2, med), gbs(2 * n * 2, mn)))

print("--- 2R:2W two-stream (4*%d B) : THE shape-matching probe ---" % (n * 2))


def two_rw():
    c.copy_(a)
    d.copy_(b)


med, mn = bench(two_rw)
print("  med=%.4f ms min=%.4f -> %.0f / %.0f GB/s" % (med, mn, gbs(4 * n * 2, med), gbs(4 * n * 2, mn)))

print("--- 2R:2W via torch.add (same footprint) ---")
e = torch.empty_like(a)


def add_rw():
    torch.add(a, b, out=c)
    d.copy_(e)


med, mn = bench(add_rw)
print("  med=%.4f ms min=%.4f -> %.0f / %.0f GB/s" % (med, mn, gbs(4 * n * 2, med), gbs(4 * n * 2, mn)))

print("--- 1R:0W read-only ---")
med, mn = bench(lambda: torch.sum(a))
print("  sum med=%.4f ms min=%.4f -> %.0f GB/s" % (med, mn, gbs(n * 2, med)))

print("--- 0R:1W write-only ---")
med, mn = bench(lambda: c.zero_())
print("  zero med=%.4f ms min=%.4f -> %.0f GB/s" % (med, mn, gbs(n * 2, med)))

print()
print("=== HIP kernel with WRITE_RO=1, BLOCK_ROWS=2 ===")
lib = ctypes.CDLL("build/fa_rms_mr2_ro.so")
lib.fused_rms_mr_launch.restype = None
lib.fused_rms_mr_launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int, ctypes.c_float]

x = torch.randn(M, H, device=DEV, dtype=torch.float32).to(DT)
r = torch.randn(M, H, device=DEV, dtype=torch.float32).to(DT)
w = torch.randn(H, device=DEV, dtype=torch.float32).to(DT)
y = torch.empty_like(x)
ro = torch.empty_like(r)


def hip_call():
    lib.fused_rms_mr_launch(x.data_ptr(), r.data_ptr(), w.data_ptr(),
                            y.data_ptr(), ro.data_ptr(), M, H, EPS)


med, mn = bench(hip_call)
byts = 4 * M * H * 2
print("  med=%.4f ms min=%.4f -> %.0f / %.0f GB/s  (%.1f%% / %.1f%% of 1350)"
      % (med, mn, gbs(byts, med), gbs(byts, mn),
         gbs(byts, med) / 1350 * 100, gbs(byts, mn) / 1350 * 100))

# correctness
h = x.to(torch.float32) + r.to(torch.float32)
yref = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS) * w.to(torch.float32)).to(DT)
href = h.to(DT)


def ulp(p, q):
    pi = p.flatten().view(torch.int16).to(torch.int32)
    qi = q.flatten().view(torch.int16).to(torch.int32)
    return (pi - qi).abs().max().item()


print("  acc: out ulp=%d  residual_out ulp=%d" % (ulp(y, yref), ulp(ro, href)))