"""Sweep compiled configs; pick the fastest by batched (kernel-body) time.

Batched = N launches inside one event pair, so CPU launch time amortizes to ~0
and we compare kernel bodies. The delivered entry is then validated with
event_isolated as well.
"""
import ctypes
import glob
import os
import torch

M, H = 8192, 4096
EPS = 1e-6
DEV = "cuda"
DT = torch.bfloat16
L2 = 32 * 1024 * 1024
NB = M * H * 2
P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float

x = torch.randn(M, H, device=DEV, dtype=torch.float32).to(DT)
r = torch.randn(M, H, device=DEV, dtype=torch.float32).to(DT)
w = torch.randn(H, device=DEV, dtype=torch.float32).to(DT)
y = torch.empty_like(x)
ro = torch.empty_like(r)
fb = torch.empty(L2 // 4, dtype=torch.float32, device=DEV)

h = x.to(torch.float32) + r.to(torch.float32)
yref = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS) * w.to(torch.float32)).to(DT)
href = h.to(DT)


def ulp(p, q):
    pi = p.flatten().view(torch.int16).to(torch.int32)
    qi = q.flatten().view(torch.int16).to(torch.int32)
    return (pi - qi).abs().max().item()


def batched(call, n=20, reps=12, warmup=5):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        fb.zero_()
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record()
        for _ in range(n):
            call()
        e2.record()
        torch.cuda.synchronize()
        out.append(e1.elapsed_time(e2) / n)
    out.sort()
    m = len(out)
    return (out[m // 2] if m % 2 else 0.5 * (out[m // 2 - 1] + out[m // 2]), out[0])


rows = []
for so in sorted(glob.glob("build/fa_w*.so")):
    lib = ctypes.CDLL(so)
    fn = lib.fused_rms_mr_launch
    fn.restype = None
    fn.argtypes = [P, P, P, P, P, I, I, F]

    def call(fn=fn):
        fn(x.data_ptr(), r.data_ptr(), w.data_ptr(), y.data_ptr(), ro.data_ptr(), M, H, EPS)

    y.zero_(); ro.zero_()
    call()
    torch.cuda.synchronize()
    acc = (ulp(y, yref), ulp(ro, href))
    med, mn = batched(call)
    rows.append((med, mn, os.path.basename(so), acc, 4 * NB / med * 1e-6))

rows.sort()
print("%-28s %9s %9s %8s %s" % ("so", "batch_med", "batch_min", "GB/s", "acc(ulp y,ro)"))
print("-" * 78)
for med, mn, name, acc, g in rows:
    print("%-28s %9.4f %9.4f %8.0f  %s" % (name, med, mn, g, acc))
print()
print("stream 2R:2W floor (no reduction) = 0.1623 ms; best kernel / floor = %.3f"
      % (rows[0][0] / 0.1623))