"""Is 1593 GB/s real, or is my traffic accounting wrong?

Three cross-checks:
  1. Pure streaming 2R:2W kernel (no reduction, no barrier) — the pattern floor.
  2. 1R:1W copy kernel on the same code path.
  3. CPU-side launch time of each entry (memory: event_isolated == T_cpu + T_kernel,
     so a fat Python entry inflates the reading).
  4. batched timing (N launches inside one event pair) — amortizes T_cpu away,
     gives the true kernel body time.
"""
import ctypes
import time
import torch

M, H = 8192, 4096
EPS = 1e-6
DEV = "cuda"
DT = torch.bfloat16
L2 = 32 * 1024 * 1024
NB = M * H * 2          # bytes per tensor


def load(path, name, argtypes):
    lib = ctypes.CDLL(path)
    f = getattr(lib, name)
    f.restype = None
    f.argtypes = argtypes
    return f


P = ctypes.c_void_p
I = ctypes.c_int
SZ = ctypes.c_size_t
F = ctypes.c_float

stream_2r2w = load("build/stream_probe.so", "stream_2r2w_launch", [P, P, P, P, SZ])
copy_1r1w = load("build/stream_probe.so", "copy_1r1w_launch", [P, P, SZ])
fa_rms = load("build/fa_rms_mr2_ro.so", "fused_rms_mr_launch", [P, P, P, P, P, I, I, F])

x = torch.randn(M, H, device=DEV, dtype=torch.float32).to(DT)
r = torch.randn(M, H, device=DEV, dtype=torch.float32).to(DT)
w = torch.randn(H, device=DEV, dtype=torch.float32).to(DT)
y = torch.empty_like(x)
ro = torch.empty_like(r)

fb = torch.empty(L2 // 4, dtype=torch.float32, device=DEV)


def iso(call, iters=50, warmup=10):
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
    return (ts[n // 2] if n % 2 else 0.5 * (ts[n // 2 - 1] + ts[n // 2])), ts[0]


def batched(call, n=20, reps=10, warmup=5):
    """N launches between one event pair -> T_cpu amortized to ~0."""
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
    return (out[m // 2] if m % 2 else 0.5 * (out[m // 2 - 1] + out[m // 2])), out[0]


def cpu_time(call, n=200):
    for _ in range(20):
        call()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        call()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6      # us


cases = [
    ("stream 2R:2W (pure copy pattern)", lambda: stream_2r2w(x.data_ptr(), r.data_ptr(), y.data_ptr(), ro.data_ptr(), NB), 4 * NB),
    ("stream 1R:1W (copy)", lambda: copy_1r1w(x.data_ptr(), y.data_ptr(), NB), 2 * NB),
    ("hip fa-rms BLOCK_ROWS=2 WRITE_RO=1", lambda: fa_rms(x.data_ptr(), r.data_ptr(), w.data_ptr(), y.data_ptr(), ro.data_ptr(), M, H, EPS), 4 * NB),
]

print("%-38s %9s %9s %9s %9s %8s" % ("case", "iso_med", "iso_min", "batch_med", "cpu_us", "GB/s"))
print("-" * 92)
for name, call, byts in cases:
    im, imin = iso(call)
    bm, bmin = batched(call)
    cu = cpu_time(call)
    print("%-38s %9.4f %9.4f %9.4f %9.2f %8.0f"
          % (name, im, imin, bm, cu, byts / bm * 1e-6))
    print("%-38s   -> iso T_cpu+T_kernel; batch is kernel body; implied T_cpu = %.2f us"
          % ("", (im - bm) * 1e3))

print()
print("Reference points from the mandated denominator:")
print("  t_sol(1350 GB/s, 4 passes) = %.4f ms" % (4 * NB / 1350e9 * 1e3))
print("  stated baseline t_b        = 0.21424 ms" % ())