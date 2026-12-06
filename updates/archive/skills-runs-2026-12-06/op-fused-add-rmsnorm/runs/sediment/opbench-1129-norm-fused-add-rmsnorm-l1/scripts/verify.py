"""Verification gates before any number goes into report.md.

1. Input non-mutation (so the per-iteration restore is provably unnecessary).
2. Accuracy vs an fp32 reference on several M.
3. Stability: 3 independent full measurements, report spread.
4. CPU-side overhead of the delivered entry vs a per-call CDLL load (the
   failure mode the brief warns about) to show the module-level load matters.
5. impl-field parse: path exists, function exists, callable with positional
   tensors + keyword eps.
"""
import ctypes
import importlib.util
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fused_add_rmsnorm_hip as F  # noqa: E402

DEV, DT, H, EPS = "cuda", torch.bfloat16, 4096, 1e-6


def make(M, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(M, H, generator=g, device=DEV, dtype=torch.float32).to(DT)
    r = torch.randn(M, H, generator=g, device=DEV, dtype=torch.float32).to(DT)
    w = torch.randn(H, generator=g, device=DEV, dtype=torch.float32).to(DT)
    return x, r, w


def ulp_max(a, b):
    ai = a.flatten().view(torch.int16).to(torch.int32)
    bi = b.flatten().view(torch.int16).to(torch.int32)
    return (ai - bi).abs().max().item()


print("=== 1. input non-mutation ===")
ok_mut = True
for M in (1, 512, 8192):
    x, r, w = make(M)
    xc, rc, wc = x.clone(), r.clone(), w.clone()
    F.fused_add_rmsnorm(x, r, w, eps=EPS)
    torch.cuda.synchronize()
    mx = (x != xc).sum().item()
    mr = (r != rc).sum().item()
    mw = (w != wc).sum().item()
    print(f"  M={M:5d}: changed elems x={mx} residual={mr} weight={mw}")
    ok_mut &= (mx == 0 and mr == 0 and mw == 0)
print("  -> inputs NOT mutated:", ok_mut)

print("\n=== 2. accuracy vs fp32 reference ===")
ok_acc = True
for M in (1, 32, 512, 2048, 8192, 16384):
    x, r, w = make(M)
    out, rout = F.fused_add_rmsnorm(x, r, w, eps=EPS)
    h = x.to(torch.float32) + r.to(torch.float32)
    yref = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS) * w.to(torch.float32)).to(DT)
    href = h.to(DT)
    uy, ur = ulp_max(out, yref), ulp_max(rout, href)
    cos = torch.nn.functional.cosine_similarity(
        out.flatten().to(torch.float32), yref.flatten().to(torch.float32), dim=0).item()
    print(f"  M={M:5d}: ulp out={uy:3d} residual_out={ur:3d}  cos={cos:.8f}")
    ok_acc &= (uy <= 2 and ur == 0)
print("  -> accuracy gates pass:", ok_acc)

print("\n=== 3. stability: 3 independent measurements at M=8192 ===")
x, r, w = make(8192)
fb = torch.empty(32 * 1024 * 1024 // 4, dtype=torch.float32, device=DEV)


def one(iters=50, warmup=10):
    for _ in range(warmup):
        F.fused_add_rmsnorm(x, r, w, eps=EPS)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        fb.zero_()
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record()
        F.fused_add_rmsnorm(x, r, w, eps=EPS)
        e2.record()
        torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))
    ts.sort()
    n = len(ts)
    return (ts[n // 2] if n % 2 else 0.5 * (ts[n // 2 - 1] + ts[n // 2])), ts[0]


runs = [one() for _ in range(3)]
byts = 4 * 8192 * H * 2
for i, (m, mn) in enumerate(runs):
    print(f"  run{i+1}: median={m:.4f} ms min={mn:.4f} ms -> {byts/m*1e-6:.0f} / {byts/mn*1e-6:.0f} GB/s"
          f"  ({byts/m*1e-6/1350*100:.1f}% of 1350)")
meds = [m for m, _ in runs]
spread = (max(meds) - min(meds)) / (sum(meds) / len(meds)) * 100
print(f"  median spread across runs = {spread:.2f}%  (values {['%.4f'%m for m in meds]})")

print("\n=== 4. CPU-side overhead: module-level load vs per-call CDLL ===")
for _ in range(20):
    F.fused_add_rmsnorm(x, r, w, eps=EPS)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(300):
    F.fused_add_rmsnorm(x, r, w, eps=EPS)
t1 = time.perf_counter()
torch.cuda.synchronize()
cpu_delivered = (t1 - t0) / 300 * 1e6

so = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "fa_rms_final.so")


def per_call_cdll():
    lib = ctypes.CDLL(so)           # the anti-pattern from the brief
    f = lib.fused_add_rmsnorm_reg_launch
    f.restype = None
    f.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int, ctypes.c_float]
    return f


t0 = time.perf_counter()
for _ in range(50):
    per_call_cdll()
t1 = time.perf_counter()
cpu_bad = (t1 - t0) / 50 * 1e6
print(f"  delivered entry  CPU = {cpu_delivered:.2f} us  ({cpu_delivered/meds[0]/10:.1f}% of GPU median)")
print(f"  per-call CDLL    CPU = {cpu_bad:.2f} us  ({cpu_bad/meds[0]/10:.1f}% of GPU median)")
print("  -> module-level load keeps entry overhead well under the 20% flag:",
      cpu_delivered / meds[0] / 10 < 20)

print("\n=== 5. impl-field parse check ===")
impl = "scripts/fused_add_rmsnorm_hip.py:fused_add_rmsnorm"
path, fname = impl.split(":")
exists = os.path.exists(path)
spec = importlib.util.spec_from_file_location("_probe", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
has_fn = hasattr(mod, fname)
import inspect
sig = inspect.signature(getattr(mod, fname))
params = list(sig.parameters)
print(f"  path exists: {exists}  function exists: {has_fn}")
print(f"  signature: fused_add_rmsnorm{tuple(str(p) for p in sig.parameters.values())}")
print(f"  positional order == inputs order: {params[:3] == ['x', 'residual', 'weight']}")
print(f"  eps keyword-with-default: {sig.parameters['eps'].default == 1e-6}")
# call it exactly as a re-tester would: tensors positional, eps by keyword
o, ro = getattr(mod, fname)(x, r, w, eps=EPS)
torch.cuda.synchronize()
print(f"  re-tester call works, out={tuple(o.shape)} residual_out={tuple(ro.shape)}")
print(f"  no-op re-call cost (no rebuild): {cpu_delivered:.2f} us")

json.dump(dict(input_not_mutated=ok_mut, accuracy_ok=ok_acc,
               stability_medians_ms=meds, stability_spread_pct=spread,
               cpu_overhead_us=cpu_delivered, cpu_overhead_bad_us=cpu_bad,
               impl_parses=bool(exists and has_fn),
               positional_order_ok=params[:3] == ["x", "residual", "weight"]),
          open("results/verify.json", "w"), indent=2)