"""Probe which non-lightop implementations exist and are numerically correct.

Semantics under test (H=4096):
    h = x + residual                 -> residual_out (must be persisted, fed to next layer)
    y = h * rsqrt(mean(h^2,-1)+eps) * weight

Reference is computed in fp32.
"""
import torch
import aiter

M, H = 8192, 4096
EPS = 1e-6
dev = "cuda"
dt = torch.bfloat16


def make_inputs(M, H, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(M, H, generator=g, device=dev, dtype=torch.float32).to(dt)
    r = torch.randn(M, H, generator=g, device=dev, dtype=torch.float32).to(dt)
    w = torch.randn(H, generator=g, device=dev, dtype=torch.float32).to(dt)
    return x, r, w


def reference(x, r, w, eps=EPS):
    h = x.to(torch.float32) + r.to(torch.float32)
    ms = h.pow(2).mean(-1, keepdim=True)
    y = h * torch.rsqrt(ms + eps) * w.to(torch.float32)
    return y.to(dt), h.to(dt)


def ulp_stats(got, ref):
    """Max ULP distance and cosine similarity between two bf16 tensors."""
    g = got.to(torch.float32).flatten()
    rf = ref.to(torch.float32).flatten()
    # bf16 -> int ordered representation for ULP distance
    gi = got.flatten().view(torch.int16).to(torch.int32)
    ri = ref.flatten().view(torch.int16).to(torch.int32)
    ulp = (gi - ri).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(g, rf, dim=0).item()
    maxabs = (g - rf).abs().max().item()
    return ulp, cos, maxabs


def check(name, fn):
    x, r, w = make_inputs(M, H)
    y_ref, h_ref = reference(x, r, w)
    out = torch.zeros_like(x)
    rout = torch.zeros_like(r)
    try:
        fn(out, x.clone(), r.clone(), rout, w.clone(), EPS)
        torch.cuda.synchronize()
    except Exception as e:
        print(f"[FAIL-CALL] {name}: {type(e).__name__}: {str(e)[:200]}")
        return False
    uy, cy, my = ulp_stats(out, y_ref)
    uh, ch, mh = ulp_stats(rout, h_ref)
    print(f"[OK] {name}: out ulp={uy} cos={cy:.8f} maxabs={my:.3e} | "
          f"residual_out ulp={uh} cos={ch:.8f} maxabs={mh:.3e}")
    return uy <= 8 and uh <= 1


print("=== aiter.rmsnorm2d_fwd_with_add (CK 2D, explicit out buffers) ===")
check("aiter.rmsnorm2d_fwd_with_add", aiter.rmsnorm2d_fwd_with_add)


def _inplace(out, x, r, rout, w, eps):
    """aiter.fused_add_rms_norm_cu mutates x and r in place."""
    inp = x.clone()
    res = r.clone()
    aiter.fused_add_rms_norm_cu(inp, res, w, eps)
    out.copy_(inp)
    rout.copy_(res)


print("\n=== aiter.fused_add_rms_norm_cu (in-place: input/residual are in/out) ===")
check("aiter.fused_add_rms_norm_cu[via copies]", _inplace)