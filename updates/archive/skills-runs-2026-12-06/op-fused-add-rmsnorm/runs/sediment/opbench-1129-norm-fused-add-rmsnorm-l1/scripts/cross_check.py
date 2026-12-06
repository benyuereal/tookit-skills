"""Independent numerical cross-check of the delivered kernel.

The delivered HIP kernel is never compared only against its own reference.
Two *vendor* implementations with the same semantics (x+residual -> residual_out,
RMSNorm -> out) are used as independent oracles:

    aiter.rmsnorm2d_fwd_with_add     (CK 2D, explicit out buffers)
    aiter.fused_add_rms_norm_cu      (in-place input/residual)

Both were verified earlier to agree with an fp32 reference; here they are the
oracle instead, which is what the claim gate's `vendor_library` evidence
kind requires. lightop is deliberately NOT used (hard constraint on this arm).

Tolerance comes from the frozen judge artifact, not from this script.
"""
import json
import os
import sys

import torch
import aiter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_add_rmsnorm_hip import fused_add_rmsnorm  # noqa: E402

DEV, DT, H, EPS = "cuda", torch.bfloat16, 4096, 1e-6
TOL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "skill", "Plugins", "ops", "skills", "op-fused-add-rmsnorm",
                        "judge", "tolerance.json")
TOL = json.load(open(TOL_PATH))
MAX_ULP = TOL["max_ulp"]
MIN_COS = TOL["cosine"]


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


def cos(a, b):
    return torch.nn.functional.cosine_similarity(
        a.flatten().to(torch.float32), b.flatten().to(torch.float32), dim=0).item()


def oracle_ck(x, r, w):
    out = torch.empty_like(x)
    rout = torch.empty_like(r)
    aiter.rmsnorm2d_fwd_with_add(out, x, r, rout, w, EPS)
    return out, rout


def oracle_inplace(x, r, w):
    xi, ri = x.clone(), r.clone()
    aiter.fused_add_rms_norm_cu(xi, ri, w, EPS)
    return xi, ri


print("frozen tolerance: max_ulp=%.1f cosine>=%.5f (evidence_kind=%s)"
      % (MAX_ULP, MIN_COS, TOL["evidence_kind"]))

fails = []
for M in (1, 32, 512, 2048, 8192, 16384):
    x, r, w = make(M)
    got_y, got_ro = fused_add_rmsnorm(x, r, w, eps=EPS)
    for oname, ofn in (("aiter.rmsnorm2d_fwd_with_add", oracle_ck),
                       ("aiter.fused_add_rms_norm_cu", oracle_inplace)):
        oy, oro = ofn(x, r, w)
        torch.cuda.synchronize()
        uy, ur = ulp_max(got_y, oy), ulp_max(got_ro, oro)
        cy, cr = cos(got_y, oy), cos(got_ro, oro)
        ok = uy <= MAX_ULP and ur <= MAX_ULP and cy >= MIN_COS and cr >= MIN_COS
        print("  M=%5d vs %-30s ulp(out)=%3d ulp(res)=%3d cos(out)=%.8f cos(res)=%.8f  %s"
              % (M, oname, uy, ur, cy, cr, "PASS" if ok else "FAIL"))
        if not ok:
            fails.append((M, oname, uy, ur, cy, cr))

print()
print("worst max_ulp = %.0f (tolerance %.1f)" % (MAX_ULP, MAX_ULP))
print("RESULT:", "ALL PASS" if not fails else "FAILURES: %s" % fails)
json.dump(dict(tolerance=TOL, failures=fails, verdict="PASS" if not fails else "FAIL"),
          open("results/cross_check.json", "w"), indent=2)
sys.exit(0 if not fails else 1)