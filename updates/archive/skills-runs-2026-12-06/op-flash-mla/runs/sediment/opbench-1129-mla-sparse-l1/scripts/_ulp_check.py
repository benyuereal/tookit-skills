"""ULP distance of the delivered impl against the fp64 reference rounded to bf16.

A bf16 kernel cannot beat the rounding of the true value to bf16; if the impl is
doing correct rounding, its distance to `round_bf16(ref_fp64)` is 0..1 ULP.
`max_abs` against fp64 is dominated by that rounding floor and is NOT an error
budget -- report both so the two are never confused.
"""
import sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from bench_std import make_inputs, SHAPES
from _acc_probe import ref_fp64
from sparse_mla_fwd import sparse_mla_fwd, SM_SCALE

def ulp_dist(a, b):
    """Elementwise ULP distance for two bf16 tensors, monotonic bit ordering."""
    ai = a.contiguous().flatten().view(torch.int16).to(torch.int32)
    bi = b.contiguous().flatten().view(torch.int16).to(torch.int32)
    def mono(x):
        sign = (x >> 15) & 1                      # 0 for +, 1 for -
        mag = x & 0x7FFF
        return torch.where(sign == 1, -mag, mag)
    return (mono(ai) - mono(bi)).abs()

res={}
for tag,p in SHAPES:
    q,kv,idx = make_inputs(p)
    ref64 = ref_fp64(q,kv,idx,SM_SCALE)
    refbf = ref64.to(torch.bfloat16)
    out = sparse_mla_fwd(q,kv,idx)
    torch.cuda.synchronize()
    u = ulp_dist(out, refbf)
    d_fp64 = (out.double()-ref64).abs()
    d_round = (refbf.double()-ref64).abs()
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref64.float().flatten(), dim=0).item()
    r = dict(max_ulp=u.max().item(), mean_ulp=u.float().mean().item(),
             p99_ulp=u.float().quantile(0.99).item(),
             frac_within_1ulp=(u<=1).float().mean().item(),
             max_abs_vs_fp64=d_fp64.max().item(),
             bf16_rounding_floor_max_abs=d_round.max().item(),
             cosine_vs_fp64=cos)
    res[tag]=r
    print(f"\n=== {tag} ===")
    for k,v in r.items():
        print(f"  {k:30s} {v:.6g}" if isinstance(v,float) else f"  {k:30s} {v}")
json.dump(res, open('results/_ulp_check.json','w'), indent=2)
