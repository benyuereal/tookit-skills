"""ULP distance, restricted to elements where the reference is not near zero.

The unguarded ULP metric is meaningless at the zero crossing: a bf16 value that
should be +1e-38 and comes out -1e-38 is a few thousand ULP apart while being
numerically identical. So the honest statement has two parts:
  * absolute error budget: max_abs vs fp64, compared against the bf16 output
    rounding floor (|round_bf16(ref) - ref|) -- if they are equal, the whole
    absolute error is explained by output quantisation, not by the kernel;
  * ULP over elements with |ref| >= rel_floor, which is where ULP is meaningful.
"""
import sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from bench_std import make_inputs, SHAPES
from _acc_probe import ref_fp64
from sparse_mla_fwd import sparse_mla_fwd, SM_SCALE

def ulp_dist(a, b):
    ai = a.contiguous().flatten().view(torch.int16).to(torch.int32)
    bi = b.contiguous().flatten().view(torch.int16).to(torch.int32)
    def mono(x):
        sign = (x >> 15) & 1
        mag = x & 0x7FFF
        return torch.where(sign == 1, -mag, mag)
    return (mono(ai) - mono(bi)).abs()

res = {}
for tag, p in SHAPES:
    q, kv, idx = make_inputs(p)
    ref64 = ref_fp64(q, kv, idx, SM_SCALE)
    refbf = ref64.to(torch.bfloat16)
    out = sparse_mla_fwd(q, kv, idx)
    torch.cuda.synchronize()

    u_all = ulp_dist(out, refbf)
    abs_ref = ref64.abs().flatten()
    # relative floor: bf16 has 7 explicit mantissa bits => 2^-8 relative step.
    # Guarding at 1% of the output RMS keeps ULP meaningful without hiding error.
    rms = ref64.pow(2).mean().sqrt().item()
    for floor_frac in (0.01, 0.1):
        keep = abs_ref >= floor_frac * rms
        u = u_all[keep]
        key = f"ulp_among_|ref|>={floor_frac}*rms"
        res.setdefault(tag, {})[key] = dict(
            rms=rms, n_kept=int(keep.sum()), n_total=int(keep.numel()),
            max_ulp=u.max().item(), mean_ulp=u.float().mean().item(),
            p99_ulp=u.float().quantile(0.99).item(),
            frac_within_1ulp=(u <= 1).float().mean().item(),
            frac_within_4ulp=(u <= 4).float().mean().item())
    d_fp64 = (out.double() - ref64).abs()
    d_round = (refbf.double() - ref64).abs()
    res[tag]['abs'] = dict(
        max_abs_vs_fp64=d_fp64.max().item(),
        bf16_rounding_floor_max_abs=d_round.max().item(),
        ratio=d_fp64.max().item() / d_round.max().item(),
        cosine_vs_fp64=torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref64.float().flatten(), dim=0).item())
    print(f"\n=== {tag} ===  rms={rms:.4f}  |out|max={ref64.abs().max():.4f}")
    for k, v in res[tag].items():
        print(f"  {k}")
        for kk, vv in v.items():
            print(f"      {kk:32s} {vv:.6g}" if isinstance(vv, float) else f"      {kk:32s} {vv}")
json.dump(res, open('results/_ulp_check.json', 'w'), indent=2)
