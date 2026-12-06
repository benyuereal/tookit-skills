"""Does the scored shape benefit from L2?  Vary only the KV pool size, keep axes.

`peak_achievable:read` = 1870 GB/s is a *DRAM* read peak.  If a shape's KV pool
fits in (or nearly fits) the 8 MB L2, part of its nominal traffic never reaches
DRAM and the achieved "GB/s" computed from nominal bytes can exceed the DRAM
peak without anything unphysical happening.  This script establishes whether
that is what is going on, by holding S/TOPK/H/D fixed and varying only SKV.

SKV is NOT a scored axis value here -- the scored run uses SKV=8192 and is
measured separately in bench_std.py.  This is a diagnostic, not a scored shape.
"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from bench_std import make_inputs, measure, traffic_bytes, L2_FLUSH_BYTES
from sparse_mla_fwd import sparse_mla_fwd

PEAK = 1870.0
rows = []
print(f"{'SKV':>7} {'pool_MiB':>9} {'S':>5} {'median_ms':>10} {'GB/s(nominal)':>14} {'ach':>7} {'DRAM_floor_ms':>13}")
for S in (512, 2048):
    for SKV in (8192, 16384, 65536, 262144, 1048576):
        p = dict(H=16, SKV=SKV, TOPK=256, D=576, KVG=1, DV=512, S=S)
        q, kv, idx = make_inputs(p)
        st = measure(sparse_mla_fwd, q, kv, idx, iters=30, warmup=10)
        byts, _ = traffic_bytes(p)
        gbs = byts / st["median_ms"] * 1e-6
        rows.append(dict(S=S, SKV=SKV, pool_mib=SKV*576*2/2**20,
                         median_ms=round(st["median_ms"], 6),
                         gbs=round(gbs, 1), ach=round(gbs/PEAK, 4)))
        print(f"{SKV:>7} {SKV*576*2/2**20:9.1f} {S:>5} {st['median_ms']:10.4f} {gbs:14.1f} "
              f"{gbs/PEAK:7.3f} {byts/PEAK/1e6:13.4f}")
        del q, kv, idx
        torch.cuda.empty_cache()
    print()
json.dump(rows, open('results/_l2_sensitivity.json','w'), indent=2)
