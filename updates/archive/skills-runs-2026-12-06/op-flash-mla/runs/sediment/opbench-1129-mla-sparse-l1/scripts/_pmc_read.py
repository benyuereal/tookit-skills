"""Read the PMC CSV: find the sparse-MLA kernel, sum TCC_HIT/MISS across SEs,
convert to DRAM bytes, and compare against the declared traffic model.

Rule (op-profiling SKILL §四): DRAM read bytes = (TCC_HIT + TCC_MISS) * 128B, miss
component; take the row with the *minimum* GRBM as the steady-state sample because
the first launch under PMC is inflated ~40%.
"""
import csv, json, sys, re
from collections import defaultdict

CSV = sys.argv[1] if len(sys.argv) > 1 else '/tmp/pmcout/msla_s512.csv'
SECTOR = 128

def sum_suffixed(row, prefix):
    return sum(int(v) for k, v in row.items() if k.startswith(prefix) and v)

rows = list(csv.DictReader(open(CSV)))
by_kernel = defaultdict(list)
for r in rows:
    by_kernel[r['KernelName']].append(r)

# drop torch noise kernels
skip = ('distribution_elementwise', 'vectorized_elementwise', 'randperm', 'fill', 'copy_kernel',
        'elementwise_kernel', 'reduce_kernel', 'Cijk', 'hipblas', 'at::native')
cand = {k: v for k, v in by_kernel.items() if not any(s in k for s in skip)}
print("candidate kernels (non-torch):")
for k, v in sorted(cand.items(), key=lambda kv: -len(kv[1]))[:10]:
    grbm = [int(r['GRBM_COUNT']) for r in v]
    print(f"  n={len(v):4d} minGRBM={min(grbm):>12d} grd={v[0]['grd']:>8s} wgr={v[0]['wgr']} "
          f"vgpr={v[0]['arch_vgpr']}+{v[0]['accum_vgpr']} lds={v[0]['lds']}  {k[:70]}")

# pick the kernel with the largest total DRAM traffic
def traffic(row):
    return (sum_suffixed(row, 'TCC_HIT[') + sum_suffixed(row, 'TCC_MISS[')) * SECTOR

best = None
for k, v in cand.items():
    tot = sum(traffic(r) for r in v)
    if best is None or tot > best[1]:
        best = (k, tot, v)
k, tot, v = best
v = sorted(v, key=lambda r: int(r['GRBM_COUNT']))
steady = v[0]
print(f"\nmain kernel: {k[:90]}")
print(f"  launches captured: {len(v)}   GRBM min={steady['GRBM_COUNT']} max={v[-1]['GRBM_COUNT']}")
hit = sum_suffixed(steady, 'TCC_HIT[')
miss = sum_suffixed(steady, 'TCC_MISS[')
print(f"  steady row (min GRBM): TCC_HIT={hit}  TCC_MISS={miss} (sum over 32 SE)")
print(f"    -> touched bytes  = (HIT+MISS)*128 = {(hit+miss)*SECTOR/1e6:.3f} MB")
print(f"    -> DRAM read bytes= MISS*128       = {miss*SECTOR/1e6:.3f} MB")
print(f"    -> L2 hit rate    = {hit/(hit+miss):.3f}")
w = sum_suffixed(steady, 'TCC_EA_WRREQ_STALL[')
print(f"  TCC_EA_WRREQ_STALL sum={w}   SQ_INSTS_VALU={steady['SQ_INSTS_VALU']}  SQ_INSTS_LDS={steady['SQ_INSTS_LDS']}")
out = dict(kernel=k, launches=len(v), grbm_min=int(steady['GRBM_COUNT']),
           tcc_hit=hit, tcc_miss=miss,
           touched_bytes=(hit+miss)*SECTOR, dram_read_bytes=miss*SECTOR,
           l2_hit_rate=hit/(hit+miss) if (hit+miss) else None,
           sector_bytes=SECTOR)
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else 'results/_pmc_read.json', 'w'), indent=2)
