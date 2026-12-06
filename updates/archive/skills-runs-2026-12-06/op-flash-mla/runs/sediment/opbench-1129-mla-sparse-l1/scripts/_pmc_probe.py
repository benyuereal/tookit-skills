"""Single-shot PMC harvest of the delivered path, plus per-iteration DRAM accounting.

Wraps the *delivered* entry (scripts/sparse_mla_fwd.py:sparse_mla_fwd) so the
counter run measures the same code path the bench measures.  Run under hipprof:

    hipprof --pmc --pmc-type 3 -o /tmp/pmcout/msla python3 scripts/_pmc_probe.py S512

Timing is NOT taken from PMC (wall clock differs from the event-timed bench);
this file only exists to read the memory counters.
"""
import sys, os, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from bench_std import make_inputs, SHAPES
from sparse_mla_fwd import sparse_mla_fwd

TAG = sys.argv[1] if len(sys.argv) > 1 else 'S512'
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
p = dict(SHAPES[0][1]) if TAG == 'S512' else dict(SHAPES[1][1])

q, kv, idx = make_inputs(p)
for _ in range(3):
    sparse_mla_fwd(q, kv, idx)
torch.cuda.synchronize()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(REPS):
    sparse_mla_fwd(q, kv, idx)
torch.cuda.synchronize()
print(f"[pmc_probe] {TAG} reps={REPS} wall_ms_per_call={(time.time()-t0)/REPS*1e3:.4f}")
