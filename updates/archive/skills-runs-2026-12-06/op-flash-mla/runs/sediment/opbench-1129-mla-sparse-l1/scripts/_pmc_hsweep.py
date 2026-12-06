"""PMC load provider: same axes as pub-S512 except H, to see whether the KV
traffic the kernel actually issues scales with H (cross-head reuse) or not.

usage: python3 scripts/_pmc_hsweep.py <H> [S] [reps]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from bench_std import make_inputs
from sparse_mla_fwd import sparse_mla_fwd

H = int(sys.argv[1]); S = int(sys.argv[2]) if len(sys.argv) > 2 else 512
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
p = dict(H=H, SKV=8192, TOPK=256, D=576, KVG=1, DV=512, S=S)
q, kv, idx = make_inputs(p)
for _ in range(2):
    sparse_mla_fwd(q, kv, idx)
torch.cuda.synchronize()
for _ in range(REPS):
    sparse_mla_fwd(q, kv, idx)
torch.cuda.synchronize()
print(f"[hsweep] H={H} S={S} reps={REPS} q={tuple(q.shape)} kv={tuple(kv.shape)}")
