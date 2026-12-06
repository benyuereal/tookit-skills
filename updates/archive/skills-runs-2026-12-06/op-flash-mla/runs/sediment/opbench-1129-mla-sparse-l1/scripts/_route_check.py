"""Verify the shipped routing predicate never diverges from the library wrapper.

For every scored/edge shape, compare:
  * shipped sparse_mla_fwd(...) output
  * flash_mla.flash_mla_sparse_fwd(...)[0]
  * and check whether the library mutated indices
"""
import sys, os, math, itertools, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from sparse_mla_fwd import sparse_mla_fwd, SM_SCALE
import flash_mla
import flash_mla.flash_mla_interface as fmi

DEV='cuda'; DT=torch.bfloat16

def build(S,H,SKV,TOPK,seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn((S,H,576), generator=g, device=DEV, dtype=torch.float32).to(DT)
    kv = torch.randn((SKV,1,576), generator=g, device=DEV, dtype=torch.float32).to(DT)
    idx = torch.empty((S,1,TOPK), dtype=torch.int32, device=DEV)
    for t in range(S):
        idx[t,0] = torch.randperm(SKV, generator=g, device=DEV)[:TOPK].to(torch.int32)
    return q,kv,idx.contiguous()

rows=[]
for S,H,SKV,TOPK in [(512,16,8192,256),(2048,16,8192,256),(8,16,8192,256),
                     (128,16,8192,2048),(128,64,8192,256),(128,32,8192,256)]:
    q,kv,idx = build(S,H,SKV,TOPK)
    pred = fmi._should_sort_d576_sparse_prefill(q,kv,idx,512,None,None)
    a = sparse_mla_fwd(q,kv,idx.clone(), SM_SCALE, 512)
    c = idx.clone()
    b,_,_ = flash_mla.flash_mla_sparse_fwd(q,kv,c, SM_SCALE, 512)
    torch.cuda.synchronize()
    row = dict(S=S,H=H,TOPK=TOPK, lib_sort_pred=bool(pred),
               lib_mutated=bool(not torch.equal(idx,c)),
               shipped_bit_exact=bool(torch.equal(a,b)))
    rows.append(row)
    print(f"S={S:5d} H={H:2d} TOPK={TOPK:5d}  lib_sort={str(pred):5s} lib_mutated={str(row['lib_mutated']):5s} "
          f"shipped==wrapper: {row['shipped_bit_exact']}")
json.dump(rows, open('results/_route_check.json','w'), indent=2)
assert all(r['shipped_bit_exact'] for r in rows), "ROUTING DIVERGES"
print("\nAll shapes: shipped entry bit-exact vs library wrapper.")
