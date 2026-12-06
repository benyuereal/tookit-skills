"""A/B: python wrapper vs raw .so entry, both event-timed with L2 flush.

The event window is e1.record() -> fn() -> e2.record(), so any Python time spent
before the kernel is actually enqueued shows up as GPU-idle time inside the
measurement. At S512 the kernel is only ~140 us, so ~30 us of wrapper overhead is
~18% of the number -- worth removing if it is real.
"""
import sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from bench_std import make_inputs, SHAPES, L2_FLUSH_BYTES
import flash_mla, flash_mla.cuda as fc
from sparse_mla_fwd import sparse_mla_fwd, SM_SCALE

def raw(q, kv, idx, sm_scale=SM_SCALE, d_v=512):
    out = fc.sparse_prefill_fwd(q, kv, idx, float(sm_scale), int(d_v), None, None)
    return out[0]

def bench(fn, q, kv, idx, iters=50, warmup=10):
    fb = torch.empty(L2_FLUSH_BYTES//4, dtype=torch.float32, device='cuda')
    for _ in range(warmup): fn(q, kv, idx)
    torch.cuda.synchronize()
    ts=[]
    for _ in range(iters):
        fb.zero_()
        e1,e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record(); fn(q,kv,idx); e2.record(); torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))
    ts.sort(); n=len(ts)
    med = ts[n//2] if n%2 else 0.5*(ts[n//2-1]+ts[n//2])
    return med, ts[0]

res={}
for tag,p in SHAPES:
    q,kv,idx = make_inputs(p)
    res[tag]={}
    print(f"\n=== {tag} ===")
    for name,fn in [('sparse_mla_fwd (wrapper)', sparse_mla_fwd), ('cuda.sparse_prefill_fwd (raw)', raw)]:
        med,mn = bench(fn,q,kv,idx)
        res[tag][name]={'median_ms':round(med,5),'min_ms':round(mn,5)}
        print(f"  {name:32s} median={med*1e3:8.2f} us  min={mn*1e3:8.2f} us")
    # identical output?
    a = sparse_mla_fwd(q,kv,idx.clone()); b = raw(q,kv,idx.clone())
    torch.cuda.synchronize()
    print(f"  bit-exact: {torch.equal(a,b)}")
    res[tag]['bit_exact']=bool(torch.equal(a,b))
json.dump(res, open('results/_ab_entry.json','w'), indent=2)
