"""CPU-side (Python) cost of each candidate entry point vs its GPU time."""
import sys, os, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _check_correct import build
SCALE=1.0/math.sqrt(640)

def cpu_us(fn, args, n=200):
    for _ in range(20): fn(*args)
    torch.cuda.synchronize()
    t0=time.perf_counter()
    for _ in range(n): fn(*args)
    t1=time.perf_counter()
    torch.cuda.synchronize()
    return (t1-t0)/n*1e6

def gpu_ms(fn, args, iters=30):
    for _ in range(10): fn(*args)
    torch.cuda.synchronize()
    ts=[]
    for _ in range(iters):
        e1,e2=torch.cuda.Event(True),torch.cuda.Event(True)
        e1.record(); fn(*args); e2.record(); torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))
    ts.sort(); return ts[len(ts)//2]

import flash_mla, flash_mla.cuda as fc
for tag,args in [('S512',(512,16,8192,256)),('S2048',(2048,16,8192,256))]:
    q,kv,idx = build(*args)
    a=(q,kv,idx,SCALE,512)
    fns={
      'flash_mla.flash_mla_sparse_fwd': lambda q,kv,i,s,d: flash_mla.flash_mla_sparse_fwd(q,kv,i,s,d_v=d),
      'cuda.sparse_prefill_fwd (raw)' : lambda q,kv,i,s,d: fc.sparse_prefill_fwd(q,kv,i,s,d,None,None),
    }
    print(f"\n=== {tag} ===")
    for n,f in fns.items():
        g=gpu_ms(f,a); c=cpu_us(f,a)
        print(f"  {n:34s} gpu={g*1e3:8.2f} us  cpu={c:7.2f} us  cpu/gpu={c/(g*1e3)*100:5.1f}%")
