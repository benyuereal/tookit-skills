"""Quick A/B of candidate impls at the two scored shapes. GPU-event timing, L2 flushed."""
import torch, time, json, sys

DEV='cuda'; DT=torch.bfloat16
L2_FLUSH = 32*1024*1024
SHAPES = [("pub-S512",  dict(H=16, SKV=8192, TOPK=256, D=576, KVG=1, DV=512, S=512)),
          ("pub-S2048", dict(H=16, SKV=8192, TOPK=256, D=576, KVG=1, DV=512, S=2048))]

def make(p, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    S,H,SKV,TOPK,D,KVG,DV = p['S'],p['H'],p['SKV'],p['TOPK'],p['D'],p['KVG'],p['DV']
    q = torch.randn((S,H,D), generator=g, device=DEV, dtype=torch.float32).to(DT)
    kv = torch.randn((SKV,KVG,D), generator=g, device=DEV, dtype=torch.float32).to(DT)
    # distinct random topk per row out of the full SKV pool
    idx = torch.stack([torch.randperm(SKV, generator=g, device=DEV)[:TOPK] for _ in range(S)])
    idx = idx.to(torch.int32).unsqueeze(1).contiguous()
    return q, kv, idx

def bench(fn, q, kv, idx, iters=50, warmup=10):
    fb = torch.empty(L2_FLUSH//4, dtype=torch.float32, device=DEV)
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

def main():
    import flash_mla, boltops.mla as bm
    scale = 1.0/(576+64)**0.5
    impls = {
        'flash_mla': lambda q,kv,idx: flash_mla.flash_mla_sparse_fwd(q,kv,idx,scale,d_v=512)[0],
        'boltops'  : lambda q,kv,idx: bm.flash_mla_sparse_fwd(q,kv,idx,scale,d_v=512)[0],
    }
    out={}
    for tag,p in SHAPES:
        q,kv,idx = make(p)
        out[tag]={}
        print(f"\n=== {tag}  q{tuple(q.shape)} kv{tuple(kv.shape)} idx{tuple(idx.shape)} ===")
        for name,fn in impls.items():
            try:
                med,mn = bench(fn,q,kv,idx)
                out[tag][name]={'median_ms':round(med,5),'min_ms':round(mn,5)}
                print(f"  {name:10s} median={med:.5f} ms  min={mn:.5f} ms")
            except Exception as e:
                print(f"  {name:10s} FAIL {type(e).__name__}: {e}")
        print(f"  t_b=0.36653  -> ratio median/t_b:", {k: round(v['median_ms']/0.36653,3) for k,v in out[tag].items()})
    json.dump(out, open('results/_quick_bench.json','w'), indent=2)

main()
