"""Why max_abs ~3e-3: is it bf16 output rounding or a real semantic difference?

Compares each impl against an fp64 reference, and reports ULP distance plus the
magnitude of the values that carry the largest absolute error.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _check_correct import build
DEV='cuda'; SCALE = 1.0/math.sqrt(640)

def ref_fp64(q, kv, idx, scale, d_v=512, chunk=64):
    S,H,_ = q.shape; SKV = kv.shape[0]; topk = idx.shape[-1]
    outs=[]
    for i0 in range(0,S,chunk):
        i1=min(i0+chunk,S)
        qi=q[i0:i1].to(torch.float64); ii=idx[i0:i1,0,:]
        valid=(ii>=0)&(ii<SKV); safe=torch.where(valid,ii,torch.zeros_like(ii))
        kn=kv[safe,0,:].to(torch.float64)
        sc=torch.einsum('shd,std->sht',qi,kn)*scale
        sc=sc.masked_fill(~valid[:,None,:], float('-inf'))
        p=torch.exp(sc-sc.max(-1,keepdim=True).values)
        p=p/p.sum(-1,keepdim=True)
        outs.append(torch.einsum('sht,std->shd',p,kn[...,:d_v]))
    return torch.cat(outs,0)

def ulp_dist(a, b):
    """ULP distance between two bf16-representable tensors (viewed as int16)."""
    ai = a.contiguous().view(torch.int16).to(torch.int64)
    bi = b.contiguous().view(torch.int16).to(torch.int64)
    # map sign-magnitude to monotonic ordering
    def mono(x):
        neg = x < 0
        return torch.where(neg, -(x & 0x7fff), x)
    return (mono(ai)-mono(bi)).abs()

def main():
    import flash_mla, boltops.mla as bm
    runners={'flash_mla':flash_mla.flash_mla_sparse_fwd,'boltops':bm.flash_mla_sparse_fwd}
    for tag,args in [('S512',(512,16,8192,256)),('S2048',(2048,16,8192,256))]:
        q,kv,idx = build(*args)
        ref64 = ref_fp64(q,kv,idx,SCALE)
        refbf = ref64.to(torch.bfloat16)
        print(f"\n=== {tag} ===  |out| max={ref64.abs().max():.4f} mean={ref64.abs().mean():.4f}")
        print(f"  fp32-ref -> bf16 rounding alone: max_abs={(refbf.double()-ref64).abs().max():.3e}")
        outs={}
        for name,fn in runners.items():
            o,_,_ = fn(q,kv,idx.clone(),SCALE,512); torch.cuda.synchronize()
            outs[name]=o
            d=(o.double()-ref64).abs()
            u=ulp_dist(o, refbf)
            print(f"  {name:10s} vs fp64: max_abs={d.max():.3e}  max_rel={(d/ref64.abs().clamp_min(1e-30)).max():.3e}  max_ulp={u.max().item()}")
            # where is the worst element?
            i = d.argmax(); print(f"             worst elem: impl={o.flatten()[i].item():.6f} ref={ref64.flatten()[i].item():.6f} |ref|={ref64.flatten()[i].abs().item():.4f}")
        if len(outs)==2:
            a,b = outs['flash_mla'], outs['boltops']
            d=(a.double()-b.double()).abs()
            print(f"  flash_mla vs boltops: max_abs={d.max():.3e} max_ulp={ulp_dist(a,b).max().item()} "
                  f"cos={torch.nn.functional.cosine_similarity(a.float().flatten(),b.float().flatten(),dim=0).item():.9f}")

main()
