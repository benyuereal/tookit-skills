"""Correctness of each candidate vs a chunked fp32 reference, incl. edge cases."""
import sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ref_fp32 import ref_sparse_mla_fwd

DEV='cuda'; DT=torch.bfloat16
SCALE = 1.0/math.sqrt(576+64)

def build(S,H,SKV,TOPK,pad_ratio=0.0,pad_pos='tail',distinct=True,seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn((S,H,576), generator=g, device=DEV, dtype=torch.float32).to(DT)
    kv = torch.randn((SKV,1,576), generator=g, device=DEV, dtype=torch.float32).to(DT)
    k = TOPK - int(round(TOPK*pad_ratio))
    idx = torch.full((S,1,TOPK), -1, dtype=torch.int32, device=DEV)
    for t in range(S):
        if distinct and SKV >= TOPK:
            pick = torch.randperm(SKV, generator=g, device=DEV)[:k]
        else:
            pick = torch.randint(0, SKV, (k,), generator=g, device=DEV)
        if pad_pos=='tail': idx[t,0,:k] = pick
        else:               idx[t,0,TOPK-k:] = pick
    return q, kv, idx

def metrics(out, ref):
    a = out.to(torch.float32); b = ref.to(torch.float32)
    max_abs = (a-b).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    return max_abs, cos

def run_case(name, q, kv, idx, runners):
    ref,_,_ = ref_sparse_mla_fwd(q, kv, idx, SCALE)
    print(f"\n--- {name}: q{tuple(q.shape)} kv{tuple(kv.shape)} idx{tuple(idx.shape)} "
          f"pad={float((idx<0).float().mean()):.2f} ---")
    res={}
    for rname, fn in runners.items():
        idx_copy = idx.clone()   # every impl gets its own copy: flash_mla may normalise in place
        try:
            out,_,_ = fn(q, kv, idx_copy, SCALE, 512)
            ma, cos = metrics(out, ref)
            ok = bool(ma<=2e-3 and cos>=0.9999)
            res[rname]={'max_abs':ma,'cosine':cos,'ok':ok}
            print(f"  {rname:12s} max_abs={ma:.3e}  cos={cos:.8f}  {'PASS' if ok else 'FAIL'}")
        except Exception as e:
            res[rname]={'error':f"{type(e).__name__}: {e}"}
            print(f"  {rname:12s} ERROR {type(e).__name__}: {str(e)[:160]}")
    return res

def main():
    import flash_mla
    import boltops.mla as bm
    runners = {
        'flash_mla': flash_mla.flash_mla_sparse_fwd,
        'boltops':   bm.flash_mla_sparse_fwd,
    }
    cases = []
    cases.append(('S512 full-valid distinct', build(512,16,8192,256)))
    cases.append(('S512 50% tail-pad',         build(512,16,8192,256,pad_ratio=0.5)))
    cases.append(('S512 1-valid-slot',         build(64,16,8192,256,pad_ratio=255/256)))
    # head-padded -1 (tilelang breaks here; flash_mla is documented to be fine)
    cases.append(('S512 50% head-pad',         build(512,16,8192,256,pad_ratio=0.5,pad_pos='head')))
    # out-of-range sentinel: >= SKV must be treated as invalid, same as -1
    q,kv,idx = build(128,16,8192,256,pad_ratio=0.5)
    idx_bad = idx.clone(); idx_bad[idx_bad==-1] = 999999
    cases.append(('S128 half >=SKV sentinel', (q,kv,idx_bad)))
    # min shape
    cases.append(('S1 topk=1',  build(1,16,8192,1)))
    all_res={}
    for cname,(q,kv,idx) in cases:
        all_res[cname]=run_case(cname,q,kv,idx,runners)
    # determinism (bit-exact) for the winner
    print("\n--- determinism (5 repeats, bit-exact) ---")
    q,kv,idx = build(512,16,8192,256)
    for rname,fn in runners.items():
        outs=[fn(q,kv,idx.clone(),SCALE,512)[0] for _ in range(5)]
        same = all(torch.equal(outs[0],o) for o in outs[1:])
        print(f"  {rname:12s} bit-exact={same}")
        all_res.setdefault('determinism',{})[rname]=bool(same)
    # does each impl mutate indices?
    print("\n--- input mutation ---")
    q,kv,idx = build(64,16,8192,256,pad_ratio=0.5)
    for rname,fn in runners.items():
        c=idx.clone(); fn(q,kv,c,SCALE,512); torch.cuda.synchronize()
        print(f"  {rname:12s} mutates_indices={not torch.equal(idx,c)}")
    json.dump(all_res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','_correct.json'),'w'),
              indent=2, default=str)

main()
