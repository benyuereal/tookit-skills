import torch, time
torch.manual_seed(0)
S,H,SKV,TOPK,D,DV,KVG = 512,16,8192,256,576,512,1
dev='cuda'
q = torch.randn((S,H,D),dtype=torch.bfloat16,device=dev)
kv = torch.randn((SKV,KVG,D),dtype=torch.bfloat16,device=dev)
idx = torch.stack([torch.randperm(SKV,device=dev)[:TOPK] for _ in range(S)]).to(torch.int32).unsqueeze(1).contiguous()
print('idx', tuple(idx.shape), idx.dtype, idx.is_contiguous())
scale = 1.0/(576+64)**0.5

import flash_mla
idx_copy = idx.clone()
t0=time.time()
out, mx, lse = flash_mla.flash_mla_sparse_fwd(q, kv, idx_copy, scale, d_v=DV)
torch.cuda.synchronize()
print('flash_mla ok', tuple(out.shape), out.dtype, tuple(mx.shape), tuple(lse.shape), 'first-call s', round(time.time()-t0,2))
print('idx mutated by flash_mla?', not torch.equal(idx, idx_copy))
print('out sample', out[0,0,:4].tolist(), 'lse', lse[0,:3].tolist())

import boltops.mla as bm
out2, mx2, lse2 = bm.flash_mla_sparse_fwd(q, kv, idx, scale, d_v=DV)
torch.cuda.synchronize()
print('boltops ok', tuple(out2.shape), out2.dtype)
print('out2 sample', out2[0,0,:4].tolist(), 'lse2', lse2[0,:3].tolist())
d = (out.float()-out2.float()).abs()
print('max_abs diff', d.max().item(), 'cos', torch.nn.functional.cosine_similarity(out.float().flatten(), out2.float().flatten(), dim=0).item())
