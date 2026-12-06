"""Chunked fp32 reference for sparse MLA forward (never materialises [S, SKV])."""
import torch

def ref_sparse_mla_fwd(q, kv, indices, sm_scale, d_v=512, chunk=64):
    """q:[S,H,576] kv:[SKV,G,576] indices:[S,G,topk] -> out:[S,H,512] fp32.

    Invalid slot = index < 0 OR index >= SKV (flash_mla convention). The tail
    (last 64 dims of kv) only feeds the score; the output reads the first d_v.
    """
    S, H, d_qk = q.shape
    SKV, G, _ = kv.shape
    assert G == 1, "this reference only covers kv_group=1"
    topk = indices.shape[-1]
    outs = []
    for i0 in range(0, S, chunk):
        i1 = min(i0 + chunk, S)
        qi = q[i0:i1].to(torch.float32)                      # [s,H,d_qk]
        ii = indices[i0:i1, 0, :]                            # [s,topk]
        valid = (ii >= 0) & (ii < SKV)
        safe = torch.where(valid, ii, torch.zeros_like(ii))
        kn = kv[safe, 0, :].to(torch.float32)                # [s,topk,d_qk]
        v = kn[..., :d_v]                                    # [s,topk,d_v]
        sc = torch.einsum('shd,std->sht', qi, kn) * sm_scale  # [s,H,topk]
        sc = sc.masked_fill(~valid[:, None, :], float('-inf'))
        # rows with zero valid slots -> all -inf; softmax would be nan, define as 0
        m = sc.max(dim=-1, keepdim=True).values
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp(sc - m)                                 # [-inf] -> 0
        l = p.sum(dim=-1, keepdim=True)
        p = p / torch.where(l > 0, l, torch.ones_like(l))
        outs.append(torch.einsum('sht,std->shd', p, v))
    return torch.cat(outs, dim=0), None, None
