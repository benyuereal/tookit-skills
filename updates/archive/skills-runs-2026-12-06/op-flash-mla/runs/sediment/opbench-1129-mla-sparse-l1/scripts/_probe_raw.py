"""Does the raw .so entry differ from the python wrapper in traffic/correctness?

flash_mla_interface.flash_mla_sparse_fwd() does three extra things on gfx936:
  (a) _is_gfx936_tensor()        -> device property lookup (python)
  (b) skip_sort_for_small_d576   -> q.shape[0] <= 128
  (c) _safe_sort_sparse_indices_inplace -> a triton sort kernel, an extra
      full read+write of `indices` and an extra kernel launch
We are on gfx938, not gfx936, so (c) is NOT skipped; _should_sort_d576_sparse_prefill
matches H==64 or H<=16 and topk==2048. Our topk is 256, so it should NOT sort.
Verify, then measure wrapper vs raw.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _check_correct import build
from _ref_fp32 import ref_sparse_mla_fwd
import flash_mla, flash_mla.cuda as fc
import flash_mla.flash_mla_interface as fmi
SCALE=1.0/math.sqrt(640)

def main():
    q,kv,idx = build(512,16,8192,256)
    print("_should_sort_d576_sparse_prefill ->",
          fmi._should_sort_d576_sparse_prefill(q,kv,idx,512,None,None))
    print("_is_gfx936_tensor ->", fmi._is_gfx936_tensor(q),
          " device ->", torch.cuda.get_device_properties(0).gcnArchName)
    # was indices touched at all by the wrapper?  -> hash before/after
    h0 = idx.clone()
    fmi.flash_mla_sparse_fwd(q,kv,idx,SCALE,512); torch.cuda.synchronize()
    print("wrapper mutated indices ->", not torch.equal(h0, idx))

    ref,_,_ = ref_sparse_mla_fwd(q,kv,idx,SCALE)
    a,_,_ = fmi.flash_mla_sparse_fwd(q,kv,idx.clone(),SCALE,512)
    b,_,_ = fc.sparse_prefill_fwd(q,kv,idx.clone(),SCALE,512,None,None)
    torch.cuda.synchronize()
    print("wrapper vs raw  bit-exact ->", torch.equal(a,b),
          " max_abs ->", (a.float()-b.float()).abs().max().item())

    # Does the wrapper's `_safe_sort_sparse_indices` fire when topk==2048?
    q2,kv2,idx2 = build(128,16,8192,2048,pad_ratio=0.5)
    print("\ntopk=2048 H=16: _should_sort ->",
          fmi._should_sort_d576_sparse_prefill(q2,kv2,idx2,512,None,None))
    c0 = idx2.clone()
    fmi.flash_mla_sparse_fwd(q2,kv2,idx2,SCALE,512); torch.cuda.synchronize()
    print("  wrapper mutated indices (reorder/-1 to tail) ->", not torch.equal(c0, idx2))
    c0 = idx2.clone()
    fc.sparse_prefill_fwd(q2,kv2,idx2,SCALE,512,None,None); torch.cuda.synchronize()
    print("  raw mutated indices ->", not torch.equal(c0, idx2))

main()
