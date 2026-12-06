import torch, traceback
import lightop
E,K=64,8
M=128
torch.manual_seed(0)
g = torch.randn(M,E,device="cuda",dtype=torch.float32)
bias = torch.zeros(E, device="cuda", dtype=torch.float32)

def try_call(name, fn):
    print("=== %s" % name, flush=True)
    try:
        out = fn()
        if isinstance(out,(tuple,list)):
            print("  OK ->", [type(x).__name__+str(tuple(x.shape)) for x in out], flush=True)
        else:
            print("  OK ->", type(out).__name__, tuple(out.shape), out.dtype, flush=True)
            if out.numel() and out.dtype in (torch.float32,):
                print("  row0:", [round(v,6) for v in out[0].flatten().tolist()][:10], flush=True)
    except Exception as e:
        print("  FAIL %s: %s" % (type(e).__name__, str(e)[:400]), flush=True)

try_call("moe_fuse_gate_per_gourp_topk(g,bias,1,8,0,0,1.0)",
         lambda: lightop.moe_fuse_gate_per_gourp_topk(g,bias,1,K,0,0,1.0))
try_call("moe_fused_gate_sqrtsoftplus(g,None,8,0,True,1.0,False)",
         lambda: lightop.moe_fused_gate_sqrtsoftplus(g,None,K,0,True,1.0,False))
try_call("topk(g,8)", lambda: lightop.topk(g, K))
try_call("topk(g,8,-1)", lambda: lightop.topk(g, K, -1))
