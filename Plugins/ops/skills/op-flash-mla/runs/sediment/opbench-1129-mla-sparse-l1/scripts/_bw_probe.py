"""Read-only streaming peak on this box, this session: calibrates the 1870 GB/s denominator."""
import torch, triton, triton.language as tl, json

@triton.jit
def _read_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o = tl.arange(0, BLOCK)
    base = pid * BLOCK
    v = tl.load(x_ptr + base + o, mask=base + o < n, other=0.)
    tl.store(out_ptr + pid, tl.sum(v.to(tl.float32)))

def main():
    n = 1 << 30                                    # 1 Gi bf16 = 2 GiB
    x = torch.ones(n, dtype=torch.bfloat16, device='cuda')
    BLOCK = 8192
    grid = (triton.cdiv(n, BLOCK),)
    out = torch.empty(grid[0], dtype=torch.float32, device='cuda')
    for _ in range(5):
        _read_kernel[grid](x, out, n, BLOCK)
    torch.cuda.synchronize()
    ts = []
    for _ in range(30):
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record(); _read_kernel[grid](x, out, n, BLOCK); e2.record()
        torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))
    ts.sort(); med = ts[len(ts)//2]
    gbs_med, gbs_min = n*2/med*1e-6, n*2/ts[0]*1e-6
    r = dict(tensor_mb=n*2/2**20, iters=30, median_ms=round(med,5), min_ms=round(ts[0],5),
             gbs_median=round(gbs_med,1), gbs_min=round(gbs_min,1),
             denominator_gbs=1870.0, achieved_over_denominator=round(gbs_med/1870.0,4))
    print(json.dumps(r, indent=2))
    json.dump(r, open('results/_bw_probe.json','w'), indent=2)

main()
