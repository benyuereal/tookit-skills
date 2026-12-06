#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最小 GPU 探活：逐级加复杂度，定位"从哪一步开始崩"。

用法：python3 -I scripts/smoke_gpu.py
每一步单独 flush 输出；崩了就停在那一步（VMFault 会带走进程）。
"""
import torch

print("torch", torch.__version__, flush=True)
print("devices", torch.cuda.device_count(), flush=True)
print("name", torch.cuda.get_device_name(0), flush=True)
free, total = torch.cuda.mem_get_info()
print("mem free/total = %.2f / %.2f GiB" % (free / 2**30, total / 2**30), flush=True)

print("step1 tensor fill ...", flush=True)
a = torch.zeros(1024, device="cuda", dtype=torch.float32)
torch.cuda.synchronize()
print("  ok  a.sum=%s" % a.sum().item(), flush=True)

print("step2 randn+copy ...", flush=True)
b = torch.randn(128, 64, device="cuda", dtype=torch.float32)
c = b + 1.0
torch.cuda.synchronize()
print("  ok  c[0,0]=%.6f" % c[0, 0].item(), flush=True)

print("step3 softmax dim=-1 [128,64] ...", flush=True)
p = torch.softmax(b, dim=-1)
torch.cuda.synchronize()
print("  ok  rowsum=%.6f" % p[0].sum().item(), flush=True)

print("step4 topk [128,64] k=8 ...", flush=True)
v, i = torch.topk(p, 8, dim=-1, largest=True, sorted=True)
torch.cuda.synchronize()
print("  ok  idx0=%s" % i[0].tolist(), flush=True)

print("step5 topk on [8192,64] ...", flush=True)
big = torch.randn(8192, 64, device="cuda", dtype=torch.float32)
pb = torch.softmax(big, dim=-1)
vb, ib = torch.topk(pb, 8, dim=-1, largest=True, sorted=True)
torch.cuda.synchronize()
print("  ok  idx0=%s" % ib[0].tolist(), flush=True)

print("ALL STEPS OK", flush=True)