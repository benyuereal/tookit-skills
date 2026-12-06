#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""二分定位：探针里到底哪一行触发 VMFault。

每步都 synchronize + flush；崩了就停在那一行。
"""
import sys

import torch

E, K, M = 64, 8, 128


def step(name, fn):
    print("--- %s ..." % name, end="", flush=True)
    r = fn()
    torch.cuda.synchronize()
    print(" ok", flush=True)
    return r


torch.manual_seed(0)
g = torch.randn(M, E, device="cuda", dtype=torch.float32)
print("g ready", g.shape, g.dtype, flush=True)

gf = step("g.float()", lambda: g.float())
p = step("softmax(dim=-1)", lambda: torch.softmax(gf, dim=-1))
v, i = step("topk(k=8)", lambda: torch.topk(p, K, dim=-1, largest=True, sorted=True))
print("  i dtype=%s" % i.dtype, flush=True)
i32 = step("i.to(int32)", lambda: i.to(torch.int32))
i64 = step("i32.long()", lambda: i32.long())
sorted_v = step("i32.sort(1).values", lambda: i32.sort(1).values)
eq = step("torch.equal", lambda: torch.equal(sorted_v, i32))
w = step("randn_like w", lambda: torch.randn(M, K, device="cuda", dtype=torch.float32))
gathered = step("gather(w,1,i64)", lambda: torch.gather(w, 1, i64))
step("gathered-w", lambda: (gathered - gathered))
step("w[0].tolist()", lambda: w[0].tolist())
step("w.sum(1).min()", lambda: w.sum(1).min())
print("ALL OK", flush=True)