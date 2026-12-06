#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨进程重复：同一个实现在 N 个独立进程里各测一遍，给出真实可复现区间。

为什么必须做：本卡是「主机派发 + 一次 launch」型的小算子，绝对值随主机状态
（CPU 频率 / 核迁移 / 其它进程）漂移，而**同一进程内**的交替比值稳定。
评审复测会在新进程里跑，所以报告必须给出跨进程区间，而不是一个漂亮数字。

每个子进程：测 op 与 empty（同进程交替），输出 op 的 median 与 op/empty 比值。
父进程汇总：绝对值区间 vs 比值区间 —— 对比两者就能说明"哪个量可信"。

复跑：python3 -I scripts/cross_process.py
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

CHILD = r'''
import json, sys
sys.path.insert(0, %r)
import torch
import gating_impl as G
from timing import EventTimer

M = %d
x = G.make_inputs(M, E=64, seed=0)
tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
op = lambda: G.gating_topk_softmax(x, k=8)
em = lambda: tiny.fill_(0.0)
R = %d
o, e = [], []
for _ in range(R):
    o.append(EventTimer().measure(op, warmup=10, iters=40)["median_ms"])
    e.append(EventTimer().measure(em, warmup=10, iters=40)["median_ms"])
print(json.dumps({"op": statistics.median(o) if False else o,
                  "empty": e,
                  "op_median": __import__("statistics").median(o),
                  "empty_median": __import__("statistics").median(e)}))
''' % (str(HERE), 0, 5)


def run_child(M, repeats=5):
    code = CHILD.replace("M = 0", "M = %d" % M).replace(
        "R = 5", "R = %d" % repeats)
    p = subprocess.run([sys.executable, "-I", "-c", code],
                       capture_output=True, text=True, cwd=str(ROOT))
    if p.returncode != 0:
        return None, (p.stdout or "") + (p.stderr or "")
    for ln in reversed((p.stdout or "").splitlines()):
        ln = ln.strip()
        if ln.startswith("{"):
            return json.loads(ln), ""
    return None, (p.stdout or "") + (p.stderr or "")


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    out = {"processes": N, "tiers": {}}
    for M in (128, 8192):
        ops, empties, ratios = [], [], []
        print("\n=== M=%d  跨 %d 个进程 ===" % (M, N), flush=True)
        for i in range(N):
            d, err = run_child(M)
            if d is None:
                print("  proc %d FAIL: %s" % (i, err[-300:]), flush=True)
                continue
            ops.append(d["op_median"])
            empties.append(d["empty_median"])
            r = d["op_median"] / d["empty_median"]
            ratios.append(r)
            print("  proc %d: op=%.5f ms  empty=%.5f ms  ratio=%.2f×"
                  % (i, d["op_median"], d["empty_median"], r), flush=True)
        tier = {
            "op_medians": ops, "empty_medians": empties, "ratios": ratios,
            "op_min": min(ops), "op_max": max(ops),
            "op_median": statistics.median(ops),
            "op_spread_pct": (max(ops) / min(ops) - 1) * 100,
            "ratio_median": statistics.median(ratios),
            "ratio_min": min(ratios), "ratio_max": max(ratios),
            "ratio_spread_pct": (max(ratios) / min(ratios) - 1) * 100,
        }
        out["tiers"]["M%d" % M] = tier
        print("  ⇒ 绝对值 %.5f ms（区间 %.5f~%.5f，极差 %.0f%%）"
              % (tier["op_median"], tier["op_min"], tier["op_max"],
                 tier["op_spread_pct"]), flush=True)
        print("  ⇒ op/empty 比值 %.2f×（区间 %.2f~%.2f，极差 %.0f%%）"
              % (tier["ratio_median"], tier["ratio_min"], tier["ratio_max"],
                 tier["ratio_spread_pct"]), flush=True)

    (ROOT / "results" / "cross_process.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/cross_process.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())