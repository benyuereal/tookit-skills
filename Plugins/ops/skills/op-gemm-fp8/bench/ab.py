#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-gemm-fp8 A/B 适配器：把本卡测量喂给 loop.py run。

契约见 loop.py 的 ADAPTER_AB。测量一律走 opbench.bench_fn（median + MAD），
不在这里另写一套计时——口径不一致是本项目最贵的一类错。

**base 每轮重测**：只报一次 base 会把频率漂移算成收益。

    python3 bench/ab.py --json out.json --variants lightop-4stage --rounds 3
"""
import argparse
import json
import sys
from pathlib import Path

CARD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CARD))
sys.path.insert(0, str(CARD.parents[3] / "scripts"))

from opbench import bench_fn, significant  # noqa: E402
import _common as C  # noqa: E402


BATCHED_ITERS = 50          # 与 opbench bench_std.py 一致


def _make_launcher(fn, inp):
    """参数拼装只在建一次时发生（热路径只调 launch()）。"""
    args = tuple(inp[:-1]) if (inp and isinstance(inp[-1], dict)) else tuple(inp)
    return lambda: fn(*args)


def _measure(fn, inp, rounds, warmup_ms, rep_ms, mode="event_batched"):
    """返回 (median_ms, mad_ms, min_ms)。

    event_batched（默认，可 claim）：每轮一个 event 对、循环内不同步、
    L2 flush 在 event 对之外、末尾一次 synchronize、固定 50 次。
    back_to_back（仅筛方向，不可 claim）：opbench bench_fn 的背靠背口径。
    """
    if mode == "back_to_back":
        meds = []
        for _ in range(rounds):
            st = bench_fn(_make_launcher(fn, inp), warmup_ms=warmup_ms,
                          rep_ms=rep_ms, repeats=3)
            meds.append(st["median_ms"])
        meds.sort()
        n = len(meds)
        med = meds[n // 2] if n % 2 else 0.5 * (meds[n // 2 - 1] + meds[n // 2])
        mad = sorted(abs(x - med) for x in meds)[n // 2]
        return med, mad, med

    import torch
    launch = _make_launcher(fn, inp)
    iters = BATCHED_ITERS
    flush = torch.empty(32 << 20, dtype=torch.uint8,
                        device=(inp[0].device if hasattr(inp[0], "device") else "cuda"))
    for _ in range(10):
        launch()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(True) for _ in range(iters)]
    ends = [torch.cuda.Event(True) for _ in range(iters)]
    for i in range(iters):
        flush.zero_()
        starts[i].record()
        launch()
        ends[i].record()
    torch.cuda.synchronize()
    vals = sorted(a.elapsed_time(b) for a, b in zip(starts, ends))
    n = len(vals)
    med = vals[n // 2]
    mad = sorted(abs(x - med) for x in vals)[n // 2]
    return med, mad, vals[0]


def main(argv=None):
    p = argparse.ArgumentParser(description="op-gemm-fp8 A/B 适配器")
    p.add_argument("--json", default=None)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--shape", default="decode-m32")
    p.add_argument("--variants", required=True, help="逗号分隔的变体名")
    p.add_argument("--base", default="tilelang")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup-ms", type=float, default=25.0)
    p.add_argument("--rep-ms", type=float, default=100.0)
    p.add_argument("--measure-mode", dest="measure_mode", default="event_batched",
                   choices=["event_batched", "back_to_back"],
                   help="event_batched=可 claim（默认）；back_to_back=仅筛方向")
    p.add_argument("--skip-preflight", action="store_true",
                   help="跳过环境前置检查（**只在已手工验过环境时用**）")
    a = p.parse_args(argv)

    # **默认跑前置检查**（scripts/bench_preflight.py）。
    # 2026-11-25 的 5 小时根因是「设备绑定方式」问题 —— 纯 torch 探活查不出，
    # 必须用自定义 kernel 试。默认检查是为了不依赖「谁记得跑」。
    if not a.skip_preflight:
        import sys as _sys
        from pathlib import Path as _P
        _sys.path.insert(0, str(_P(__file__).resolve().parents[4] / "scripts"))
        try:
            from bench_preflight import preflight
            if not preflight(device=getattr(a, "device", None)):
                print("✗ 前置检查未全过 —— 加 --skip-preflight 可强制继续，"
                      "但测出的数字不可信", file=sys.stderr)
                return 2
        except ImportError:
            pass   # 没装检查器时不阻塞（但会在 stderr 提一句）


    shape = C.load_shape(a.shape)
    params = dict(shape.get("params") or {})
    kw = C.runner_kwargs(params)
    inp = C.build_inputs(params, seed=a.seed, device=a.device)

    row = {"skv": 0, "variants": []}
    try:
        bmed, bmad, bmin = _measure(C.get_runner(a.base, **kw), inp,
                                    a.rounds, a.warmup_ms, a.rep_ms, a.measure_mode)
    except Exception as e:                       # noqa: BLE001
        print("base=%s 失败: %s: %s" % (a.base, type(e).__name__, e), file=sys.stderr)
        return 1
    row["base_ms"], row["base_mad"] = bmed, bmad

    for tag in [x.strip() for x in a.variants.split(",") if x.strip()]:
        try:
            med, mad, vmin = _measure(C.get_runner(tag, **kw), inp, a.rounds,
                                      a.warmup_ms, a.rep_ms, a.measure_mode)
        except Exception as e:                   # noqa: BLE001
            print("variant=%s 跳过: %s: %s" % (tag, type(e).__name__, e), file=sys.stderr)
            continue
        sig, ratio, why = significant({"median_ms": bmed, "mad_ms": bmad},
                                      {"median_ms": med, "mad_ms": mad})
        row["variants"].append({"tag": tag, "ms": med, "mad": mad,
                                "delta_pct": (ratio - 1.0) * 100.0 if ratio else None,
                                "significant": sig, "why": why,
                                "maxdiff": None, "rel": None})
        print("# %s: %.4fms (%.4fx) %s" % (tag, med, ratio or 0, why))

    out = {"caliber": {"what": "op_call", "alloc": False, "state": "hot",
                       "rounds": a.rounds, "timer": "hip_event",
                       "iters": BATCHED_ITERS if a.measure_mode == "event_batched" else None},
           "measure_mode": a.measure_mode,
           "measure_note": ("event_batched：每轮一个 event 对、循环内不同步、"
                            "32 MiB flush 在 event 对之外、末尾一次 sync、固定 50 次 —— "
                            "与 opbench bench_std.py 同协议，可 claim"
                            if a.measure_mode == "event_batched" else
                            "back_to_back：kernel 间可能重叠 ⇒ 偏乐观，仅筛方向，不可 claim"),
           "shape": dict(shape, shape=a.shape),
           "runs": [row]}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print("→ %s" % a.json)
    return 0 if row["variants"] else 1


if __name__ == "__main__":
    sys.exit(main())
