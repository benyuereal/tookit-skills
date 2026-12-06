import argparse
import json
import sys
from pathlib import Path
BATCHED_ITERS = 50
_LAST_ITERS = {"n": 0}
def parse_args(argv=None, description="通用 A/B 适配器"):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--json", default=None)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--shape", default="s0")
    p.add_argument("--shapes", default=None,
                   help="逗号分隔的形状名（覆盖 --shape；各自出一个 run）")
    p.add_argument("--variants", required=True, help="逗号分隔的变体名")
    p.add_argument("--base", default="ref-heavy")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup-ms", type=float, default=25.0)
    p.add_argument("--rep-ms", type=float, default=100.0)
    p.add_argument("--measure-mode", default="event_isolated", dest="measure_mode",
                   choices=["back_to_back", "event_isolated", "event_batched", "end_to_end"])
    p.add_argument("--repeat", type=int, default=None, help="已废弃，兼容旧 bench_args")
    p.add_argument("--skip-preflight", action="store_true", dest="skip_preflight",
                   help="跳过环境前置检查（只在已手工验过环境时用）")
    a = p.parse_args(argv)
    if a.rounds < 3:
        a.rounds = 3
    return a
def tags_of(a):
    return [x.strip() for x in a.variants.split(",") if x.strip()]
def shape_names(a):
    return ([x.strip() for x in a.shapes.split(",") if x.strip()]
            if a.shapes else [a.shape])
def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return 0.0, 0.0
    med = xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])
    mad = sorted(abs(x - med) for x in xs)[n // 2]
    return med, mad
def _make_launcher(fn, inp):
    """把 (fn, inp) 解析成零参可调用：参数拼装只在建一次时发生。"""
    args = tuple(inp[:-1]) if (inp and isinstance(inp[-1], dict)) else tuple(inp)
    return lambda: fn(*args)
def _measure(fn, inp, rounds, mode):
    """返回 (median_ms, mad_ms, min_ms)。inp 的最后一项是输出/占位，不传进 fn。"""
    import torch
    launch = _make_launcher(fn, inp)
    if mode == "event_batched":
        iters = BATCHED_ITERS
        _LAST_ITERS["n"] = iters
        dev = inp[0].device if hasattr(inp[0], "device") else "cuda"
        flush = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
        for _ in range(10):
            launch()
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(True) for _ in range(iters)]
        ends = [torch.cuda.Event(True) for _ in range(iters)]
        for i in range(iters):
            flush.zero_()          # 在 event 对之外
            starts[i].record()
            launch()
            ends[i].record()
        torch.cuda.synchronize()   # 循环内不同步，末尾一次
        vals = [s.elapsed_time(e) for s, e in zip(starts, ends)]
        med, mad = _median(vals)
        return med, mad, min(vals)
    if mode == "event_isolated":
        def _timed():
            e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
            e1.record()
            launch()
            e2.record()
            torch.cuda.synchronize()
            return e1.elapsed_time(e2)
        for _ in range(5):
            _timed()
        vals = [_timed() for _ in range(max(3, rounds * 7))]
        _LAST_ITERS["n"] = len(vals)
        med, mad = _median(vals)
        return med, mad, min(vals)
    for _ in range(5):
        launch()
    torch.cuda.synchronize()
    vals = []
    for _ in range(max(3, rounds * 7)):
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record()
        for _ in range(3):
            launch()
        e2.record()
        torch.cuda.synchronize()
        vals.append(e1.elapsed_time(e2) / 3.0)
    _LAST_ITERS["n"] = max(3, rounds * 7) // 3
    med, mad = _median(vals)
    return med, mad, min(vals)
def _call(fn, inp):
    """build_inputs 约定返回 (…输入, meta)；meta 不是张量就不传。"""
    if inp and isinstance(inp[-1], dict):
        return fn(*inp[:-1])
    return fn(*inp)
def run(a, card, common=None):
    """按契约跑一轮 A/B，写 --json（可选），返回进程码。"""
    sys.path.insert(0, str(card))
    import _common as C  # noqa: E402  卡自己的 adapter（build_inputs / get_runner）
    names = shape_names(a)
    tags = tags_of(a)
    if not tags:
        print("--variants 为空：本适配器只测显式点名的变体，不猜", file=sys.stderr)
        return 2
    runs, first_shape = [], None
    for nm in names:
        shape = C.load_shape(nm)
        params = dict(shape.get("params") or {})
        kw = C.runner_kwargs(params) if hasattr(C, "runner_kwargs") else {}
        inp = C.build_inputs(params, seed=a.seed, device=a.device)
        if first_shape is None:
            first_shape = dict(shape, shape=nm)
        row = {"shape": nm, "params": params, "skv": 0, "variants": []}
        try:
            bmed, bmad, bmin = _measure(C.get_runner(a.base, **kw), inp,
                                        a.rounds, a.measure_mode)
        except Exception as e:  # noqa: BLE001
            print("base=%s @%s 失败: %s: %s" % (a.base, nm, type(e).__name__, e),
                  file=sys.stderr)
            return 1
        row["base_ms"], row["base_mad"], row["base_min_ms"] = bmed, bmad, bmin
        for tag in tags:
            try:
                med, mad, vmin = _measure(C.get_runner(tag, **kw), inp,
                                          a.rounds, a.measure_mode)
            except Exception as e:  # noqa: BLE001
                print("variant=%s @%s 跳过: %s: %s" % (tag, nm, type(e).__name__, e),
                      file=sys.stderr)
                continue
            delta = (med / bmed - 1.0) * 100.0 if bmed else None
            sig = bool(bmed and mad + bmad > 0 and abs(bmed - med) > 3.0 * max(mad, bmad))
            row["variants"].append({
                "tag": tag, "ms": med, "mad": mad, "min_ms": vmin, "delta_pct": delta,
                "significant": sig,
                "reason": "Δ=%.2f%% vs base=%.4fms（3×MAD 判据）" % (delta or 0, bmed),
                "maxdiff": None, "rel": None,
            })
            print("# %s @%s: %.4fms (%.4fx) Δ=%.2f%% sig=%s"
                  % (tag, nm, med, (med / bmed) if bmed else 0, delta or 0, sig))
        runs.append(row)
    out = {"shape": first_shape,
           "measure_mode": a.measure_mode,
           "caliber": {"what": "op_call", "alloc": False, "state": "hot",
                       "rounds": a.rounds, "timer": "hip_event",
                       "iters": (_LAST_ITERS["n"] if _LAST_ITERS["n"] else a.rounds),
                       "wrapper": (C.wrapper_kind([a.base] + tags)
                                   if hasattr(C, "wrapper_kind") else "as-is")},
           "runs": runs}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print("→ %s" % a.json)
    return 0 if runs and all(r["variants"] for r in runs) else 1