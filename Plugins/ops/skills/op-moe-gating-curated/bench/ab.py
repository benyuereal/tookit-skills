#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用 A/B 适配器 —— 由 `scripts/op_bootstrap.py` 拷进新卡的 bench/ab.py。

契约见 `engine/loop.py` 的 ADAPTER_AB：输出
    {"shape": {...}, "runs": [{"base_ms", "base_mad", "variants": [
        {"tag", "ms", "mad", "delta_pct", "significant", "why", "maxdiff", "rel"}]}]}

**为什么要有通用版**：新建卡（op_bootstrap）以前只生成 contract/shapes/
_common/SKILL/variants，没有 `bench/ab.py`，于是 `loop.py run` 直接拒绝
（"本卡没有 A/B 适配器"）——"建卡 → 闭环"这条链在最后一环断掉。
本文件只依赖卡自己的 `_common.py`（build_inputs / runner_kwargs /
get_runner / load_shape），所以对任何算子都成立。

口径：`--measure-mode event_isolated` 才可 claim（每次调用前后插 event +
synchronize）；`back_to_back` 只用来筛方向。base **每轮重测**。
"""
import argparse
import os
import json
import sys
from pathlib import Path

CARD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CARD))
_root = next((q for q in CARD.parents if os.path.isfile(os.path.join(str(q), "scripts", "opverify.py"))),
             CARD.parents[4])
sys.path.insert(0, str(_root / "scripts"))

import _common as C  # noqa: E402


def _mad(xs):
    med = _median(xs)
    return _median([abs(x - med) for x in xs]) if xs else 0.0


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _call(fn, inp):
    """本仓库的 build_inputs 约定：返回 (…输入, meta)。meta 不是张量就不传。"""
    try:
        import torch
        if inp and isinstance(inp[-1], dict):
            return fn(*inp[:-1])
    except Exception:  # noqa: BLE001
        pass
    return fn(*inp)


def _make_launcher(fn, inp):
    """把 (fn, inp) 解析成**零参可调用**：参数拼装只在建一次时发生。

    与 opbench `bench_std.py` 的 `fn = lambda: entry(x, w, i)` 同一层：
    热路径里不再出现 `isinstance` / 切片 / 参数展开（DISPATCH-19 §0.1）。
    """
    if inp and isinstance(inp[-1], dict):
        args = tuple(inp[:-1])
    else:
        args = tuple(inp)
    return lambda: fn(*args)


_LAST_ITERS = {"n": 0}          # 上一次 event_batched 的实际迭代数（写进 caliber）
BATCHED_ITERS = 50              # 与 opbench 固定 50 次一致（DISPATCH-19 §0.1）


def _measure(fn, inp, rounds, warmup_ms, rep_ms, mode):
    """返回 (median_ms, mad_ms, min_ms)。inp 的最后一项是输出/占位，不传进 fn。

    `min_ms` 单独采：median 受调度抖动影响，min 更接近真实可达（题面要求两者都记）。
    """
    if mode == "event_batched":
        # **与 opbench / harness/recheck 完全同协议**（2026-11-30 对齐）：
        # 每轮一个 event 对；循环内**不同步**；L2 flush 在 event 对之外；
        # 全部排完最后同步一次。这样量到的接近 GPU 时间，CPU 派发被排队掩盖。
        # 对比：event_isolated 每次调用都 synchronize，会把 Python/pybind
        # 派发（小算子上 15–25µs）算进区间，导致 38.6µs vs 9.3µs 这种假差距。
        import torch
        # 与 harness/recheck 一致：**固定 50 次**、10 次预热 —— 迭代数太少时
        # CPU 还没跑赢 GPU，量到的仍是派发间隙（实测 7 次 → 19µs，50 次 → 9µs）。
        # DISPATCH-19 §0.1：不再取 rounds*7，迭代数两边必须相同且 =50。
        iters = BATCHED_ITERS
        launch = _make_launcher(fn, inp)
        _LAST_ITERS["n"] = iters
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
        vals = [a.elapsed_time(b) for a, b in zip(starts, ends)]
        return _median(vals), _mad(vals), min(vals)

    if mode == "event_isolated":
        import torch

        launch = _make_launcher(fn, inp)

        def _timed():
            e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
            e1.record()
            launch()
            e2.record()
            torch.cuda.synchronize()
            return e1.elapsed_time(e2)

        for _ in range(5):          # warmup
            _timed()
        vals = [_timed() for _ in range(max(3, rounds * 7))]
        return _median(vals), _mad(vals), min(vals)

    # back_to_back：连续调用取中位；仅筛方向，不可 claim
    import torch
    launch = _make_launcher(fn, inp)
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
    return _median(vals), _mad(vals), min(vals)


def main(argv=None):
    p = argparse.ArgumentParser(description="通用 A/B 适配器（bootstrap 生成）")
    p.add_argument("--json", default=None)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--shape", default="s0")
    # **多档位**：题面给的是两个 uuid（pub-decode-128 / pub-prefill-8192），
    # 必须都测到且 axes 逐项一致。单 `--shape` 只出一档，交付物会缺档 ⇒ 判无效。
    # 逗号分隔即可：`--shapes pub-decode-128,pub-prefill-8192`。
    p.add_argument("--shapes", default=None,
                   help="逗号分隔的 shapes.yaml 档位名；给了就忽略 --shape")
    p.add_argument("--variants", required=True, help="逗号分隔的变体名")
    p.add_argument("--base", default="ref-heavy")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup-ms", type=float, default=25.0)
    p.add_argument("--rep-ms", type=float, default=100.0)
    p.add_argument("--measure-mode", default="event_isolated", dest="measure_mode",
                   choices=["back_to_back", "event_isolated", "event_batched", "end_to_end"])
    p.add_argument("--skip-preflight", action="store_true",
                   dest="skip_preflight",
                   help="跳过环境前置检查（**只在已手工验过环境时用**）")
    a = p.parse_args(argv)

    # DISPATCH-19 §0.1：口径五点。rounds 至少 3（只影响取多少轮，不影响单轮 50 次）。
    if a.rounds < 3:
        a.rounds = 3
    if a.measure_mode == "event_batched":
        print("prebind=yes iters=%d flush=outside sync=end" % BATCHED_ITERS, flush=True)

    # **默认跑前置检查**（scripts/bench_preflight.py）。
    # 2026-11-25 的 5 小时根因是「设备绑定方式」问题 —— 纯 torch 探活查不出，
    # 必须用自定义 kernel 试。默认检查是为了不依赖「谁记得跑」。
    # 想跳过必须显式 --skip-preflight，且那时测出的数字不可信。
    if not a.skip_preflight:
        try:
            from bench_preflight import preflight
        except ImportError:                                      # 没装检查器不阻塞
            preflight = None
        if preflight is not None and not preflight(
                device=getattr(a, "device", None)):
            print("✗ 前置检查未全过 —— 加 --skip-preflight 可强制继续，"
                  "但测出的数字不可信", file=sys.stderr)
            return 2

    shape_names = ([x.strip() for x in a.shapes.split(",") if x.strip()]
                   if a.shapes else [a.shape])

    runs = []
    shapes_meta = []
    ok_any = False
    for sname in shape_names:
        shape = C.load_shape(sname)
        params = dict(shape.get("params") or {})
        kw = C.runner_kwargs(params) if hasattr(C, "runner_kwargs") else {}
        inp = C.build_inputs(params, seed=a.seed, device=a.device)
        print("== shape=%s params=%s ==" % (sname, params), flush=True)

        row = {"skv": 0, "variants": [], "shape": sname, "params": params}
        try:
            bmed, bmad, bmin = _measure(C.get_runner(a.base, **kw), inp, a.rounds,
                                  a.warmup_ms, a.rep_ms, a.measure_mode)
        except Exception as e:  # noqa: BLE001
            print("base=%s 失败: %s: %s" % (a.base, type(e).__name__, e),
                  file=sys.stderr)
            return 1
        row["base_ms"], row["base_mad"], row["base_min_ms"] = bmed, bmad, bmin

        for tag in [x.strip() for x in a.variants.split(",") if x.strip()]:
            try:
                med, mad, vmin = _measure(C.get_runner(tag, **kw), inp, a.rounds,
                                    a.warmup_ms, a.rep_ms, a.measure_mode)
            except Exception as e:  # noqa: BLE001
                print("variant=%s 跳过: %s: %s" % (tag, type(e).__name__, e),
                      file=sys.stderr)
                continue
            delta = (med / bmed - 1.0) * 100.0 if bmed else None
            # 显著性：沿用本仓库的 3×MAD 判据（与 op-bench 一致）
            sig = (bmed and mad + bmad > 0
                   and abs(bmed - med) > 3.0 * max(mad, bmad))
            row["variants"].append({
                "tag": tag, "ms": med, "mad": mad, "min_ms": vmin, "delta_pct": delta,
                "significant": bool(sig),
                "why": "Δ=%.2f%% vs base=%.4fms（3×MAD 判据）" % (delta or 0, bmed),
                "maxdiff": None, "rel": None,
            })
            ok_any = True
            print("# [%s] %s: %.5fms (%.4fx) Δ=%.2f%% sig=%s"
                  % (sname, tag, med, (med / bmed) if bmed else 0, delta or 0, sig))
        runs.append(row)
        shapes_meta.append({"shape": sname, "params": params})

    # `shape` 保留（单档兼容）；`shapes` 是本次真的测了的档位列表。
    # write_bench_std 按 runs[].shape/params 逐档落行，所以两档会各写一行。
    out = {"shape": dict(C.load_shape(shape_names[0]),
                         shape=shape_names[0]),
           "shapes": shapes_meta,
           "measure_mode": a.measure_mode,
           "caliber": {"what": "op_call", "alloc": False, "state": "hot",
                       "rounds": a.rounds, "timer": "hip_event",
                       # DISPATCH-20 §1：两边是否都走预绑定。跨臂只比同档。
                       "wrapper": (C.wrapper_kind([a.base] + [x.strip() for x in
                                    a.variants.split(",") if x.strip()])
                                   if hasattr(C, "wrapper_kind") else "as-is"),
                       # event_batched 的真实迭代数（rounds 只是 ab 的参数名，
                       # 引擎写 bench_std 时要用**实际** iters，别写 rounds）
                       "iters": (_LAST_ITERS["n"] if _LAST_ITERS["n"] else a.rounds)},
           "runs": runs}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print("→ %s" % a.json)
    return 0 if ok_any else 1


if __name__ == "__main__":
    sys.exit(main())
