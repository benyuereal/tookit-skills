#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用 A/B 适配器 —— 由 `scripts/op_bootstrap.py` 拷进新卡的 bench/ab.py。

契约见 `engine/loop.py` 的 ADAPTER_AB：输出
    {"shape": {...}, "runs": [{"base_ms", "base_mad", "variants": [
        {"tag", "ms", "mad", "delta_pct", "significant", "reason", "maxdiff", "rel"}]}]}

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
# 卡必须落在仓库树里：往外找 `<repo>/scripts/opverify.py`。
# 找不到时**说清楚**，不要用 parents[4] 兜底 —— 树浅一层就抛 IndexError，
# 复现的人只看到 "IndexError: 4"，不知道该把卡放回仓库（2026-12-02 实测）。
_root = next((q for q in CARD.parents if os.path.isfile(os.path.join(str(q), "scripts", "opverify.py"))), None)
if _root is None:
    raise RuntimeError(
        "卡必须在仓库树内（找不到 <repo>/scripts/opverify.py）：%s —— "
        "把卡放到 <repo>/Plugins/ops/skills/ 下再跑" % CARD)
sys.path.insert(0, str(_root / "scripts"))

import _common as C  # noqa: E402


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
    if inp and isinstance(inp[-1], dict):
        args = tuple(inp[:-1])
    else:
        args = tuple(inp)
    return lambda: fn(*args)


BATCHED_ITERS = 50          # 与 opbench bench_std.py 一致（DISPATCH-20 §2）
_LAST_ITERS = {"n": 0}


def _measure(fn, inp, rounds, warmup_ms, rep_ms, mode):
    """返回 (median_ms, mad_ms, min_ms)。inp 的最后一项是输出/占位，不传进 fn。

    event_batched 的四条固定（DISPATCH-20 §2）：
      flush 在 event 对**外**、循环内**不 sync**、末尾**一次** synchronize、
      median 与 min 都落盘。
    """
    if mode == "event_batched":
        import torch
        iters = BATCHED_ITERS
        _LAST_ITERS["n"] = iters
        launch = _make_launcher(fn, inp)
        flush = torch.empty(32 << 20, dtype=torch.uint8,
                            device=(inp[0].device if hasattr(inp[0], "device") else "cuda"))
        for _ in range(10):         # warmup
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
        vals = [a.elapsed_time(b) for a, b in zip(starts, ends)]
        med, mad = _median(vals)
        return med, mad, min(vals)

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
        # **必须记下真实迭代数**：不记的话 bench_std.iters 会退回 rounds(=3)，
        # 而实际测了 21 次 —— 「0.1864 是 3 次还是 21 次的中位」就答不出来
        # （2026-12-02 评估实测：24 条记录里 iters 全缺）。
        _LAST_ITERS["n"] = len(vals)
        med, mad = _median(vals)
        return med, mad, min(vals)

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
    med, mad = _median(vals)
    return med, mad, min(vals)


def main(argv=None):
    p = argparse.ArgumentParser(description="通用 A/B 适配器（bootstrap 生成）")
    p.add_argument("--json", default=None)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--shape", default="s0")
    # 题面往往有多档（pub-2048 / pub-4096）。**一档一个 run**，因为
    # `loop.py write_bench_std` 是按 runs[] 里的 shape/params 出 uuid 的 ——
    # 只测一档会让交付物少一半，或被误判成 uuid 不合题面。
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
    p.add_argument("--skip-preflight", action="store_true",
                   dest="skip_preflight",
                   help="跳过环境前置检查（**只在已手工验过环境时用**）")
    a = p.parse_args(argv)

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

    if a.rounds < 3:                     # DISPATCH-20 §2：rounds 下限 3
        a.rounds = 3

    names = ([x.strip() for x in a.shapes.split(",") if x.strip()]
             if a.shapes else [a.shape])
    tags = [x.strip() for x in a.variants.split(",") if x.strip()]

    runs, first_shape = [], None
    for nm in names:
        shape = C.load_shape(nm)
        params = dict(shape.get("params") or {})
        kw = C.runner_kwargs(params) if hasattr(C, "runner_kwargs") else {}
        inp = C.build_inputs(params, seed=a.seed, device=a.device)
        if first_shape is None:
            first_shape = dict(shape, shape=nm)

        # 每档带自己的名字与参数：write_bench_std 靠它们出 uuid。
        row = {"shape": nm, "params": params, "skv": 0, "variants": []}
        try:
            bmed, bmad, bmin = _measure(C.get_runner(a.base, **kw), inp, a.rounds,
                                        a.warmup_ms, a.rep_ms, a.measure_mode)
        except Exception as e:  # noqa: BLE001
            print("base=%s @%s 失败: %s: %s" % (a.base, nm, type(e).__name__, e),
                  file=sys.stderr)
            return 1
        row["base_ms"], row["base_mad"], row["base_min_ms"] = bmed, bmad, bmin

        for tag in tags:
            try:
                med, mad, vmin = _measure(C.get_runner(tag, **kw), inp, a.rounds,
                                          a.warmup_ms, a.rep_ms, a.measure_mode)
            except Exception as e:  # noqa: BLE001
                print("variant=%s @%s 跳过: %s: %s" % (tag, nm, type(e).__name__, e),
                      file=sys.stderr)
                continue
            delta = (med / bmed - 1.0) * 100.0 if bmed else None
            # 显著性：沿用本仓库的 3×MAD 判据（与 op-bench 一致）
            sig = (bmed and mad + bmad > 0 and abs(bmed - med) > 3.0 * max(mad, bmad))
            row["variants"].append({
                "tag": tag, "ms": med, "mad": mad, "min_ms": vmin, "delta_pct": delta,
                "significant": bool(sig),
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
                       # 实际迭代数（引擎写 bench_std 用它，不写 rounds）
                       "iters": (_LAST_ITERS["n"] if _LAST_ITERS["n"] else a.rounds),
                       "wrapper": (C.wrapper_kind([a.base] + [x.strip() for x in
                                    a.variants.split(",") if x.strip()])
                                   if hasattr(C, "wrapper_kind") else "as-is")},
           "runs": runs}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print("→ %s" % a.json)
    return 0 if runs and all(r["variants"] for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
