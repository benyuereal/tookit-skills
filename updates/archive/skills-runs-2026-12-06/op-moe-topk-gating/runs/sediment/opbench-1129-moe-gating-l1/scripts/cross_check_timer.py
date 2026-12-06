#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两种测量实现的交叉核对：卡内 ab.py 的 _measure vs scripts/timing.EventTimer。

为什么要做：同一天里同一个 aiter 调用被量出 19.6 / 22.2 / 28.8 / 30.9 µs，
如果连"哪套计时器报的"都分不清，报告里的数就不可审计。

本脚本在同一进程里**交替**跑两套实现，对同一个入口函数、同一形状：
  命题 A：两套实现有系统性偏差（那就只能留一套做结论）
  命题 B：偏差在噪声内（那就可以互换，报告里选一套并写明）

复跑：python3 -I scripts/cross_check_timer.py
"""
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402
from timing import EventTimer                # noqa: E402

CARD = ROOT / "skill" / "Plugins" / "ops" / "skills" / "op-softmax-topk-gating"
ROUNDS = 6


def _load_card_ab():
    spec = importlib.util.spec_from_file_location("card_ab", CARD / "bench" / "ab.py")
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(CARD))
    spec.loader.exec_module(m)
    return m


def main():
    ab = _load_card_ab()
    out = {"env": {"device": torch.cuda.get_device_name(0)}, "tiers": {}}

    for M in (128, 8192):
        x = G.make_inputs(M, E=64, seed=0)
        # card ab.py 的 _call 会按位置把输入喂给 fn；这里给一个吃 *a 的包装，
        # 两个计时器调用同一个入口函数（这是可比的前提）。
        def fn(_x=x, *a, **kw):
            return G.gating_topk_softmax(_x, k=8)

        inp = (x, {"M": M})

        a_vals, b_vals = [], []
        print("\n=== M=%d  交替 %d 轮 ===" % (M, ROUNDS), flush=True)
        for r in range(ROUNDS):
            b_med, b_mad = ab._measure(fn, inp, 3, 25.0, 100.0, "event_isolated")
            st = EventTimer().measure(fn, warmup=10, iters=50)
            a_vals.append(st["median_ms"])
            b_vals.append(b_med)
            print("  round %d: card_ab=%.5f (mad %.5f)   EventTimer=%.5f"
                  % (r, b_med, b_mad, st["median_ms"]), flush=True)

        ta, tb = statistics.median(a_vals), statistics.median(b_vals)
        tier = {
            "EventTimer_rounds": a_vals, "card_ab_rounds": b_vals,
            "EventTimer_median": ta, "card_ab_median": tb,
            "delta_pct": (tb - ta) / ta * 100,
            "EventTimer_spread_pct": (max(a_vals) / min(a_vals) - 1) * 100,
            "card_ab_spread_pct": (max(b_vals) / min(b_vals) - 1) * 100,
        }
        out["tiers"]["M%d" % M] = tier
        print("  ⇒ EventTimer=%.5f (极差 %.0f%%)  card_ab=%.5f (极差 %.0f%%)  差 %+.1f%%"
              % (ta, tier["EventTimer_spread_pct"], tb,
                 tier["card_ab_spread_pct"], tier["delta_pct"]), flush=True)
        del x

    (ROOT / "results" / "cross_check_timer.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/cross_check_timer.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())