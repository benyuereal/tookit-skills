#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""入口内各步骤的微成本：找出 2.9 µs 税花在哪。

对每个候选"步"，量纯 Python 层面的成本（不发 kernel）。
这样能判断优化入口是否值得，以及收益上限。

复跑：python3 -I scripts/micro_entry.py
"""
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402


def t_us(fn, n=200000):
    for _ in range(2000):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    return (t1 - t0) / n * 1e6


def main():
    x = G.make_inputs(128, E=64, seed=0)
    dev = x.device
    key_str = (128, 8, str(dev))
    key_obj = (128, 8, dev)
    cache = {(128, 8, dev): ("w", "i", "t")}

    rows = {
        "noop": lambda: None,
        "x.shape[0]": lambda: x.shape[0],
        "x.device": lambda: x.device,
        "str(x.device)": lambda: str(x.device),
        "tuple_key_str": lambda: (128, 8, str(x.device)),
        "tuple_key_dev": lambda: (128, 8, x.device),
        "dict_get_str": lambda: G._CACHE.get(key_str),
        "dict_get_dev": lambda: cache.get((128, 8, dev)),
        "bool(False)": lambda: bool(False),
        "global_lookup": lambda: G._OP,
        "shape_unpack": lambda: x.shape,
    }
    out = {"rows": {}}
    print("%-20s %10s" % ("step", "us"), flush=True)
    for name, fn in rows.items():
        us = t_us(fn)
        out["rows"][name] = us
        print("%-20s %10.4f" % (name, us), flush=True)

    (ROOT / "results" / "micro_entry.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/micro_entry.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())