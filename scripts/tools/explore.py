#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""explore —— 没有候选时，从**通用信号**出题；不拒绝，也不放松六道门（**入口**）。
## 为什么需要它（2026-11-27 实测）
C 臂在三臂测试里**唯一一次**执行 loop.py 是：
loop.py -C Plugins/ops/skills/op-moe-topk-gating status
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "Plugins/ops/engine"

# 「按路径加载 engine 模块」只有 engine/_loader.py 一份实现（见其头注释：
# 失败时清理 sys.modules，避免半成品模块被后续调用拿到）。
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
from _loader import sibling as _engine  # noqa: E402

# 历史名字：既有脚本/测试点过这些名字，转发到新位置（同一批对象，不是副本）。
_signals = _engine("signals")
_propose = _engine("propose")
load_surfaces = _signals.load_surfaces
achieved_us = _signals.achieved_us
direction_budget = _signals.direction_budget
available_variants = _signals.available_variants
collect_signals = _signals.collect
propose = _propose.propose
render = _propose.render

def explore(card, shape=None, limit=5):
    return _engine("cli").explore_report(card, shape, limit)

def main(argv=None):
    return _engine("cli").main_explore(argv)

if __name__ == "__main__":
    raise SystemExit(main())
