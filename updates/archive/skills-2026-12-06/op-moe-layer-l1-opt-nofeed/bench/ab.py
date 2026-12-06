#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-moe-layer-l1-opt-nofeed 的 A/B 适配器 —— **薄适配**：通用实现在 `skills/_shared/bench_ab.py`。

为什么薄：19 张卡的 `bench/ab.py` 曾各抄一份 150~260 行的计时循环，口径漂移过一次
（iters 取 rounds*7、没有 event_batched、base 不每轮重测）。现在协议只有一份：
event_isolated / event_batched / end_to_end 可 claim，back_to_back 只筛方向；
rounds 下限 3；base 每轮重测；真实迭代数写进 caliber.iters。

契约见 `engine/loop.py` 的 ADAPTER_AB。
"""
import os
import sys
from pathlib import Path

CARD = Path(__file__).resolve().parents[1]
_root = next((q for q in CARD.parents
              if os.path.isfile(os.path.join(str(q), "scripts", "opverify.py"))), None)
if _root is None:
    raise RuntimeError(
        "卡必须在仓库树内（找不到 <repo>/scripts/opverify.py）：%s —— "
        "把卡放到 <repo>/Plugins/ops/skills/ 下再跑" % CARD)
_SHARED = CARD.parents[1] / "_shared"
for _p in (str(_SHARED), str(_root / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_ab as _ab  # noqa: E402


def main(argv=None):
    a = _ab.parse_args(argv, description="op-moe-layer-l1-opt-nofeed A/B 适配器")
    # **默认跑前置检查**（scripts/bench_preflight.py）：2026-11-25 的 5 小时根因
    # （设备绑定方式）本来 30 秒能查出来。想跳过必须显式 --skip-preflight，
    # 且那时测出的数字不可信。
    if not a.skip_preflight:
        try:
            from bench_preflight import preflight
        except ImportError:                                  # 没装检查器不阻塞
            preflight = None
        if preflight is not None and not preflight(device=getattr(a, "device", None)):
            print("✗ 前置检查未全过 —— 加 --skip-preflight 可强制继续，"
                  "但测出的数字不可信", file=sys.stderr)
            return 2
    return _ab.run(a, CARD)


if __name__ == "__main__":
    sys.exit(main())
