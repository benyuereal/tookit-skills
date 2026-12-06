#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-moe-layer-l1-opt-nofeed 的精度适配器 —— **薄适配**：通用实现在 `skills/_shared/acc_probe.py`。

ADAPTER_ACC 契约（qscale 结构 + ULP 判据 + 多输出取最差）只有一份。
文件不存在时 loop.py 的精度检查会被**静默跳过**（acc_ok 恒 False），所以保留本入口。
"""
import sys
from pathlib import Path

CARD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CARD.parents[1] / "_shared"))

from acc_probe import run as _run  # noqa: E402


def main(argv=None):
    return _run(argv, CARD)


if __name__ == "__main__":
    sys.exit(main())
