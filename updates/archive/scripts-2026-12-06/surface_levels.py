#!/usr/bin/env python3
"""按 level 统计 surfaces.yaml 的手法分布（P0-P4）。

判据（业主 P3）：每条都有 level、取值合法、脚本可统计。
"""
import sys
from collections import Counter
from pathlib import Path

import yaml

VALID = ("P0", "P1", "P2", "P3", "P4")
P = (Path(__file__).resolve().parents[1]
     / "Plugins/ops/skills/auto-iteration/references/surfaces.yaml")


def load() -> list:
    d = yaml.safe_load(P.read_text(encoding="utf-8"))
    return d if isinstance(d, list) else (d.get("surfaces") or [])


def main(argv=None) -> int:
    items = load()
    bad = [(it.get("id"), it.get("level")) for it in items
           if str(it.get("level")) not in VALID]
    cnt = Counter(str(it.get("level")) for it in items)
    print("surfaces: %d 条" % len(items))
    for lv in VALID:
        print("  %s  %2d 条" % (lv, cnt.get(lv, 0)))
    if bad:
        print("✗ 非法 level: %s" % bad, file=sys.stderr)
        return 1
    print("✓ level 覆盖 100%%，取值全部合法")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
