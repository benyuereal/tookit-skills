#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给**旧**的 `bench_std.json` 补一个诚实的标记：不可比。

为什么不是"补全五元组"
----------------------
旧文件里没有 sclk、没有窗口、没有代码 md5 —— 那些信息**当时就没记**。
现在补出来的任何一个值都是编的。PLAN-CALIBER-STAMP §7 写得很清楚：
**宁可标不可比，不给旧数据编造 sclk/窗口。**

所以本脚本只做一件事：没有五元组的文件 → 加

    "comparable": false,
    "comparable_reason": "pre-stamp"

**不改任何数字**（median/min/iters/shapes 一个字节都不动）。

用法
----
    python3 -I scripts/caliber_stamp.py --dry-run          # 只列出会被标的
    python3 -I scripts/caliber_stamp.py                    # 真写
    python3 -I scripts/caliber_stamp.py --root \$OPBENCH_ROOT/runs   # 换扫描根
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Plugins/ops/engine"))

from caliber import missing_stamp  # noqa: E402


def find_files(root):
    """所有 bench_std*.json（含 .base.json 这类变体）。"""
    root = Path(root)
    if root.is_file():
        return [root]
    skip = ("/.artifacts/", "/.git/", "/node_modules/", "/__pycache__/")
    return sorted(p for p in root.rglob("bench_std*.json")
                  if p.is_file() and not any(k in str(p) for k in skip))


def mark(path, dry=False):
    """返回 'stamped' | 'skipped' | 'error: ...'。"""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:                       # noqa: BLE001
        return "error: %s" % str(e)[:60]
    if not isinstance(d, dict):
        return "skipped"
    if not missing_stamp(d):
        return "skipped"                          # 已有五元组
    if d.get("comparable") is False:
        return "skipped"                          # 已经标过
    d["comparable"] = False
    d["comparable_reason"] = "pre-stamp"
    if not dry:
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    return "stamped"


def main(argv=None):
    ap = argparse.ArgumentParser(description="给旧 bench_std 标 comparable=false（不改数）")
    ap.add_argument("--root", action="append", default=None,
                    help="扫描根（可多次）；默认仓库根")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    roots = a.root or [str(REPO)]
    n_stamp = n_skip = n_err = 0
    for root in roots:
        for p in find_files(root):
            r = mark(p, dry=a.dry_run)
            if r == "stamped":
                n_stamp += 1
                print("%s %s" % ("[dry]" if a.dry_run else "[mark]", p))
            elif r == "skipped":
                n_skip += 1
            else:
                n_err += 1
                print("[err ] %s: %s" % (p, r), file=sys.stderr)
    print("\n标记 %d 个，跳过 %d 个（已有五元组或已标过），错误 %d 个"
          % (n_stamp, n_skip, n_err))
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
