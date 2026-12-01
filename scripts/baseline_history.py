#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""基线晋升历史 —— **面对新题时先查这里：同族/同形状上谁赢过。**

为什么要有它
------------
`baseline_history.yaml` 是**单卡**的审计轨迹；但新题往往不是同一张卡
（例如新的 fp8 算子），这时最值钱的信息是「同类算子里，哪个实现赢过、
赢多少、当时的证据是什么」。那需要一个**跨卡**的只读索引。

来源：`data/ops/baseline_history.jsonl`（`loop.py promote` 每次晋升追加一行）。
本脚本只读，不改历史。

用法
----
    python3 -I scripts/baseline_history.py                 # 全部（倒序）
    python3 -I scripts/baseline_history.py --family gemm   # 按族
    python3 -I scripts/baseline_history.py --card op-gemm-fp8
    python3 -I scripts/baseline_history.py --json
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INDEX = REPO / "data" / "ops" / "baseline_history.jsonl"


def load(path=INDEX):
    rows = []
    if not Path(path).is_file():
        return rows
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def query(rows, family=None, card=None):
    out = rows
    if family:
        out = [r for r in out if str(r.get("family") or "") == str(family)]
    if card:
        out = [r for r in out if str(r.get("card") or "") == str(card)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="基线晋升历史（跨卡索引）")
    ap.add_argument("--family")
    ap.add_argument("--card")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--index", default=str(INDEX))
    a = ap.parse_args(argv)

    rows = query(load(a.index), family=a.family, card=a.card)
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return 0 if rows else 1
    if not rows:
        print("（没有记录：%s）" % a.index)
        return 1
    print("%-20s %-22s %-22s %8s  %s" % ("ts", "from", "to", "delta%", "card"))
    for r in rows:
        f = (r.get("from") or {})
        t = (r.get("to") or {})
        print("%-20s %-22s %-22s %+8.1f  %s"
              % (str(r.get("ts"))[:19],
                 "%s(%.4f)" % (f.get("variant"), f.get("ms") or 0),
                 "%s(%.4f)" % (t.get("variant"), t.get("ms") or 0),
                 float(r.get("delta_pct") or 0.0), r.get("card")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
