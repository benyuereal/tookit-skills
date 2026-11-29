#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一次性回填：把已有实测补成 atlas 卡的 `last_verdict.comparison`（D3）。

背景：`sync_atlas_comparison()`（engine/loop.py）是这次新接的线，此前跑出来的
实测只有 `floor_inputs`，没有「跟谁比」——于是 depth.py 的 D3 只有 9/27。
本脚本把**真实存在**的 `event_isolated` 记录逐卡补一次。

**三条不许**（PLAN-D-EXEC §3）：
  · 没有 `event_isolated` 记录 → 跳过（不拿 `back_to_back` 充数）
  · `baseline_role` 不是从 variants.yaml 真取 → 跳过（sync 内部 fail-closed）
  · 基线是 `correctness_only` → 跳过（打赢未优化参考实现不算收益）

用法：
    python3 -I scripts/backfill_atlas_comparison.py --dry-run    # 只看会改哪些
    python3 -I scripts/backfill_atlas_comparison.py              # 真写
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKILLS = REPO / "Plugins/ops/skills"
ENGINE = REPO / "Plugins/ops/engine/loop.py"


def _load_loop():
    """按路径加载 engine/loop.py（-I 下脚本目录不在 sys.path）。"""
    key = "_backfill_loop"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(ENGINE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[key]
        raise
    return mod


def _loop_records(card: Path):
    """该卡所有 loop 流水（卡内 + .artifacts 下的隔离运行目录）。"""
    paths = list((card / "runs" / "loop").glob("*.jsonl"))
    paths += list((REPO / ".artifacts").glob("*/%s_*/runs/loop/*.jsonl" % card.name))
    out = []
    for f in paths:
        try:
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line.startswith("{"):
                    rec = json.loads(line)
                    if isinstance(rec, dict):
                        rec["_record_path"] = str(f)
                        out.append(rec)
        except (OSError, ValueError):
            continue
    return out


def _latest(recs):
    """最新一条 event_isolated 且 base/cand 都有数的记录（按 ts，其次按文件 mtime）。"""
    ok = [r for r in recs
          if str(r.get("measure_mode")) == "event_isolated"
          and isinstance(r.get("base_ms"), (int, float))
          and isinstance(r.get("cand_ms"), (int, float))]
    if not ok:
        return None
    ok.sort(key=lambda r: str(r.get("ts") or ""))
    return ok[-1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="回填 atlas last_verdict.comparison")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写文件")
    a = ap.parse_args(argv)

    loop = _load_loop()
    wrote = skipped = 0
    for card in sorted(SKILLS.glob("op-*")):
        if not card.is_dir():
            continue
        rec = _latest(_loop_records(card))
        if rec is None:
            print("跳过 %-28s 没有 event_isolated 记录（不用其它口径充数）"
                  % card.name)
            skipped += 1
            continue
        if a.dry_run:
            name, role = loop._baseline_info(card, rec)
            why = "基线=%s role=%s" % (name or "?", role or "?")
            cid = card.name[3:] if card.name.startswith("op-") else card.name
            af = REPO / "Plugins/ops/op-atlas/cards" / ("%s.yaml" % cid)
            have = {}
            if af.is_file():
                have = (loop._CARD.read_yaml(af, {}).get("last_verdict") or {}) \
                    .get("comparison") or {}
            if not name or role in ("", "correctness_only"):
                print("跳过 %-28s %s（fail-closed）" % (card.name, why))
                skipped += 1
            elif have:
                print("跳过 %-28s 已有 comparison（%s），不覆盖"
                      % (card.name, have.get("baseline") or "?"))
                skipped += 1
            else:
                print("将写 %-28s %s  cand=%.4fms base=%.4fms"
                      % (card.name, why, rec["cand_ms"], rec["base_ms"]))
                wrote += 1
            continue
        ok, why = loop.sync_atlas_comparison(card, rec)
        if ok:
            print("写入 %-28s %s" % (card.name, why))
            wrote += 1
        else:
            print("跳过 %-28s %s" % (card.name, why))
            skipped += 1

    print("\n合计：%s %d / 跳过 %d" % ("将写" if a.dry_run else "写入", wrote, skipped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
