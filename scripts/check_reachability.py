#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""覆盖率可达性检查（WB, 2026-12-04）

为什么不用「真臂碰不碰得到」当判据：
  14 类 action 里混着三种性质——
    · 主路径（analyze/implement/ab_test/claim/deliver）：每轮都该走
    · 异常路径（card/fix）：只在特定坏状态下才该走
    · 收尾路径（sediment/stop/promote）：没活干时才走
  用「每轮都出现」要求它们，等于要求每轮建卡+修 bug+收工。

本脚本构造**最小状态**，直接问 plan_next「这个状态你该返回什么」：
  HIT  = 条件满足时能走到（可达）
  MISS = 条件满足却走不到（结构 bug，必须修）

用法：
  python3 -I scripts/check_reachability.py            # 全部用例
  python3 -I scripts/check_reachability.py fix stop   # 只跑指定
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "Plugins" / "ops" / "engine"))

import nextstep as ns  # noqa: E402

SRC = _REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"


def _clone(tmp: Path, name: str) -> Path:
    d = tmp / name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(SRC, d)
    for sub in ("runs/loop", "results", "runs/advance"):
        p = d / sub
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
    return d


def _plan(card: Path):
    try:
        p = ns.plan_next(card)
        return p.get("action"), p.get("task_type"), str(p.get("why") or "")[:120]
    except Exception as e:  # noqa: BLE001
        return "EXC", type(e).__name__, str(e)[:120]


def _yaml_write(p: Path, data) -> None:
    import yaml
    p.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                 encoding="utf-8")


def build_cases(tmp: Path):
    """返回 [(期望 action, 卡目录, 说明)]"""
    cases = []

    # card：卡骨架缺失（6 件套之一）
    d = _clone(tmp, "case_card")
    for f in ("shapes.yaml", "contract.yaml", "_common.py"):
        p = d / f
        if p.exists():
            p.unlink()
    cases.append(("card", d, "缺 shapes/contract/_common"))

    # direction：全新卡（无候选/无记录/无知识/无交付）→ 该出题，不是收尾
    d = _clone(tmp, "case_direction")
    for sub in ("runs", "results", "knowledge"):
        p = d / sub
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
    try:
        import yaml
        data = yaml.safe_load((d / "candidates.yaml").read_text(encoding="utf-8")) or {}
        data["candidates"] = []
        data["methods"] = []
        data["directions"] = []
        _yaml_write(d / "candidates.yaml", data)
    except Exception:  # noqa: BLE001
        pass
    cases.append(("direction", d, "空白卡：无候选/无记录/无知识"))

    # analyze：roofline 缺失但 shapes 在
    d = _clone(tmp, "case_analyze")
    for f in ("roofline.json", "runs/roofline.json"):
        p = d / f
        if p.exists():
            p.unlink()
    cases.append(("analyze", d, "删 roofline.json"))

    # sediment：交付齐、知识未沉淀、无更高优先级
    d = _clone(tmp, "case_sediment")
    kb = d / "knowledge" / "best_known.json"
    if kb.exists():
        kb.unlink()
    # 队列清空，避免被「有候选可跑」抢前
    try:
        import yaml
        data = yaml.safe_load((d / "candidates.yaml").read_text(encoding="utf-8")) or {}
        data["candidates"] = []
        data["methods"] = []
        _yaml_write(d / "candidates.yaml", data)
    except Exception:  # noqa: BLE001
        pass
    cases.append(("sediment", d, "队列空 + 知识未沉淀"))

    # stop：队列空 + 无可跑候选（第二个合法 stop 理由）
    d = _clone(tmp, "case_stop")
    try:
        import yaml
        data = yaml.safe_load((d / "candidates.yaml").read_text(encoding="utf-8")) or {}
        data["candidates"] = []
        data["methods"] = []
        _yaml_write(d / "candidates.yaml", data)
    except Exception:  # noqa: BLE001
        pass
    cases.append(("stop", d, "队列空 + 无候选"))

    # fix：一条坏候选（缺 means/change_scope），且队列里只有它
    d = _clone(tmp, "case_fix")
    try:
        import yaml
        data = yaml.safe_load((d / "candidates.yaml").read_text(encoding="utf-8")) or {}
        data["candidates"] = [{
            "id": "broken-x", "variant": "impl-x", "status": "todo",
            "direction": "tiling", "priority": 1,
            # 故意缺 means / change_scope / predicted_effect
        }]
        data["methods"] = []
        _yaml_write(d / "candidates.yaml", data)
    except Exception:  # noqa: BLE001
        pass
    cases.append(("fix", d, "唯一候选缺字段，应给修复路径"))

    return cases


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*", help="只跑这些 action")
    a = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="reach_"))
    cases = build_cases(tmp)
    if a.only:
        cases = [c for c in cases if c[0] in a.only]

    print("=" * 72)
    hit = 0
    for want, d, note in cases:
        act, tt, why = _plan(d)
        ok = (act == want) or (tt == want)
        hit += ok
        print(f"[{'HIT ' if ok else 'MISS'}] {want:9s} ← {note}")
        print(f"        实际 {act}/{tt}")
        if not ok:
            print(f"        why: {why}")
    print("=" * 72)
    print(f"可达 {hit}/{len(cases)}")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if hit == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
