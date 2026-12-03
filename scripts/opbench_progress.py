#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三臂进度一览：给巡检用的一条命令（不占卡、只读产物）。

为什么要有它
------------
巡检每 30 分钟要报「opbench 各臂现在什么状态」。手写那段每次都不一样，
容易漏掉关键判据（uuid 是否合题面、impl 是不是它自己的实现、精度门过没过）。
这里把判据固定下来，**同一张表、同一套口径**，跨轮次可直接对比。

用法
----
    python3 -I scripts/opbench_progress.py                    # 默认 gemm-fp8-l1
    python3 -I scripts/opbench_progress.py --task moe-gating-l1
    python3 -I scripts/opbench_progress.py --json
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = (os.environ.get("OPBENCH_ISOLATED_ROOT")
        or os.path.join(os.environ.get("OPBENCH_ROOT",
                                        "/workspace/claude-session"), "runs"))
TASKS_DIR = Path("/workspace/toolkit-opbench/tasks")


def _work_of(task, axes):
    """按任务定义算 work（flop）。目前只需要 gemm 族：2*M*N*K。"""
    try:
        d = json.loads((TASKS_DIR / task / "definition.json").read_text(encoding="utf-8"))
    except Exception:                                    # noqa: BLE001
        return None
    expr = (d.get("dcu") or {}).get("work")
    if expr == "2*M*N*K":
        try:
            return 2.0 * float(axes["M"]) * float(axes.get("N", 4096)) * float(axes.get("K", 4096))
        except Exception:                                # noqa: BLE001
            return None
    return None


def _expected_uuids(task):
    p = TASKS_DIR / task / "workload.jsonl"
    out = set()
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.add(json.loads(line).get("uuid"))
                except json.JSONDecodeError:
                    pass
    return out


def collect(task, root=ROOT):
    rows = []
    expect = _expected_uuids(task)
    for arm in ("A", "C", "D"):
        d = Path(root) / ("arm-%s" % arm) / task / "attempt-1"
        rec = {"arm": arm, "attempt": d.is_dir(), "status": None, "wall_s": None,
               "device": None, "bench_std": False, "shapes": [], "problems": [],
               "engine_generated": None}
        if not d.is_dir():
            rows.append(rec)
            continue
        mj = d / "meta.json"
        if mj.is_file():
            try:
                m = json.loads(mj.read_text(encoding="utf-8"))
                rec["status"] = m.get("status")
                rec["wall_s"] = m.get("wall_time_s")
                rec["device"] = m.get("device")
                # 交付物是引擎写的还是臂手写的（2026-12-02 起 harness 会记）
                _prov = m.get("deliverable_provenance") or {}
                if _prov:
                    rec["engine_generated"] = bool(_prov.get("engine_generated"))
            except Exception:                            # noqa: BLE001
                rec["problems"].append("meta.json 读不了")
        bs = d / "results" / "bench_std.json"
        rec["bench_std"] = bs.is_file()
        if bs.is_file():
            try:
                doc = json.loads(bs.read_text(encoding="utf-8"))
                for s in doc.get("shapes") or []:
                    ms = s.get("median_ms")
                    work = _work_of(task, s.get("axes") or {})
                    tf = (work / (ms * 1e9)) if (work and ms) else None
                    rec["shapes"].append({"uuid": s.get("uuid"), "ms": ms, "tf": tf})
                    if expect and s.get("uuid") not in expect:
                        rec["problems"].append("uuid 不合题面：%s" % s.get("uuid"))
                if not doc.get("impl"):
                    rec["problems"].append("缺 impl 字段")
                if rec["engine_generated"] is None:
                    rec["engine_generated"] = bool(
                        (doc.get("detail") or {}).get("generated_by"))
            except Exception as e:                       # noqa: BLE001
                rec["problems"].append("bench_std 读不了：%s" % str(e)[:40])
        elif rec["status"] == "ok":
            rec["problems"].append("status=ok 但没有 bench_std")
        rows.append(rec)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="三臂进度一览（只读）")
    ap.add_argument("--task", default="gemm-fp8-l1")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    rows = collect(a.task, a.root)
    if a.json:
        print(json.dumps({"task": a.task, "arms": rows}, ensure_ascii=False, indent=1))
        return 0

    print("task=%s" % a.task)
    print("%-3s %-8s %-7s %-6s %-9s %-4s %s"
          % ("arm", "status", "wall", "dev", "bench_std", "来源", "结果"))
    for r in rows:
        res = "; ".join("%s %.4f ms%s" % (s["uuid"], s["ms"], (" %.1f TF" % s["tf"]) if s["tf"] else "")
                        for s in r["shapes"]) or "—"
        _src = ("-" if r["engine_generated"] is None
                else ("引擎" if r["engine_generated"] else "手写"))
        print("%-3s %-8s %-7s %-6s %-9s %-4s %s"
              % (r["arm"], r["status"] or "跑中",
                 ("%ss" % int(r["wall_s"])) if r["wall_s"] else "-",
                 r["device"] if r["device"] is not None else "-",
                 "有" if r["bench_std"] else "无", _src, res))
    for r in rows:
        for p in r["problems"]:
            print("  ⚠ %s：%s" % (r["arm"], p))

    # **跨臂排名只在同一张卡、同一窗口下成立。**
    # 2026-12-02 实测：A 自报 396.9 TF、同窗口重测是 524.1 TF —— 差 24%，
    # 全部来自卡与窗口。表里并排放数字，读的人一定会横着比，所以这里显式拦。
    devs = {r["device"] for r in rows if r["device"] is not None}
    if len(devs) > 1:
        print("  ⚠ 各臂不在同一张卡上（%s）：表内数字只能各自报，**不能排名**"
              % " / ".join("%s=%s" % (r["arm"], r["device"]) for r in rows
                           if r["device"] is not None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
