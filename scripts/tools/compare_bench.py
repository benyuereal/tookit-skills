#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比较两份 `bench_std.json` —— **只认五元组，缺一即拒收**。

为什么不是"打印差异"
--------------------
2026-12-01 的三臂表就是「两份数放一起、没人问它们是不是同一件事」：
A 的 8.64 是写死常数（代码 md5 不同）、C 的 33 是另一口径（mode 不同）、
D 的 27 是另一个窗口（sclk 不同）。三列都"有数"，但**没有一列可比**。

规则（PLAN-CALIBER-STAMP §3）：任一不满足 → NOT_COMPARABLE，非零退出。
    1. 两边都有 caliber / code / env / window / denominator
    2. caliber.sha256 相同（口径指纹：mode/iters/warmup/flush/sync/wrapper/time_source）
    3. code.impl_sha256 相同（**同一份代码**）
    4. env.sclk_mhz 相差 ≤5%
    5. window.contention 两边都是 clean
    6. denominator.variant 相同
    --strict 额外要求 window.duration_s ≤ 1800（同窗口 = 30 分钟内）

用法
----
    python3 -I scripts/compare_bench.py a.json b.json [--strict] [--json]
"""
import argparse
import json
import sys
from pathlib import Path

REQUIRED = ("caliber", "code", "env", "window", "denominator")
STRICT_WINDOW_S = 1800
SCLK_TOL = 0.05


def _load(p):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise ValueError("%s 顶层不是对象" % p)
    return d


def comparable(a, b, strict=False):
    """返回 (ok, why)。ok=False 时 why 是**给人看的原因**。"""
    for name, doc in (("A", a), ("B", b)):
        miss = [k for k in REQUIRED if not isinstance(doc.get(k), dict)]
        if miss:
            return False, "%s 缺五元组 %s（旧文件或不完整）" % (name, miss)

    ca, cb = a["caliber"], b["caliber"]
    if ca.get("sha256") != cb.get("sha256"):
        return False, ("口径指纹不同：%s(iters=%s,flush=%s,sync=%s,wrapper=%s) "
                       "vs %s(iters=%s,flush=%s,sync=%s,wrapper=%s)"
                       % (ca.get("mode"), ca.get("iters"), ca.get("flush"),
                          ca.get("sync"), ca.get("wrapper"),
                          cb.get("mode"), cb.get("iters"), cb.get("flush"),
                          cb.get("sync"), cb.get("wrapper")))

    ia = (a.get("code") or {}).get("impl_sha256")
    ib = (b.get("code") or {}).get("impl_sha256")
    if not ia or not ib or ia != ib:
        return False, "实现代码 md5 不同（%s vs %s）—— 不是同一份代码" % (
            (ia or "缺")[:12], (ib or "缺")[:12])

    sa = (a.get("env") or {}).get("sclk_mhz")
    sb = (b.get("env") or {}).get("sclk_mhz")
    if sa is None or sb is None:
        return False, "缺 sclk（env.sclk_mhz）—— 无法判断是否同频"
    if abs(sa - sb) / max(sb, 1) > SCLK_TOL:
        return False, "sclk 差 %.1f%%（>5%%）：%s vs %s MHz" % (
            abs(sa - sb) / max(sb, 1) * 100, sa, sb)

    for name, doc in (("A", a), ("B", b)):
        if (doc.get("window") or {}).get("contention") != "clean":
            return False, "%s 的测量窗口不干净（%s）" % (
                name, (doc.get("window") or {}).get("reason") or "dirty")

    va = (a.get("denominator") or {}).get("variant")
    vb = (b.get("denominator") or {}).get("variant")
    if not va or not vb or va != vb:
        return False, "分母不同：%r vs %r" % (va, vb)

    if strict:
        for name, doc in (("A", a), ("B", b)):
            dur = (doc.get("window") or {}).get("duration_s")
            if dur is None or dur > STRICT_WINDOW_S:
                return False, "%s 的窗口时长 %r 超过 %ds（--strict 要求同窗口）" % (
                    name, dur, STRICT_WINDOW_S)
    return True, "OK"


def main(argv=None):
    ap = argparse.ArgumentParser(description="只用五元组判断两份 bench_std 是否可比")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--strict", action="store_true", help="额外要求同窗口（≤1800s）")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    try:
        da, db = _load(a.a), _load(a.b)
    except Exception as e:                              # noqa: BLE001
        print(json.dumps({"comparable": False, "reason": "读文件失败: %s" % e},
                         ensure_ascii=False) if a.json
              else "NOT_COMPARABLE: 读文件失败: %s" % e)
        return 2

    ok, why = comparable(da, db, strict=a.strict)
    if a.json:
        print(json.dumps({"comparable": ok, "reason": why}, ensure_ascii=False))
    else:
        print(("COMPARABLE: " if ok else "NOT_COMPARABLE: ") + why)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
