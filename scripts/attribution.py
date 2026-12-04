#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""attribution.py — 消融归因的结构化产出（**纯读/纯写文件，不跑 bench**）。

三个子命令，对应一条完整链路：

    menu    族名 + 卡信号 -> 本轮该试的轴（agent 的输入菜单，人读）
    prompt  同上，直接出给 agent 的完整 prompt
    record  把一次实验的归因/消融写成一个 `Attribution` JSON（后续分析的唯一入口）
    show    读回一个 JSON，打印占比 + 对账 + 判据

用法:
    python3 -I scripts/attribution.py menu   --family gemm --card <卡> --bound compute \\
        --surfaces occupancy,prefetch-depth --achieved-pct 59.1
    python3 -I scripts/attribution.py prompt --family gemm --card <卡>
    python3 -I scripts/attribution.py record --card <卡> --family gemm --shape ... \\
        --measured-us 38.46 --part kloop=24.6:stamp --part store=5.6:stamp \\
        --ablation "a-path:copy-lds->global-frag=296.0:ci=1.0:numerics=stale A" \\
        --out <卡>/runs/attribution/2026-12-04.json
    python3 -I scripts/attribution.py show --path <卡>/runs/attribution/2026-12-04.json

退出码: 0 ok；1 判据不过（加总对不上 / 消融结论不合法）；2 用法或族未定义。
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
                 Path(__file__).resolve().parents[1])
_ENGINE = REPO_ROOT / "Plugins/ops/engine"
if str(_ENGINE) not in sys.path:
    sys.path.insert(0, str(_ENGINE))

import attribution as A  # noqa: E402


def _split(csv):
    return [s.strip() for s in (csv or "").split(",") if s.strip()]


def _parse_part(spec):
    """`kloop=24.6:stamp:note` -> dict。冒号只切前两段，note 里可以有冒号。"""
    left, _, meta = spec.partition(":")
    stage, _, us = left.partition("=")
    if not stage or not us:
        raise ValueError("--part 要写成 stage=us[:method[:note]]：%r" % spec)
    return {"stage": stage.strip(), "us": float(us),
            "method": (meta.split(":", 1)[0].strip() if meta else ""),
            "note": (meta.split(":", 1)[1] if ":" in meta else "")}


def _parse_ablation(spec):
    """`axis:from->to=delta:ci=..:interaction=..:verdict=..:numerics=..`

    除 axis/from/to 外全部可选；**没写的 Δ 就是 None，不补 0**。
    """
    head, _, rest = spec.partition("=")
    axis, _, trans = head.partition(":")
    src, _, dst = trans.partition("->")
    if not axis or not src or not dst:
        raise ValueError("--ablation 要写成 axis:from->to[=delta][:k=v...]：%r" % spec)
    row = {"axis": axis.strip(), "from_level": src.strip(), "to_level": dst.strip(),
           "delta_us": float(rest.split(":")[0]) if rest.split(":")[0] else None}
    for kv in rest.split(":")[1:]:
        k, _, v = kv.partition("=")
        k = k.strip()
        if k == "ci":
            row["ci_us"] = float(v)
        elif k == "interaction":
            row["interaction_us"] = float(v)
        elif k == "verdict":
            row["verdict"] = v.strip()
        elif k == "numerics":
            row["numerics"] = v.strip()
    row.setdefault("verdict", "measured" if row["delta_us"] is not None else "planned")
    return row


def cmd_menu(a):
    fam = A.family(a.family)
    if fam is None:
        print("✗ 族 %r 没有阶段定义（已有：%s）" % (a.family, ", ".join(A.names())),
              file=sys.stderr)
        return 2
    picked = A.select_axes(fam, bound=a.bound, surfaces=_split(a.surfaces),
                           achieved_pct=a.achieved_pct,
                           ceiling_hit=bool(a.ceiling_hit), limit=a.limit)
    print(A.render_menu(fam, picked, a.card or ""))
    return 0


def cmd_prompt(a):
    r = A.prompt_from_signals(a.card or "", a.family, bound=a.bound,
                              surfaces=_split(a.surfaces),
                              achieved_pct=a.achieved_pct,
                              ceiling_hit=bool(a.ceiling_hit), limit=a.limit)
    if not r.get("ok"):
        print("✗ %s：%s" % (r.get("reason"), r.get("detail")), file=sys.stderr)
        return 2
    print(r["prompt"])
    return 0


def cmd_record(a):
    att = A.Attribution(card=a.card or "", family=a.family, shape=a.shape or "",
                        workload=a.workload or "", measured_us=a.measured_us,
                        caliber=a.caliber or "", missing=_split(a.missing),
                        note=a.note or "")
    for spec in a.part or []:
        att.add_part(**_parse_part(spec))
    for spec in a.ablation or []:
        att.add_ablation(**_parse_ablation(spec))
    rep = att.check()
    if a.out:
        p = att.write(a.out)
        print("已写出：%s" % p)
    else:
        print(att.to_json())
    if a.require_ok:
        for prob in rep["problems"]:
            print("✗ %s" % prob, file=sys.stderr)
        return 0 if rep["ok"] else 1
    return 0


def cmd_show(a):
    att = A.Attribution.read(a.path)
    d = att.to_dict()
    s = d["summary"]
    print("卡 %s / 族 %s / %s%s" % (att.card, att.family, att.shape or "-",
                                    (" / " + att.workload) if att.workload else ""))
    print("\n归因构成（分母 = 各项之和 %.1f us）" % s["part_sum_us"])
    for p in sorted(att.parts, key=lambda x: -x.us):
        pct = s["shares"].get(p.stage, 0.0) * 100
        print("  %-12s %8.2f us  %5.1f%%  %s" % (p.stage, p.us, pct, p.method))
    rec = s["reconcile"]
    print("\n加总对账：%s（实测 %s us，残差 %s us，偏差 %s%% / 允许 %s%%）"
          % ("✓" if rec.get("ok") else "✗", rec.get("measured_us"),
             rec.get("residual_us"), rec.get("deviation_pct"),
             rec.get("tolerance_pct")))
    if att.ablations:
        print("\n消融（Δ 为正 = 该开关有价值；不可加总）")
        for x in att.ablations:
            ci = "±%.2f" % x.ci_us if x.ci_us is not None else "±?"
            delta = "%.2f" % x.delta_us if x.delta_us is not None else "-"
            mark = "✓" if x.significant() else "（无显著差异）"
            inter = "" if x.interaction_us is None else "  交互 %+.2f" % x.interaction_us
            print("  %-18s %-12s -> %-12s %8s us %-8s %-8s %s%s"
                  % (x.axis, x.from_level, x.to_level, delta, ci,
                     x.verdict, mark, inter))
    chk = s["check"]
    print("\n判据：%s" % ("✓ 可当结论" if chk["ok"] else "✗ 不可当结论"))
    for prob in chk["problems"]:
        print("  - %s" % prob)
    return 0 if chk["ok"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--family", required=True, help="op-atlas family 名")
        p.add_argument("--card", default="", help="卡目录")
        p.add_argument("--bound", default=None, choices=["memory", "compute"])
        p.add_argument("--surfaces", default="", help="本卡攻击面 id，逗号分隔")
        p.add_argument("--achieved-pct", type=float, default=None,
                       dest="achieved_pct", help="已达成的带宽/算力百分比")
        p.add_argument("--ceiling-hit", action="store_true", dest="ceiling_hit",
                       help="同类轴已证伪/已到顶，降权")
        p.add_argument("--limit", type=int, default=A.MAX_AXES_PER_ROUND)

    p = sub.add_parser("menu", help="本轮该试的轴（人读）")
    common(p)
    p.set_defaults(func=cmd_menu)

    p = sub.add_parser("prompt", help="给 agent 的完整 prompt")
    common(p)
    p.set_defaults(func=cmd_prompt)

    p = sub.add_parser("record", help="写一个 Attribution JSON")
    p.add_argument("--card", required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--shape", default="")
    p.add_argument("--workload", default="")
    p.add_argument("--measured-us", type=float, default=None, dest="measured_us")
    p.add_argument("--caliber", default="", help="caliber.stamp 的 sha256")
    p.add_argument("--part", action="append", metavar="STAGE=US[:METHOD[:NOTE]]")
    p.add_argument("--ablation", action="append",
                   metavar="AXIS:FROM->TO[=DELTA][:ci=..][:numerics=..]")
    p.add_argument("--missing", default="", help="没测到的项，逗号分隔")
    p.add_argument("--note", default="")
    p.add_argument("--out", default="", help="写到这个路径；不给就打到 stdout")
    p.add_argument("--require-ok", action="store_true",
                   help="判据不过就退出码 1")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("show", help="读回一个 JSON 并打印")
    p.add_argument("--path", required=True)
    p.set_defaults(func=cmd_show)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
