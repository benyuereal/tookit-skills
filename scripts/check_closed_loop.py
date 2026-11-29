#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_closed_loop.py —— 把「闭环」变成可机器检查的四条判据。

## 为什么需要

2026-11-29 的复盘结论：我们多次宣布「闭环了」，但**每一次用的都是「流程能跑」这个判据**，
而不是「上一环的产出真的成为下一环的输入」。三臂测试把这个窟窿暴露成 0 胜 1 平 2 负。

四条判据（对应四个环）：

  ① 引擎内环  下一轮 prompt 必须含上一轮 record 字段（vs_base / claim / changed_files）
  ② 资产环    每轮 KEEP 的实现必须进卡（variants.yaml 或 _common.py 里有这个变体）
  ③ 使用环    C 臂交付的 bench_std.json 必须带 detail.generated_by（= 引擎生成）
  ④ 信任环    agent 自量的数字与引擎数字差 ≤ 20%（差太多说明它不采信引擎）

## 用法

    python3 -I scripts/check_closed_loop.py                  # 人读
    python3 -I scripts/check_closed_loop.py --json           # 机器读
    python3 -I scripts/check_closed_loop.py --strict         # ④ 从 20% 收紧到 10%

退出码：四条全过 0；否则 1（哪条不过看输出）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CARDS = REPO / "Plugins/ops/skills"
ENGINE = REPO / "Plugins/ops/engine"

CARD_RE = re.compile(r"Plugins/ops/skills/(op-[A-Za-z0-9_\-]+)/")


def _load_jsonl(paths):
    out = []
    for p in paths:
        try:
            for line in Path(p).open(encoding="utf-8", errors="replace"):
                line = line.strip()
                if line.startswith("{"):
                    out.append(json.loads(line))
        except (OSError, ValueError):
            continue
    return out


# ---------------------------------------------------------------- ① 引擎内环
def check_inner(artifacts: Path):
    """下一轮 prompt 必须消费上一轮的 record 字段。"""
    ev, ok = [], True

    # 静态：prompt 渲染器里确实序列化了这些字段
    src = (ENGINE / "prompt.py")
    text = src.read_text(encoding="utf-8") if src.is_file() else ""
    need = ("vs_base", "claim", "changed_files")
    miss = [k for k in need if ('"%s"' % k) not in text and ("r.%s" % k) not in text]
    ev.append("prompt.py 含 record 字段 %s：%s" % (list(need), "缺 %s" % miss if miss else "✓"))
    ok = ok and not miss

    # 静态：orchestrator 把 records 传给渲染器
    orch = (ENGINE / "orchestrator.py")
    otext = orch.read_text(encoding="utf-8") if orch.is_file() else ""
    passed_in = "render_student_prompt(records" in otext or "render_student_prompt(\n" in otext
    ev.append("orchestrator 把 records 传进 prompt：%s" % ("✓" if passed_in else "✗"))
    ok = ok and passed_in

    # 实测（可选）：沙箱里有 prompt.txt 时，检查第 2 轮 prompt 是否含上一轮字段
    prompts = sorted(glob.glob("/tmp/opbench-run/arm-*/**/prompt.txt", recursive=True))
    if prompts:
        p = prompts[-1]
        try:
            t = Path(p).read_text(encoding="utf-8", errors="replace")
        except OSError:
            t = ""
        hit = [k for k in need if k in t]
        ev.append("实测 prompt（%s）：命中 %d/%d 个字段" % (Path(p).parent.name, len(hit), len(need)))
    else:
        ev.append("实测 prompt：沙箱里没有 prompt.txt（跳过，不算失败）")

    return ok, ev


# ---------------------------------------------------------------- ② 资产环
def check_asset(artifacts: Path):
    """每轮 KEEP 的实现必须进卡。"""
    ev, ok = [], True
    recs = _load_jsonl(sorted(glob.glob(str(artifacts / "**" / "iterate-*.jsonl"), recursive=True)))
    keeps = [r for r in recs if r.get("verdict") == "KEEP"]
    ev.append("iterate 记录 %d 条，其中 KEEP %d 条" % (len(recs), len(keeps)))
    if not keeps:
        ev.append("没有 KEEP → 无法判定（不算失败，但闭环没验证过）")
        return False, ev

    lost = []
    for r in keeps:
        files = [f for f in (r.get("changed_files") or []) if CARD_RE.search(f)]
        cards = sorted({CARD_RE.search(f).group(1) for f in files})
        if not cards:
            continue
        for c in cards:
            card = CARDS / c
            if not card.is_dir():
                lost.append("%s（卡目录不存在）" % c)
                continue
            # 变体是否在 variants.yaml 或 _common.py 里留下痕迹
            variants = card / "variants.yaml"
            common = card / "_common.py"
            blob = ""
            for p in (variants, common):
                if p.is_file():
                    blob += p.read_text(encoding="utf-8", errors="replace")
            tag = str(r.get("candidate") or "") or ""
            # 记录里的 tag 可能没存；退而求其次：本轮改过的文件名里有没有 kernel/变体名
            names = [Path(f).stem for f in files]
            hit = any(n and n in blob for n in names if n not in ("_common", "build"))
            ev.append("KEEP[%s] card=%s 变体痕迹：%s" % (r.get("iter"), c, "✓" if hit else "✗（卡里找不到）"))
            ok = ok and hit
    if lost:
        ev.append("卡目录缺失：%s" % lost)
    return ok, ev


# ---------------------------------------------------------------- ③ 使用环
def check_usage(run_root: Path):
    """C 臂交付的 bench_std.json 必须由引擎生成。"""
    ev = []
    cands = []
    for pat in ("arm-C/*/attempt-*/results/bench_std.json",
                "_archive_*/*C__*/results/bench_std.json"):
        cands += glob.glob(str(run_root / pat))
    cands = sorted(set(cands))
    ev.append("找到 C 臂交付 %d 份" % len(cands))
    if not cands:
        return False, ev + ["没有 C 臂交付 → 无法判定"]

    good = 0
    for p in cands:
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            ev.append("  %s：读不了" % Path(p).parent.parent.name)
            continue
        gen = ((d.get("detail") or {}).get("generated_by") or "")
        okk = bool(gen)
        good += 1 if okk else 0
        ev.append("  %-42s %s" % (Path(p).parent.parent.name, "✓ " + gen if okk else "✗ 无 generated_by"))
    return good == len(cands), ev


# ---------------------------------------------------------------- ④ 信任环
def check_trust(run_root: Path, limit: float = 0.20):
    """agent 自量 vs 引擎数字，差超过 limit 视为不采信。"""
    ev = []
    pairs = []
    for agent in glob.glob(str(run_root / "arm-*/**/results/bench_std.json"), recursive=True):
        d = Path(agent).parent
        engines = sorted(glob.glob(str(d / "engine_bench_std*.json")))
        if engines:
            pairs.append((agent, engines[-1]))
    ev.append("同时有 agent 自量与引擎数字的单元：%d 个" % len(pairs))
    if not pairs:
        return False, ev + ["没有可对照的样本 → 无法判定"]

    bad = 0
    for agent, engine in pairs:
        try:
            a = json.loads(Path(agent).read_text(encoding="utf-8"))
            e = json.loads(Path(engine).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        ash = (a.get("shapes") or [{}])[0].get("median_ms")
        esh = (e.get("shapes") or [{}])[0].get("median_ms")
        if not (isinstance(ash, (int, float)) and isinstance(esh, (int, float)) and esh > 0):
            continue
        diff = abs(ash - esh) / esh
        flag = diff <= limit
        bad += 0 if flag else 1
        ev.append("  %-40s agent=%.4f engine=%.4f 差 %.0f%% %s"
                  % (Path(agent).parent.parent.name[:40], ash, esh, diff * 100, "✓" if flag else "✗"))
    return bad == 0, ev


# ---------------------------------------------------------------- 主流程
def main(argv=None):
    ap = argparse.ArgumentParser(description="闭环四条判据的自检")
    ap.add_argument("--artifacts", default=str(REPO / ".artifacts"))
    ap.add_argument("--run-root", default="/tmp/opbench-run")
    ap.add_argument("--json", action="store_true", dest="as_json")
    ap.add_argument("--strict", action="store_true", help="信任环阈值 20%% → 10%%")
    a = ap.parse_args(argv)

    artifacts = Path(a.artifacts)
    run_root = Path(a.run_root)
    limit = 0.10 if a.strict else 0.20

    checks = [
        ("① 引擎内环（下一轮消费上一轮）", check_inner(artifacts)),
        ("② 资产环（KEEP 进卡）", check_asset(artifacts)),
        ("③ 使用环（交付须引擎生成）", check_usage(run_root)),
        ("④ 信任环（采信引擎数字）", check_trust(run_root, limit)),
    ]
    results = [{"name": n, "passed": bool(ok), "evidence": ev} for n, (ok, ev) in checks]
    npass = sum(1 for r in results if r["passed"])

    if a.as_json:
        print(json.dumps({"passed": npass, "total": len(results), "checks": results},
                         ensure_ascii=False, indent=1))
    else:
        print("闭环自检 —— %d / %d 条通过" % (npass, len(results)))
        for r in results:
            print("\n%s  %s" % ("✓" if r["passed"] else "✗", r["name"]))
            for line in r["evidence"]:
                print("    %s" % line)
    return 0 if npass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
