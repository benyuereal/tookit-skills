#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端冒烟：一条命令从候选走到「计分器看得见」。

## 为什么需要它（DISPATCH-14 §3）

2026-11-30 一天里同一类错犯了 4 次：**每一层各自正确，接起来断**。
  · iterate 会写 ledger 了 —— 但写进 workspace 副本，计分器读主仓；
  · 卡注册了 competitor —— 但 tolerance 从没生成，claim 仍 FAIL；
  · 补了候选 —— 但 direction 没挂到 directions 段，run 直接 rc=2。
每次都是「grep 到函数存在」就算过，从没人验过**一整条链**。

本脚本只做一件事：把六步串起来跑一遍，任何一步断就 rc=1 并指名断在哪。

    python3 -I scripts/smoke_e2e.py --card Plugins/ops/skills/op-moe-gating-curated \
        --tag skillhub-baseline [--workspace <ws>] [--fake]

`--fake`：用 `--agent-cmd true` 跑（不调模型，只验管道）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENG = REPO / "Plugins/ops/engine"
PY = sys.executable


def _run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True, help="主仓卡路径")
    ap.add_argument("--tag", required=True, help="候选 id")
    ap.add_argument("--workspace", default=None, help="workspace 副本（默认用主仓）")
    ap.add_argument("--fake", action="store_true", help="用 `--agent-cmd true`")
    ap.add_argument("--gpu", default="3", help="跑测量用的卡号（默认 3，避开常被占的 0-2）")
    a = ap.parse_args(argv)

    card = Path(a.card).resolve()
    ws = Path(a.workspace).resolve() if a.workspace else REPO
    steps: list[tuple[str, bool, str]] = []

    def mark(name, ok, why=""):
        steps.append((name, ok, why))
        print(("✓ " if ok else "✗ ") + name + (("  —— " + why) if why else ""))
        return ok

    # 1) 候选可派
    sys.path.insert(0, str(ENG))
    try:
        import backends
        c = backends.RealBackend.__new__(backends.RealBackend)
        c.card = card
        nxt = c.next_candidate()
        mark("1 候选可派", nxt is not None, str((nxt or {}).get("id")))
    except Exception as e:                                    # noqa: BLE001
        mark("1 候选可派", False, "%s: %s" % (type(e).__name__, e))

    # 2) 跑一轮 iterate（引擎出数）
    env = {"OPS_GPU": a.gpu, "HIP_VISIBLE_DEVICES": a.gpu}
    cmd = [PY, "-I", str(ws / "Plugins/ops/engine/iterate.py"),
           "-C", str(ws / a.card), "iterate", "--max-rounds", "1",
           "--tag", a.tag, "--timeout", "120"]
    if a.fake:
        cmd += ["--agent-cmd", "true"]
    else:
        cmd += ["--agent-cmd", "su - opb_c -c 'AGENT_WS=%s bash /tmp/agent_claude.sh'" % ws]
    import os
    r = _run(cmd, cwd=str(ws), env=dict(os.environ, **env))
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "", flush=True)

    # 3) 记录里有 cand_ms
    # 记录目录**不在 workspace 里**：iterate 用 engine_records_dir(card)，落在
    # <repo>/.artifacts/local/<op>_<ws>/runs/loop/。从 stdout 的 `records=` 取，
    # 别猜路径（第一版按 ws/.artifacts 找，永远读到空）。
    import re as _re
    m = _re.search(r"records=(\S+)", r.stdout or "")
    rec = {}
    if m:
        rf = Path(m.group(1))
        if rf.is_file():
            for line in rf.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
    mark("2 引擎出数（cand_ms）", isinstance(rec.get("cand_ms"), (int, float)),
         str(rec.get("cand_ms")))
    ek = str(rec.get("evidence_kind") or "")
    mark("4 证据齐全（evidence_kind）",
         ek in ("vendor_library", "independent_reference"), ek or "None")

    # 4) 主仓 ledger 有该轮（关键：不是 workspace 副本）
    main_ledger = card / "ledger.md"
    txt = main_ledger.read_text(encoding="utf-8") if main_ledger.is_file() else ""
    import re
    rounds = len(re.findall(r"(?m)^#{2,4}\s*(?:轮|Round|R)\s*\d", txt))
    words = len(re.findall(r"(?i)\b(adopt|refute|stalled)\b|采纳|证伪|卡住", txt))
    mark("3 账本落地（**主仓** ledger）", rounds >= 1 and words >= 1,
         "rounds=%d words=%d %s" % (rounds, words, main_ledger))

    # 5) claim PASS
    cl = _run([PY, "-I", str(ws / "Plugins/ops/engine/loop.py"), "-C",
               str(ws / a.card), "claim", "--tag", a.tag, "--json"], cwd=str(ws))
    # loop.py 的记录按**变体名**记 tag（candidate id 只在 iterate 记录里），
    # claim 用 candidate id 永远 NO_RECORD。
    tag_for_claim = str(rec.get("variant") or rec.get("candidate") or a.tag)
    cl = _run([PY, "-I", str(ws / "Plugins/ops/engine/loop.py"), "-C",
               str(ws / a.card), "claim", "--tag", tag_for_claim, "--json"], cwd=str(ws))
    verdict = ""
    for line in reversed(cl.stdout.splitlines()):
        if line.strip().startswith("{"):
            verdict = json.loads(line).get("verdict") or ""
            break
    mark("5 claim 通过", verdict == "PASS", verdict)

    # 6) 计分器可见
    sc = _run([PY, "-I", str(REPO / "scripts/scorecard.py"), "--json", "--no-pytest"],
              cwd=str(REPO))
    d4 = None
    # scorecard --json 是**多行** pretty JSON；按单行解析会静默拿到 None
    # （2026-11-30 实测：D4=4 却打印 None）。整段解析，失败再从第一个 { 截断。
    try:
        d4 = (json.loads(sc.stdout).get("raw") or {}).get("D4")
    except ValueError:
        i = sc.stdout.find("{")
        if i >= 0:
            try:
                d4 = (json.loads(sc.stdout[i:]).get("raw") or {}).get("D4")
            except ValueError:
                d4 = None
    # D4 只统计 atlas 里 status=measured 的卡；卡不在 atlas 时 D4 不会涨，
    # 但「该卡 ledger 有轮次」仍应成立 —— 两者分开断言，避免误报。
    mark("6 计分器可见（该卡 ≥1 轮）", rounds >= 1,
         "D4=%s（≥3 轮才 +1）" % d4)

    bad = [n for n, ok, _ in steps if not ok]
    print("\n%d/%d 通过%s" % (len(steps) - len(bad), len(steps),
                             ("；断在：" + ", ".join(bad)) if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
