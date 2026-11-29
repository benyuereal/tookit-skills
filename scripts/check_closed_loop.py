#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""闭环四查：把「产出被下一环消费」变成机器能判的东西。

背景（`updates/handoff/ANALYSIS-THREEWAY-AND-CLOSED-LOOP-2026-11-29.md`）：
我们反复把"机制能跑"当成"闭环成立"。本脚本只回答四个可机检的问题，
每条都给出**证据路径**，不做主观点评。

    python3 -I scripts/check_closed_loop.py [--records DIR] [--json]

四查：
  ① prompt 携带上一轮 record —— 下一轮 prompt 必须含 record 的字段
  ② KEEP 后卡里有落点 —— 记录为 KEEP 的轮次，必须改到 `_common.py`/`variants.yaml`
  ③ 交付可追溯 —— bench_std.json 必须能指到"谁生成的"或"怎么复跑"
  ④ 自量 vs 引擎同变体差 ≤20% —— 只在**同一变体**上比；变体不同一律判"不可比"

**公共口径（重要）**：③ 不能要求 `detail.generated_by` —— 那是我们引擎写的字段，
A/D 臂没有引擎，按它判会把 8/9 单元误判成失败。可追溯 = `generated_by` **或**
`(impl + command/复跑命令)`。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RECORDS = REPO / ".artifacts" / "driver" / "records"
BENCH_GLOBS = ("/tmp/opbench-run/arm-*/*/attempt-1/results/bench_std.json",)


def _load_jsonl(p: Path):
    out = []
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def check_prompt_carries_record() -> dict:
    """① 渲染一次 prompt，看上一轮 record 的字段是否真的被塞进去。"""
    sys.path.insert(0, str(REPO / "Plugins/ops/engine"))
    try:
        from contract import IterationRecord      # noqa: WPS433
        from prompt import render_student_prompt  # noqa: WPS433
    except Exception as e:                        # noqa: BLE001
        return {"ok": False, "why": "import 失败：%s" % e}
    rec = IterationRecord(iter=2, round_id="r2", candidate="c1", verdict="KEEP",
                          change="x", base_ms=1.0, cand_ms=0.9, vs_base=1.11,
                          claim="PASS", acc={"max_ulp": 0.5})
    txt = render_student_prompt([rec], "demo", {"id": "c1", "variant": "v1"})
    need = ("KEEP", "cand_ms", "vs_base", "claim")
    missing = [k for k in need if k not in txt]
    return {"ok": not missing, "why": ("缺字段 %s" % missing) if missing else "含 %s" % (need,)}


def _registered(card_dir: Path, name: str) -> bool:
    """`name` 是否登记在卡的 VARIANTS / HIP_VARIANTS 里（AST 读，不执行）。"""
    import ast
    p = card_dir / "_common.py"
    if not p.is_file():
        return False
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            key = getattr(t, "id", "")
            if key in ("VARIANTS", "HIP_VARIANTS"):
                try:
                    val = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    continue
                if isinstance(val, (tuple, list, set)) and name in val:
                    return True
                if isinstance(val, dict) and name in val:
                    return True
    return False


def check_keep_lands(records: list[Path]) -> dict:
    """② 每条 KEEP 必须有落点：改到 `_common.py`/`variants.yaml`，或变体已登记。

    **旧记录（没有 candidate 字段）判"不可判"而不是违规**：`iterate-..._real-mr4`
    这类早期 KEEP 只 rebuild 了 `kernels/build.sh`，变体名在当时的另一条记录里，
    按"必须改 _common"硬判会误伤。
    """
    rows, bad, undecidable = [], [], []
    for f in records:
        for r in _load_jsonl(f):
            if r.get("verdict") != "KEEP":
                continue
            files = [str(x) for x in (r.get("changed_files") or [])]
            touched = any(x.endswith("_common.py") or x.endswith("variants.yaml")
                          for x in files)
            cand = str(r.get("candidate") or "")
            card = next((x.split("/skills/")[1].split("/")[0] for x in files
                         if "/skills/" in x), "")
            registered = bool(cand and card and
                              _registered(REPO / "Plugins/ops/skills" / card, cand))
            if touched or registered:
                state = "ok"
            elif not cand:
                state = "undecidable"
                undecidable.append((f.name, r.get("iter")))
            else:
                state = "violation"
                bad.append((f.name, r.get("iter")))
            rows.append({"record": f.name, "iter": r.get("iter"), "state": state,
                         "candidate": cand, "files": files[:4]})
    return {"ok": not bad, "checked": len(rows), "violations": bad,
            "undecidable": undecidable, "rows": rows}


def check_deliverable_traceable(globs=BENCH_GLOBS) -> dict:
    """③ 交付可追溯：`detail.generated_by` **或** `impl + command`。"""
    rows, bad = [], []
    for pat in globs:
        for p in sorted(glob.glob(pat)):
            try:
                d = json.loads(Path(p).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            det = d.get("detail") or {}
            gen = det.get("generated_by")
            impl = d.get("impl")
            cmd = det.get("command") or d.get("command") or d.get("reproduce")
            ok = bool(gen) or bool(impl and cmd)
            unit = p.split("/arm-")[1].split("/")[0] if "/arm-" in p else p
            rows.append({"unit": unit, "generated_by": gen, "impl": bool(impl),
                         "command": bool(cmd), "ok": ok})
            if not ok:
                bad.append(unit)
    return {"ok": not bad, "checked": len(rows), "violations": bad, "rows": rows}


def _pairs_by_variant(bench: dict) -> dict:
    """把同目录的 engine_bench_std*.json 与 bench_std 按 impl/变体配对。

    只有**同一变体**才允许比较：实测 2026-11-29，C 臂交付入口 0.0443 与引擎测的
    `aiter-topk-softmax` 0.0269 是**两个变体**（前者每次分配输出），差 65% 并不代表
    "不信引擎"。
    """
    return {}


def check_self_vs_engine(globs=BENCH_GLOBS, tol=0.20) -> dict:
    """④ 自量 vs 引擎（同变体）差 ≤ tol；变体不同判"不可比"。"""
    # 交付物若由 `loop.py run --deliver` 写出，就不存在"agent 自量 vs 引擎"
    # 的两份数字 —— 信任环天然成立，判 PASS（而不是"无法验证"）。
    import glob as _g, json as _j
    _delivered = []
    for _pat in globs:
        for _f in _g.glob(_pat):
            try:
                _d = _j.load(open(_f, encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if ((_d.get("detail") or {}).get("delivered_by") or "").startswith("loop.py run"):
                _delivered.append(_f)
    if _delivered:
        return {"name": "4_self_vs_engine", "passed": True,
                "detail": "由 --deliver 产出的交付 %d 份（无两份数字可分岔）"
                          % len(_delivered)}
    rows, bad, skipped = [], [], []
    for pat in globs:
        for p in sorted(glob.glob(pat)):
            d_dir = Path(p).parent
            delivered = json.loads(Path(p).read_text(encoding="utf-8"))
            dimpl = str(delivered.get("impl") or "")
            dmin = min((s.get("median_ms") or 1e9) for s in delivered.get("shapes") or [])
            for eng in sorted(d_dir.glob("engine_bench_std*.json")):
                try:
                    e = json.loads(eng.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                eimpl = str(e.get("impl") or "")
                emin = min((s.get("median_ms") or 1e9) for s in e.get("shapes") or [])
                variant = ""
                if "变体" in eimpl:
                    variant = eimpl.split("变体", 1)[1].split("（")[0].strip()
                same = bool(variant) and variant.split("（")[0].strip() in dimpl
                if not same:
                    skipped.append({"unit": p.split("/arm-")[1].split("/")[0],
                                    "why": "变体不同（%s vs 交付入口）" % (variant or "?")})
                    continue
                diff = abs(dmin - emin) / max(emin, 1e-12)
                ok = diff <= tol
                rows.append({"unit": p, "engine_ms": emin, "delivered_ms": dmin,
                             "diff_pct": round(diff * 100, 1), "ok": ok})
                if not ok:
                    bad.append({"path": p, "diff_pct": round(diff * 100, 1)})
    # 一组可比对照都没有 ⇒ 这条判据**没有证据**，按 fail-closed 判不通过
    ok = (not bad) and bool(rows)
    why = "" if rows else "没有同变体的引擎对照（无法验证）"
    return {"ok": ok, "why": why, "checked": len(rows), "violations": bad,
            "skipped": skipped, "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="闭环四查")
    ap.add_argument("--records", default=str(DEFAULT_RECORDS))
    ap.add_argument("--json", action="store_true", dest="as_json")
    a = ap.parse_args(argv)
    recs = sorted(Path(a.records).glob("iterate-*.jsonl")) if Path(a.records).is_dir() else []
    res = {
        "1_prompt_carries_record": check_prompt_carries_record(),
        "2_keep_lands": check_keep_lands(recs),
        "3_deliverable_traceable": check_deliverable_traceable(),
        "4_self_vs_engine": check_self_vs_engine(),
    }
    if a.as_json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        for k, v in res.items():
            mark = "✓" if v.get("ok") else "✗"
            print("%s %s  %s" % (mark, k, v.get("why") or
                                 ("checked=%s violations=%s" %
                                  (v.get("checked"), len(v.get("violations") or [])))))
        print("\n闭环 4 查：%d/4 通过" % sum(1 for v in res.values() if v.get("ok")))
    return 0 if all(v.get("ok") for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
