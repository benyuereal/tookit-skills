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
    # 克隆下来的真卡 `op-moe-layer-l1` 的 roofline.json 自洽门是 **mismatch**
    # （叙述说 LDS、PMC 说 VGPR）。判定表行 2 要求它必须拦在 analyze，所以
    # 不摘掉 pmc_crosscheck 的话，行 5–8 的用例会全部先命中行 2。
    # 这里摘掉它 = 让夹具回到「分析层可信」的中性状态；**不改任何期望值**，
    # 行 2 自己的用例（`行2·自洽门 mismatch`）用 `_mini` 显式构造矛盾。
    import json as _json
    rf = d / "roofline.json"
    if rf.is_file():
        try:
            doc = _json.loads(rf.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and doc.pop("pmc_crosscheck", None) is not None:
                rf.write_text(_json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        except (OSError, ValueError):
            pass
    return d


def _plan(card: Path, env=None):
    """env: {NAME: value} —— 只在本次 plan_next 期间生效（预算行要用）。"""
    import os
    old = {}
    try:
        for k, v in (env or {}).items():
            old[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        p = ns.plan_next(card)
        return p.get("action"), p.get("task_type"), str(p.get("reason") or "")[:120]
    except Exception as e:  # noqa: BLE001
        return "EXC", type(e).__name__, str(e)[:120]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _yaml_write(p: Path, data) -> None:
    import yaml
    p.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                 encoding="utf-8")


def _write_json(p: Path, data) -> None:
    import json
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _mini(tmp: Path, name: str, *, cands=(), recs=(), knowledge=None,
          deliv=False, ablate=None, methods=None, base=None,
          roof=None, floor_rem=None, skeleton=True) -> Path:
    """判定表的**最小构造**：只放这一行判定需要读的产物。

    与 `_clone`（克隆真卡）分开：真卡带 200 条记录、8 条候选、knowledge、
    floor —— 想命中「队列空」「无冠军」这类行必须先拆掉一半状态，拆的过程
    本身就成了被测对象。最小构造只放行号要求的那几样，差异可读。
    """
    c = tmp / name
    c.mkdir(parents=True, exist_ok=True)
    if not skeleton:
        return c
    (c / "_common.py").write_text(
        'VARIANTS = ("v1", "v2")\n\n\n'
        'def get_runner(name, **kw):\n    return lambda *a, **k: None\n',
        encoding="utf-8")
    (c / "bench").mkdir(exist_ok=True)
    (c / "bench" / "ab.py").write_text("# stub\n", encoding="utf-8")
    (c / "shapes.yaml").write_text("s0:\n  params:\n    M: 128\n", encoding="utf-8")
    r = {"schema": 1, "layer": "implementation", "binding": "occupancy",
         "bound": "memory"}
    if floor_rem is not None:
        r.update(t_floor_us=100.0, t_actual_us=100.0 * (1 + floor_rem),
                 remaining=floor_rem)
    r.update(roof or {})
    _write_json(c / "roofline.json", r)
    doc = {"bottleneck": {"bound": "memory"},
           "directions": [{"id": "occupancy", "statement": "x", "status": "open",
                           "refutes": 0}],
           "candidates": list(cands), "refuted": []}
    if methods:
        doc["methods"] = [{"id": m, "desc": "x"} for m in methods]
    if base:
        doc["defaults"] = {"base": base}
    _yaml_write(c / "candidates.yaml", doc)
    if recs:
        (c / "runs" / "loop").mkdir(parents=True)
        (c / "runs" / "loop" / "x.jsonl").write_text(
            "\n".join(_json_dumps(x) for x in recs) + "\n", encoding="utf-8")
    if knowledge is not None:
        _write_json(c / "knowledge" / "best_known.json",
                    {"schema": 1, "best": knowledge})
    if deliv:
        _write_json(c / "results" / "bench_std.json", {"detail": {"card": name}})
        (c / "report.md").write_text("# x\n", encoding="utf-8")
    if ablate:
        (c / "runs" / "ablate").mkdir(parents=True)
        (c / "runs" / "ablate" / "a.jsonl").write_text(
            _json_dumps({"champion": ablate, "measurable_n": 2}) + "\n",
            encoding="utf-8")
    return c


def _json_dumps(d) -> str:
    import json
    return json.dumps(d, ensure_ascii=False)


def _rec(tag="v1", dec="ACCEPTED_BITEXACT", ms=0.5, base_ms=1.0, mad=0.0005,
         sig=True, acc=True, claim="PASS", **kw):
    """一条能过「冠军 + claim PASS」的最小记录；按行改一个字段即可。"""
    r = {"ts": "2030-01-01T00:00:00", "tag": tag,
         "measure_mode": "event_isolated", "decision": dec,
         "cand_ms": ms, "base_ms": base_ms, "mad": mad,
         "significant": sig, "acc_ok": acc,
         "evidence_kind": "independent_reference",
         "caliber": {"what": "op_call", "alloc": False, "state": "hot",
                     "shape": "s0", "device": "gpu"}}
    if acc:
        r["acc"] = {"1": {"max_abs": 0.001, "max_ulp": 1.0,
                          "cosine": 0.99999, "nonfinite": 0}}
    if claim:
        r["claim"] = claim
    r.update(kw)
    return r


def _cand(cid, variant=None, **kw):
    d = {"id": cid, "status": "pending", "priority": 1, "direction": "occupancy"}
    if variant:
        d["variant"] = variant
    d.update(kw)
    return d


def build_cases(tmp: Path):
    """返回 [(期望 action, 卡目录, 说明)]"""
    cases = []

    # card：卡骨架缺失（6 件套之一）
    d = _clone(tmp, "case_card")
    for f in ("shapes.yaml", "contract.yaml", "_common.py"):
        p = d / f
        if p.exists():
            p.unlink()
    cases.append(("card", d, "缺 shapes/contract/_common", None))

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
    cases.append(("direction", d, "空白卡：无候选/无记录/无知识", None))

    # analyze：roofline 缺失但 shapes 在
    d = _clone(tmp, "case_analyze")
    for f in ("roofline.json", "runs/roofline.json"):
        p = d / f
        if p.exists():
            p.unlink()
    cases.append(("analyze", d, "删 roofline.json", None))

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
    cases.append(("sediment", d, "队列空 + 知识未沉淀", None))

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
    cases.append(("stop", d, "队列空 + 无候选", None))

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
    cases.append(("fix", d, "唯一候选缺字段，应给修复路径", None))

    # ══════════════════════════════════════════════════════════════════
    # 判定表逐行用例（docs/judgment/JUDGMENT-TABLE.md 行 0–16）
    #
    # 用例名自带行号：`行0·地板贴底`。跑 `--rows` 只跑这一组。
    # 每条都用 `_mini` 的最小构造 —— 只放该行判定要读的产物，避免
    # 「拆真卡」的副作用混进结论。
    # ══════════════════════════════════════════════════════════════════
    import time as _t

    def add(want, card, note, env=None):
        cases.append((want, card, note, env))

    # 行 0：地板 remaining < 0.10 —— 与 knowledge/记录无关
    add("stop", _mini(tmp, "row0_floor", floor_rem=0.02),
        "行0·地板贴底（remaining=0.02、无记录）")

    # 行 1：卡骨架缺
    add("card", _mini(tmp, "row1_card", skeleton=False),
        "行1·卡骨架全缺")

    # 行 2：roofline 缺
    d = _mini(tmp, "row2_analyze", roof={"layer": "implementation"})
    (d / "roofline.json").unlink()
    add("analyze", d, "行2·roofline.json 缺失")

    # 行 2（自洽门）：PMC 说 vgpr，叙述说 LDS → 必须 analyze
    add("analyze", _mini(tmp, "row2_selfcheck", roof={
        "layer_why": "LDS 64KB 把驻留卡在 1",
        "pmc_crosscheck": {"residency_by_lds": 2, "residency_by_vgpr": 1,
                           "likely_limiter": "vgpr"}}),
        "行2·自洽门 mismatch（叙述 LDS vs PMC VGPR）")

    # 行 3：预算临界 + 有冠军 → deliver（交付物缺）
    add("deliver", _mini(tmp, "row3_budget_champ", recs=[_rec()]),
        "行3·预算剩 10s + 冠军 + 交付物缺", env={
            "OPBENCH_DEADLINE_TS": _t.time() + 10, "OPBENCH_BUDGET_S": 900})

    # 行 3 第二步：交付齐 + 知识空 → sediment
    add("sediment", _mini(tmp, "row3_budget_sed", recs=[_rec()], deliv=True),
        "行3·预算剩 10s + 冠军 + 交付齐 + 知识空", env={
            "OPBENCH_DEADLINE_TS": _t.time() + 10, "OPBENCH_BUDGET_S": 900})

    # 行 3 第三步：交付齐 + 知识有 → stop
    add("stop", _mini(tmp, "row3_budget_stop", recs=[_rec()], deliv=True,
                      knowledge={"s0": {"ms": 0.5, "variant": "v1"}}),
        "行3·预算剩 10s + 冠军 + 交付齐 + 知识有", env={
            "OPBENCH_DEADLINE_TS": _t.time() + 10, "OPBENCH_BUDGET_S": 900})

    # 行 4：预算临界 + 无冠军 + 有记录 → sediment
    add("sediment", _mini(tmp, "row4_budget", recs=[_rec(dec="REJECTED_NO_GAIN")]),
        "行4·预算剩 10s + 无冠军 + 有记录", env={
            "OPBENCH_DEADLINE_TS": _t.time() + 10, "OPBENCH_BUDGET_S": 900})

    # 行 5：队列空 + 无记录无交付 → direction
    add("direction", _mini(tmp, "row5_direction"),
        "行5·队列空 + 无记录无交付")

    # 行 6：队列空 + 有记录 + knowledge 空 → sediment
    add("sediment", _mini(tmp, "row6_sediment",
                          recs=[_rec(dec="REJECTED_NO_GAIN")]),
        "行6·队列空 + 有记录 + 知识空")

    # 行 7：队列空 + 有记录 + knowledge 有 → stop
    add("stop", _mini(tmp, "row7_stop", recs=[_rec(dec="REJECTED_NO_GAIN")],
                      knowledge={"s0": {"ms": 0.5, "variant": "v1"}}),
        "行7·队列空 + 有记录 + 知识有")

    # 行 8：有候选 + 全部预检失败 + 至少一条可修 → fix
    #   可修 = 有命令（纯分析层）或 `_fix_steps`（登记字段）
    add("fix", _mini(tmp, "row8_fix", cands=[_cand("a", "v1", direction="nosuch")],
                     recs=[_rec(dec="REJECTED_NO_GAIN")],
                     knowledge={"s0": {"ms": 1.0, "variant": "v1"}}),
        "行8·候选登记字段坏（direction 拼错）+ 可修")

    # 行 9：有候选 + 变体未实现 → implement
    add("implement", _mini(tmp, "row9_implement",
                           cands=[_cand("a", "v-new")]),
        "行9·变体未实现")

    # 行 10：有候选 + 变体已实现 → ab_test
    add("ab_test", _mini(tmp, "row10_ab",
                         cands=[_cand("a", "v1")]),
        "行10·变体已实现可跑")

    # 行 11：有冠军 + measurable_n == 0 → ablate
    add("ablate", _mini(tmp, "row11_ablate", recs=[_rec()],
                        methods=["m1", "m2"]),
        "行11·冠军 + runs/ablate 空（measurable_n=0）")

    # 行 12：有冠军 + 缺 ISA 证据 → isa
    add("isa", _mini(tmp, "row12_isa", recs=[_rec(isa_expect=["ds_read_b128"])],
                     ablate="v1", methods=["m1", "m2"]),
        "行12·冠军声明 isa_expect、无 runs/isa 证据")

    # 行 13：有冠军 + 需配对复测 → paired
    add("paired", _mini(tmp, "row13_paired", recs=[_rec(sig=False)],
                        ablate="v1", base="v2"),
        "行13·冠军 significant=false + 有对照组")

    # 行 14：有冠军 + 缺 claim → claim
    add("claim", _mini(tmp, "row14_claim",
                       recs=[_rec(claim=None, acc=False,
                                  evidence_kind="self-consistent")],
                       ablate="v1"),
        "行14·冠军 claim 五项不全")

    # 行 15：claim 过 + 未晋升 → promote
    add("promote", _mini(tmp, "row15_promote", recs=[_rec()],
                         ablate="v1", base="v2"),
        "行15·claim PASS + 未晋升")

    # 行 16：有冠军 + 缺交付物 → deliver
    add("deliver", _mini(tmp, "row16_deliver", recs=[_rec()],
                         ablate="v1", base="v1"),
        "行16·冠军 + 交付物缺")

    return cases


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*", help="只跑这些 action")
    ap.add_argument("--rows", action="store_true",
                    help="只跑判定表逐行用例（用例名以「行N·」开头）")
    a = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="reach_"))
    cases = build_cases(tmp)
    if a.rows:
        cases = [c for c in cases if c[2].startswith("行")]
    if a.only:
        cases = [c for c in cases if c[0] in a.only]

    print("=" * 72)
    hit = 0
    for want, d, note, env in cases:
        act, tt, why = _plan(d, env)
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
