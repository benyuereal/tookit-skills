#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop 的视图 / 只读子命令（P3.3 的 L5 层）。

enumerate / resume / next / status / queue / do 的渲染与提示。
**纯搬运**，函数体未改。"""

import json
import os
import re
import subprocess
import sys
import traceback
import tempfile
import time
from pathlib import Path

# ---- P3.3：兄弟模块加载（复用 engine/_loader.py 的唯一实现）----
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    # `python3 -I` 下脚本目录不进 sys.path（同 deliverable.py / yaml_edit.py）
    sys.path.insert(0, str(_ENGINE_DIR))
from _loader import sibling as _loader_sibling  # noqa: E402

# P4-C：`blocked` 五字段结构（plan/blocked.py）。单文件部署/裁剪副本可能没有
# plan/ 包 —— 那种环境退化为 None，渲染层自动跳过，不许因此让 status 崩掉。
try:                                             # pragma: no cover - 环境分支
    from plan import blocked as _BLOCKED        # noqa: E402
except Exception:                                # noqa: BLE001
    _BLOCKED = None


def _sibling(name):
    """加载 engine/ 下的兄弟模块；**文件不存在时返回 None**。

    与 loop.py::_engine 同一语义、同一个 sys.modules key（`_ops_engine_<name>`）；
    真正的加载实现只有 `engine/_loader.py::sibling` 一份。
    """
    if not (_ENGINE_DIR / (name + ".py")).is_file():
        return None
    return _loader_sibling(name)


_OUTPUT = _sibling("loop_output")
_LEDGER = _sibling("loop_ledger")
_GATES = _sibling("loop_gates")
_BASE = _sibling("loop_base")
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
WARN = _OUTPUT.WARN
_CARD = _OUTPUT._CARD
_agent_cmd = _OUTPUT._agent_cmd
_c = _OUTPUT._c
_json_child_stdio = _OUTPUT._json_child_stdio
_json_line = _OUTPUT._json_line
_json_dumps = _OUTPUT._json_dumps
_nextstep = _OUTPUT._nextstep
_want_json = _OUTPUT._want_json
load_candidates = _OUTPUT.load_candidates
direction_table = _LEDGER.direction_table
read_records = _LEDGER.read_records
budget_problems = _GATES.budget_problems
claim_gate = _GATES.claim_gate
done_when_problems = _GATES.done_when_problems
stalled_parent_problems = _GATES.stalled_parent_problems
DECISION_VS_TASK_BASELINE = _BASE.DECISION_VS_TASK_BASELINE




# ---------------------------------------------------------------- 子命令

# references/ 是**知识**，留在 auto-iteration/ 下（见 docs/architecture/ENGINE.md 模块表）。
# 实现迁到 engine/ 后，这里必须显式跨目录 —— 原先是同目录，迁移时漏了这一处。
_REFS = Path(__file__).resolve().parents[1] / "skills" / "auto-iteration" / "references"

SURFACES_PATH = _REFS / "surfaces.yaml"

SCENARIOS_PATH = _REFS / "scenarios.yaml"



def load_surfaces():
    """读攻击面表。缺文件返回空表（不报错——老卡片环境可能没有）。"""
    d = _CARD.read_yaml(SURFACES_PATH, [])
    return [s for s in d if isinstance(s, dict) and s.get("id")]



def load_scenarios():
    """读场景映射。缺文件返回空列表（老环境兼容）。"""
    d = _CARD.read_yaml(SCENARIOS_PATH, {})
    return [s for s in (d.get("scenarios") or []) if isinstance(s, dict) and s.get("id")]



def _surface_json_rows(rows, table):
    """把 enumerate 的人读行翻成机器读的攻击面列表。

    字段**只取 cmd_enumerate 实际算出来的东西**（id/class/cost/law/statement/
    state/note + 方向预算的 refutes），不额外发明数据。
    """
    out = []
    for state, sid, cls, cost, law, stmt, note in rows:
        info = table.get(sid) or {}
        out.append({
            "id": sid,
            "statement": stmt,
            "class": cls,
            "cost": cost,
            "law": law,
            "status": state,
            "sealed": state == "SEALED",
            "dead_end": state == "DEAD_END",
            "refutes": int(info.get("refutes") or 0),
            "note": note,
        })
    return out



def _scenarios_json(table):
    """scenarios.yaml 的机读形态。`priority` = 场景内给定的优先序（第几条先试）。"""
    out = []
    for s in load_scenarios():
        surfaces = []
        for i, item in enumerate(s.get("surfaces") or [], 1):
            sid = item.get("id")
            info = table.get(sid) or {}
            sealed = bool(info.get("exhausted"))
            surfaces.append({
                "id": sid,
                "priority": i,
                "status": "SEALED" if sealed else "OPEN",
                "sealed": sealed,
                "refutes": int(info.get("refutes") or 0),
                "reason": item.get("reason"),
                "check": item.get("check"),
            })
        entry = {"id": s.get("id"), "statement": s.get("statement"),
                 "detect": s.get("detect"), "bound": s.get("bound"),
                 "surfaces": surfaces}
        if s.get("engine_ref"):
            entry["engine_ref"] = s["engine_ref"]
        if s.get("dead_ends"):
            entry["dead_ends"] = list(s["dead_ends"])
        out.append(entry)
    return out



def cmd_enumerate(a):
    """列出可用攻击面，并标出「已被方向预算封掉」的那些。

    这是给人和 agent 看的候选菜单：direction 只能从这张表里挑，
    不再允许凭空发明。已封的方向直接标出来，避免白跑。

    --new 只打印可以填进 candidates.yaml 的 YAML 片段。
    --scenario <id> 按场景给**优先序**（这是「该先试哪几条」的答案）。
    --list-scenarios 列出所有场景。
    --json 末行输出 `{card, surfaces:[...], scenarios:[...]}`（出题/编排侧取数用）。
    """
    if getattr(a, "list_scenarios", False):
        scs = load_scenarios()
        if not scs:
            if _want_json(a):
                _json_line(_json_dumps({"ok": False, "reason": "没有 scenarios.yaml"},
                                      ensure_ascii=False))
            else:
                print("没有 scenarios.yaml")
            return 2
        for s in scs:
            print("%-22s %s" % (s["id"], s.get("statement", "")))
        if _want_json(a):
            _json_line(_json_dumps({
                "card": a.card.name,
                "scenarios": [{"id": s.get("id"), "statement": s.get("statement"),
                               "detect": s.get("detect"), "bound": s.get("bound")}
                              for s in scs],
            }, ensure_ascii=False))
        return 0

    if getattr(a, "scenario", None):
        return _enumerate_by_scenario(a)

    surfaces = load_surfaces()
    if not surfaces:
        print(_c("找不到 %s" % SURFACES_PATH, WARN), file=sys.stderr)
        if _want_json(a):
            _json_line(_json_dumps({"ok": False,
                                   "reason": "找不到 %s" % SURFACES_PATH},
                                  ensure_ascii=False))
        return 2

    cands = load_candidates(a.card)
    table = direction_table(cands)
    pending_dirs = {str(c.get("direction")) for c in (cands.get("candidates") or [])
                    if isinstance(c, dict) and str(c.get("status") or "pending") == "pending"}

    rows = []
    for s in surfaces:
        sid = str(s["id"])
        # ---- P0-4：dead_end 不进候选推荐
        # surfaces.yaml 里 `verdict: dead_end` 的两条（slc-policy / prefetch-depth-isa）
        # 是**已实测证伪的死路**。bound-to-class.yaml 的注释写着
        # 「留在映射里是为了查得到、别重试，不是推荐去试」，但代码不读 verdict，
        # 于是它们照样出现在候选菜单里。
        if str(s.get("verdict") or "") == "dead_end":
            rows.append(("DEAD_END", sid, str(s.get("class") or ""),
                         str(s.get("cost") or ""), str(s.get("law") or ""),
                         str(s.get("statement") or ""),
                         "已实测证伪，只进 recall 不进推荐"))
            continue
        info = table.get(sid)
        if info and info["exhausted"]:
            state, note = "SEALED", "已证伪 %d 次，回 L1 重定约束" % info["refutes"]
        elif sid in pending_dirs:
            state, note = "QUEUED", "已有 pending 候选挂在这个方向"
        elif info and info["refutes"]:
            state, note = "OPEN*", "已证伪 %d 次（再 1 次封方向）" % info["refutes"]
        else:
            state, note = "OPEN", ""
        rows.append((state, sid, s.get("class", ""), s.get("cost", ""),
                     s.get("law", ""), s.get("statement", ""), note))

    if a.new:
        snippets = []
        for state, sid, cls, cost, law, stmt, _ in rows:
            if state.startswith("OPEN"):
                print("- id: %s" % sid)
                print("  direction: %s" % sid)
                print("  status: pending")
                print("  # %s（%s/%s  %s）" % (stmt, cls, cost, law))
                snippets.append({"id": sid, "direction": sid, "status": "pending"})
        if _want_json(a):
            _json_line(_json_dumps({"card": a.card.name, "new": snippets},
                                  ensure_ascii=False))
        return 0

    print("%-7s %-18s %-12s %-4s %-4s %s" %
          ("状态", "surface", "class", "cost", "law", "说明"))
    for state, sid, cls, cost, law, stmt, note in rows:
        color = {"OPEN": "", "OPEN*": WARN, "QUEUED": "", "SEALED": WARN}.get(state, "")
        line = "%-7s %-18s %-12s %-4s %-4s %s" % (state, sid, cls, cost, law, stmt)
        if note:
            line += "  ← " + note
        print(_c(line, color) if color else line)

    open_n = sum(1 for r in rows if r[0].startswith("OPEN"))
    print("\n可挑 %d 条 / 共 %d 条；已封 %d 条。"
          % (open_n, len(rows), sum(1 for r in rows if r[0] == "SEALED")))
    print("下一步：把选中的 id 填进 candidates.yaml 的 direction（可加 --new 直接出片段）")
    if _want_json(a):
        _json_line(_json_dumps({
            "card": a.card.name,
            "surfaces": _surface_json_rows(rows, table),
            "scenarios": _scenarios_json(table),
        }, ensure_ascii=False))
    return 0



def cmd_resume(a):
    """一句话回答「上下文丢了以后，下一个该跑谁」。

    这是「状态机 ≥ 上下文」的最小实现：所有判断都从落盘状态算出来，
    不依赖任何模型记忆。上下文清空、换人接手、隔天重开，跑这一条就够。

    输出四段：
      next     可以立刻跑的（方向 open、无 claim、未超预算）
      blocked  不该跑的（方向已封 / 被 claim 占着）
      held     跑过但不达主张门槛的（要补口径/轮数/精度，不是重跑）
      counts   总量

    --json 给机器读；默认给人读。
    """
    card = a.card
    cands = load_candidates(card)
    table = direction_table(cands)
    pending = [c for c in cands["candidates"] if isinstance(c, dict)
               and str(c.get("status") or "pending") == "pending"]

    # 每条 tag 的最新记录：用来判 held（最后跑过的那次是否达门槛）
    latest = {}
    for r in read_records(card):
        if r.get("tag") and "cand_ms" in r:
            latest[r["tag"]] = r

    claims = {}
    cdir = card / "runs" / "loop" / "claims"
    if cdir.is_dir():
        for p in cdir.glob("*.claim"):
            try:
                claims[p.stem] = json.loads(p.read_text())
            except (ValueError, OSError):
                claims[p.stem] = {"worker": "?", "pid": 0}

    nxt, blocked, held = [], [], []
    for c in pending:
        tag = str(c.get("id") or "?")
        d = str(c.get("direction") or "")
        rec = latest.get(tag)

        if rec is not None:
            ok, reasons = claim_gate(rec)
            if not ok:
                held.append({"tag": tag, "surface": d, "reasons": reasons})
                continue

        info = table.get(d)
        if info and info["exhausted"]:
            blocked.append({"tag": tag, "reason": "direction exhausted (%s %d/%d)"
                            % (d, info["refutes"], MAX_DIRECTION_REFUTES)})
            continue
        if tag in claims:
            blocked.append({"tag": tag, "reason": "claim held by %s"
                            % claims[tag].get("worker", "?")})
            continue

        surf = {s["id"]: s for s in load_surfaces()}.get(d, {})
        nxt.append({"tag": tag, "surface": d, "law": surf.get("law"),
                    # 方向不在 surfaces.yaml 里 = 本算子特有的方向，没挂定律。
                    # 不隐藏这一点：判死时就没法追溯到机制。
                    "in_table": bool(surf),
                    "priority": c.get("priority"), "status": "open"})

    nxt.sort(key=lambda x: (x.get("priority") is None, x.get("priority") or 0, x["tag"]))

    # 前置检查：run 需要卡内 A/B 适配器。缺了就别建议一条注定失败的命令——
    # 冷启动最伤人的体验就是「照着提示跑，立刻被拒」。
    defaults = cands.get("defaults") or {}
    bench_rel = defaults.get("bench", "bench/ab.py")
    bench_ok = (card / bench_rel).exists()
    if not bench_ok:
        blocked.append({"tag": "(全部)", "reason": "缺 A/B 适配器 %s —— 先补齐再跑"
                        % bench_rel})

    counts = {"pending": len(pending), "refuted": len(cands["refuted"]),
              "next": len(nxt), "blocked": len(blocked), "held": len(held)}

    if _want_json(a):
        _json_line(_json_dumps({"next": nxt, "blocked": blocked, "held": held,
                               "bench_ready": bench_ok,
                               "counts": counts}, ensure_ascii=False))
        return 0

    print("下一个该跑谁（全部从落盘状态算出，不依赖记忆）\n")
    if nxt:
        print("可跑 %d 条%s：" % (len(nxt), "" if bench_ok else "（但当前跑不了，见下）"))
        for x in nxt:
            law = x.get("law") or ("(算子特有方向，无定律)" if not x["in_table"] else "-")
            print("  %-22s direction=%-24s law=%s"
                  % (x["tag"], x["surface"] or "(未声明)", law))
        if bench_ok:
            print("\n  → python3 loop.py -C %s run %s" % (a.card.name, nxt[0]["tag"]))
        else:
            print("\n  ✗ 先补 %s 才能跑（当前卡片没有 A/B 适配器）" % bench_rel)
    else:
        print(_c("没有可跑的候选。", WARN))
        if not pending:
            print("  candidates.yaml 里没有 pending 候选 —— 用 enumerate --new 生成方向片段。")
        print("  → python3 loop.py -C %s enumerate --new" % a.card.name)

    real_blocked = [x for x in blocked if x["tag"] != "(全部)"]
    if real_blocked:
        print("\n不该跑 %d 条：" % len(real_blocked))
        for x in real_blocked:
            print("  %-22s %s" % (x["tag"], x["reason"]))
    if held:
        print("\n跑过但不够格 %d 条（补证据，不是重跑）：" % len(held))
        for x in held:
            print("  %-22s %s" % (x["tag"], ", ".join(x["reasons"])))
        print("  → python3 loop.py -C %s report --all 看逐条补齐方法" % a.card.name)

    print("\n合计：pending %(pending)d / 可跑 %(next)d / 阻塞 %(blocked)d / 待补 %(held)d"
          " / 已判死 %(refuted)d" % counts)
    return 0



def _enumerate_by_scenario(a):
    """按场景列出攻击面优先序——回答「这个场景该先试哪几条」。"""
    scs = {s["id"]: s for s in load_scenarios()}
    s = scs.get(a.scenario)
    if s is None:
        print(_c("未知场景 %r；可用：%s" % (a.scenario, sorted(scs)), WARN))
        if _want_json(a):
            _json_line(_json_dumps({"ok": False, "reason": "unknown scenario",
                                   "scenario": a.scenario,
                                   "available": sorted(scs)}, ensure_ascii=False))
        return 2

    cands = load_candidates(a.card)
    table = direction_table(cands)

    print("场景 %s —— %s" % (s["id"], s.get("statement", "")))
    print("判据   %s" % s.get("detect", ""))
    print("瓶颈   %s\n" % s.get("bound", ""))
    print("%-4s %-18s %-6s %s" % ("序", "surface", "状态", "为什么在这个场景优先"))
    for i, item in enumerate(s.get("surfaces") or [], 1):
        sid = item.get("id")
        info = table.get(sid)
        state = "SEALED" if (info and info["exhausted"]) else "OPEN"
        line = "%-4d %-18s %-6s %s" % (i, sid, state, item.get("reason", ""))
        print(_c(line, WARN) if state == "SEALED" else line)
        if state == "SEALED":
            print("     └ 已封（证伪 %d 次）——本场景跳过它" % info["refutes"])
    er = s.get("engine_ref")
    if er:
        # engine 层结论：pipeline 级决策，不是单算子结论。
        # 指向 op-atlas/cards/<card>.yaml，那里有完整 scope。
        print("\n适用本场景的 engine 层结论（layer: engine，非单算子）：")
        print("  卡       %s（op-atlas/cards/%s.yaml）" % (er.get("card"), er.get("card")))
        if er.get("applies_when"):
            print("  适用条件 %s" % er["applies_when"])
        print("  决策     %s" % er.get("decision", ""))
        if er.get("reason"):
            print("  理由     %s" % er["reason"])
        print("  注意     engine 级数字带 scope，不要当单算子结论引用")

    if s.get("dead_ends"):
        print("\n本场景的已知死路（先排掉，别试）：")
        for d in s["dead_ends"]:
            print("  ✗ %s" % d)
    print("\n下一步：把选中的 surface id 填进 candidates.yaml 的 direction")
    if _want_json(a):
        ordered = []
        for i, item in enumerate(s.get("surfaces") or [], 1):
            sid = item.get("id")
            info = table.get(sid) or {}
            sealed = bool(info.get("exhausted"))
            ordered.append({
                "id": sid,
                "priority": i,
                "status": "SEALED" if sealed else "OPEN",
                "sealed": sealed,
                "refutes": int(info.get("refutes") or 0),
                "reason": item.get("reason"),
                "check": item.get("check"),
            })
        out = {"card": a.card.name,
               "scenario": {"id": s.get("id"), "statement": s.get("statement"),
                            "detect": s.get("detect"), "bound": s.get("bound")},
               "surfaces": ordered}
        if s.get("engine_ref"):
            out["engine_ref"] = s["engine_ref"]
        if s.get("dead_ends"):
            out["dead_ends"] = list(s["dead_ends"])
        _json_line(_json_dumps(out, ensure_ascii=False))
    return 0



def round_stats(recs):
    """**轮次 ≠ 重跑次数**。

    一条 round = (card, shape, direction, tag) 的**首次出现**；
    同 key 之后的行是 rerun（重复测同一个东西，不产生新信息）。

    为什么必须分开：R0 的 5 条记录是同一个 tag 重跑 5 次，不是 5 轮实验。
    如果 DS 的 D4（≥3 轮）按 jsonl 行数算，重跑 3 次就"达标"了——
    那是刷分，不是迭代。所以 D4 只许数 round，且每轮 verdict 必须
    ∈ {adopt, refute, stalled} 之一。
    """
    seen = {}
    rounds, reruns = [], []
    for r in recs:
        key = (r.get("card"), json.dumps(r.get("shape") or {}, sort_keys=True),
               r.get("direction"), r.get("tag"))
        if key in seen:
            reruns.append(r)
        else:
            seen[key] = r
            rounds.append(r)
    return rounds, reruns



def next_step_hint(cands, runnable, card_name=""):
    """没有可跑候选时给下一步。返回 (文案, 是否需要补线)。

    为什么要单独成一个函数：这里是「引擎与使用者的唯一接口」，而它此前在
    「待做 0」时什么都不说。agent 唯一一次执行 loop.py 就是在这一步走掉的。
    """
    pend = [c for c in cands.get("candidates") or []
            if isinstance(c, dict) and c.get("status", "pending") == "pending"]
    prop = [c for c in cands.get("candidates") or []
            if isinstance(c, dict) and c.get("status") == "proposed"]
    cmd = _agent_cmd("scripts/tools/explore.py",
                     "--card %s --apply" % (card_name or "<卡>"))
    if runnable:
        return "", False
    if pend:
        return ("\n下一步：待做的 %d 条都被方向预算或登记门拦住了（见上）。"
                % len(pend)), False
    if prop:
        lines = ["\n下一步：待做 0 条，已有 %d 条**拟做**（status=proposed）。"
                 "它们还没有实现变体，所以 run 会（且应该）拒绝：" % len(prop)]
        for c in sorted(prop, key=lambda x: x.get("priority", 99))[:3]:
            lines.append("  [%s] %s — %s" % (c.get("priority", "-"), c.get("id"),
                                              str(c.get("hypothesis", ""))[:70]))
        lines.append("  推进：实现变体 → 把 status 改成 pending 并补 variant/done_when "
                     "→ loop.py run <id>")
        return "\n".join(lines), False
    return ("\n下一步：待做 0 条、拟做 0 条 —— 这张卡上没有候选了。\n"
            "  从通用信号（roofline / 带宽 / 占用率 / LDS / 串行比）生成拟做候选：\n"
            "    %s\n"
            "  只看不写：去掉 --apply。生成的是**拟做**不是待做：变体实现出来之前\n"
            "  run 仍然会拒，这是设计如此，不是故障。" % cmd), True



def _budget_line():
    """剩余预算一行。harness 注入 `OPBENCH_DEADLINE_TS`（绝对 unix 秒）。

    2026-12-02 实测：引擎里没有任何预算/deadline 概念，C 臂自己在 12:18:49
    用 `date` 手算了一次 60% 线；最后 2 分 8 秒还在等模型响应，被 SIGKILL 收走。
    agent 看不到剩余时间，就没法把"再跑一轮"和"先写结论"排序。
    """
    try:
        _dl = float(os.environ.get("OPBENCH_DEADLINE_TS") or 0)
    except (TypeError, ValueError):
        return ""
    if _dl <= 0:
        return ""
    import time as _t
    _left = int(_dl - _t.time())
    if _left < 0:
        _left = 0
    _m, _s = divmod(_left, 60)
    _warn = "  ← **先写 report.md / 落交付物，别再开新一轮**" if _left < 180 else ""
    return "剩余预算  %d 分 %02d 秒%s" % (_m, _s, _warn)



def _next_v2_block(card):
    """W1（V2-WIRING-PLAN）：`next --json` 的 v2 只读影子块 → (block|None, warning)。

    开关解析 / 构建 / 降级全在 `engine/v2_shadow.py`；这里只做两件兜底：
    模块缺失（单文件裁剪部署）→ 不输出（等同 off）；任何异常 → `{"ok": False}`，
    **绝不改变 rc / 旧字段**。告警文案由调用方打到 stderr（stdout 只留 JSON 契约行）。
    """
    try:
        _v2 = _sibling("v2_shadow")
        if _v2 is None:
            return None, ""
        return _v2.next_block(card)
    except Exception as _exc:  # noqa: BLE001 - 影子块失败不许影响 next
        # 连 v2_shadow 都加载不了时读不到它的开关解析；但 `OPS_V2=off` 是硬承诺：
        # 关了就不许出现 v2 键。这里只做这一个字面量兜底（其余非法值由模块归一）。
        if (os.environ.get("OPS_V2") or "").strip().lower() == "off":
            return None, ""
        return {"ok": False, "error": "%s: %s" % (type(_exc).__name__, _exc)}, ""


def cmd_next(a):
    """打印「下一步做什么」—— 给 agent 和人都只用读这几行。"""
    ns = _nextstep()
    plan = ns.plan_next(a.card)
    # FIX10：上次测量被 GPU 窗口拒过 → blocked[] 里给 gpu.busy +「等 GPU 窗口」。
    # 只读窗口标记、**不现场采样**（否则 next 输出会随机器负载变化，快照/断言 flaky；
    # 为什么这样取舍见 engine/gpu_window.py::plan_blockers 的 docstring）。
    _gwb = _gpu_blockers(a.card, plan)
    if _gwb:
        plan = dict(plan)
        # 放最前：窗口被占是「现在就能解」的阻塞（人读只显示前 4 条）
        plan["blocked"] = _gwb + list(plan.get("blocked") or [])
    if _want_json(a):
        # W1（V2-WIRING-PLAN §3）：附加只读 v2 影子块（默认 shadow，OPS_V2=off 关闭）。
        # 旧字段一字不改：新键加在末尾，除 `v2` 外旧 JSON 逐字节相同；rc 不受影响。
        _v2_block, _v2_warn = _next_v2_block(a.card)
        if _v2_warn:
            print(_v2_warn, file=sys.stderr)
        if _v2_block is not None:
            plan = dict(plan)
            plan["v2"] = _v2_block
        # 单行：调用方常用 `| tail -1 | json.tool` 取契约行。
        _json_line(_json_dumps(plan, ensure_ascii=False))
    else:
        _b = _budget_line()
        if _b:
            print(_b)
        print(ns.render(plan))
        # ★ P4-C（2026-12-06）：阻塞必须**在第一屏说清 rule_id + 满足方式**。
        # attempt-64 实测：agent 读 10 次引擎源码才拼出「为什么被拒」——
        # 因为 `next` 只给散文 reason，不给判据。这里直接给 `blocked`。
        _pb = plan.get("blocked") or []
        if _pb:
            print("\n阻塞（报告 rule_id，**不要读 engine/ 源码推规则、不要绕门**）：")
            for _ln in _blocked_lines(_pb):
                print(_ln)
            print("  （机器读：`loop.py next --json | jq .blocked`）")
        # ★ 强制晋升状态（2026-12-04）：把硬标准挂到 `next` 第一屏。
        #
        # 为什么必须印在这里：`gate_problems` 只在 `run` 时拒绝，agent 读
        # `next` 时并不知道规则与原因。真臂实测它连读 8 次 next 都没意识到
        # 「P0 是强制的」——规则只写在文档/代码里等于没写。
        _esc = _engine("escalation")
        if _esc is not None:
            try:
                _rep = _esc.escalation_report(a.card)
            except Exception:                                # noqa: BLE001
                _rep = {}
            _esc_lines = []
            _rl = str(_rep.get("required_level") or "")
            _la = str(_rep.get("required_language") or "")
            if _rl:
                _esc_lines.append("最低可做层 **%s** —— 更低层的候选 `run` 会被拒绝"
                                  % _rl)
            if _la and _la != "triton":
                _esc_lines.append("要求实现语言 **%s** —— 候选需声明 `language: %s`"
                                  % (_la, _la))
            # ★ P 层覆盖（动态选层的依据）：让 agent 看到「哪层试过/没试」，
            # 否则它只会看到「最低可做层 P0」却不知道 P0 从没试过（实测根因）。
            _st = (((_rep.get("route") or {}).get("level_stats")) or {})
            if _st:
                _cov = " · ".join(
                    "%s %d/%d(试%d%s)" % (
                        lv, int(st.get("attempted") or 0),
                        int(st.get("total") or 0), int(st.get("attempts") or 0),
                        ", NO_GAIN %d" % st.get("nogain")
                        if st.get("nogain") else "")
                    for lv, st in _st.items())
                _esc_lines.append("P 层覆盖（动态选层依据）：" + _cov)
            for _r in (_rep.get("reasons") or [])[:3]:
                _esc_lines.append("· " + str(_r))
            # 语言档可用性：让 agent 知道哪档真能用（缺库/没权限的档要求它也做不到）
            try:
                _avail = _esc.available_languages() if _esc is not None else {}
            except Exception:                                # noqa: BLE001
                _avail = {}
            if _avail:
                _ok = [k for k, v in _avail.items() if v[0]]
                _no = [("%s（%s）" % (k, str(v[1])[:40]))
                       for k, v in _avail.items() if not v[0]]
                _esc_lines.append("可用语言档：%s" % ", ".join(_ok))
                if _no:
                    _esc_lines.append("不可用：" + "；".join(_no))
            if _esc_lines:
                print("\n强制晋升（**硬标准，不是建议**）：")
                for _l in _esc_lines:
                    print("  " + _l)
        # ★ 传统优化矩阵阶段（2026-12-04）：让 agent 知道「这层该做什么、什么条件下必须停」。
        # 只印结论行，不印整张矩阵（会淹没问题本身）。
        _om = _engine("opt_matrix")
        if _om is not None:
            try:
                _plan = _om.traditional_plan(a.card)
            except Exception:                                # noqa: BLE001
                _plan = {}
            if _plan.get("stage"):
                if _plan.get("ceiling"):
                    print("\n传统矩阵  **物理触顶**：%s" % str(_plan.get("reason"))[:120])
                else:
                    # 层门优先：传统矩阵给的是「该层内用什么技术」，
                    # 而「先做哪一层」由强制晋升门决定 —— 两行并排时必须说清，
                    # 否则 agent 会读成「一个让做 P0、一个让做 P1」。
                    _rl = ""
                    try:
                        _esc2 = _engine("escalation")
                        if _esc2 is not None:
                            _rl = str((_esc2.escalation_report(
                                a.card) or {}).get("required_level") or "")
                    except Exception:                        # noqa: BLE001
                        _rl = ""
                    _note = ("（**先做哪层由强制晋升门定**：当前最低可做 %s；"
                             "本行说的是该层内用什么技术）" % _rl) if _rl else ""
                    print("\n传统矩阵  技术上该做 **%s**（%s）%s"
                          % (_plan["stage"], str(_plan.get("reason"))[:90], _note))
                    if _plan.get("skipped"):
                        print("           已跳过：%s" % ", ".join(_plan["skipped"]))
                    _m = _plan.get("m")
                    if _m is not None:
                        print("           M=%s → 带宽触顶阈值 %.1f%%"
                              % (_m, (_plan.get("bw_ceiling") or 0) * 100))
        # ★ 性能目标（2026-12-05 业主口径）：把**这张卡的达标线**印在首屏。
        #
        # 真臂实测（op-moe-layer-l1 第 7 轮）：agent 跑赢基线 11.95% 就收工，
        # 而 roofline 上 achieved_tf/achievable_tf = 41.9%（目标 70%）。
        # 根因不是它偷懒，是**它从没见过达标线** —— 那个比值要它自己翻
        # roofline.json、自己挑分母、自己算，于是它不算。
        # 目标由 `engine/perf_targets.py` 从卡内 roofline/contract/shapes 推；
        # 这里只负责显示（「能不能收工」的判定在 nextstep 的收工门，不在这）。
        _pt = _engine("perf_targets")
        if _pt is not None:
            try:
                _ev = _pt.evaluate(a.card) or {}
            except Exception:                                # noqa: BLE001
                _ev = {}
            _hl = str(_pt.headline(_ev) or "") if _ev else ""
            if _hl:
                print("\n性能目标  " + _hl)
                try:
                    _note_lines = _pt.notes(_ev) or []
                except Exception:                            # noqa: BLE001
                    _note_lines = []
                # 首屏 notes 上限从 4 提到 6：新增的「硬件上下文」和
                # 「结构升级路径」都在尾部，4 条会把最有用的两行吃掉
                # （真臂 attempt-13 实测：agent 只看到前半截）。
                for _nl in _note_lines[:6]:
                    print("          " + str(_nl))
        # 单步命令之外，明确告诉 agent 还有多轮编排入口（REVIEW-3-ADVANCE）：
        # 少了这一行，next 的语义就是「跑一条 / 停」，它会以为引擎只有单轮。
        print("\n多轮编排  想一次跑完整多轮（含队列空时自动 forge）→ "
              + _agent_cmd("scripts/advance.py",
                           "--card %s --max-rounds 3" % a.card))
    # 退出码：能推进=0，已收敛/需收尾=1。脚本化调用靠它判断是否继续。
    return 0 if plan.get("action") in ("run", "baseline", "implement", "explore") else 1



#: `do --exec` 允许执行的 loop.py 子命令（都是一次性动作）。
#: `next` / `do` 会再次进入协调器 → 成环，明确拒绝（见 _cmd_do 的 docstring）。
_ONE_SHOT_SUBCMDS = ("status", "queue", "report", "enumerate", "resume", "record",
                     "promote", "claim", "run", "probe", "impl-broken",
                     "direction-refuted", "stalled", "verify", "adopt",
                     "diagnose", "toolbox", "paired", "ablate")



def _chain_cmd_safety(cmd):
    """`do --exec` 执行前检查 → (ok, why)：防递归、防「不是命令的命令」。

    规则（与 _cmd_do 的 docstring 同源）：
      ① 不是 shell 命令（例如 implement 的「编辑 <卡>/_common.py」）→ 不执行，
         只打印。那种步骤必须模型动手，subprocess 代跑没有意义；
      ② 命令里调 `loop.py` 且子命令是 `next` / `do` → 拒绝。**这两个会再次
         进入协调器**，do→next→do 就是环；其它 loop.py 子命令（run/claim/
         promote/... 一次跑完就退出）放行。
    """
    import shlex as _shlx
    text = str(cmd or "").strip()
    if not text:
        return False, "没有可执行的命令（cmd 为空）"
    try:
        toks = _shlx.split(text)
    except ValueError as e:
        return False, "命令解析失败：%s" % e
    if not toks:
        return False, "没有可执行的命令（cmd 为空）"
    if Path(toks[0]).name not in ("python3", "python", "sh", "bash", "env"):
        return False, ("这一步不是一条 shell 命令（%r）—— 需要模型/人动手，"
                       "do --exec 不代跑；命令已打印在上面，照做后重新 do"
                       % text.splitlines()[0][:120])
    for i, tok in enumerate(toks):
        if Path(tok).name != "loop.py":
            continue
        # loop.py 自己的选项（-C/--card/--json/...）不是子命令：跳过它们再找
        # 第一个裸 token。否则 `loop.py -C <卡> next` 会被误读成子命令 "-C"。
        j = i + 1
        while j < len(toks):
            if toks[j] in ("-C", "--card"):
                j += 2                      # 选项 + 它的值
                continue
            if toks[j].startswith("-"):
                j += 1
                continue
            break
        sub = toks[j] if j < len(toks) else ""
        if sub in ("next", "do"):
            return False, ("命令会再次进入协调器（loop.py %s）—— do --exec 拒绝执行，"
                           "防止 next→do 成环；判定已打印，照 cmd 手动跑一次即可"
                           % (sub or "?"))
        if sub and sub not in _ONE_SHOT_SUBCMDS:
            return False, "loop.py 子命令 %r 不在 do 的一次性白名单里，拒绝执行" % sub
    return True, ""



def _cmd_do(a):
    """`loop.py -C <卡> do [--exec] [--json]` —— 把协调器收口成一条命令。

    调 `nextstep.plan_next()` 拿 `{task_type, why, cmd}`：
      · 默认只打印判定（任务类型 / 为什么 / 消费与产出 / 命令），**不执行**；
      · `--exec` 用 subprocess 执行那条命令（引擎自己生成的命令，不是用户输入），
        退出码原样返回；`--json` 输出 `{ok,task_type,why,cmd,blocked_by,executed,rc}`。

    ## 防递归：选择「明确拒绝执行（只打印）」，不静默跳过

    `loop.py` 自己的**一次性**子命令是允许执行的（do --exec → run/claim/promote/
    ablate/paired/...，每个跑完就退出，不会再回来问"下一步"）。会成环的只有两类，
    两条都堵死：
      ① 命令里又调 `loop.py next` / `loop.py do` —— 协调器调协调器。识别方式：
         cmd 里的 loop.py 后面跟的子命令 ∈ {next, do} → 拒绝，rc=2；
      ② `do --exec` 的子进程里再跑 `do --exec`（例如 cmd 是个包装脚本）。识别方式：
         执行时给子进程注入 `TOOKIT_LOOP_DO_DEPTH=<n+1>`；`_cmd_do` 一旦看到该
         环境变量（>0）就拒绝 `--exec`，只打印判定。任何层级的重入都不会真执行。
    拒绝时 plan 仍然完整打印（--json 下仍给契约行），agent 可以决定自己照 cmd 跑。
    """
    ns = _nextstep()
    plan = ns.plan_next(a.card)
    cmd = str(plan.get("cmd") or "")
    want_exec = bool(getattr(a, "do_exec", False))
    try:
        depth = int(os.environ.get("TOOKIT_LOOP_DO_DEPTH") or 0)
    except (TypeError, ValueError):
        depth = 0

    out = {"ok": True, "action": "do",
           "task_type": plan.get("task_type"),
           "next_action": plan.get("action"),
           "reason": plan.get("reason"), "cmd": cmd,
           "upstream": plan.get("upstream") or [],
           "downstream": plan.get("downstream") or [],
           "blocked_by": plan.get("blocked_by") or [],
           "executed": False, "rc": None, "refused": None}

    refuse = None
    if want_exec:
        if depth > 0:
            refuse = ("检测到 TOOKIT_LOOP_DO_DEPTH=%d：do --exec 的递归重入被拒绝，"
                      "只打印判定（防环）" % depth)
        else:
            _ok, _why = _chain_cmd_safety(cmd)
            if not _ok:
                refuse = _why

    if want_exec and not refuse:
        out["executed"] = True
        env = dict(os.environ)
        env["TOOKIT_LOOP_DO_DEPTH"] = str(depth + 1)
        sys.stdout.flush()
        sys.stderr.flush()
        proc = subprocess.run(cmd, shell=True, env=env,
                              **_json_child_stdio())     # --json 时子进程日志走 stderr
        out["rc"] = int(proc.returncode)
        out["ok"] = proc.returncode == 0
        rc = int(proc.returncode)
    else:
        out["refused"] = refuse
        rc = 2 if refuse else 0
        if not _want_json(a):
            print(ns.render(plan))
            print("\n任务类型  %s（action=%s）"
                  % (plan.get("task_type"), plan.get("action")))
            if plan.get("upstream"):
                print("消费      %s" % ", ".join(plan["upstream"]))
            if plan.get("downstream"):
                print("产出      %s" % ", ".join(plan["downstream"]))
            if plan.get("blocked_by"):
                print(_c("不可达    %s；%s" % ("；".join(plan["blocked_by"]),
                                              "先补上游再 next"), WARN))
            if refuse:
                print(_c("不执行    %s" % refuse, WARN))
            else:
                print("\n执行      %s" % ("已执行（--exec）" if want_exec
                                          else "未执行（加 --exec 才跑）"))
    if _want_json(a):
        _json_line(_json_dumps(out, ensure_ascii=False))
    return rc



def _knowledge_lines(know):
    """`status` 的知识层行：每形状一行，形如

        已知最好  pub-2048 0.1824 ms（impl-a, 50 iters, sclk 1200）
                   pub-4096 未测

    `ms: null` 的形状必须显示「未测」—— 不许把没测过的形状说成有数。
    没有 knowledge 文件时返回空列表（`status` 保持原样，不打印噪声）。

    为什么 status 要单独报它：2026-12-02 实测，C 臂工作目录里 `runs/` 被
    排除（证据门要求），引擎于是报「共记录 0 条 / 先跑 baseline-ref」，
    而这张卡历史上已经做到 0.1824 ms。知识层让「本轮没账本」不再等于
    「这张卡没有历史」。
    """
    best = (know or {}).get("best") or {}
    if not isinstance(best, dict) or not best:
        return []
    names = [str(n) for n in best]
    width = max(len(n) for n in names) + 1
    out, first = [], True
    for name in names:
        e = best.get(name)
        e = e if isinstance(e, dict) else {}
        head = "已知最好  " if first else "          "
        first = False
        ms = e.get("ms")
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            out.append("%s%-*s未测" % (head, width, name))
            continue
        bits = []
        if e.get("variant"):
            bits.append(str(e["variant"]))
        if e.get("iters") is not None:
            bits.append("%s iters" % e["iters"])
        if e.get("sclk_mhz") is not None:
            bits.append("sclk %s" % e["sclk_mhz"])
        out.append("%s%-*s%.4f ms（%s）"
                   % (head, width, name, float(ms),
                      ", ".join(bits) or "口径未记录"))
    return out



def _knowledge_json(know):
    """`status --json` 的 knowledge 段：只给数，**不参与证据/轮次判定**。"""
    best = (know or {}).get("best") or {}
    if not isinstance(best, dict):
        return {}
    return {str(k): {"ms": (v or {}).get("ms"), "variant": (v or {}).get("variant"),
                     "iters": (v or {}).get("iters"),
                     "sclk_mhz": (v or {}).get("sclk_mhz")}
            for k, v in best.items() if isinstance(v, dict)}



def _brief_line(card) -> str:
    """status 第一屏的「简报」一行：**先读这个再动手**。

    ## 为什么必须在第一屏（2026-12-03 真臂实测）

    wave3（budget 900s）把 67% 的预算花在读文件（必读 1410 行），第一次 `run`
    出现在起跑 10 分钟后。同一天 `status` 的教训是：**agent 只读第一屏**
    （C 臂唯一一次执行 loop.py 就是 `status`，读到「待做 0」就走了）。

    所以「有一份 60 行的简报，先读它」这件事必须出现在第一屏；写在第二屏
    等于没说。简报路径优先看 attempt 根（harness 落位的 `BRIEF.md`），
    其次卡内 `knowledge/brief.md`（直接对着仓库卡跑时）。
    """
    import os
    cands = [os.path.join(os.getcwd(), "BRIEF.md"),
             str(Path(card) / "knowledge" / "brief.md")]
    for p in cands:
        try:
            if os.path.isfile(p):
                with open(p, encoding="utf-8", errors="replace") as f:
                    n = len(f.read().splitlines())
                rel = os.path.relpath(p, os.getcwd())
                return "简报      %s（约 %d 行，先读这个再动手）" % (rel, n)
        except OSError:
            continue
    return "简报      无（卡里还没有 knowledge/brief.md；先按 SKILL.md 走）"



def _ctxmod():
    """惰性加载 `engine/ctx.py`。失败返回 None，**绝不抛**。"""
    try:
        import importlib.util as _ilu
        import sys as _sys
        p = Path(__file__).resolve().parent / "ctx.py"
        if not p.is_file():
            return None
        if "_ctxmod" in _sys.modules:
            return _sys.modules["_ctxmod"]
        spec = _ilu.spec_from_file_location("_ctxmod", str(p))
        m = _ilu.module_from_spec(spec)
        _sys.modules["_ctxmod"] = m
        spec.loader.exec_module(m)
        return m
    except Exception:
        return None



def _ctx_line(card):
    """status 第一屏的进度行。失败返回空串（**绝不因为 ctx 崩 status**）。"""
    m = _ctxmod()
    if m is None:
        return ""
    try:
        return m.summary_line(card) or ""
    except Exception:
        return ""



def _ctx_failed_line(card):
    m = _ctxmod()
    if m is None:
        return ""
    try:
        return m.failed_plans_text(card) or ""
    except Exception:
        return ""



def _budget_from_records(card, recs):
    """从账本最近一条的 ts 推「这一轮已过了多少秒」→ 余量。

    注：拿不到总预算时返回 None（模板会写「—」，不编造）。
    """
    import os as _os
    import time as _t
    try:
        tot = float(_os.environ.get("OPBENCH_BUDGET_S") or 0)
    except (TypeError, ValueError):
        tot = 0
    if tot <= 0 or not recs:
        return None
    try:
        last = recs[-1]
        ts = str(last.get("ts") or "")
        if len(ts) >= 19:
            started = _t.mktime(_t.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S"))
            return max(0, int(tot - (_t.time() - started)))
    except (ValueError, OverflowError):
        pass
    return None



def _budget_left_s():
    """剩余预算秒数（读 OPBENCH_DEADLINE_TS 环境变量）。拿不到返回 None。"""
    import os as _os
    import time as _t
    try:
        dl = float(_os.environ.get("OPBENCH_DEADLINE_TS") or 0)
        if dl > 0:
            return max(0, int(dl - _t.time()))
    except (TypeError, ValueError):
        pass
    return None



#: `status` 人读最多列几条阻塞（其余指向 --json）。
_BLOCKED_SHOW = 4


def _blocked_entry(rule_id, current="", **kw):
    """造一条阻塞；`plan.blocked` 不可用时返回 None（调用方过滤）。"""
    if _BLOCKED is None:
        return None
    return _BLOCKED.entry(rule_id, current, **kw)


def _blocked_merge(items):
    """去重合并（`plan.blocked` 不可用时原样返回非空项）。"""
    if _BLOCKED is None:
        try:
            from plan.blocked import merge as _m
            return _m(items)
        except Exception:                        # noqa: BLE001
            return [x for x in items if x]
    return _BLOCKED.merge(items)


def _blocked_lines(items, limit=_BLOCKED_SHOW):
    """人读行；`plan.blocked` 不可用时给一行兜底（不许静默消失）。"""
    if not items:
        return []
    if _BLOCKED is None:
        return ["  - " + str(x) for x in items[:limit]]
    return _BLOCKED.render_lines(items, limit=limit)


def _gpu_blockers(card, plan):
    """FIX10：GPU 窗口标记 → `gpu.busy` 五字段（next/status 共用；失败返回 []）。"""
    mod = _engine("gpu_window")
    if mod is None:
        return []
    try:
        return mod.plan_blockers(Path(str(card)), plan)
    except Exception:                                    # noqa: BLE001
        return []                                        # 窗口提示坏了不许让 next/status 崩


def _gate_blockers(card, plan, recs, cands):
    """`status` 的阻塞全量 = plan 的阻塞 + **运行期才会撞到的门**（P4-C）。

    ## 为什么 status 要比 next 多算一步（attempt-64 实测）

    attempt-64 的 `next` 打印「六道门·方向预算 通过」，agent 照做却被
    `run` 的语言门/性能证据门拒；因为 `next` 的 preflight 与 `run` 的门不是
    同一套。它于是 08:26:52 / 08:36:35 两次去 `grep engine/loop.py` 反推。
    这里把「run 前会被哪道门拒」提前算出来，agent 读一次 `status --json` 就有
    rule_id + 满足方式，不必读源码。

    额外三类（next 看不到，因为它们在测量/交付时刻才成立）：
      · 性能证据缺项（perf_evidence.check：direction → 必需 pmc/isa/trace）；
      · 脏窗口（最近一条记录 window.contention=dirty / 脏分母熔断）；
      · 预算（剩余秒数低于收尾阈值）。
    """
    items = list((plan or {}).get("blocked") or [])
    det = (plan or {}).get("detail") or {}
    _cands = [c for c in (cands or {}).get("candidates") or []
              if isinstance(c, dict)]
    # ① 性能证据门：run 前会被拒的缺项（与 run 的判据同源）
    try:
        _pe = _engine("perf_evidence")
        _tag = str(det.get("tag") or "")
        if not _tag and recs:
            _tag = str(recs[-1].get("tag") or "")
        _cand = None
        for _c in _cands:
            if _tag and str(_c.get("id") or "") == _tag:
                _cand = _c
                break
            if _tag and str(_c.get("variant") or "") == _tag:
                _cand = _c
                break
        _dirn = str((_cand or {}).get("direction") or "")
        if _pe is not None and _dirn:
            _probs = [p for p in _pe.check(Path(str(card)), _dirn, _tag)
                      if not p.get("soft")]
            for _p in _probs[:3]:
                _e = _blocked_entry(
                    _p.get("rule_id") or "gate.perf_evidence",
                    current=_p.get("why") or "缺必需性能证据",
                    how_to_satisfy=_p.get("hint") or "")
                if _e:
                    items.append(_e)
    except Exception:                            # noqa: BLE001
        pass                                     # 门判定坏了不许让 status 崩
    # ② 窗口脏 / 脏分母熔断（最近一条记录的 window）
    if recs:
        _last = recs[-1]
        _win = _last.get("window") or {}
        _why = str(_last.get("reason") or "")
        _cont = str(_win.get("contention") or "")
        if _cont == "dirty" or "脏分母" in _why:
            _e = _blocked_entry(
                "gate.dirty_denominator" if "脏分母" in _why else "env.gpu_contended",
                current="%s %s：%s" % (_last.get("tag") or "?",
                                      _last.get("decision") or "?",
                                      _why or "窗口不 clean"))
            if _e:
                items.append(_e)
    # ③ 预算：低于 3 分钟时先收尾，不再开新方向（与 L4 预算门同阈值口径）
    _bl = _budget_left_s()
    if _bl is not None and _bl <= 180:
        _e = _blocked_entry("budget.exhausted", current="剩余 %ds" % _bl)
        if _e:
            items.append(_e)
    # ④ 非 normal purpose 的队列候选：只可诊断，不可 claim/交付（P4-B 白名单）
    _diag = [str(c.get("id") or "?") for c in _cands
             if str(c.get("status") or "pending") in ("pending", "todo", "proposed")
             and str(c.get("purpose") or "performance").lower()
             in ("ablation", "calibration", "ablate", "debug")]
    if _diag:
        _e = _blocked_entry(
            "gate.purpose_exempt",
            current="队列里 %d 条诊断件（%s）—— 只出诊断数，不进 claim/交付"
                    % (len(_diag), ", ".join(_diag[:4])))
        if _e:
            items.append(_e)
    # ⑤ FIX10：GPU 窗口忙（上次测量被快速拒测过）→ 给「等 GPU 窗口」的机器可读阻塞。
    # 与 run 的快速拒测同源（engine/gpu_window.py）；只读窗口标记，不现场采样。
    # 放最前：窗口被占是「现在就能解」的阻塞（status 人读只显示前 4 条）。
    items = _gpu_blockers(card, plan) + items
    return _blocked_merge(items)


def _status_records(card):
    """`status` 的账本视图：**与 `next` 同源**（本轮 `.artifacts` + 卡内历史）。

    ## 为什么不能直接用 `read_records`（2026-12-05 实测）

    `read_records()` 只读 `db_dir(card)`（本轮运行账），而 `next` 走
    `nextstep.read_records()`（本轮 + 卡内历史，去重）。两个消费者读两个
    路径 → 同一屏两个数：

        op-moe-layer-l1: `status` 共记录 24 条 / `next` 记录 365 条

    agent 以 `status` 为准就会以为「没跑过」，以 `next` 为准又会看到历史
    混进本轮。这里统一到 `nextstep.read_records()`（`_run_ledger_dir` 那条路）。

    ## 仍然丢掉无 `tag` 的行

    `read_records()` 的既有契约（2026-12-05 op-flash-mla 实测：`queue` 按
    `r["tag"]` 取值直接 KeyError）。`nextstep.read_records()` 不做这个过滤，
    所以这里补上 —— 视图对齐不等于把 iteration 行也当测量。

    取不到 nextstep（单文件部署）时退回原 `read_records()`，行为与改动前一致。
    """
    try:
        ns = _nextstep()
        if ns is not None:
            return [r for r in ns.read_records(Path(str(card)))
                    if isinstance(r, dict) and "tag" in r]
    except Exception:                                 # noqa: BLE001
        pass
    return read_records(card)



def cmd_status(a):
    card, cands = a.card, load_candidates(a.card)
    recs = _status_records(card)
    pend = [c for c in cands["candidates"]
            if isinstance(c, dict) and c.get("status", "pending") == "pending"]
    _blk_printed = False
    # 兜底：模板块不可用时，退回原单行（至少告诉它「第几步」）
    if not _blk_printed:
        _sl = _ctx_line(a.card)
        if _sl and not _want_json(a):
            print(_sl)
            _fl = _ctx_failed_line(a.card)
            if _fl:
                print(_fl)
            print()
    print("卡片      %s" % card)
    # **第一行就说下一步**。实测（2026-11-28）：C 臂唯一一次执行 loop.py 就是
    # `status`，读到「待做 0」就走了。它不会再读第二屏 —— 所以下一步必须在这儿。
    _plan = None
    _ns = None
    _blocked = []
    try:
        _ns = _nextstep()
        _plan = _ns.plan_next(card)
        _blocked = _gate_blockers(card, _plan, recs, cands)
        _lbl = {"run": "跑实验", "implement": "实现变体", "explore": "出题",
                "baseline": "先测基线", "stop": "停止"}.get(_plan.get("action"),
                                                           _plan.get("action"))
        print("下一步    %s —— %s" % (_lbl, str(_plan.get("reason", ""))[:100]))
        print("命令      %s" % _plan.get("cmd", ""))
        if _blocked and not _want_json(a):
            print("\n阻塞（机器读 `loop.py status --json | jq .blocked`；"
                  "报告 rule_id，不要读 engine/ 源码、不要绕门）：")
            for _ln in _blocked_lines(_blocked):
                print(_ln)
        # ★ stage 模板块（2026-12-03，业主设计）：role/rules/context/next 四段。
        # 必须传真实 _plan —— 传 None 会让字段全变「—」且 stage 误判 blocked（已实测）。
        # 注意：禁止写进 harness prompt（三臂必须逐字相同），只在这里渲染。
        # 2026-12-03：预算。status 由部分场景拿不到 OPBENCH_DEADLINE_TS
        # （agent 手动跑、或 staging 没传），此时从记录里的 started_at 推。
        _bl = _budget_left_s()
        if _bl is None:
            try:
                _bl = _budget_from_records(card, recs)
            except Exception:                         # noqa: BLE001
                _bl = None
        try:
            _sp = _engine("stage_prompt")
            if _sp is not None and not _want_json(a):
                # tool_id/tool_args 用与工具行相同的 stage 映射（保证两处一致）
                _stg_map = {
                    "no_candidate":  ("toolbox_list", {}),
                    "has_candidate": ("kernel_trace", None),
                    "has_champion":  ("pmc_counters", None),
                }
                _act0 = str((_plan or {}).get("action") or "")
                _st0 = ("no_candidate" if _act0 in ("explore", "card") else
                        "has_champion" if _act0 in ("ablate", "claim", "promote", "stop") else
                        "has_candidate")
                _tid0, _ta0 = _stg_map.get(_st0, ("", {}))
                if _tid0 and _ta0 is None:
                    try:
                        _ta0 = {"card": str(Path(str(card)).resolve())}
                        if _tid0 == "kernel_trace":
                            _ta0.update({"kernel_filter": "", "iters": 1})
                    except OSError:
                        _ta0 = {}
                _blk = _sp.render_stage_block(
                    Path(str(card)), _plan, budget_left=_bl,
                    tool_id=_tid0, tool_args=_ta0)
                if _blk:
                    print(_blk)
                    print()
                    _blk_printed = True
        except Exception:                             # noqa: BLE001
            pass
        # ★ 工具指令（2026-12-03 实测）：只列"可用工具"无效（34 次调用 0 次 MCP），
        # 但明确命令会让模型真的调用。把工具写成「下一步的必做前置」，紧跟命令之后。
        _stage_tool = {
            "no_candidate":  ("toolbox_list",  "先看清这张卡能用哪些工具，再动手"),
            "has_candidate": ("kernel_trace",  "先看时间花在哪个 kernel 上，再决定改哪里"),
            "has_champion":  ("pmc_counters",  "先看为什么慢（带宽/算力/延迟/寄存器），再决定下一步"),
        }
        _act = str(_plan.get("action") or "")
        _st = ("no_candidate" if _act in ("explore", "card") else
               "has_champion" if _act in ("ablate", "claim", "promote", "stop") else
               "has_candidate")
        if _st in _stage_tool:
            _tid, _twhy = _stage_tool[_st]
            # 2026-12-03 attempt-17 实测：工具选对了，但**目标卡跑不了** ——
            # `pmc_kernel_driver.py` 硬要求 `baselines/impl.py`（否则拒绝退回临时 matmul，
            # 因为"采的是这个 kernel"会变成假话）。nofeed 卡没有它 → rc=1 白调。
            # 所以这里做可行性判断：不满足就换成不需要 impl 的工具，并说明原因。
            # 自己判（不复用下面的 _real_card_dir，它在此处还未定义）
            _rc_tmp = Path(str(card))
            try:
                _rc_tmp = _rc_tmp.resolve()
                if not ((_rc_tmp / "baselines" / "impl.py").is_file()):
                    for _b in (_rc_tmp / "skill" / "Plugins" / "ops" / "skills",
                               _rc_tmp / "Plugins" / "ops" / "skills"):
                        try:
                            if _b.is_dir():
                                for _d in sorted(_b.iterdir()):
                                    if (_d / "baselines" / "impl.py").is_file():
                                        _rc_tmp = _d
                                        break
                        except OSError:
                            pass
            except OSError:
                pass
            _need_impl = _tid in ("kernel_trace", "pmc_counters", "att_trace", "kernel_stack")
            _has_impl = (_rc_tmp / "baselines" / "impl.py").is_file()
            if _need_impl and not _has_impl:
                _tid, _twhy = ("toolbox_list",
                               "本卡**没有 baselines/impl.py**，照不出真实 kernel —— "
                               "先看工具清单/补实现，别调 kernel_trace（会 rc=1）")
                _st = "no_impl"
            # 2026-12-03 attempt-15 实测：工具行生效（MCP 0→1），但**参数传错** ——
            # card 传了 attempt 目录而不是卡目录，那次返回是错的，等于白调。
            # 所以这里把「可直接粘贴的参数」写死，别让模型自己猜 card 是什么。
            # 2026-12-03 attempt-16 实测：agent 会用 `loop.py -C . status`（把卡内容
            # cp 到 attempt 根），此时 a.card 是 attempt 目录 → 工具参数给错位置，
            # 那次调用返回的东西根本不对。所以这里要**找出真卡目录**。
            def _real_card_dir(_c):
                _c = Path(str(_c)).resolve()
                # ① 自己就是卡
                try:
                    if (_c / "candidates.yaml").is_file() and (_c / "contract.yaml").is_file():
                        return _c
                except OSError:
                    pass
                # ② 下面的 skill/Plugins/ops/skills/<卡>
                for _base in (_c / "skill" / "Plugins" / "ops" / "skills",
                              _c / "Plugins" / "ops" / "skills"):
                    try:
                        if _base.is_dir():
                            _cands = [d for d in sorted(_base.iterdir())
                                      if (d / "candidates.yaml").is_file()]
                            if _cands:
                                return _cands[0]
                    except OSError:
                        pass
                # ③ 向上找
                for _p in [_c] + list(_c.parents):
                    try:
                        if ((_p / "candidates.yaml").is_file()
                                and (_p / "contract.yaml").is_file()):
                            return _p
                    except OSError:
                        continue
                return _c
            try:
                _card_abs = str(_real_card_dir(card))
            except OSError:
                _card_abs = str(card)
            _args = {"card": _card_abs}
            if _tid == "toolbox_list":
                _args = {}          # toolbox_list 不接 card
            elif _tid == "pmc_counters":
                _args["bottleneck_hint"] = ""
            elif _tid == "kernel_trace":
                _args["kernel_filter"] = ""
                _args["iters"] = 1
            import json as _json
            print("工具      mcp__ops-toolbox__%s —— %s" % (_tid, _twhy))
            print("参数      %s" % _json.dumps(_args, ensure_ascii=False))
            print("          ★ 跑上面的命令之前，先调用这个工具（**照上面的参数原样传**）；")
            print("            把返回的关键数字（如 kernel 名 + 耗时占比）贴进报告的 evidence")

    except Exception as _e:                      # noqa: BLE001
        print(_c("下一步    算不出来（%s: %s）" % (type(_e).__name__, _e), WARN))
    # **单轮视图之外还有「多轮编排」**：scripts/advance.py 是唯一入口
    # （plan → 前提门 → 批量 run top-K → replan → 停，队列空还能 --forge 自动造候选）。
    # 必须放第一屏：2026-12-02 实测 C 臂只读到「待做 7 / 共记录 0」就走了 ——
    # 因为从没人告诉它「还能一条命令跑完整多轮」（REVIEW-3-ADVANCE-2026-12-02.md）。
    print("多轮编排（推荐）")
    print("  单轮实验之外，还有多轮自动编排：计划 → 前提门 → 批量跑 top-K → 复规划 → 停")
    print("  命令  " + _agent_cmd("scripts/advance.py",
                                    "--card %s --max-rounds 3" % card))
    # 知识层：卡作者维护的已知最好成绩。**不是本轮证据** —— 只显示，
    # 不进 read_records/calib/轮次统计/claim 门（那些只认 runs/loop 账本）。
    _know = {}
    try:
        _know = _ns.read_knowledge(card) if _ns is not None else {}
    except Exception as _e:                      # noqa: BLE001
        print(_c("已知最好  读 knowledge 失败（%s: %s）"
                 % (type(_e).__name__, _e), WARN))
    _rounds, _reruns = round_stats(recs)
    _b = _budget_line()
    if _b:
        print(_b)
    # 简报：**先读这个再动手**。放在「候选」之前 —— agent 读到「共记录 N 条」
    # 之前就知道有一份 60 行的沉淀，不用通读 1400 行（wave3 实测 67% 预算在读）。
    print(_brief_line(card))
    prop = [c for c in cands["candidates"]
            if isinstance(c, dict) and c.get("status") == "proposed"]
    print("候选      待做 %d / 拟做 %d / 已判死 %d / 停滞可作父代 %d / 共记录 %d 条"
          % (len(pend), len(prop), len(cands["refuted"]),
             len(cands.get("stalled") or []), len(recs)))
    # 紧跟着「共记录 N 条」报知识层：两者是两个独立的数（本轮证据 vs 卡的历史），
    # 并排放才能一眼看出「本轮 0 条，但卡里知道 0.1824」。
    for _ln in _knowledge_lines(_know):
        print(_ln)
    # 轮次与重跑分开报：同一 tag 反复测不算多轮（P0-6）
    print("轮次      独立实验 %d 轮 / 重跑 %d 次（D4 只数前者）"
          % (len(_rounds), len(_reruns)))
    table = direction_table(cands)
    if table:
        print("方向      " + " · ".join(
            "%s %d/%d%s" % (k, v["refutes"], MAX_DIRECTION_REFUTES,
                            "（已封）" if v["exhausted"] else "")
            for k, v in sorted(table.items())))
    for prob in budget_problems(cands):
        print(_c("caveat " + prob, WARN))
    for prob in stalled_parent_problems(cands):
        print(_c("caveat " + prob, WARN))
    if recs:
        last = recs[-1]
        print("最近一次  %s %s → %s" % (last.get("ts"), last.get("tag"), last.get("decision")))
    best = {}
    _vs_task = []
    for r in recs:
        # 漏洞1：ACCEPTED_VS_TASK_BASELINE 只赢了题目基线，**不是**当前最强 ——
        # 不能混进「最强」（混进去就等于把假胜利再展示一遍）。
        if r.get("decision") == DECISION_VS_TASK_BASELINE:
            _vs_task.append(r)
            continue
        if r.get("decision", "").startswith("ACCEPTED") and r.get("decision") != "ACCEPTED_NUMERICS_PENDING_E2E":
            key = r["skv"]
            if key not in best or r["cand_ms"] < best[key]["cand_ms"]:
                best[key] = r
    for skv in sorted(best):
        r = best[skv]
        print("最强      SKV=%-7d %-14s %.4f（base %.4f，%+.1f%%）"
              % (skv, r["tag"], r["cand_ms"], r["base_ms"], r["delta_pct"]))
    if _vs_task:
        print(_c("caveat  有 %d 条记录判定 %s（只赢了题目基线，不是当前最强）——"
                 "不进「最强」列表、不可晋升；要声称打赢最强，请换当前最强作 base 重测"
                 % (len(_vs_task), DECISION_VS_TASK_BASELINE), WARN))
    runnable = [c for c in pend if not budget_problems(cands, tags={c.get("id")})]
    # A1（2026-12-03）：**「下一步」只有一个** —— 以第一行的 plan_next 为准。
    # 原来这里也打印 "下一步：" + 候选列表，与第一行的 "下一步 ablate" 打架。
    # 真臂实测：agent 读完这一屏就放弃引擎循环（scripts/moe_impl.py + /tmp/sweep.py）。
    # 但候选列表**本身是有用的信息**（哪些能跑、被预算/登记门拦住的是哪些），
    # 所以不删，改成独立标签「可跑候选」——与「下一步」分开读，不再有两个下一步。
    if runnable:
        print("\n可跑候选（%d 条，按优先级；被拦住的见上面 caveat）：" % len(runnable))
        for c in sorted(runnable, key=lambda x: x.get("priority", 99))[:3]:
            print("  [%s] %s — %s" % (c.get("priority", "-"), c.get("id"),
                                      str(c.get("hypothesis") or "")[:70]))
    # 工具清单：引擎里已有的检查器（check_means / design_space / ablate …）。
    # **能力不可见 = 没有**（REVIEW-2-WIRING-2026-12-02.md）：status 是 agent
    # 的唯一入口，这里不提它就等于不存在 —— C 臂读完「共记录 0 条」就走、
    # opt 手写 7 个脚本，根因都是这个。按当前状态只露 3–5 条（多了不看）。
    # A3（2026-12-03）：**roofline 摘要进第一屏**。
    # 真臂实测：agent 不会主动去 cat roofline.json（它决定"改什么"恰恰依赖这个），
    # 而 `status` 里原来只在工具命令的参数里出现过一次路径。
    # 若 A2 的自洽门判矛盾，把 blocked_by 也打出来 —— 别让 agent 照错的叙述动手。
    try:
        if _ns is not None:
            _rs = _ns.roofline_state(card)
            if isinstance(_rs, dict) and _rs.get("done"):
                _d = _rs.get("diag") or {}
                _ro = _d.get("roofline") if isinstance(_d.get("roofline"), dict) else {}
                _gaps = _ro.get("gaps") if isinstance(_ro.get("gaps"), dict) else {}
                _gs = " ".join("%s=%.2f" % (k, v) for k, v in _gaps.items()
                               if isinstance(v, (int, float))) if _gaps else ""
                print("口径      roofline: binding=%s limiter=%s%s%s"
                      % (_d.get("binding") or "-",
                         _rs.get("real_limiter") or "-",
                         ("  " + _gs) if _gs else "",
                         ("  confidence=" + str(_d.get("binding_confidence")))
                         if _d.get("binding_confidence") else ""))
                if _rs.get("blocked_by"):
                    print(_c("          ⛔ %s" % _rs["blocked_by"], WARN))
                if _rs.get("selfcheck") == "unknown":
                    print(_c("          (roofline 无 pmc_crosscheck，无法自洽校验)",
                             WARN))
    except Exception:                                   # noqa: BLE001
        pass

    _toolbox = _engine("toolbox")
    if _toolbox is not None:
        # **stage 与「下一步」同源**（2026-12-03 修）：
        # 原来 stage 由 `best` 算（只认 ACCEPTED、排除 NUMERICS_PENDING_E2E），
        # 「下一步」由 plan_next 算（从 knowledge 看冠军）—— 两套冠军判定，
        # 实测出现 stage=has_candidate 却推 ablate（has_champion 的工具）。
        # 现在优先按「下一步的 action」反查注册表 → 两边必然一致。
        # **以「实际显示出来的下一步」为准**（2026-12-03 真臂实测）：
        # 上面 `if runnable: print 候选列表` 这个分支不走 `_plan`，
        # 只对齐 `_plan` 仍会出现「下一步 run 候选 + 工具推 ablate」的矛盾。
        _act = (_plan or {}).get("action") if isinstance(_plan, dict) else None
        _stage_by_plan = (_toolbox.stage_for_tool(_act, None)
                          if (_act and hasattr(_toolbox, "stage_for_tool")) else None)
        # A1（2026-12-03）：**`_stage` 只由 plan 反查**，不许被 runnable 覆盖。
        # 原来 `if runnable: _stage="has_candidate"` 会盖掉 plan 给的 ablate
        # （has_champion 工具），造成「下一步 ablate + 工具推 check_means」矛盾。
        if _stage_by_plan:
            _stage = _stage_by_plan
        elif runnable:
            _stage = "has_candidate"
        else:
            _stage = ("has_champion" if best
                      else "has_candidate" if pend else "no_candidate")
        try:
            _tools_txt = _toolbox.render(card, _stage)
        except Exception as _e:                  # noqa: BLE001
            _tools_txt = ""
            print(_c("工具清单  渲染失败（%s: %s）" % (type(_e).__name__, _e), WARN))
        if _tools_txt:
            print("\n" + _tools_txt)
    if _want_json(a):
        # 机器读的摘要：调 status 的人（driver/CI）不用解析上面那些中文行。
        _json_line(_json_dumps({
            "card": card.name,
            "next": ({"action": _plan.get("action"), "reason": _plan.get("reason"),
                      "cmd": _plan.get("cmd"),
                      # 结构化阻塞（五字段：rule_id/threshold/current/
                      # how_to_satisfy/retry_hint）。P4-C 起是**契约字段**。
                      "blocked": _blocked} if _plan else None),
            "candidates": {"pending": len(pend), "proposed": len(prop),
                           "refuted": len(cands["refuted"]),
                           "stalled": len(cands.get("stalled") or [])},
            "records": {"total": len(recs), "rounds": len(_rounds),
                        "reruns": len(_reruns)},
            # 顶层也放一份（`next.blocked` 之外，status 才有「运行期阻塞」）。
            "blocked": _blocked,
            # 知识层（卡作者维护的已知最好）。**不是本轮证据**，不进上面
            # records/rounds/best 任何一项 —— 调用方要区分「本轮」与「历史」。
            "knowledge": _knowledge_json(_know),
            # 简报是**辅助材料**，不是证据：这里的行数只是「有没有 / 多长」，
            # 不进 records/rounds/best 任何一项。
            "brief": _brief_line(card),
            "directions": {k: {"refutes": v["refutes"],
                               "exhausted": bool(v["exhausted"])}
                           for k, v in sorted(table.items())},
            "best": {str(k): {"tag": r.get("tag"), "cand_ms": r.get("cand_ms"),
                              "base_ms": r.get("base_ms"),
                              "delta_pct": r.get("delta_pct")}
                     for k, r in sorted(best.items())},
        }, ensure_ascii=False))



def cmd_queue(a):
    d = load_candidates(a.card)
    done = {r["tag"] for r in read_records(a.card)}
    table = direction_table(d)
    if table:
        print("# 方向预算（证伪 %d 次封方向 ⇒ 该方向的候选一律不再受理）" % MAX_DIRECTION_REFUTES)
        for k, v in sorted(table.items()):
            print("%-26s %d/%d  %-9s %s" % (k, v["refutes"], MAX_DIRECTION_REFUTES,
                                           v["status"], v["statement"]))
        print()
    print("# 待做（按 priority）")
    for c in sorted([c for c in d["candidates"]
                     if isinstance(c, dict) and c.get("status", "pending") == "pending"],
                    key=lambda x: x.get("priority", 99)):
        mark = "已跑过" if c["id"] in done else ""
        print("%-3s %-22s [%s] %s" % (c.get("priority", "-"), c["id"],
                                      c.get("direction", "无方向"), c.get("hypothesis", "")))
        for k in ("expect", "reason", "evidence"):
            if c.get(k):
                print("      %-8s %s" % (k, c[k]))
        fails = c.get("fails") or []
        if fails:
            print("      %-8s %d/%d 次实现失败；最近：%s"
                  % ("fails", len(fails), MAX_IMPL_FAILS, fails[-1]))
        if mark:
            print("      %-8s %s" % ("note", mark))
    if d.get("stalled"):
        print("\n# 停滞（变慢但结构变了 —— 可以当父代，方向未封）")
        for r in d["stalled"]:
            print("%-22s %-28s %s" % (r["id"], r.get("what_changed", ""), r.get("reason", "")))
    if d["refuted"]:
        print("\n# 已判死（别重开；机制比结论重要）")
        for r in d["refuted"]:
            print("%-22s %-10s %s" % (r["id"], r.get("kind", "impl"), r.get("reason", "")))
    dw = done_when_problems(d)
    if dw:
        print()
        for prob in dw:
            print(_c("caveat " + prob, WARN))
    probs = budget_problems(d)
    if probs:
        print()
        for prob in probs:
            print(_c("caveat " + prob, WARN))
        if _want_json(a):
            _json_line(_json_dumps(_queue_json(d, done), ensure_ascii=False))
        return 2
    if _want_json(a):
        _json_line(_json_dumps(_queue_json(d, done), ensure_ascii=False))
    return 0



def _queue_json(d, done):
    """`queue --json` 的形状：方向预算 + 待做 + 停滞 + 已判死。"""
    def _cand(c):
        return {"id": c.get("id"), "priority": c.get("priority"),
                "direction": c.get("direction"), "status": c.get("status", "pending"),
                "variant": c.get("variant"), "expect": c.get("expect"),
                "ran": c.get("id") in done,
                "fails": len(c.get("fails") or [])}
    return {
        "directions": {k: {"refutes": v["refutes"], "status": v["status"],
                           "exhausted": bool(v["exhausted"]),
                           "statement": v["statement"]}
                       for k, v in sorted(direction_table(d).items())},
        "candidates": [_cand(c) for c in d["candidates"] if isinstance(c, dict)],
        "stalled": d.get("stalled") or [],
        "refuted": d["refuted"],
    }
