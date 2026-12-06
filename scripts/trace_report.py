#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""trace_report —— 把 `<attempt>/trace/events.jsonl` 变成人能读的轨迹。

## 三个消费者（design: `docs/design/TRACE-SCHEMA.md`）

1. **单 attempt 时间线**（`--attempt <ref>`）：一轮迭代里「签名 → 决策 →
   工具 → 被拒 → 测量 → 落盘 → 沉淀」按时间排开，带决策链与门拒绝表。
2. **多 attempt 聚合**（`--aggregate a1 a2 ...` 或 `--aggregate-all`）：
   rule_id 命中率、工具分布、耗时分解、每轮事件完整度 —— 用来回答
   「哪道门最常拒 / 哪一步最耗时 / 哪一轮链路是断的」。
3. **反哺流程**：聚合表就是输入。`--json` 让脚本化消费（改门/改提示/改
   stage 顺序）不用解析中文。

## 为什么 trace 只在 attempt 里、不在仓库里

trace 是**运行态证据**（attempt 一次性、git 不收），与账本（`runs/loop/*.jsonl`）
是同一类东西的两种视角：账本记「测量结论」，trace 记「过程链路」。两者用
`record_id` 对齐，见 `docs/design/TRACE-SCHEMA.md` §4。

## 用法

```
python3 -I scripts/trace_report.py --attempt 70
python3 -I scripts/trace_report.py --attempt <attempt 目录>
python3 -I scripts/trace_report.py --aggregate 64 66 70 --json out.json
python3 -I scripts/trace_report.py --aggregate-all --markdown out.md
```

路径解析与 `scripts/design_metrics.py` 同口径（`attempt-70` / `70` / 路径都认，
`OPS_TRACE_ATTEMPT_BASES` 可覆盖搜索根），这样才能对着同一批真臂目录工作。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: 真臂 attempt 根（与 design_metrics.py 的 ATTEMPT_BASES 同口径）。
ATTEMPT_BASES = ("/workspace/claude-session/runs/*/*",)
_ENV_BASES = "OPS_TRACE_ATTEMPT_BASES"

#: 事件类型（与 engine/trace.py::KINDS 同集合；漂移由测试守）。
KINDS = ("run_start", "signature", "decision", "task_plan", "tool_call",
         "gate_reject", "measure", "persist", "sediment", "run_end")

#: 聚合表的「耗时分解」字段来源：measure 事件的 ms、tool_call 的 duration_ms、
#: run 的 wall（run_end - run_start，两事件 ts 的差，缺失则 None）。
AGG_TOP_N = 12


# ─────────────────────────────────────────────────────────────── 路径解析

def _bases():
    raw = os.environ.get(_ENV_BASES)
    if raw:
        return [p for p in re.split(r"[,\s]+", raw) if p]
    return list(ATTEMPT_BASES)


def _expand_bases():
    out = []
    for pat in _bases():
        hit = sorted(glob.glob(os.path.expanduser(str(pat))))
        out.extend(hit or [str(pat)])
    return out


def attempt_names(ref):
    """`70` / `attempt-70` / 路径 → 候选目录名列表（与 design_metrics 同口径）。"""
    name = str(ref).strip()
    if not name:
        return []
    names = [name]
    m = re.fullmatch(r"(\d+)", name)
    if m is not None:
        names.append("attempt-%s" % m.group(1))
    return names


def resolve_attempt(ref, tried=None):
    """把 attempt 引用解析成目录；解析不了返回 None（**不静默当空 attempt**）。"""
    p = Path(os.path.expanduser(str(ref)))
    if p.is_dir():
        return p
    for base in _expand_bases():
        for name in attempt_names(ref):
            for cand in (Path(base) / name,):
                if tried is not None:
                    tried.append(str(cand))
                if cand.is_dir():
                    return cand
            for hit in sorted(glob.glob(str(Path(base) / "*" / name))):
                if tried is not None:
                    tried.append(hit)
                if os.path.isdir(hit):
                    return Path(hit)
    return None


def trace_path(attempt_dir):
    """trace 文件位置：`<attempt>/trace/events.jsonl`；也认显式 `--trace` 指的文件。"""
    p = Path(str(attempt_dir))
    if p.is_file():
        return p
    return p / "trace" / "events.jsonl"


# ─────────────────────────────────────────────────────────────── 读事件

def read_events(path):
    """读 events.jsonl → (events, problems)。坏行跳过但留问题（不静默）。"""
    problems = []
    events = []
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [], ["读不到 trace：%s（%s）" % (path, exc)]
    for i, line in enumerate(raw.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except ValueError as exc:
            problems.append("第 %d 行不是 JSON：%s" % (i, exc))
            continue
        if not isinstance(ev, dict):
            problems.append("第 %d 行不是对象" % i)
            continue
        if ev.get("kind") not in KINDS:
            problems.append("第 %d 行未知事件类型：%r" % (i, ev.get("kind")))
            continue
        events.append(ev)
    events.sort(key=lambda e: (int(e.get("seq") or 0), str(e.get("ts") or "")))
    return events, problems


def _ts_of(ev):
    return str(ev.get("ts") or "")


def _short(v, limit=120):
    s = str(v if v is not None else "")
    s = s.replace("\n", " ⏎ ")
    return s if len(s) <= limit else s[:limit] + "…"


def _num(v):
    return v if isinstance(v, (int, float)) else None


# ─────────────────────────────────────────────────── 单 attempt：时间线

def _timeline_head(attempt_dir, events):
    """首段：attempt / arm / task / 时间范围 / 事件计数。"""
    first = events[0] if events else {}
    last = events[-1] if events else {}
    kinds = Counter(str(e.get("kind")) for e in events)
    lines = [
        "# 迭代轨迹：%s" % Path(str(attempt_dir)).name,
        "",
        "| 字段 | 值 |",
        "|---|---|",
        "| attempt | `%s` |" % str(first.get("attempt") or Path(str(attempt_dir)).name),
        "| arm / task | %s / %s |" % (str(first.get("arm") or "?"),
                                      str(first.get("task") or "?")),
        "| trace_id | `%s` |" % str(first.get("trace_id") or "?"),
        "| 时间范围 | %s → %s |" % (_ts_of(first) or "?", _ts_of(last) or "?"),
        "| 事件数 | %d（%s） |" % (len(events), "、".join(
            "%s×%d" % (k, kinds[k]) for k in KINDS if kinds.get(k))),
        "| trace 文件 | `%s` |" % str(trace_path(attempt_dir)),
        "",
    ]
    return lines


def _run_summary(events):
    """run_start/run_end 配对摘要（每轮 run 一行）。"""
    starts = [e for e in events if e.get("kind") == "run_start"]
    ends = [e for e in events if e.get("kind") == "run_end"]
    if not starts and not ends:
        return []
    rows = ["## 1. run 轮次", "",
            "| # | 起始 | rc | 判定 | 记录（decision） |",
            "|---|---|---|---|---|"]
    for i, st in enumerate(starts[:50], 1):
        tag = str(st.get("trace_id") or "")
        end = next((e for e in ends if str(e.get("trace_id") or "") == tag), None)
        rc = end.get("rc") if end else "（未收尾）"
        dec = (end or {}).get("worst") or ""
        n = (end or {}).get("n_records")
        tail = "%s%s" % (dec or "—",
                         ("（%d 条：%s）" % (n, "、".join(
                             (end or {}).get("decisions") or []))) if n else "")
        rows.append("| %d | %s | %s | %s | %s |" % (
            i, _ts_of(st), rc, _short(st.get("tags"), 40), _short(tail, 90)))
    rows.append("")
    return rows


def _sig_decisions(events):
    """决策链：signature → decision（为什么这么判）。"""
    sigs = [e for e in events if e.get("kind") == "signature"]
    decs = [e for e in events if e.get("kind") == "decision"]
    if not sigs and not decs:
        return []
    rows = ["## 2. 决策链", ""]
    if sigs:
        sig = sigs[-1]
        st = sig.get("state") or {}
        rows.append("最近一次 state signature（`%s`，%d 步判定链）：" % (
            _ts_of(sig), int(sig.get("n_steps") or 0)))
        rows.append("")
        rows.append("| 维度 | 值 |")
        rows.append("|---|---|")
        for k in ("n_records", "n_claimable", "n_pending", "n_proposed",
                  "n_refuted", "route_kind", "route_level", "champion",
                  "first_champion", "budget_low", "budget_critical"):
            if k in st:
                rows.append("| %s | `%s` |" % (k, _short(st.get(k), 70)))
        for k in ("pending", "proposed", "refuted"):
            if st.get(k):
                rows.append("| %s | %s |" % (k, _short("、".join(st[k]), 90)))
        rows.append("")
    if decs:
        rows.append("| 时刻 | 判定器 | phase | task_type | 为什么 | cmd |")
        rows.append("|---|---|---|---|---|---|")
        for e in decs[-25:]:
            rows.append("| %s | `%s` | %s | `%s` | %s | %s |" % (
                _ts_of(e), e.get("planner") or "?", e.get("phase") or "—",
                e.get("decision") or e.get("action") or "?",
                _short(e.get("why"), 110),
                ("`%s`" % _short(e.get("cmd"), 70)) if e.get("cmd") else "—"))
        rows.append("")
    return rows


def _gate_table(events):
    """门拒绝表：rule_id / 次数 / 阈值 / 怎么满足。**这是反哺流程的主输入。**"""
    rej = [e for e in events if e.get("kind") == "gate_reject"]
    if not rej:
        return []
    cnt = Counter(str(e.get("rule_id") or "?") for e in rej)
    by_rule = {}
    for e in rej:
        by_rule.setdefault(str(e.get("rule_id") or "?"), e)
    rows = ["## 3. 门拒绝（rule_id 命中）", "",
            "| rule_id | 次数 | 阈值 | 怎么满足 | 最近一次 |",
            "|---|---|---|---|---|"]
    for rid, n in cnt.most_common(30):
        ev = by_rule[rid]
        rows.append("| `%s` | %d | %s | %s | %s |" % (
            rid, n, _short(ev.get("threshold"), 80),
            _short(ev.get("how_to_satisfy"), 100), _ts_of(ev)))
    rows.append("")
    return rows


def _measure_table(events):
    """测量表：每条判定事件一行（shape / base / cand / Δ / 判定）。"""
    ms = [e for e in events if e.get("kind") == "measure" and e.get("decision")]
    if not ms:
        return []
    rows = ["## 4. 测量与判定", "",
            "| 时刻 | shape | tag | base_ms | cand_ms | Δ% | 判定 | record_id |",
            "|---|---|---|---|---|---|---|---|"]
    for e in ms[-40:]:
        rows.append("| %s | %s | %s | %s | %s | %s | `%s` | %s |" % (
            _ts_of(e), _short(e.get("shape"), 24), _short(e.get("tag"), 28),
            _fmt(_num(e.get("base_ms"))), _fmt(_num(e.get("cand_ms"))),
            _fmt(_num(e.get("delta_pct"))), e.get("decision") or "?",
            ("`%s`" % _short(e.get("record_id"), 44)) if e.get("record_id") else "—"))
    rows.append("")
    return rows


def _fmt(v, nd=4):
    if v is None:
        return "—"
    try:
        return ("%." + str(nd) + "f") % float(v)
    except (TypeError, ValueError):
        return str(v)


def _tool_table(events):
    """工具分布：tool_id / 次数 / rc 分布 / 总耗时。"""
    tc = [e for e in events if e.get("kind") == "tool_call"]
    if not tc:
        return []
    cnt = Counter(str(e.get("tool_id") or "?") for e in tc)
    dur = {}
    rc_bad = Counter()
    for e in tc:
        tid = str(e.get("tool_id") or "?")
        d = _num(e.get("duration_ms"))
        if d is not None:
            dur[tid] = dur.get(tid, 0.0) + float(d)
        rc = e.get("rc")
        if rc not in (0, "0", None):
            rc_bad[tid] += 1
    rows = ["## 5. 工具调用分布", "",
            "| tool_id | 次数 | rc≠0 | 总耗时 ms | 均耗时 ms |",
            "|---|---|---|---|---|"]
    for tid, n in cnt.most_common(30):
        tot = dur.get(tid, 0.0)
        rows.append("| `%s` | %d | %d | %.1f | %.1f |" % (
            tid, n, rc_bad.get(tid, 0), tot, tot / n if n else 0.0))
    rows.append("")
    return rows


def _persist_table(events):
    """落盘表：persist / sediment 事件（哪一步成功、哪一步被跳过）。"""
    ps = [e for e in events
          if e.get("kind") in ("persist", "sediment")]
    if not ps:
        return []
    rows = ["## 6. 落盘与沉淀", "",
            "| 时刻 | 类型 | step/what | status | 细节 |",
            "|---|---|---|---|---|"]
    for e in ps[-40:]:
        kind = e.get("kind")
        what = e.get("step") if kind == "persist" else e.get("what")
        detail = []
        for k in ("tag", "base_after", "bench_std", "deliver", "to_card",
                  "wrote", "added", "reason"):
            if e.get(k) not in (None, "", False, [], {}):
                detail.append("%s=%s" % (k, _short(e.get(k), 40)))
        rows.append("| %s | %s | %s | %s | %s |" % (
            _ts_of(e), kind, _short(what, 28), e.get("status") or "—",
            _short("；".join(detail), 110)))
    rows.append("")
    return rows


def _chrono(events, limit=120):
    """全量时间线（最近 N 条）：时刻 / 事件 / 一句话。"""
    rows = ["## 7. 时间线（最近 %d 条）" % limit, "",
            "| seq | 时刻 | 事件 | 摘要 |",
            "|---|---|---|---|"]
    for e in events[-limit:]:
        rows.append("| %s | %s | `%s` | %s |" % (
            e.get("seq"), _ts_of(e), e.get("kind"), _event_gist(e)))
    rows.append("")
    return rows


def _event_gist(ev):
    kind = ev.get("kind")
    if kind == "run_start":
        return "run %s（repeat=%s）" % (_short(ev.get("tags"), 50),
                                        ev.get("repeat"))
    if kind == "run_end":
        return "rc=%s 判定=%s" % (ev.get("rc"), _short(ev.get("worst"), 50))
    if kind == "signature":
        st = ev.get("state") or {}
        return "待做%d/拟做%d/判死%d 路由=%s" % (
            int(st.get("n_pending") or 0), int(st.get("n_proposed") or 0),
            int(st.get("n_refuted") or 0), st.get("route_level") or "—")
    if kind == "decision":
        return "%s ← %s（%s）" % (ev.get("decision") or ev.get("action") or "?",
                                  _short(ev.get("why"), 80),
                                  ev.get("planner") or "?")
    if kind == "tool_call":
        return "%s rc=%s %.1fms" % (ev.get("tool_id"), ev.get("rc"),
                                    float(_num(ev.get("duration_ms")) or 0.0))
    if kind == "gate_reject":
        return "%s：%s" % (ev.get("rule_id"), _short(ev.get("message"), 90))
    if kind == "measure":
        if ev.get("decision"):
            return "%s Δ=%s → %s" % (_short(ev.get("tag"), 30),
                                     _fmt(_num(ev.get("delta_pct"))),
                                     ev.get("decision"))
        return "shape=%s（%d 档）" % (_short(ev.get("shape"), 40),
                                      len(ev.get("runs") or []))
    if kind == "persist":
        return "%s %s" % (ev.get("step"), ev.get("status") or "")
    if kind == "sediment":
        return "%s %s" % (ev.get("what"), ev.get("status") or "")
    if kind == "task_plan":
        return "%s（%d 步）" % (ev.get("task_type"),
                                len(ev.get("steps") or []))
    return _short(ev.get("why") or ev.get("message"), 90)


def build_timeline(attempt_dir, events, problems=None):
    """单 attempt 时间线的 markdown 文本（纯函数，测试直接调它）。"""
    if not events:
        return "\n".join([
            "# 迭代轨迹：%s" % Path(str(attempt_dir)).name, "",
            "（没有 trace 事件）", "",
            "trace 文件：`%s`" % str(trace_path(attempt_dir)),
            "",
            "可能原因：① 这一轮跑在 trace 落地之前（`OPS_TRACE` 默认 on 是"
            "当前分支之后才有的）；② `OPS_TRACE=0`；③ cwd 不在 attempt 里"
            "（找不到 attempt 根时 trace 静默关闭）；④ attempt 目录不对。",
            "",
        ])
    blocks = []
    blocks.extend(_timeline_head(attempt_dir, events))
    blocks.extend(_run_summary(events))
    blocks.extend(_sig_decisions(events))
    blocks.extend(_gate_table(events))
    blocks.extend(_measure_table(events))
    blocks.extend(_tool_table(events))
    blocks.extend(_persist_table(events))
    blocks.extend(_chrono(events))
    if problems:
        blocks.append("## 8. 解析告警")
        blocks.append("")
        for p in problems[:20]:
            blocks.append("- %s" % p)
        blocks.append("")
    return "\n".join(blocks)


# ───────────────────────────────────────────────────── 多 attempt：聚合

def aggregate(paths, *, label="aggregate"):
    """多条 trace 的聚合（纯函数）。

    返回 dict：
    ```json
    {"attempts": [{"name","events","path","complete","wall_s"}...],
     "gate_reject": {"gate.xxx": {"count": 3, "attempts": 2, "rate": 0.5}},
     "tools": {"pmc_collect": {"count","total_ms","avg_ms","attempts"}},
     "kinds": {"run_start": 9, ...},
     "time_split": {"measure_ms":..., "tool_ms":..., "run_wall_s":...},
     "decisions": {"implement": 3, ...}}
    ```
    """
    rows = []
    gate_cnt = Counter()
    gate_att = Counter()
    tool_cnt = Counter()
    tool_ms = {}
    tool_att = Counter()
    tool_bad = Counter()
    kind_cnt = Counter()
    decisions = Counter()
    total_tool_ms = 0.0
    total_wall_s = 0.0
    for p in paths:
        evs, probs = read_events(p)
        kinds = Counter(str(e.get("kind")) for e in evs)
        n_start = kinds.get("run_start", 0)
        n_end = kinds.get("run_end", 0)
        # 完整度：每个 run 都收尾 + 至少一条 run_start（空 trace 不算完整）
        complete = bool(n_start) and n_end >= n_start and not probs
        wall = 0.0
        try:
            if evs:
                _t0 = _parse_iso(_ts_of(evs[0]))
                _t1 = _parse_iso(_ts_of(evs[-1]))
                if _t0 is not None and _t1 is not None:
                    wall = max(0.0, _t1 - _t0)
        except (TypeError, ValueError):
            wall = 0.0
        total_wall_s += wall
        rows.append({"name": Path(str(p)).parent.parent.name
                     if Path(str(p)).name == "events.jsonl" else Path(str(p)).name,
                     "path": str(p), "events": len(evs),
                     "run_start": n_start, "run_end": n_end,
                     "complete": bool(complete), "wall_s": round(wall, 3),
                     "problems": probs[:5]})
        kind_cnt.update(kinds)
        _seen_gate = set()
        _seen_tool = set()
        for e in evs:
            k = e.get("kind")
            if k == "gate_reject":
                rid = str(e.get("rule_id") or "?")
                gate_cnt[rid] += 1
                _seen_gate.add(rid)
            elif k == "tool_call":
                tid = str(e.get("tool_id") or "?")
                tool_cnt[tid] += 1
                _seen_tool.add(tid)
                d = _num(e.get("duration_ms"))
                if d is not None:
                    tool_ms[tid] = tool_ms.get(tid, 0.0) + float(d)
                    total_tool_ms += float(d)
                rc = e.get("rc")
                if rc not in (0, "0", None):
                    tool_bad[tid] += 1
            elif k == "decision":
                decisions[str(e.get("decision") or e.get("action") or "?")] += 1
            elif k == "measure":
                # 单变体 measure（带 decision）自带 cand/base ms：按判定数的
                # 逐个累加没有意义（它们是同一个数的重复视角），所以耗时分解
                # 只统计 **tool_call.duration_ms**，measure 只计条数。
                pass
        for rid in _seen_gate:
            gate_att[rid] += 1
        for tid in _seen_tool:
            tool_att[tid] += 1
    n_att = len(paths)
    gate = {}
    for rid, n in gate_cnt.most_common():
        gate[rid] = {"count": n, "attempts": gate_att.get(rid, 0),
                     "per_attempt": round(n / float(n_att), 3) if n_att else 0.0}
    tools = {}
    for tid, n in tool_cnt.most_common():
        tot = tool_ms.get(tid, 0.0)
        tools[tid] = {"count": n, "attempts": tool_att.get(tid, 0),
                      "rc_bad": tool_bad.get(tid, 0),
                      "total_ms": round(tot, 1),
                      "avg_ms": round(tot / n, 2) if n else 0.0,
                      "share_of_tool_ms": (round(tot / total_tool_ms, 4)
                                           if total_tool_ms else 0.0)}
    return {
        "schema": 1,
        "label": str(label),
        "attempts": rows,
        "n_attempts": n_att,
        "kinds": dict(kind_cnt),
        "gate_reject": gate,
        "tools": tools,
        "decisions": dict(decisions),
        "time_split": {
            "tool_ms": round(total_tool_ms, 1),
            "run_wall_s": round(total_wall_s, 3),
            "tool_share_of_wall": (round((total_tool_ms / 1000.0) / total_wall_s, 4)
                                   if total_wall_s else 0.0),
        },
        "completeness": {
            "complete": sum(1 for r in rows if r["complete"]),
            "total": n_att,
        },
    }


def _parse_iso(text):
    """ISO8601 → epoch 秒；解析不了返回 None（不抛）。"""
    import datetime as _dt
    s = str(text or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return _dt.datetime.strptime(s, fmt).timestamp()
        except ValueError:
            continue
    return None


def build_aggregate_md(agg):
    """聚合表的 markdown（纯函数）。"""
    rows = ["# 轨迹聚合：%s" % agg.get("label"), ""]
    comp = agg.get("completeness") or {}
    rows.append("| 指标 | 值 |")
    rows.append("|---|---|")
    rows.append("| attempt 数 | %d |" % int(agg.get("n_attempts") or 0))
    rows.append("| 链路完整 | %d/%d |" % (int(comp.get("complete") or 0),
                                          int(comp.get("total") or 0)))
    ts = agg.get("time_split") or {}
    rows.append("| 工具总耗时 | %.1f ms（占墙钟 %.2f%%） |" % (
        float(ts.get("tool_ms") or 0.0),
        100.0 * float(ts.get("tool_share_of_wall") or 0.0)))
    rows.append("| 墙钟（首末事件差） | %.1f s |" % float(ts.get("run_wall_s") or 0.0))
    rows.append("")
    gate = agg.get("gate_reject") or {}
    rows.append("## 1. rule_id 命中率（哪道门最常拒）")
    rows.append("")
    if gate:
        rows.append("| rule_id | 次数 | 涉及 attempt | 次/attempt |")
        rows.append("|---|---|---|---|")
        for rid, d in list(gate.items())[:AGG_TOP_N]:
            rows.append("| `%s` | %d | %d | %s |" % (
                rid, int(d.get("count") or 0), int(d.get("attempts") or 0),
                ("%.2f" % float(d.get("per_attempt") or 0.0))))
    else:
        rows.append("（没有 gate_reject 事件）")
    rows.append("")
    tools = agg.get("tools") or {}
    rows.append("## 2. 工具分布（哪个工具最耗时）")
    rows.append("")
    if tools:
        rows.append("| tool_id | 次数 | rc≠0 | 总耗时 ms | 均耗时 ms | 占比 |")
        rows.append("|---|---|---|---|---|---|")
        for tid, d in list(tools.items())[:AGG_TOP_N]:
            rows.append("| `%s` | %d | %d | %.1f | %.2f | %.1f%% |" % (
                tid, int(d.get("count") or 0), int(d.get("rc_bad") or 0),
                float(d.get("total_ms") or 0.0), float(d.get("avg_ms") or 0.0),
                100.0 * float(d.get("share_of_tool_ms") or 0.0)))
    else:
        rows.append("（没有 tool_call 事件）")
    rows.append("")
    dec = agg.get("decisions") or {}
    rows.append("## 3. 决策分布（引擎让 agent 做什么）")
    rows.append("")
    if dec:
        rows.append("| decision | 次数 |")
        rows.append("|---|---|")
        for k, n in sorted(dec.items(), key=lambda kv: -kv[1])[:AGG_TOP_N]:
            rows.append("| `%s` | %d |" % (k, n))
    else:
        rows.append("（没有 decision 事件）")
    rows.append("")
    kinds = agg.get("kinds") or {}
    rows.append("## 4. 事件完整度（每类事件出现次数）")
    rows.append("")
    rows.append("| 事件 | 次数 |")
    rows.append("|---|---|")
    for k in KINDS:
        rows.append("| `%s` | %d |" % (k, int(kinds.get(k) or 0)))
    rows.append("")
    rows.append("## 5. 每 attempt 概况")
    rows.append("")
    rows.append("| attempt | 事件 | run_start | run_end | 完整 | 墙钟 s |")
    rows.append("|---|---|---|---|---|---|")
    for r in (agg.get("attempts") or [])[:60]:
        rows.append("| `%s` | %d | %d | %d | %s | %.1f |" % (
            r.get("name"), int(r.get("events") or 0), int(r.get("run_start") or 0),
            int(r.get("run_end") or 0), "✓" if r.get("complete") else "✗",
            float(r.get("wall_s") or 0.0)))
    rows.append("")
    rows.append("> 反哺用法：rule_id 命中率 → 改门阈值/提示；工具分布 → 改 stage "
                "顺序与提示；事件完整度 → 找链路断点（缺 measure 说明测量没到、"
                "缺 persist 说明落地没做）。")
    rows.append("")
    return "\n".join(rows)


# ───────────────────────────────────────────────────────────────── CLI

def _paths_for(refs, as_dir=True):
    """一组 attempt 引用 → trace 文件路径列表（解析不了的记 WARN 到 stderr）。"""
    out, missing = [], []
    for ref in refs:
        tried = []
        d = resolve_attempt(ref, tried=tried)
        if d is None:
            missing.append((ref, tried))
            continue
        out.append(trace_path(d))
    for ref, tried in missing:
        print("[trace_report] WARN 解析不到 attempt：%r（试过 %d 个路径）"
              % (ref, len(tried)), file=sys.stderr)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="把 <attempt>/trace/events.jsonl 变成时间线 / 聚合表",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attempt", default=None,
                    help="单 attempt 时间线（`70` / `attempt-70` / 目录）")
    ap.add_argument("--trace", default=None,
                    help="直接指定 events.jsonl（覆盖 --attempt 的路径解析）")
    ap.add_argument("--aggregate", nargs="+", default=None, metavar="ATTEMPT",
                    help="多 attempt 聚合表（`--aggregate 64 66 70`）")
    ap.add_argument("--aggregate-all", action="store_true", dest="aggregate_all",
                    help="聚合所有能解析到的 attempt（只取有 trace 的）")
    ap.add_argument("--json", default="", metavar="PATH",
                    help="把机器可读 JSON 写到 PATH（`-` = stdout 末行）")
    ap.add_argument("--markdown", default="", metavar="PATH",
                    help="把 markdown 写到 PATH（默认只打印到 stdout）")
    ap.add_argument("--quiet", action="store_true", help="不打印 markdown")
    a = ap.parse_args(argv)

    if not any((a.attempt, a.trace, a.aggregate, a.aggregate_all)):
        ap.error("至少给一个：--attempt <ref> / --trace <events.jsonl> / "
                 "--aggregate <refs...> / --aggregate-all")

    md, payload = "", None
    if a.attempt or a.trace:
        if a.trace:
            path = Path(os.path.expanduser(a.trace))
            attempt_dir = path.parent.parent if path.name == "events.jsonl" else path.parent
        else:
            attempt_dir = resolve_attempt(a.attempt)
            if attempt_dir is None:
                print("[trace_report] 解析不到 attempt：%r（试过 %d 个路径）"
                      % (a.attempt, 0), file=sys.stderr)
                return 2
            path = trace_path(attempt_dir)
        events, problems = read_events(path)
        md = build_timeline(attempt_dir, events, problems)
        payload = {"schema": 1, "attempt": str(attempt_dir), "trace": str(path),
                   "events": events, "problems": problems,
                   "summary": {
                       "n_events": len(events),
                       "n_gate_reject": sum(1 for e in events
                                            if e.get("kind") == "gate_reject"),
                       "n_tool_call": sum(1 for e in events
                                          if e.get("kind") == "tool_call"),
                       "n_measure": sum(1 for e in events
                                        if e.get("kind") == "measure"),
                       "kinds": dict(Counter(str(e.get("kind")) for e in events)),
                   }}

    if a.aggregate or a.aggregate_all:
        refs = list(a.aggregate or [])
        if a.aggregate_all:
            for base in _expand_bases():
                for hit in sorted(glob.glob(str(Path(base) / "*" / "attempt-*"))):
                    if os.path.isdir(os.path.join(hit, "trace")):
                        refs.append(hit)
            seen, uniq = set(), []
            for r in refs:
                rp = str(Path(r))
                if rp not in seen:
                    seen.add(rp)
                    uniq.append(r)
            refs = uniq
        paths = _paths_for(refs) if refs else []
        paths = [p for p in paths if Path(str(p)).is_file()]
        if not paths:
            print("[trace_report] 没有任何可用 trace（%d 个 attempt 引用）"
                  % len(refs), file=sys.stderr)
            return 2
        agg = aggregate(paths, label="%d attempts" % len(paths))
        agg_md = build_aggregate_md(agg)
        md = (md + "\n\n" + agg_md).strip() if md else agg_md
        payload = {"schema": 1, "timeline": payload, "aggregate": agg}

    if a.markdown:
        op = Path(os.path.expanduser(a.markdown))
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(md + "\n", encoding="utf-8")
        print("[trace_report] markdown → %s" % op, file=sys.stderr)
    if a.json:
        blob = json.dumps(payload, ensure_ascii=False, indent=2)
        if a.json == "-":
            print(blob)
        else:
            jp = Path(os.path.expanduser(a.json))
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(blob + "\n", encoding="utf-8")
            print("[trace_report] json → %s" % jp, file=sys.stderr)
    if not a.quiet:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
