#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`runs/ctx.json` + 从**产物**推导当前阶段。

## 为什么这样设计（2026-12-03 真臂实测）

跨 115 个真臂 transcript 的子命令使用分布：
```
run     223 次 (45%)   ← agent 的自然循环
status  216 次 (44%)   ← agent 每轮必看
claim    43 次
next      2 次 (0.4%)  ← 几乎不用
state     0 次         ← 独立状态机 0 次使用（失败教训）
```

**结论**：状态不能是「独立命令」。它必须是 `status`/`run` 的**自动副作用**，
agent 不需要知道它的存在。

## 两条铁律

1. **phase 从产物推导，不存 json** —— 存了就会漂移（真臂 4 轮 task_type 不变的现场）
2. **ctx.json 只存「产物推不出来的事实」** —— 轮次、重试次数、失败方案、当前 expect

即使 `ctx.json` 丢了，phase 依然正确，只丢「试了几次」。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

CTX_REL = Path("runs") / "ctx.json"
SCHEMA = 1

#: 阶段顺序。**推导时按这个顺序，第一个"未完成"的就是当前阶段。**
PHASES = ("BASELINE", "PROFILING", "ANALYZING", "GENERATING",
          "EVALUATING", "ABLATING", "DELIVER")

#: 同一阶段最多重试几次（超过就说明卡住了）
MAX_RETRY = 3


# ──────────────────────────────────── ctx.json


def ctx_path(card) -> Path:
    return Path(card) / CTX_REL


def load_ctx(card) -> dict:
    """读 ctx.json。**不存在就返回默认，不写盘**（读操作无副作用）。"""
    d = {
        "schema": SCHEMA,
        "iteration": 0,
        "retry": {},
        "failed_plans": [],
        "expect": "",
        "suspended": None,
    }
    try:
        p = ctx_path(card)
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                # 字段只增不减：老文件缺的用默认补
                for k, v in raw.items():
                    d[k] = v
                # 类型兜底
                d["iteration"] = int(d.get("iteration") or 0)
                d["retry"] = dict(d.get("retry") or {})
                d["failed_plans"] = list(d.get("failed_plans") or [])
                d["expect"] = str(d.get("expect") or "")
    except (OSError, ValueError, TypeError):
        pass
    return d


def save_ctx(card, ctx: dict) -> Path | None:
    """原子写。失败不抛（**状态记失败绝不能弄崩引擎**）。"""
    p = ctx_path(card)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        ctx["schema"] = SCHEMA
        ctx["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ctx, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, p)
        return p
    except OSError:
        return None


def bump_iteration(card) -> dict:
    c = load_ctx(card)
    c["iteration"] = int(c.get("iteration") or 0) + 1
    save_ctx(card, c)
    return c


def record_failure(card, *, phase, plan, why) -> dict:
    """记一次失败。**同 plan 不重复记**（否则重度重复的方案会刷屏）。

    ★ 2026-12-03：让 `MAX_RETRY` 真生效 —— 之前它定义了但主循环没人读（摆设）。
    同一 phase 失败超过 MAX_RETRY 次 → 在 ctx 里置 `suspended`，
    `status` 会显示「已卡住」并建议换方向，而不是无限重试。
    """
    c = load_ctx(card)
    c["retry"] = dict(c.get("retry") or {})
    c["retry"][phase] = int(c["retry"].get(phase, 0)) + 1
    fps = list(c.get("failed_plans") or [])
    key = (str(plan or "").strip())[:120]
    if key and not any(str(x.get("plan") or "").strip()[:120] == key for x in fps):
        fps.append({"plan": key, "reason": str(why or "")[:200],
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        c["failed_plans"] = fps[-20:]      # 只留最近 20 条
    # ★ MAX_RETRY 真生效：同一 phase 失败太多次 → 标记卡住（给人/agent 看的信号）
    if int(c["retry"].get(phase, 0)) >= MAX_RETRY:
        c["suspended"] = ("%s 已失败 %d 次（上限 %d）—— 同一方向不该再试，"
                          "换方向或人工介入" % (phase, int(c["retry"][phase]), MAX_RETRY))
    save_ctx(card, c)
    return c


# ──────────────────────────────────── 从产物推导阶段

def _json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _n_files(d: Path, pat="*") -> int:
    try:
        return sum(1 for _ in d.glob(pat)) if d.is_dir() else 0
    except OSError:
        return 0


def _records(card) -> list:
    """账本记录。**必须走 paths.db_dir** —— 账本在 `.artifacts` 里，
    直接拼 `card/runs/loop` 会永远读到空（实测：本函数此前恒返回 []，
    而消费方据此判「本卡没有记录」）。"""
    out = []
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from _loader import sibling as _sib
        d = _sib("paths").db_dir(card)
    except Exception:                                  # noqa: BLE001
        d = Path(card) / "runs" / "loop"
    try:
        for f in sorted(d.glob("*.jsonl")):
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    continue
    except OSError:
        pass
    return out


def _best_ms(recs) -> dict:
    out = {}
    for r in recs:
        dec = str(r.get("decision") or "")
        if not dec.startswith("ACCEPTED"):
            continue
        shape = r.get("uuid") or r.get("shape")
        if isinstance(shape, dict):
            shape = shape.get("uuid") or shape.get("_name") or shape.get("shape")
        shape = str(shape or "")
        ms = r.get("cand_ms")
        if shape and isinstance(ms, (int, float)):
            if shape not in out or ms < out[shape]:
                out[shape] = float(ms)
    return out


def _must_beat(card) -> dict:
    """门槛：题面 definition.json > knowledge/best_known.json 推算。"""
    try:
        for base in (Path(card), Path(card).parent, Path.cwd()):
            for d in [base] + list(base.glob("tasks/*")):
                doc = _json(d / "definition.json")
                mb = (doc or {}).get("must_beat")
                if isinstance(mb, dict) and mb:
                    return {str(k): float(v) for k, v in mb.items()
                            if isinstance(v, (int, float))}
    except OSError:
        pass
    return {}


#: task_type → phase 映射（**权威来源是 plan_next**）
TASK2PHASE = {
    "card": "BASELINE",
    "analyze": "PROFILING",
    "direction": "ANALYZING",
    "implement": "GENERATING",
    "ab_test": "EVALUATING",
    "ablate": "ABLATING", "isa": "ABLATING", "paired": "ABLATING",
    "claim": "ABLATING", "promote": "ABLATING",
    "deliver": "DELIVER", "sediment": "DELIVER",
    "stop": "DELIVER", "fix": "BASELINE",
}


def _plan_phase(card) -> dict | None:
    """调 `nextstep.plan_next` 拿权威判定，映射成 phase。

    **这是 phase 的真源**：引擎说下一步做什么，就是当前处于哪个阶段。
    失败（import 不到/抛异常）返回 None，由调用方降级。
    """
    try:
        import importlib.util as _ilu
        p = Path(__file__).resolve().parent / "nextstep.py"
        if not p.is_file():
            return None
        spec = _ilu.spec_from_file_location("_ns_for_ctx", str(p))
        m = _ilu.module_from_spec(spec)
        sys.modules["_ns_for_ctx"] = m
        spec.loader.exec_module(m)
        plan = m.plan_next(card)
        tt = str(plan.get("task_type") or "")
        ph = TASK2PHASE.get(tt)
        if not ph:
            return None
        return {"phase": ph, "task_type": tt,
                "reason": str(plan.get("reason") or "")[:160],
                "cmd": str(plan.get("cmd") or "")[:120],
                "blocked_by": list(plan.get("blocked_by") or [])}
    except Exception:                                 # noqa: BLE001
        return None


def derive_phase(card) -> dict:
    """推导当前阶段。

    **真源是 `plan_next`**（12 类 task_type 的权威判定），我做映射：
      card→BASELINE / analyze→PROFILING / direction→ANALYZING /
      implement→GENERATING / ab_test→EVALUATING /
      ablate|isa|paired|claim|promote→ABLATING / deliver|sediment→DELIVER

    `plan_next` 不可用时降级为「从产物推断」（下面的 all_phases）。
    返回 {"phase", "reason", "evidence", "all_phases", "authority"}
    """
    card = Path(card)
    recs = _records(card)
    best = _best_ms(recs)
    must = _must_beat(card)
    ro = _json(card / "roofline.json") or {}

    steps = []

    # ① BASELINE —— 有收据吗
    rc = _n_files(card / "runs" / "receipts", "*.json")
    steps.append({"phase": "BASELINE", "done": rc > 0,
                  "evidence": "收据 %d 张" % rc})

    # ② PROFILING —— 有 roofline 吗
    steps.append({"phase": "PROFILING", "done": bool(ro),
                  "evidence": ("binding=%s limiter=%s" %
                               (ro.get("binding"), ro.get("limiter"))) if ro
                              else "无 roofline.json"})

    # ③ ANALYZING —— 有方向/计划吗
    cands = {}
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import card as _cardmod                       # noqa: WPS433
        cands = _cardmod.load_candidates(card) or {}
    except Exception:                                 # noqa: BLE001
        pass
    has_plan = bool(cands.get("plan") or cands.get("route_eval")
                    or load_ctx(card).get("expect"))
    steps.append({"phase": "ANALYZING", "done": has_plan,
                  "evidence": "有 plan/route_eval" if has_plan else "无方向记录"})

    # ④ GENERATING —— 有新变体（mtime 晚于 plan）
    vdir = card / "baselines"
    new_var = _n_files(vdir, "impl-*.py") + _n_files(card / "variants", "*.json")
    steps.append({"phase": "GENERATING", "done": new_var > 0,
                  "evidence": "%d 个变体" % new_var})

    # ⑤ EVALUATING —— 有记录但未全达标
    met = bool(must) and all((best.get(k) is not None and best[k] < v)
                             for k, v in must.items())
    steps.append({"phase": "EVALUATING", "done": met,
                  "evidence": ("达标 %s" % best) if met else
                              ("未达标 best=%s must=%s" % (best, must)) if must
                              else ("有 %d 条记录，无门槛" % len(recs))})

    # ⑥ ABLATING —— 达标后归因
    ab = _json(card / "runs" / "ablate" / "latest.json") or {}
    n_meas = int(ab.get("measurable_n") or 0)
    steps.append({"phase": "ABLATING", "done": met and n_meas > 0,
                  "evidence": "measurable_n=%d" % n_meas if met else "未达标，不需要归因"})

    # ⑦ DELIVER —— 交付物齐
    bs = (card / "results" / "bench_std.json").is_file()
    rp = (card / "results" / "report.md").is_file()
    steps.append({"phase": "DELIVER", "done": bs and rp,
                  "evidence": "bench_std=%s report=%s" % (bs, rp)})

    # ── 真源：plan_next 说下一步做什么，就说明当前在哪个阶段 ──
    _pp = _plan_phase(card)
    if _pp:
        return {"phase": _pp["phase"], "reason": _pp["reason"],
                "authority": "plan_next:%s" % _pp["task_type"],
                "task_type": _pp["task_type"], "cmd": _pp["cmd"],
                "blocked_by": _pp["blocked_by"],
                "evidence": {"best_ms": best, "must_beat": must,
                             "n_records": len(recs), "n_receipts": rc},
                "all_phases": steps}

    # ── 降级：plan_next 不可用时，从产物推断 ──
    cur = next((s for s in steps if not s["done"]), steps[-1])
    return {"phase": cur["phase"], "reason": cur["evidence"],
            "authority": "products(降级)",
            "evidence": {"best_ms": best, "must_beat": must,
                         "n_records": len(recs),
                         "n_receipts": rc},
            "all_phases": steps}


# ──────────────────────────────────── 给 status 的一行

def summary_line(card, width=110) -> str:
    """`status` 第一屏的一行。**≤110 字符**（超长砍末尾）。

    例：`第 2 轮 · EVALUATING · 已试 4 方向（2 失败）· 未达标 best=0.1946 must=0.1824`
    """
    try:
        c = load_ctx(card)
        ph = derive_phase(card)
        n_fail = len(c.get("failed_plans") or [])
        retry = sum(int(v) for v in (c.get("retry") or {}).values())
        n_try = n_fail + (1 if c.get("iteration") else 0)
        ev = ph.get("evidence") or {}
        best = ev.get("best_ms") or {}
        must = ev.get("must_beat") or {}
        tail = ""
        if must:
            # ★ 2026-12-03 修假绿：**逐档比**，不许拿不同档位的 min 互比。
            # 原实现 `min(best) < min(must)` 会在「best 只有 pub-2048、must 还有 pub-4096」
            # 时输出「已达标」——而 pub-4096 根本没测（真卡实测就是这个 false green）。
            missing = [k for k in must if k not in best]
            failed = [k for k, v in must.items() if k in best and best[k] >= v]
            if failed:
                k = failed[0]
                tail = " · 未达标 %s best=%.4f must=%.4f" % (k, best[k], must[k])
            elif missing:
                tail = " · 未测 %s（**未达标**）" % ",".join(missing[:2])
            elif best:
                tail = " · 已达标 %d 档" % len(must)
        if c.get("suspended"):
            return ("⚠️ 卡住：%s" % str(c["suspended"])[:90])[:width]
        _tt = ph.get("task_type") or ""
        s = "第 %d 轮 · %s%s · 已试 %d 方向（%d 失败）%s" % (
            int(c.get("iteration") or 0), ph["phase"],
            ("(%s)" % _tt) if _tt else "", n_try, retry, tail)
        return s[:width]
    except Exception:                                 # noqa: BLE001
        return ""


def failed_plans_text(card, limit=3) -> str:
    """`别再试：<方案>（<原因>）/ ...`。空则返回 ""。"""
    try:
        c = load_ctx(card)
        fps = list(c.get("failed_plans") or [])[-limit:]
        if not fps:
            return ""
        parts = []
        for f in fps:
            p = str(f.get("plan") or "")[:40]
            w = str(f.get("reason") or "")[:30]
            parts.append("%s（%s）" % (p, w) if w else p)
        return "别再试     " + " / ".join(parts)
    except Exception:                                 # noqa: BLE001
        return ""


# ──────────────────────────────────── CLI（调试用）
