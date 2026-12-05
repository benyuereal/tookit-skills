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
import re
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
        "tool_ledger": [],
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
                d["tool_ledger"] = list(d.get("tool_ledger") or [])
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


# ─────────────────────────── 工具使用台账（2026-12-05）
#
# ## 为什么需要
#
# 旧门禁 `_tool_gate` 只查「本轮 transcript 里有没有 mcp__ 调用」，两个硬伤：
#   ① 「卡里已有数据」识别不了 —— attempt-56 被逼着重调 kernel_trace，
#      而卡里 runs/pmc/ 已有 478 项、roofline.json 也有 pmc_crosscheck；
#   ② 「本轮不需要」只能靠重试 marker 绕过 —— 零成本、无痕迹、不可审计。
#
# ## 铁律（与 ctx.py 既有两条一致）
#
# 台账只存「产物推不出来的事实」：**哪一轮用了什么工具、依据是什么文件、
# 声明能用到第几轮、为什么够用**。数据本身不存（在 runs/ 里，用 mtime 核）。
#
# ## valid_until_iter 会被引擎强制失效
#
# agent 可以声明「这个数据能用到第 17 轮」，但引擎在判新鲜度时**额外检查
# 候选方向是否变了**：方向变了说明改了算法，时间分布必然变，台账直接失效。
# 这条防止 agent 声明「永久有效」来逃避重测。
TOOL_LEDGER_KEY = "tool_ledger"
#: 台账最多留几条（防无限膨胀；最近的在后面）。
MAX_TOOL_ENTRIES = 30


#: 卡内「被测实现」源码后缀。PMC / trace 数据只对生成它的那份代码成立。
#: 刻意不含 .so —— 产物变化必源于源码变化，要求 .so 存在会让 staging 后
#: 尚未编译的轮次被误判失效。
KERNEL_SRC_SUFFIXES = (".hip", ".cpp", ".cu", ".cc", ".c")


def _kernel_source_snapshot(card):
    """kernels/ 下源码的 {文件名: sha256} 快照。

    ## 为什么要它（2026-12-05 实测）

    `tool_evidence_fresh` 原先只比对「候选方向指纹」（candidates.yaml 的
    direction）。方向不变但**实现改了**的情况它完全看不见：
      · 同一 direction 下调 tile / 改 swizzle / 换 LDS 布局
      · 这些改动会让 PMC 的时间分布**整体变化**，旧数据不再代表当前实现

    实测 op-moe-layer-l1：`kernels/moe_ops.cpp` 在 13:23 被改过，而
    `runs/pmc/*.json` 的 `profiled_files` 只含 driver + impl.py + kernels.py，
    **压根不覆盖 moe_ops.cpp** —— PMC 指纹始终不变，失效检测失灵。

    所以台账自己在记录时刻快照一份源码 hash，判定时逐文件比对。
    比依赖 PMC 的 profiled_files 更可靠：后者受采集脚本的覆盖范围限制，
    前者由台账自己保证。
    """
    out = {}
    try:
        kdir = Path(card) / "kernels"
        if not kdir.is_dir():
            return out
        import hashlib
        for f in sorted(kdir.iterdir()):
            try:
                if not f.is_file() or f.suffix.lower() not in KERNEL_SRC_SUFFIXES:
                    continue
                out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
            except OSError:
                continue
    except OSError:
        pass
    return out


def _direction_fingerprint(card):
    """候选方向的指纹（8 位）。读不到就返回 None（不因缺文件失效）。"""
    import hashlib
    try:
        p = Path(card) / "candidates.yaml"
        if not p.is_file():
            return None
        dirs = sorted(set(re.findall(r"^\s*direction:\s*(\S+)",
                                     p.read_text(encoding="utf-8", errors="replace"),
                                     re.M)))
        if not dirs:
            return None
        return hashlib.sha256("|".join(dirs).encode()).hexdigest()[:8]
    except OSError:
        return None


def record_tool_use(card, *, tool, evidence="", summary="", why="",
                    valid_until_iter=None) -> dict:
    """记一条工具使用。返回写入后的 ctx。

    `evidence` 指向卡内证据文件（runs/pmc/... / runs/kernel-trace/...）。
    `why` 是「为什么这份数据够用」——**空字符串允许**，但门禁会当成「未声明理由」。
    """
    ctx = load_ctx(card)
    entry = {
        "tool": str(tool or "")[:64],
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "iter": int(ctx.get("iteration") or 0),
        "evidence": str(evidence or "")[:300],
        "summary": str(summary or "")[:400],
        "why": str(why or "")[:400],
        "valid_until_iter": (None if valid_until_iter is None
                             else int(valid_until_iter)),
        # 记录时刻的候选方向指纹：方向一变，时间分布必然变，台账自动失效。
        "direction_fp": _direction_fingerprint(card),
        # 记录时刻的 kernel 源码快照：**同方向但改了实现**时，方向指纹看不出来，
        # 靠这份快照判。空 dict 表示卡里没有 kernels/（不因此失效）。
        "source_snapshot": _kernel_source_snapshot(card),
    }
    led = list(ctx.get(TOOL_LEDGER_KEY) or [])
    led.append(entry)
    if len(led) > MAX_TOOL_ENTRIES:
        led = led[-MAX_TOOL_ENTRIES:]
    ctx[TOOL_LEDGER_KEY] = led
    save_ctx(card, ctx)
    return ctx


def tool_evidence_fresh(card, tool, *, need_why=False) -> tuple:
    """(是否可用, 理由, 条目)。

    可用条件（**全部满足**）：
      ① 台账里有该工具的条目
      ② evidence 文件存在（台账说的文件真在卡里）
      ③ 未过声明期限（valid_until_iter 为 None 视为「本轮内有效」，
         即 iter 必须等于当前 iteration）
      ④ 方向未变（台账记录时的 candidates 方向指纹 == 现在）
      ⑤ 源码未变（台账记录时的 kernels/ 源码快照 == 现在 —— 同方向改实现也拦得住）
      ⑥ need_why=True 时，why 不能为空

    返回理由字符串，供门禁直接贴给 agent（说清为什么算/不算够用）。
    """
    import hashlib
    ctx = load_ctx(card)
    led = [e for e in (ctx.get(TOOL_LEDGER_KEY) or [])
           if isinstance(e, dict) and e.get("tool") == tool]
    if not led:
        return False, "台账里没有 %s 的记录（本轮没调过，卡里也没有可复用的）" % tool, None
    e = led[-1]
    ev = str(e.get("evidence") or "")
    if ev:
        try:
            if not (Path(card) / ev).exists():
                return False, ("台账说证据在 %s，但卡里没有这个文件"
                               "（可能是上一轮 attempt 目录，没回写）" % ev), e
        except OSError:
            pass
    cur_iter = int(ctx.get("iteration") or 0)
    until = e.get("valid_until_iter")
    if until is None:
        if int(e.get("iter") or 0) != cur_iter:
            return False, ("台账记录在第 %s 轮，当前第 %s 轮；"
                           "未声明有效期（valid_until_iter）视为仅本轮有效"
                           % (e.get("iter"), cur_iter)), e
    else:
        try:
            if cur_iter > int(until):
                return False, ("台账声明有效期到第 %s 轮，当前第 %s 轮已过期"
                               % (until, cur_iter)), e
        except (TypeError, ValueError):
            pass
    # 源码快照比对：同方向但实现改了 ⇒ 时间分布不再成立。
    snap0 = e.get("source_snapshot")
    if snap0:
        snap1 = _kernel_source_snapshot(card)
        if snap1:
            changed = sorted(k for k in set(snap0) | set(snap1)
                             if snap0.get(k) != snap1.get(k))
            if changed:
                return False, (
                    "台账记录后 kernel 源码变了（%s）—— PMC/时间分布只对"
                    "生成它的那份代码成立，改了实现必须重测"
                    % "、".join(changed[:4]) + (" 等" if len(changed) > 4 else "")
                ), e
    fp0 = e.get("direction_fp")
    if fp0 is not None:
        fp1 = _direction_fingerprint(card)
        if fp1 is not None and fp0 != fp1:
            return False, ("台账记录后候选方向变了（%s → %s）—— "
                           "改了算法的时间分布不再成立，必须重测"
                           % (fp0, fp1)), e
    if need_why and not str(e.get("why") or "").strip():
        return False, ("台账里 %s 这条没写 why（为什么这份数据够用）—— "
                       "不写理由的跳过不可审计" % tool), e
    return True, ("台账第 %s 轮记录了 %s：%s%s"
                  % (e.get("iter"), tool, e.get("summary") or ev,
                     ("（%s）" % e["why"]) if e.get("why") else "")), e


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
    except Exception as e:                            # noqa: BLE001
        print("[warn] ctx.derive_phase: 候选读取失败，ANALYZING 阶段按「无方向」判定："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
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
