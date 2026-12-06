#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop run 的阶段函数（判定/记账层）：run_evaluate + 单变体判定/记账。P3.3b 从 cmd_run 逐段搬出，函数体未改（只加 ctx 进出）。"""

import json
import sys
import time
import os
import sys
from statistics import median
from pathlib import Path
# ---- P3.3b：兄弟模块加载（复用 engine/_loader.py 的唯一实现）----
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    # `python3 -I` 下脚本目录不进 sys.path（同 deliverable.py / yaml_edit.py）
    sys.path.insert(0, str(_ENGINE_DIR))
from _loader import sibling as _loader_sibling  # noqa: E402


def _sibling(name):
    """加载 engine/ 下的兄弟模块；文件不存在返回 None（与 loop.py::_engine 同语义）。"""
    if not (_ENGINE_DIR / (name + ".py")).is_file():
        return None
    return _loader_sibling(name)


_OUTPUT = _sibling("loop_output")
_LEDGER = _sibling("loop_ledger")
_GATES = _sibling("loop_gates")
_BASE = _sibling("loop_base")
_IMPL = _sibling("loop_impl")
_PROMOTE = _sibling("loop_promote")
_VIEWS = _sibling("loop_views")
_ACTIONS = _sibling("loop_actions")
_CALIBER = _sibling("caliber")
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
DECISION_VS_TASK_BASELINE = _BASE.DECISION_VS_TASK_BASELINE
WARN = _OUTPUT.WARN
_base_health = _IMPL._base_health
_base_record_fields = _BASE._base_record_fields
_bn_signal = _BASE._bn_signal
_c = _OUTPUT._c
_caliber_get = _GATES._caliber_get
_cand_level = _OUTPUT._cand_level
_cid_of = _BASE._cid_of
_downgrade_decision = _BASE._downgrade_decision
_env_fingerprint = _ACTIONS._env_fingerprint
_falsified_of = _BASE._falsified_of
_five_tuple = _ACTIONS._five_tuple
_five_tuple_of = _PROMOTE._five_tuple_of
_is_suspect_inconclusive = _BASE._is_suspect_inconclusive
_ledger_impl_text = _OUTPUT._ledger_impl_text
_should_downgrade = _BASE._should_downgrade
_significant = _GATES._significant
_variant_backend = _OUTPUT._variant_backend
append_record = _LEDGER.append_record
apply_e2e_decision = _ACTIONS.apply_e2e_decision
db_dir = _OUTPUT.db_dir
decide = _GATES.decide


# ══════════════════════════════════════════════════════════════════════
# P4-A（2026-12-06）：脏采样熔断 —— 基准改成「该 base 自己的历史」
# ══════════════════════════════════════════════════════════════════════
#
# 问题（attempt-64 真臂 thinking）：
#   旧实现 `_base_health()` 拿「同 shape 全部记录里**最快的 base_ms**」当可信性
#   基准 —— 那通常是**冠军当分母**时测出的数。弱 base 不可能落在冠军 3% 以内，
#   于是每轮都熔断；而「冠军不能当 base（防重测）」又让 agent 换不回去 ⇒
#   无解死锁，弱 base 永远产不出可 claim 的校准/结论（attempt-64 原文：
#   "circuit breaker compares base measurement to the CHAMPION's best, not the
#   base's own best. That's a bug/mismatch"）。
#
# 新语义（三层）：
#   ① contended 采样（窗口被占 / bench_std.window.contention=dirty / HCU 超阈）
#      → `INCONCLUSIVE_DIRTY`：**不消耗方向 refute、不写 best、不撤已有
#      claimable bench_std 记录**；安静窗口重测可通过（retry_hint 写清楚）。
#   ② base 自身可信性基准 = **该 base 自己**同 variant / 同 shape / 同口径的
#      近期中位数（窗口 BASE_HISTORY_WINDOW 条；无历史才退回同轮重复测量方差
#      base_mad）；**不与冠军/全局最好比**。
#   ③ 校准/复测允许 base 慢于冠军：校准本来就不声称收益，不再被冠军水位卡住。

INCONCLUSIVE_DIRTY = "INCONCLUSIVE_DIRTY"

#: 脏采样子类（写进记录 `dirty_kind`，便于区分「窗口被占」vs「base 自己漂」）
DIRTY_CONTENDED = "contended"
DIRTY_BASE_DRIFT = "base_drift"
DIRTY_BASE_NOISY = "base_noisy"

#: base 相对**自己**近期中位数的熔断阈值（%）。沿用旧实现的 3%，只换基准。
BASE_DRIFT_PCT = 3.0
#: 历史窗口条数：取最近的这么多条同 base / 同 shape / 同口径记录
BASE_HISTORY_WINDOW = 8
#: 无历史时的同轮方差上限（base_mad/base_ms）；与 judge 的 noise_cutoff 同源
BASE_MAD_CUTOFF = 0.05
#: HCU 占用阈值（%）：与 caliber.CONTENTION_PCT 同源，不另起一套阈值
CONTENTION_PCT = getattr(_CALIBER, "CONTENTION_PCT", 20)


def _ensure_dirty_order(order):
    """把 `INCONCLUSIVE_DIRTY` 插进判定序，返回**新 list**（不改 loop.py 的 order 表）。

    P4-A 只允许改本文件（+ 新测试），而 `order.index(decision)` 遇到表外值会
    ValueError。这里在判定本地扩展顺序，并写回 `ctx['order']`，让同一轮后续
    比较看到一致的表。位置放在 `INCONCLUSIVE` **之前**：脏采样的结论比
    「噪声内没测清」更弱（连数字都不可信），worst 应优先报它。
    """
    seq = list(order or [])
    if INCONCLUSIVE_DIRTY in seq:
        return seq
    if "INCONCLUSIVE" in seq:
        seq.insert(seq.index("INCONCLUSIVE"), INCONCLUSIVE_DIRTY)
    else:
        seq.insert(0, INCONCLUSIVE_DIRTY)
    return seq


def _ledger_roots(card):
    """候选账本根（按优先级去重）。

    真臂把账本放在 `.artifacts/<arm>/<op>_<run>/runs/loop`（paths.db_dir 已处理），
    但单测/出仓卡/迁移期还可能在 `<card>/runs/loop`、`<cwd>/runs/loop` —— 与旧
    `_base_health()` 的多根策略保持一致，避免「历史查不到」误判成无历史。
    """
    roots = []
    try:
        roots.append(Path(str(db_dir(card))))
    except Exception:                                   # noqa: BLE001
        pass
    roots.append(Path(str(card)) / "runs" / "loop")
    roots.append(Path.cwd() / "runs" / "loop")
    out = []
    for r in roots:
        if r not in out:
            out.append(r)
    return out


def _read_ledger_records(card):
    """读本卡账本（旧→新、去重）。坏行/读不到一律跳过（fail-open，不拦跑）。"""
    out, seen, seq = [], set(), 0
    for rd in _ledger_roots(card):
        if not rd.is_dir():
            continue
        try:
            files = sorted(rd.glob("*.jsonl"))
        except OSError:
            continue
        for f in files:
            try:
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for i, ln in enumerate(lines):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if not isinstance(r, dict) or "tag" not in r:
                    continue
                key = (str(f), i)
                if key in seen:
                    continue
                seen.add(key)
                seq += 1
                r = dict(r)
                r["_ledger_seq"] = seq
                out.append(r)
    out.sort(key=lambda r: (str(r.get("ts") or ""), r.get("_ledger_seq") or 0))
    return out


def _base_history(card, shape, base_variant, measure_mode=None):
    """**该 base 自己**在同 shape / 同口径下的历史 base_ms（旧→新）。

    过滤规则（缺一不可）：
      · shape 全等（hygon：Shapes are never silently resized）；
      · `base_variant` 全等 —— 这正是 P4-A 的修复点：旧 `_base_health()` 不区分
        base 是谁，拿全 shape 最快值（通常是冠军水位）当基准；
      · measure_mode 全等（同口径；任一侧缺 measure_mode 时不卡这条）；
      · `base_health.ok is False` 的脏窗口记录**不进历史**（不能把坏数当基准）。
    `base_variant` 未知 / 老记录缺该字段 ⇒ 返回空历史（改用同轮方差兜底），
    **绝不拿「不知道是谁的 base」去比** —— 那正是无解死锁的来源。
    """
    empty = {"n": 0, "values": [], "best": None, "median": None, "source": "none"}
    want_shape = str(shape or "")
    want_base = str(base_variant or "").strip()
    if not want_base:
        return empty
    vals = []
    for r in _read_ledger_records(card):
        if str(r.get("shape") or "") != want_shape:
            continue
        if str(r.get("base_variant") or "") != want_base:
            continue
        if measure_mode and r.get("measure_mode"):
            if str(r.get("measure_mode")) != str(measure_mode):
                continue
        bh = r.get("base_health")
        if isinstance(bh, dict) and bh.get("ok") is False:
            continue
        try:
            rb = float(r.get("base_ms"))
        except (TypeError, ValueError):
            continue
        if rb > 0:
            vals.append(rb)
    window = vals[-BASE_HISTORY_WINDOW:]
    if not window:
        return empty
    return {"n": len(window), "values": window, "best": min(window),
            "median": float(median(window)), "source": "ledger"}


def _contended_evidence(ctx, ab, run):
    """本轮采样是否落在 contended 窗口。返回原因列表（空 = 没发现争用证据）。

    证据来源（只要一条命中就算 contended —— 都是「这个数不能当结论」的硬信号）：
      · ab.py / 卡适配器自报的 preflight.idle=False 或 contended=True；
      · 五元组 stamp 的 `window.contention == "dirty"`（caliber 按 HCU 采样算的）；
      · 测量前后 HCU 采样 > CONTENTION_PCT（与 caliber 同阈值，不另起一套）。
    """
    ctx = ctx or {}
    ev = []
    if isinstance(ab, dict):
        pf = ab.get("preflight")
        if isinstance(pf, dict) and pf.get("idle") is False:
            ev.append("ab.preflight.idle=False")
        if ab.get("contended") is True:
            ev.append("ab.contended=True")
        win = ab.get("window")
        if isinstance(win, dict) and str(win.get("contention") or "") == "dirty":
            ev.append("ab.window.contention=dirty")
    if isinstance(run, dict):
        win = run.get("window")
        if isinstance(win, dict) and str(win.get("contention") or "") == "dirty":
            ev.append("run.window.contention=dirty")
    doc = ctx.get("_doc")
    if isinstance(doc, dict):
        win = doc.get("window")
        if isinstance(win, dict) and str(win.get("contention") or "") == "dirty":
            ev.append("bench_std.window.contention=dirty（%s）"
                      % (win.get("reason") or "HCU 采样超阈"))
    try:
        hcu = list(ctx.get("_hcu") or [])
    except TypeError:
        hcu = []
    for s in hcu:
        try:
            v = float(s)
        except (TypeError, ValueError):
            continue
        if v > CONTENTION_PCT:
            ev.append("测量前后 HCU 采样 %d%% > %d%%" % (int(v), CONTENTION_PCT))
            break
    return ev


def _dirty_retry_hint(kind):
    """脏采样 → 可执行的重测提示（写进记录 retry_hint，next/人读都用得上）。"""
    if kind == DIRTY_CONTENDED:
        return ("等 GPU 安静（HCU≤%d%%；别与其它 arm/任务并行）后重测 base 与候选；"
                "本轮 INCONCLUSIVE_DIRTY 不消耗方向 refute、不写 best、"
                "不撤已有 claimable 记录。" % CONTENTION_PCT)
    if kind == DIRTY_BASE_DRIFT:
        return ("先查卡是否被别的任务占用 / 频率是否掉档，再在安静窗口**重测 base**；"
                "重测结果与该 base 自身历史中位数差 ≤%.1f%% 后再测候选"
                "（本轮不出结论）。" % BASE_DRIFT_PCT)
    return ("本轮 base 重复测量方差过大（MAD 超阈）：加采样（--rounds/--repeat）"
            "后重测 base 与候选，别拿这一轮下结论。")


def base_trust(card, shape, base_variant, run, ctx=None, measure_mode=None):
    """本轮 base 可信性（P4-A 新基准）。返回 dict（ok/kind/reason/retry_hint/…）。

    判据顺序（先归因，再比较）：
      ① contended 采样 → 本轮所有结论不可信（INCONCLUSIVE_DIRTY），重测即可；
      ② 有该 base 自身历史 → 与**自己的近期中位数**比，偏离 >3% 熔断；
      ③ 无历史 → 用同轮重复测量方差（base_mad/median > 5% 熔断）；
      ④ 都没有 → fail-open（不误伤首轮 / 新 base）。
    **不与冠军/全局最好比** —— 校准/复测允许 base 慢于冠军。
    """
    out = {"ok": True, "kind": "clean", "source": "none", "n": 0,
           "history_ms": None, "median_ms": None, "deviation_pct": None,
           "deviation_vs_best_pct": None, "mad_rel_pct": None,
           "reason": "", "retry_hint": "", "evidence": []}
    if not isinstance(run, dict):
        return out
    try:
        base_ms = float(run.get("base_ms"))
    except (TypeError, ValueError):
        return out
    if base_ms <= 0:
        return out
    # 同轮方差：无论有没有历史都算出来（写记录，供审计/重测建议）
    try:
        mad = float(run.get("base_mad") or 0.0)
    except (TypeError, ValueError):
        mad = 0.0
    if mad > 0:
        out["mad_rel_pct"] = round(mad / base_ms * 100.0, 3)
    # ① contended 优先：数字都不可信，先别谈 base 漂不漂
    ev = _contended_evidence(ctx, (ctx or {}).get("ab") if isinstance(ctx, dict) else None, run)
    if ev:
        out.update({"ok": False, "kind": DIRTY_CONTENDED, "evidence": ev,
                    "reason": "测量窗口有争用证据（%s）" % "；".join(ev),
                    "retry_hint": _dirty_retry_hint(DIRTY_CONTENDED)})
        return out
    # ② 该 base **自己**的历史（同 variant / 同 shape / 同口径）
    hist = _base_history(card, shape, base_variant, measure_mode)
    out.update({"source": hist["source"], "n": hist["n"],
                "history_ms": hist["best"], "median_ms": hist["median"]})
    if hist["n"]:
        ref = hist["median"]
        if ref and ref > 0:
            out["deviation_pct"] = round((base_ms / ref - 1.0) * 100.0, 3)
        if hist["best"] and hist["best"] > 0:
            out["deviation_vs_best_pct"] = round(
                (base_ms / hist["best"] - 1.0) * 100.0, 3)
        if (out["deviation_pct"] is not None
                and out["deviation_pct"] > BASE_DRIFT_PCT):
            out.update({
                "ok": False, "kind": DIRTY_BASE_DRIFT,
                "reason": ("本次 base %.5f ms 比**它自己**近期中位数 %.5f ms"
                           "（同 base/同 shape/同口径，近 %d 条）慢 %.2f%% > %.1f%%"
                           % (base_ms, ref, hist["n"],
                              out["deviation_pct"], BASE_DRIFT_PCT)),
                "retry_hint": _dirty_retry_hint(DIRTY_BASE_DRIFT)})
        return out
    # ③ 无历史 → 同轮重复测量方差（R1：噪声底必须是同一次测量的重复 spread）
    if (out["mad_rel_pct"] is not None
            and out["mad_rel_pct"] > BASE_MAD_CUTOFF * 100.0):
        out.update({
            "ok": False, "kind": DIRTY_BASE_NOISY,
            "reason": ("该 base 无历史，且本轮 base MAD/median=%.1f%% > %.0f%% —— "
                       "重复测量方差过大，分母不可信"
                       % (out["mad_rel_pct"], BASE_MAD_CUTOFF * 100.0)),
            "retry_hint": _dirty_retry_hint(DIRTY_BASE_NOISY)})
    return out


def _base_trust_for_run(card, shape, base_variant, run, ctx):
    """`base_trust` 的本轮缓存（同 shape/base_ms/口径 只扫一次账本）。"""
    ab = (ctx or {}).get("ab") if isinstance(ctx, dict) else None
    measure_mode = (ab or {}).get("measure_mode") if isinstance(ab, dict) else None
    key = (str(shape or ""), str(base_variant or ""),
           str((run or {}).get("base_ms")), str(measure_mode))
    if not isinstance(ctx, dict):
        return base_trust(card, shape, base_variant, run, ctx,
                          measure_mode=measure_mode)
    cache = ctx.setdefault("_base_trust_cache", {})
    if key in cache:
        return cache[key]
    out = base_trust(card, shape, base_variant, run, ctx,
                     measure_mode=measure_mode)
    cache[key] = out
    return out



def _decide_variant(a, ctx, run, v, state):
    """单变体判定（搬自 cmd_run 判定段）：decide/脏分母熔断/降级/e2e/best 跟踪 + 表格行。"""
    ab = ctx['ab']
    acc = ctx['acc']
    tol = ctx['tol']
    primary = ctx['primary']
    stress_mult = ctx['stress_mult']
    # P4-A：本文件新增 INCONCLUSIVE_DIRTY；order 表定义在 loop.py（本轮不改文件），
    # 在判定入口本地扩展并写回 ctx，保证 order.index() 不 ValueError。
    order = _ensure_dirty_order(ctx['order'])
    if order is not ctx['order']:
        ctx['order'] = order
    _base_res = ctx['_base_res']
    declared = ctx['declared']
    card = ctx['card']
    worst = state['worst']
    _best_tag = state['_best_tag']
    _best_ms = state['_best_ms']
    decision, why = decide(
        {"median_ms": run["base_ms"], "mad_ms": run.get("base_mad", 0.0)},
        v, acc.get("base"), acc.get(v["tag"]), tol, primary, stress_mult,
        record_mode=ab.get("measure_mode"), card=card)
    # 显著性：与 decide 内部同一判据（3×max(MAD)），只是单独取出来给主张门用
    _sig, _ratio, _why = _significant(
        {"median_ms": run["base_ms"], "mad_ms": run.get("base_mad", 0.0)},
        {"median_ms": v.get("ms"), "mad_ms": v.get("mad", 0.0)})
    sig = bool(_sig)
    # shape_key 原先写死 "s%dk%d"（sparse-mla 的 S 与 KV）。
    # 改成：优先用适配器自报的 shape_key，否则用 sweep 值，都没有就用 "default"。
    shape_key = (ab.get("shape", {}).get("shape_key")
                 or ("s%dk%d" % (ab.get("shape", {}).get("S") or a.s or 0, run.get("skv", 0))
                     if run.get("skv") is not None else "default"))
    if decision == "ACCEPTED_NUMERICS":
        decision = "ACCEPTED_NUMERICS_PENDING_E2E"
    _cal = (declared.get(_cid_of(v["tag"])) or {}).get("purpose") == "calibration"
    if _cal:
        why = ("校准口径：base=correctness_only 参考实现，不声称收益"
               "（原判定 %s，Δ=%.1f%%）"
               % (decision, v.get("delta_pct") or 0.0))
        decision = "CALIBRATION_ONLY"
    # ---- 漏洞1 修复：base 不是该 shape 的当前最强 ⇒ ACCEPTED 降级 ----
    # 防的是 2026-12-02 的假胜利：判 ACCEPTED −68%，实际比当前最强慢 2.4%。
    # 维度是 shape：knowledge 按档存最好成绩，pub-2048 的最强不能给
    # pub-4096 的结论背书（不在场的档一律不能声称「打赢最强」）。
    # `run.shape` 可能是 dict（部分 ab.py 直接回 dict），也可能空串。
    # 原实现 `str(run.get("shape") or ...)` 遇到空串会**短路**掉后面的
    # `_name` —— 实测 flash-mla 的 ab.py 顶层 shape 带 `_name` 但
    # runs[].shape 是 ''，于是记录里 shape 恒为空，distill 认不出形状，
    # best_known 永远「未测」⇒ promote 不可达（2026-12-05）。
    _rs = run.get("shape")
    _rs = (_rs.get("_name") or _rs.get("shape")) if isinstance(_rs, dict) else _rs
    _as = ab.get("shape")
    _as = (_as.get("_name") or _as.get("shape")) if isinstance(_as, dict) else _as
    _run_shape = str(_rs or _as or "")
    _base_meta = _base_record_fields(_base_res, _run_shape)
    # ── P4-A（2026-12-06）：脏采样硬阻断 —— 基准 = **该 base 自己的历史** ──
    #
    # 旧实现（P0）读 `_base_health()`：基准是「同 shape **全部**记录里最快的
    # base_ms」，通常是**冠军当分母**时的数 ⇒ 弱 base 永远超 3%、永远熔断；
    # 而「冠军不能当 base（防重测）」又让 agent 换不回去 ⇒ 无解死锁
    # （attempt-64 实测：agent 算出 base 必须落在冠军 3% 内，写
    #  "circuit breaker compares base measurement to the CHAMPION's best,
    #   not the base's own best. That's a bug/mismatch"）。
    #
    # 新基准见 `base_trust()`：contended → INCONCLUSIVE_DIRTY；否则只跟该 base
    # **自己**同 variant / 同 shape / 同口径的近期中位数比（无历史才用同轮
    # 重复测量方差 base_mad）。三条硬约束：
    #   · 不消耗方向 refute：`_falsified_of(INCONCLUSIVE_DIRTY)` 为 None，
    #     且 `_bump_direction_refutes()` 只认 REJECTED_*；
    #   · 不写 best：best 跟踪只认 ACCEPTED_*；
    #   · 不撤已有 claimable bench_std 记录：本轮脏数不是新 claim，旧 claimable
    #     行按「对不上本轮记录 ⇒ unmatched ⇒ 保留」处理（见 deliverable 模块）。
    # 校准轮不再被冠军水位卡住 —— 校准本来就不声称收益，弱但稳定的 base 校准
    # 是合法产出（P4-A 要求 ③）。
    _trust = _base_trust_for_run(card, _run_shape,
                                 (_base_res or {}).get("base"), run, ctx)
    if _trust.get("ok") is False:
        _dec0 = decision
        _kind = _trust.get("kind") or "dirty"
        decision = INCONCLUSIVE_DIRTY
        why = ("脏采样熔断[%s]：%s —— Δ=%.1f%% 不可信，本轮不出结论（原判定 %s）。%s"
               % (_kind, _trust.get("reason") or "",
                  v.get("delta_pct") or 0.0, _dec0,
                  _trust.get("retry_hint") or ""))
        print(_c("  [脏采样:%s] %s：%s"
                 % (_kind, v["tag"], _trust.get("reason") or ""), WARN))
    _dec0 = decision
    if not _cal and _should_downgrade(_dec0, _base_meta, v.get("ms")):
        _known = _base_meta["base_known_best"]
        why = ("%s；base=%s（%s）不是该 shape(%s) 的当前最强%s —— 这个赢只是"
               "相对题目基线，**不是打赢当前最强**，判定降级为 %s（原判定 %s）"
               % (why, _base_res.get("base") or "未定",
                  _base_res.get("provenance"), _run_shape or "?",
                  ("（knowledge 当前最强=%s）" % _known["variant"]
                   if _known else "（knowledge 无该 shape 的已知最强）"),
                  DECISION_VS_TASK_BASELINE, _dec0))
        decision = _downgrade_decision(_dec0, False)
    # ── A1：端到端转正（2026-12-04）──
    #
    # 位置刻意选在**降级之后、worst 之前**：
    #   · 降级之后 —— 若 base 不是当前最强，判定已变 VS_TASK_BASELINE，
    #     不该再转正（那不是真胜利，跑 e2e 也没意义）；
    #   · worst 之前 —— worst 与 _best_tag 都必须看到**最终**判定，
    #     否则「e2e 过了」的变体仍被当成 PENDING_E2E 排除出冠军候选。
    #
    # 触发条件严格三条，缺一不转：
    #   ① 判定正是 PENDING_E2E（别的判定不需要 e2e）
    #   ② 命令行给了 --e2e（没给就保持原判，绝不自动转正）
    #   ③ 命令真的跑完且 rc=0
    _decision, _e2e_info, _e2e_suffix = apply_e2e_decision(
        decision, getattr(a, "e2e", None), card, variant=v["tag"])
    if _e2e_info is not None:
        decision = _decision
        why = why + _e2e_suffix
        if _e2e_info.get("tail"):
            print(_c("  [e2e] rc=%s 尾部：\n%s"
                     % (_e2e_info.get("rc"), _e2e_info["tail"]), WARN))
    # 校准记录一般不参与 worst（它不声称收益）；但**脏采样**是「这一轮没测准」，
    # 必须让合计判定看见（否则脏校准轮会被误报成 CALIBRATION_ONLY）。
    if ((not _cal or decision == INCONCLUSIVE_DIRTY)
            and (worst is None or order.index(decision) < order.index(worst))):
        worst = decision
    # 记录本轮最好的可接受实现，跑完后晋升为下一轮基线。
    # **降级判定不晋升**：只赢题目基线的实现不能当下一轮的分母，
    # 否则链条会拿弱参照滚动（和 promote_base 的「不慢于当前基线」同一原则）。
    if (not _cal and str(decision).startswith("ACCEPTED")
            and decision not in ("ACCEPTED_NO_NUMERICS",
                                  DECISION_VS_TASK_BASELINE)):
        if _best_ms is None or (v.get("ms") or 1e9) < _best_ms:
            _best_tag, _best_ms = v["tag"], v.get("ms")
    _skv_disp = run.get("skv")
    print("%-14s %-9s %+8.1f %s  %s" % (v["tag"],
          _skv_disp if _skv_disp is not None else "-", v.get("delta_pct", 0.0),
                                        decision, why))
    state.update({
        'worst': worst,
        '_best_tag': _best_tag,
        '_best_ms': _best_ms,
    })

    return {
        'decision': decision,
        'why': why,
        'sig': sig,
        'shape_key': shape_key,
        '_run_shape': _run_shape,
        '_base_meta': _base_meta,
        '_base_trust': _trust,
        '_e2e_info': _e2e_info,
        '_dec0': _dec0,
        '_cal': _cal,
    }


def _record_variant(a, ctx, run, v, _dec, _recs_by_tag):
    """单变体记账（搬自 cmd_run 记账段）：记录装配 + 五元组回填 + append_record。"""
    card = ctx['card']
    ab = ctx['ab']
    acc = ctx['acc']
    tol = ctx['tol']
    tags = ctx['tags']
    refuted = ctx['refuted']
    declared = ctx['declared']
    _tol_meta = ctx['_tol_meta']
    _base_res = ctx['_base_res']
    _skip_pf = ctx['_skip_pf']
    _doc = ctx['_doc']
    bound = ctx['bound']
    cmd = ctx['cmd']
    _analysis_probs = ctx['_analysis_probs']
    decision = _dec['decision']
    why = _dec['why']
    sig = _dec['sig']
    shape_key = _dec['shape_key']
    _run_shape = _dec['_run_shape']
    _base_meta = _dec['_base_meta']
    _e2e_info = _dec['_e2e_info']
    _dec0 = _dec['_dec0']
    _cal = _dec['_cal']
    _base_trust = _dec.get('_base_trust') or {}
    _rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name,
        "tag": v["tag"], "skv": run.get("skv"),
        # ★ 2026-12-05：候选 id 与被跑的变体名**不是一回事**，两者都要记。
        # `tag` 一直是变体名（历史原因，下游按它建索引）；而 `ablate`
        # 要找的是候选 id（`<冠军>-no-<方法>`）。只记变体名时，消融件
        # 跑过也认不出来（实测 op-silu-mul 的 split-2）。
        "candidate": _cid_of(v["tag"]) or v["tag"],
        "direction": (declared.get(_cid_of(v["tag"])) or {}).get("direction"),
        # 2026-12-03 修：原来写 `ab.get("shape", {})` 是整个 dict，
        # 但账本 schema 的 `shape` 是**字符串档位名**（见 4747 行的 shape_key）。
        # 后果：`_best_ms` 按 shape 建索引时拿到 dict 的 repr，
        # 与 knowledge/bench_std 的 "pub-2048" 永远对不上 → brief 按错档统计。
        "shape": _run_shape,
        "base_ms": run["base_ms"], "base_mad": run.get("base_mad", 0.0),
        # 纪律 3：基线必须**同窗口重测**。ab.py 每轮重测 base（retested）；
        # ledger 表示用了账本旧分母（此时 Δ 不许写进报告结论）。
        "base_source": "retested",
        # ★ 2026-12-04 修：retested 分母可能落在脏窗口。
        # 实测（attempt-24）：pub-4096 重测成 0.30432，而任务线 0.2880、
        # 上臂 0.2894 —— 慢了 5%，属于坏分母。对它算出的 -4.89% 无意义
        # （对 0.2880 实际是 -0.5%，只能 inconclusive）。
        # 这里记下「本次 base 相对历史最好偏离多少」，超 3% 标 suspect。
        "base_health": _base_health(card, _run_shape, run["base_ms"]),
        # ★ P4-A（2026-12-06）：`base_health` 是旧口径（基准=冠军水位，只作历史
        # 诊断保留）；**熔断实际依据**是 `base_trust`（基准=该 base 自己历史 +
        # contended 分类）。下游读「这一轮 base 可不可信」请用 base_trust。
        "base_trust": _base_trust,
        "fm_ms": run.get("fm_ms"), "fm_ratio": run.get("fm_ratio"),
        "cand_ms": v.get("ms"), "mad": v.get("mad"),
        "delta_pct": v.get("delta_pct"), "ratio_vs_base": v.get("ratio_vs_base"),
        "maxdiff": v.get("maxdiff"), "rel": v.get("rel"),
        "repeat_ms": v.get("repeat_ms"),
        "repeat_spread": v.get("repeat_spread"),
        "acc": acc.get(v["tag"], {}), "tolerance": tol,
        # ★ 2026-12-03 impl-j 事故：evidence_kind 是**卡级**判定
        # （judge._evidence_kind 读 variants.yaml 的 role），而 variants.yaml
        # 每次 attempt staging 可能不同 → 历史记录语义会翻转（同一份 acc
        # 数字 max_ulp 423/cos 0.99999446 一字未变，16:25 self →
        # 16:28 vendor）。等于换口径过关。
        # 这里把**判据本身**固化进记录，并打 frozen 标记：
        # 以后任何重判都不许改它（`_frozen_evidence_kind` 只读不写）。
        "evidence_kind": _tol_meta.get("evidence_kind"),
        "evidence_kind_source": _tol_meta.get("evidence_kind_source"),
        "evidence_kind_frozen": True,
        "tolerance_sha256": _tol_meta.get("sha256"),
        "decision": decision, "reason": why,
        # A1：端到端质量门的完整证据（命令原文 + rc + 耗时 + 输出尾部）。
        # None = 本轮没跑 e2e（不是「跑过且通过」）—— 消费方据此区分。
        "e2e": _e2e_info,
        # 降级前的原判定（有 ACCEPTED_* 被降级时留痕；没降级为 None）。
        "decision_original": (_dec0 if _dec0 != decision else None),
        # ---- 漏洞1 的账本留痕：这一轮到底跟谁比、为什么算/不算「当前最强」----
        **_base_meta,
        "base_role": ("correctness_only" if _cal else None),
        "forced": bool(a.force and v["tag"] in refuted),
        # 完成判定的裁决码：run 不跑 done_when（那是 verify 的事），记 None 让
        # 流水里字段恒在，消费方不必按记录类型分叉。
        "done_when_rc": None,
        # P0-1：测量模式必填。ab.py 的值原样搬运，缺失写 "unknown"。
        # 缺这个字段，结论的符号都不可信（R0 就是这么翻车的）。
        "measure_mode": str(ab.get("measure_mode") or "unknown"),
        # 前置检查被跳过 ⇒ 这数不进 atlas（见 sync_atlas_measurement）
        "preflight_skipped": bool(_skip_pf),
        # **五元组回填**：record 自己的 `caliber` 是 ab.py 报的薄口径
        # （只有 what/alloc/state/shape/device），完整五元组在 bench_std 里。
        # 不回填的话，「每轮五元组完整」按 record 判不过、按交付物判过，
        # 同一轮两种说法（2026-12-01 实测）。缺失的键就是 None，不假装完整。
        #
        # ★ 2026-12-05：**引擎自己能算的就地算，不等交付物**。
        # 原实现五项**全部**从 `_doc`（bench_std.json）取，而 `_doc` 只在
        # 「带了 --bench-std 且 cwd 有 results/」时才生成 ⇒ 普通 `run`
        # 五元组恒空 ⇒ `is_first_champion()` 判 False ⇒ `champ=None`
        # ⇒ 冠军链永久断 ⇒ 每轮都推 explore（实测 op-silu-mul 反复触发）。
        #
        # 其中三项本就不依赖交付物：
        #   · impl_sha256 —— 读卡内实现文件的 hash
        #   · sclk_mhz    —— hy-smi 当场读
        #   · contention  —— 测量期间卡占用（preflight 已判过空闲）
        # 只有 `caliber_sha256`（口径指纹）与 `denominator_variant`
        # 必须来自交付物 —— 它们是「这份数按什么口径量」的承诺，
        # 引擎没有资格替交付物作保，缺就保持 None。
        "five_tuple": _five_tuple(card, _doc, ab),
        # ---- 迭代链的 4 个字段（v4 §3）。少了它们，下一轮无法回读：
        # 不知道该方向预期多少（expected_effect）、为什么试（root_cause_signal）、
        # 按什么键检索（trigger_pattern）、算不算证伪（falsified）。
        # declared 的键是「候选 id」，而这里 v["tag"] 是「变体名」。
        # 所以先按 vmap 反查候选 id，否则 direction/expect 永远是 None
        # （第一版就是这样，字段进了 record 但全是空——比没进更糟，
        #  因为它看起来像"记录了"）。
        **({"expected_effect": (declared.get(_cid_of(v["tag"])) or {}).get("expect"),
            "root_cause_signal": _bn_signal(card),
            "trigger_pattern": {
                "bound": bound,
                "signal": _bn_signal(card),
                "direction": (declared.get(_cid_of(v["tag"])) or {}).get("direction"),
            }}),
        "falsified": _falsified_of(decision),
        # ---- 主张门的三项输入（run 只记录，不拒绝）
        "caliber": {
            # adapter（bench/ab.py）的输出优先；它没写的才标 unstated。
            # 字段名沿用 op-bench 契约：what / alloc / state / shape / device
            "what": _caliber_get(ab.get("caliber") or {}, "what") or "unstated",
            "alloc": _caliber_get(ab.get("caliber") or {}, "alloc"),
            "state": _caliber_get(ab.get("caliber") or {}, "state") or "unstated",
            "shape": shape_key,
            "device": (ab.get("caliber") or {}).get("device") or "unstated",
        },
        "significant": bool(sig),
        # --no-acc 时 acc_ok 恒为 False：比较可以跑，主张不许下
        "acc_ok": bool(acc.get(v["tag"])) and not a.no_acc,
        # ---- B2（2026-12-04）：三个**统计维度**字段 ----
        #
        # 为什么（交接文档 §5 B2 + DATA-CONTRACT-AUDIT §二 缺失 1-2）：
        # 293 条记录里 level/backend/action 全空，于是
        #   · P0–P4 五层覆盖统计不出来（只能事后按关键词猜）
        #   · 语言选择（triton / hip / vendor-lib）无法审计
        #   · 分段 attempt 无法按 action 统计覆盖率
        # 判据原文：新记录 100% 含这三个字段。
        #
        # 取值来源（**不猜**）：
        #   level    ← 候选的 `level`（generator 写的 P0–P4）；
        #             候选没写 → "unknown"（不是编一个 P2）
        #   action   ← 本次调用的**动作**：`run` 是 ab_test，
        #             其它子命令各自对应（见 _ACTION_OF_CMD）
        #   backend  ← 变体实现的技术栈；从 impl 路径/变体名判，
        #             判不出 → "unknown"
        "level": _cand_level(declared, v["tag"]),
        "action": "ab_test",
        "backend": _variant_backend(card, v["tag"]),
        # ---- 五项审计需要的三个字段（claim 会用）----
        # 实测 2026-11-28：`claim` 一上来就判引擎自己的记录 FAIL ——
        # 缺复跑命令 / 实现定位 / 环境指纹。我们要求 agent 留痕，
        # 自己的账本先得可审计。
        #
        # ★ 2026-12-04 修：原来写死 `%s/bench/ab.py:_measure` —— 那是
        # **计时循环**，不是算子实现。全仓 293 条记录 100% 是这个值，
        # 于是 promote 没有任何办法判断「这条记录到底跑的哪个实现」
        # （交接文档 §4 问题 2：impl-b/c/d 因此被晋升成基线 → 污染）。
        # 现在按变体 runner 反解真实实现（与交付物 `impl` 同一个解析器
        # `_impl_from_variant_runner`）；反解不出来就**如实写反解失败**，
        # 不再谎报成 bench/ab.py。
        "impl": _ledger_impl_text(card, v["tag"]),
        "command": " ".join(cmd),
        # adapter 的环境指纹原样保留：claim_gate 在 caliber 缺 device 时
        # 从这里回落取 gfx/device，避免位置不同就误判口径不全。
        "env": {**(ab.get("env") or {}), **_env_fingerprint()},
    }
    _rec["base_measured_at"] = _rec["ts"]
    # §10.7 三状态（unconfirmed / not_improved / unverified_methods）
    _sd_mod = _engine("selfdev")
    _rec["candidate_state"] = (_sd_mod.candidate_state(_rec)
                               if _sd_mod is not None else None)
    if _analysis_probs:
        _rec["analysis_problems"] = _analysis_probs
    # ★ 2026-12-04 attempt-22：写入前把五元组从 bench_std.json 补进记录。
    #
    # 实测：bench_std.json 有 code={impl_sha256:"5276da17..."}，
    # 但账本记录的 code/caliber/window/denominator 全是 None →
    # 记录不可追溯，claim 永远 FAIL:evidence。
    # _five_tuple_of 只在**读取时**补（promote 用），写入时没补。
    # 这里写前补齐：缺哪项从 bench_std.json（多根）拿。
    try:
        _ft, _ft_miss = _five_tuple_of(card, _rec)
        for _fk in ("caliber", "code", "env", "window", "denominator"):
            if (_fk not in _ft_miss) or _ft.get(_fk):
                if not isinstance(_rec.get(_fk), dict) or not _rec.get(_fk):
                    if _ft.get(_fk):
                        _rec[_fk] = _ft[_fk]
        if _ft_miss:
            print("[record] 五元组仍缺：%s" % ", ".join(_ft_miss), file=sys.stderr)
    except Exception as _fe:                  # noqa: BLE001
        print("[record] 五元组合并失败：%s" % _fe, file=sys.stderr)
    # ★ P4-A：脏采样（INCONCLUSIVE_DIRTY）→ 机器可读的重测提示 + 明确不可 claim。
    #   · `falsified` 映射里 INCONCLUSIVE_DIRTY → None（不消耗方向 refute）；
    #   · best 跟踪只认 ACCEPTED_*（不会写 best）；
    #   · 已有 claimable bench_std 记录不动（本轮脏数不是新 claim；对不上本轮
    #     记录的旧档由 deliverable.finalize_bench_std 按 unmatched 保留）。
    if decision == INCONCLUSIVE_DIRTY:
        _dk = _base_trust.get("kind") if isinstance(_base_trust, dict) else None
        _rec["needs_remeasure"] = True
        _rec["dirty_kind"] = _dk
        _rec["retry_hint"] = (_base_trust.get("retry_hint")
                              if isinstance(_base_trust, dict) else None)
        _rec["claimable"] = False
        print(_c("脏采样不产出结论：%s（%s）→ INCONCLUSIVE_DIRTY，不计 refute / "
                 "不写 best；%s"
                 % (v["tag"], _dk or "?", _rec["retry_hint"] or ""), WARN),
              flush=True)
    # ★ 可疑 INCONCLUSIVE：标 needs_remeasure，next 会生成重测动作；
    #   记录里留痕（不伪造结论，只是把"必须加采样"写成机器可读）。
    if _is_suspect_inconclusive(decision, _rec.get("delta_pct")):
        _rec["needs_remeasure"] = True
        print(_c("噪声内可疑收益：%s Δ%+.2f%% → INCONCLUSIVE 不算结论，"
                 "需加采样重测（next 会给 remeasure 动作）"
                 % (v["tag"], float(_rec.get("delta_pct") or 0)), WARN),
              flush=True)
    append_record(card, _rec)
    _recs_by_tag.setdefault(v["tag"], []).append(_rec)

def evaluate(a, ctx):
    """判定+记账驱动：按 ab 结果逐变体判定（_decide_variant）并写账本（_record_variant）。"""
    ab = ctx['ab']
    print("\n%-14s %-9s %-8s %s" % ("tag", "skv", "Δ%", "判定"))
    _best_tag, _best_ms = None, None
    _recs_by_tag = {}
    _state = {"worst": None, "_best_tag": None, "_best_ms": None}
    for run in ab["runs"]:
        for v in run["variants"]:
            _dec = _decide_variant(a, ctx, run, v, _state)
            _record_variant(a, ctx, run, v, _dec, _recs_by_tag)
    ctx.update({
        'worst': _state["worst"],
        '_best_tag': _state["_best_tag"],
        '_best_ms': _state["_best_ms"],
        '_recs_by_tag': _recs_by_tag,
    })
    return None
