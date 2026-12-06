# -*- coding: utf-8 -*-
"""
任务产物判定：card/题面定位、冠军/claim/promotion、ablate/isa/paired、性能目标。
"""
from __future__ import annotations

import re
from pathlib import Path

from plan.common import (CARD_FILES,
    _decisions,
    _exists,
    _jsonl_records,
    _load,
    _need,
    _num,
    _read_json,
    _rel)
from plan.roofline import (_show_num)
from plan.state import (knowledge_best,
    read_knowledge)



def card_problems(card) -> list:
    """card 任务的下游产物（卡骨架）缺哪些。"""
    return [f for f in CARD_FILES if not _exists(Path(card) / f)]


#: 题面文件名（`op_bootstrap --from-task` 只认这两个）。
_TASK_DEF_FILES = ("definition.json", "workload.jsonl")

#: 祖先扫描深度上限：`card.parents[: _TASKS_SCAN_MAX_UP + 1]`（5 个祖先）。
#: **硬上限，不做无限向上遍历**。臂里卡在 `<attempt>/skill/Plugins/ops/skills/<卡>/`，
#: 从 card.parent 数起 `skills(0)→ops(1)→Plugins(2)→skill(3)→<attempt>(4)`，
#: 第 4 层正好是臂根 —— 那里才有 `tasks/`。
_TASKS_SCAN_MAX_UP = 4

#: `tasks/` 下不当题面的目录（产物/噪声）。`.` 开头的由 `startswith(".")` 挡。
_TASKS_SKIP_DIRS = frozenset({"runs", "results", "scratch", "node_modules"})


def _task_def_files(d) -> list:
    return [f for f in _TASK_DEF_FILES if _exists(Path(d) / f)]


def _norm_task_name(name) -> str:
    s = str(name or "").strip().lower().replace("_", "-")
    return s[3:] if s.startswith("op-") else s


def _name_hits_card(task_dir, card) -> bool:
    t, c = _norm_task_name(Path(task_dir).name), _norm_task_name(Path(card).name)
    return bool(t and c and (t in c or c in t))


def _task_dirs_under(root) -> list:
    try:
        subs = sorted((Path(root) / "tasks").iterdir())
    except OSError:                       # 没有 tasks/ 或没权限
        return []
    out = []
    for sub in subs:
        try:
            if not sub.is_dir():
                continue
        except OSError:                   # 坏链接
            continue
        if sub.name in _TASKS_SKIP_DIRS or sub.name.startswith("."):
            continue
        if _exists(sub / "definition.json"):
            out.append(sub)
    return out


def _pick_task_dir(dirs, card):
    if not dirs:
        return None
    named = [d for d in dirs if _name_hits_card(d, card)]

    def _key(d):
        ts = []
        for f in _task_def_files(d):
            try:
                ts.append((Path(d) / f).stat().st_mtime)
            except OSError:
                pass
        return max(ts) if ts else 0.0
    return max(named or list(dirs), key=_key)


def task_definition_dir(card):
    """
        建卡任务的题面目录 → (目录, 题面文件清单)。
    """
    card = Path(card)
    for d in (card, Path.cwd()):                             # ①② 老行为
        got = _task_def_files(d)
        if got:
            return d, got

    d = _pick_task_dir(_task_dirs_under(Path.cwd()), card)   # ③ 臂布局
    if d is not None:
        return d, _task_def_files(d)

    # ④ 卡祖先兜底。用 resolve() 后的路径，避免相对卡路径的 parents 到 "." 就停。
    for anc in card.resolve().parents[:_TASKS_SCAN_MAX_UP + 1]:
        if anc == anc.parent:                                # 到根了
            break
        d = _pick_task_dir(_task_dirs_under(anc), card)
        if d is not None:
            return d, _task_def_files(d)
    return None, []


def paired_control_problem(card, cands, tag, control) -> tuple:
    """
    paired 的 control 能不能当**对照组**？返回 (problem, need)。
    """
    if not control:
        return ("candidates.yaml 没有 defaults.base —— paired 的 --control "
                "没法自己补出来",
                _need("对照组变体名（这次要跟哪个基线比）",
                      "写到：%s 的 defaults.base" % _rel(Path(card).name,
                                                       "candidates.yaml")))
    def _variant_of(x):
        for c in ((cands or {}).get("candidates") or []):
            if isinstance(c, dict) and str(c.get("id")) == str(x):
                return str(c.get("variant") or "")
        return str(x)

    ctrl_v = _variant_of(control)
    cand_v = _variant_of(tag)
    if ctrl_v and cand_v and ctrl_v == cand_v:
        return ("control %r 与 candidate %r 解析到同一个变体 %r —— 配对没有对象"
                % (control, tag, ctrl_v),
                _need(
                    "**另一个**对照组变体（与候选 %r 不同的实现）" % cand_v,
                    "写进：%s 的 defaults.base（当前值 %r 与候选同源，不能用）"
                    % (_rel(Path(card).name, "candidates.yaml"), control),
                    "或者：把另一个基线实现登记成一个变体"
                    "（%s 的 VARIANTS）再把它写成 defaults.base" % "candidates.yaml",
                ))
    return "", []


# ---------------------------------------------------------------- 死锁 C 判据
#
# 降级成 `ACCEPTED_VS_TASK_BASELINE`（防假胜利，**设计正确**）→ `champion_of()`
# 返回 None → ablate/isa/promote/deliver/sediment 全部不可达。
#
# 根因不是降级判据错，是**缺一个「首轮冠军」的合法口径**：全新卡根本不存在
#
# `is_first_champion()` 通过**四道记录级判据**的记录可以当冠军；
#
# · C3  即使 C1 不通过，`plan_next` 也必须给出**明确的 blocked_by**
#
# 而 `deliver`/`sediment` 的产物仍按原判据生成，只是**入口可达了**。

#: 首轮冠军必须完整的五元组键（与 `scripts/tools/distill_knowledge.py::FIVE_KEYS`
#: 同一口径）。缺一格就不能当冠军 —— 与「口径不全的数不进知识/交付物」同原则。
FIVE_KEYS = ("caliber_sha256", "impl_sha256", "sclk_mhz", "contention",
             "denominator_variant")


def five_tuple_missing(rec: dict) -> list:
    """记录的五元组缺哪些格。空 list = 完整。**不补不猜**。"""
    five = (rec or {}).get("five_tuple")
    if not isinstance(five, dict):
        return list(FIVE_KEYS)
    return [k for k in FIVE_KEYS if five.get(k) in (None, "")]


def current_best_card(card, know=None) -> dict | None:
    """
    knowledge 里的**当前最强**（跨档位取最小 ms）：`{variant, ms, shape}` 或 None。
    """
    if know is None:
        know = read_knowledge(card)
    best = None
    for shape, e in knowledge_best(know).items():
        ms = (e or {}).get("ms")
        if not _num(ms):
            continue
        if best is None or float(ms) < best["ms"]:
            best = {"variant": str((e or {}).get("variant") or "?"),
                    "ms": float(ms), "shape": shape}
    return best


def has_current_best(card, know=None) -> bool:
    """
        这张卡**有没有**可当「当前最强」的参照？
    """
    return current_best_card(card, know) is not None


def is_first_champion(rec: dict) -> bool:
    """
        这条**弱基线**记录能否当「首轮冠军」（★ 死锁 C 的 C1）。
    """
    dec = _decisions()
    d = str((rec or {}).get("decision") or "")
    if d == "" or not dec.is_first_champion_decision(d):
        return False
    if five_tuple_missing(rec):
        return False          # ②
    if rec.get("significant") is not True:
        return False          # ③
    if rec.get("acc_ok") is not True:
        return False          # ④
    return True


def first_champion_of(recs) -> dict | None:
    """
        弱基线记录里能当**首轮冠军**的那一条（按 cand_ms 取最快）。
    """
    best = None
    for r in recs or []:
        if not isinstance(r, dict):
            continue
        if not is_first_champion(r):
            continue
        ms = r.get("cand_ms")
        if not _num(ms):
            continue
        if best is None or float(ms) < float(best.get("cand_ms")):
            best = r
    return best


def need_current_best(card) -> list:
    """
    C3：冠军链被弱基线记录堵住时的**结构化需求**（写 `detail.need`）。
    """
    name = Path(card).name
    return _need(
        "本卡「当前最强」的参照 —— 账本里只有 %s 记录（只赢题面基线，"
        "不是当前最强），没有它冠军链不能起步"
        % _decisions().WEAK_BASELINE_DECISION,
        "补法：给 %s 写 %s 里某个档位的 ms + variant（卡作者核定的历史最好），"
        "或在候选变体真的赢过 current best 后再跑一次"
        % (name, _rel(name, "knowledge", "best_known.json")),
        "判据：knowledge 里该档位的 ms 是数值（null = 未测，不算已知最强）")


def champion_of(recs) -> dict | None:
    """
    冠军 = 账本里**最快的一条 ACCEPTED 记录**。
    """
    best = None
    for r in recs or []:
        if not isinstance(r, dict):
            continue
        if not _decisions().is_accepted(r.get("decision")):
            continue
        ms = r.get("cand_ms")
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            continue
        if best is None or float(ms) < float(best.get("cand_ms")):
            best = r
    return best


def _candidate_of(cands, tag):
    cs = [c for c in ((cands or {}).get("candidates") or []) if isinstance(c, dict)]
    for c in cs:
        if str(c.get("id")) == str(tag):
            return c
    for c in cs:
        if c.get("variant") and str(c.get("variant")) == str(tag):
            return c
    return None


def _methods_trace_hint(card, methods) -> str:
    import re as _re
    card = Path(str(card))
    try:
        blob = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for pat in ("*.py", "kernels/*", "dev/*", "baselines/*")
            for p in card.glob(pat) if p.is_file()
        ).lower()
    except OSError:
        return ""
    if not blob:
        return ""
    miss = []
    for m in methods or []:
        mid = str((m or {}).get("id") or "").strip()
        if not mid:
            continue
        words = [w for w in _re.split(r"[._\-]+", mid.lower()) if len(w) >= 4]
        if words and not all(w in blob for w in words):
            miss.append(mid)
    if not miss:
        return ""
    return ("⚠ 注意：%s 在卡内源码里找不到词形痕迹 —— 若它们其实是模板占位"
            "（不是冠军的真实改动），就造不出「删掉它」的消融件；"
            "先核对 `methods:` 段再动手。"
            % "、".join("`%s`" % x for x in miss))


def ablate_state(card, tag) -> dict:
    """ablate 的下游：`<卡>/runs/ablate/*.jsonl` 里有没有**该冠军**的**可 claim** 归因。"""
    recs = _jsonl_records(card, "ablate")
    hits = [r for r in recs
            if str(r.get("champion") or r.get("tag") or "") == str(tag)]
    # ★ 死锁6 修复（2026-12-03）：**「没有归因」≠「归因完成」**。
    # `loop.py ablate` 在 all_missing 时（attribution 全 None）照样写 champion 字段，
    # 于是这里判 done=True → 直接跳 promote，把"没做归因"当成"做完了"。
    # 现在要求：命中记录里必须有 measurable_n > 0（真的测到了至少一项消融）。
    measurable = []
    for r in hits:
        n = r.get("measurable_n")
        if n is None:
            # 老记录没有这个字段：用 attribution 非空兜底
            att = r.get("attribution") or {}
            n = sum(1 for v in att.values() if isinstance(v, (int, float))) if isinstance(att, dict) else 0
        try:
            if int(n) > 0:
                measurable.append(r)
        except (TypeError, ValueError):
            continue
    # ★ 2026-12-04 修：**删掉"有记录但没冠军字段 ⇒ done"的兜底**。
    #
    # 这正是 `docs/judgment/JUDGMENT-TABLE.md` 行 11 明令禁止的「把没做归因当做完了」。
    #
    # ★ 2026-12-07 再修（FRAMEWORK-ABSORB）：**「测到数」≠「有可 claim 的归因」**。
    #
    # `measurable_n > 0` 只说明「账本里有消融件的 cand_ms」，不说明归因能进结论。
    # attempt-70 实测（op-silu-mul）：`runs/ablate` 有 7 条记录、`measurable_n=2`、
    # 但**每一项都 `claimable=False`**（`script_status=no_significant_attribution`：
    # 跨 measure_mode / baseline 漂移）⇒ 真正的归因是 0 条，`ablate_state` 却回
    # `done=True`。于是 next 认为归因做完了、直接往下走，而方法级状态永远停在
    # `unverified_methods` —— 「消融没反馈到决策」的第二因就在这里：
    # 引擎把「测了但不可 claim」读成了「归因完成」。
    #
    # 现在的判据分三层（都比 `measurable_n>0` 严，且都能指到记录字段）：
    #   claimable  —— 记录里至少一项 `claimable=True`（判据来自唯一的
    #                 scripts/tools/ablate.py，本函数不重算）
    #   老记录（无 claimable 字段）：退回 `measured_n`（新版编排写的可测计数）
    #                 或 `attribution_evidence` 是否存在，仍不认「全 None」
    claimable_docs = []
    for r in measurable:
        changes = [c for c in (r.get("changes") or []) if isinstance(c, dict)]
        if any(c.get("claimable") is True for c in changes):
            claimable_docs.append(r)
        elif not changes and (r.get("measured_n") or 0) > 0:
            # 老编排（engine/ablate.py 被删之前）写的是 measured_n + attribution_evidence
            if r.get("attribution_evidence") and r.get("script_status") == "ok":
                claimable_docs.append(r)
    done = bool(claimable_docs)
    n_blocked = len(measurable) - len(claimable_docs)
    if done:
        reason = "已有 %d 条可 claim 的消融归因" % len(claimable_docs)
    elif measurable:
        reason = ("runs/ablate 有 %d 条可测记录，但**没有一项可 claim**"
                  "（判据脚本拒绝：跨口径/baseline 漂移/不显著）—— 归因还没成立"
                  % n_blocked)
    elif hits:
        reason = "runs/ablate 有 %d 条记录但**没有一项真正测到**（all_missing）" % len(hits)
    elif recs:
        reason = "runs/ablate 有 %d 条记录，但没有冠军 %r 的" % (len(recs), tag)
    else:
        reason = "runs/ablate 为空"
    return {"done": done, "records": len(recs), "hits": len(hits),
            "measurable_n": len(measurable), "claimable_n": len(claimable_docs),
            "blocked_n": n_blocked, "reason": reason}


def isa_state(card, cand, rec) -> dict:
    """
    isa 的判据：候选/记录**声明了** isa_expect 才要求 ISA 证据（不猜）。
    """
    declared = rec.get("isa_expect") if isinstance(rec, dict) else None
    if not declared and isinstance(cand, dict):
        declared = cand.get("isa_expect")
    if not declared:
        return {"applicable": False, "done": True, "declared": None}
    _isa_dir = Path(card) / "runs" / "isa"
    done = _isa_dir.is_dir() and bool(list(_isa_dir.glob("*.json")))
    return {"applicable": True, "done": done, "declared": declared,
            "reason": "" if done else
                   "候选声明了 isa_expect=%r，但 runs/isa/ 没有证据" % (declared,)}


def paired_state(card, tag) -> dict:
    """paired 的下游：`<卡>/runs/paired/*.jsonl` 里有没有该候选的配对记录。"""
    recs = _jsonl_records(card, "paired")
    hits = [r for r in recs if str(r.get("candidate") or "") == str(tag)
            or str(r.get("candidate_variant") or "") == str(tag)]
    return {"done": bool(hits), "records": len(recs), "hits": len(hits)}


def claim_state(rec) -> tuple:
    """
        该记录 claim PASS 没有 → (bool, reasons)。
    """
    v = (rec or {}).get("claim")
    if isinstance(v, str):
        ok = v.strip().upper().startswith("PASS")
        return ok, ([] if ok else [v])
    if isinstance(v, dict):
        ok = str(v.get("verdict") or "").strip().upper() == "PASS"
        return ok, ([] if ok else [str(x) for x in (v.get("reasons") or [])])
    loop_mod = _load("loop")
    if loop_mod is None:
        return False, ["claim 判据（loop.claim_gate）加载失败"]
    try:
        ok, reasons = loop_mod.claim_gate(rec)
    except Exception as e:                                   # noqa: BLE001
        return False, ["claim 判据跑不起来：%s: %s" % (type(e).__name__, e)]
    return bool(ok), list(reasons)


def promotion_state(card, tag) -> dict:
    """
    promote 的下游：冠军是不是已经是当前基线。
    """
    cur = ((_load("card").load_candidates(card) or {}).get("defaults") or {}).get("base") \
        if _load("card") is not None else None
    hist = []
    try:
        import yaml as _y
        p = Path(card) / "baseline_history.yaml"
        if p.is_file():
            d = _y.safe_load(p.read_text(encoding="utf-8")) or []
            hist = d if isinstance(d, list) else []
    except Exception:                                        # noqa: BLE001
        hist = []
    last_to = ((hist[-1] or {}).get("to") or {}).get("variant") if hist else None
    if cur and str(cur) == str(tag):
        return {"done": True, "how": "candidates.yaml defaults.base", "base": cur}
    if last_to and str(last_to) == str(tag):
        return {"done": True, "how": "baseline_history.yaml 最后一条", "base": cur}
    bj = _read_json(Path(card) / "runs" / "loop" / "base.json")
    if bj and str(bj.get("base") or bj.get("source_tag") or "") == str(tag):
        return {"done": True, "how": "runs/loop/base.json", "base": cur}
    return {"done": False, "how": "", "base": cur, "n_history": len(hist)}


# ══════════════════════════════════════════════════════════════════
# 性能目标门（★ 2026-12-05 业主口径：跑赢基线不是交付判据）
# ══════════════════════════════════════════════════════════════════
#
# 目标 0.70。**收工判据只看「交付物在不在」，从没看过「性能够不够」**。


def perf_targets_state(card):
    """该卡的性能目标评估（`perf_targets.evaluate`）；不可用返回 None。"""
    pt = _load("perf_targets")
    if pt is None:
        return None
    try:
        return pt.evaluate(card)
    except Exception:                                        # noqa: BLE001
        return None


def _perf_gate(card) -> tuple:
    pt = _load("perf_targets")
    if pt is None:
        return False, "性能目标模块不可用（engine/perf_targets.py）—— 按原判据收工", {}
    try:
        blocked, why, ev = pt.gate(card)
    except Exception as e:                                   # noqa: BLE001
        return False, "性能目标评估失败（%s: %s）—— 按原判据收工" % (
            type(e).__name__, str(e)[:80]), {}
    return bool(blocked), str(why), (ev if isinstance(ev, dict) else {})


def _r4(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return round(float(x), 4)


def _pdump(ev) -> dict:
    if not ev:
        return {}
    return {"verdict": ev.get("verdict"), "m": ev.get("m"),
            "targets": {k: _r4(v) for k, v in (ev.get("targets") or {}).items()},
            "actual": {k: _r4(v) for k, v in (ev.get("actual") or {}).items()},
            "short": list(ev.get("short") or []),
            "unknown": list(ev.get("unknown") or [])}


def _perf_steps(card, ev) -> list:
    steps = []
    up = str((ev or {}).get("upgrade_path") or "").strip()
    if up:
        steps.append("① 按 roofline 的升级路径改**结构**（不是再调参）：%s" % up[:400])
    if (ev or {}).get("ceiling_tf") is not None:
        steps.append("② 当前结构上限 %s TF（%s）—— 结构不动就上不去；"
                     "换结构后必须重测，2 CTA/CU 档没有实测，不许线性外推"
                     % (_show_num((ev or {}).get("ceiling_tf")),
                        (ev or {}).get("ceiling_kind") or "ceiling"))
    try:
        om = _load("opt_matrix")
        rec = om.recommend_stage(card) if om is not None else {}
        acts = [a for a in (rec.get("actions") or []) if a.get("id")][:2]
        if acts:
            steps.append("③ 传统矩阵当前该做 %s：%s" % (
                rec.get("stage") or "?",
                "；".join("%s（%s）" % (a["id"], str(a.get("name") or ""))
                          for a in acts)))
    except Exception:                                        # noqa: BLE001
        pass
    steps.append("④ 在 candidates.yaml 加一条候选（写 `level`/`direction`/`means`），"
                 "再跑 `loop.py run <tag>` 拿新的引擎实测；改口径不算")
    return steps


def _perf_need(ev) -> list:
    out = []
    for x in ((ev or {}).get("unknown") or [])[:3]:
        out.append("补数据：%s（缺它这一项目标不可判定）" % x)
    return out
