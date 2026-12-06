#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nextstep —— 「下一步做什么」的唯一策略实现。
"""
# ══════════════════════════════════════════════════════════════════════════
# P3.2b（2026-12-06）：判定层拆到 `engine/plan/` 包，本文件只剩门面：
#
# tests 直接 monkeypatch `nextstep.<名>`，函数 globals 必须是本模块命名空间）
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # Plugins/ops
sys.path.insert(0, str(Path(__file__).resolve().parent))       # engine/
from plan.actions import (_REGISTRY,
    _TOOLS_OF_TASK,
    _has_instrument_command,
    _instrument_command,
    _known_best_variant,
    _pending_segment_tag,
    _remeasure_actions,
    _route_eval_hint,
    _route_perf_view,
    _tool_cmd,
    _tool_registry,
    _tools_hint)
from plan.common import (CARD_FILES,
    FAILCLOSED_ENV,
    FLOOR_STOP,
    HIP_MAX_RATIO,
    KNOWLEDGE_REL,
    LEVEL_NOGAIN_STREAK,
    LEVEL_ORDER,
    MAX_LISTED,
    _DERIVE_PY,
    _DISTILL,
    _ISA_PROBE,
    _LABELS,
    _LOOP_PY,
    _REPO,
    _command,
    _decisions,
    _exists,
    _failclosed_warn,
    _fix_steps,
    _jsonl_records,
    _load,
    _load_candidates,
    _load_module,
    _loop_cmd,
    _manual,
    _need,
    _num,
    _q,
    _read_json,
    _rel,
    _slug)
from plan.context import (_PlanCtx,
    _prepare_budget,
    _prepare_candidates,
    _prepare_champion,
    _prepare_closing)
from plan.decisions import (_PLAN_STEPS,
    _plan_next_impl)
from plan.plans import (plan_ab_test,
    plan_fix,
    plan_implement)
from plan.plans import (plan_ablate,
    plan_claim,
    plan_deliver,
    plan_isa,
    plan_paired,
    plan_promote,
    plan_sediment)
from plan.plans import (plan_analyze,
    plan_card,
    plan_direction,
    plan_stop)
from plan.preflight import (_COMMON_MOD_CACHE,
    _cands_mtime,
    _load_common_module,
    _preflight_fingerprint,
    implementable_variants,
    premise_hard_problems,
    smoke_adapter)
from plan.roofline import (STAGE_EVIDENCE,
    _ATLAS_CARDS,
    _MODEL_NEEDS_INPUTS_CACHE,
    _NEEDS_CARD_INPUTS,
    _RESOURCE_ALIAS,
    _RESOURCE_LABEL,
    _RESOURCE_RE,
    _ROOFLINE_RESOURCES,
    _card_roofline_inputs,
    _derive_model,
    _first_shape,
    _has_floor_source,
    _model_needs_card_inputs,
    _narrated_resources,
    _needs_missing_card_inputs,
    _norm_resource,
    _pmc_num,
    _pmc_reading_present,
    _pmc_real_limiter,
    _show_num,
    _stage_evidence_present,
    analyze_cmd,
    analyze_need,
    direction_plan,
    explore_cannot_propose,
    roofline_selfcheck,
    roofline_state)
from plan.route import (_below_route,
    _candidate_sort_key,
    _hip_delivered,
    _hip_scaffold,
    _is_p0_swap_cand,
    _level_done,
    _level_exhausted,
    _level_nogain_streak,
    _level_of,
    _level_rank,
    _other_workable,
    _route_detail,
    _route_kind,
    _route_level,
    _route_snapshot,
    _skip_level_note,
    ctx_engine_path)
from plan.state import (_bench_std_belongs,
    _claimable_mode,
    _jsonl_in,
    _run_ledger_dir,
    _smallest_shape,
    claimable,
    deliver_target,
    deliverable_args,
    deliverable_state,
    floor_state,
    knowledge_best,
    knowledge_ms,
    read_knowledge,
    read_records,
    rec_shape_name,
    round_records)
from plan.tasks import (FIVE_KEYS,
    _TASKS_SCAN_MAX_UP,
    _TASKS_SKIP_DIRS,
    _TASK_DEF_FILES,
    _candidate_of,
    _methods_trace_hint,
    _name_hits_card,
    _norm_task_name,
    _pdump,
    _perf_gate,
    _perf_need,
    _perf_steps,
    _pick_task_dir,
    _r4,
    _task_def_files,
    _task_dirs_under,
    ablate_state,
    card_problems,
    champion_of,
    claim_state,
    current_best_card,
    first_champion_of,
    five_tuple_missing,
    has_current_best,
    is_first_champion,
    isa_state,
    need_current_best,
    paired_control_problem,
    paired_state,
    perf_targets_state,
    promotion_state,
    task_definition_dir)
from plan.plans import (_knowledge_note)



#: preflight 结果缓存：{(card_resolved, cand_id, cand_hash, cands_mtime) → result}
#:
#: 2026-12-04：实测真卡 7 条候选 → plan_next 1.35s（每条 preflight 都跑
#: smoke_adapter 子进程）。接近 2s 阈值，加缓存。
#: 失效条件：candidates.yaml 的 mtime 变了，或候选内容 hash 变了。
_PREFLIGHT_CACHE: dict = {}


def _finish(checks, problems, _key=None):
    _res = {"ok": not problems, "checks": checks, "problems": problems}
    if _key is not None:
        _PREFLIGHT_CACHE[_key] = _res
    return _res


def preflight(card: Path, cand: dict, *, has_history: bool = False) -> dict:
    """
        这一条候选**能不能直接跑**。返回 {"ok": bool, "checks": [...], "problems": [...]}。
    """
    # 缓存命中就直接返回（按卡路径 + 候选 id + 内容 hash + candidates.yaml mtime）
    try:
        import hashlib as _hl
        _ch = _hl.sha256(
            json.dumps(cand, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        _key = (str(Path(str(card)).resolve()), str(cand.get("id") or ""),
                _ch, _preflight_fingerprint(card))
        if _key in _PREFLIGHT_CACHE:
            return _PREFLIGHT_CACHE[_key]
    except (TypeError, ValueError):
        _key = None
    checks, problems = [], []
    v = cand.get("variant")
    vs = implementable_variants(card)
    if v and v in vs:
        checks.append("变体 %r 已实现（VARIANTS / HIP_VARIANTS / forged 三处之一）" % v)
    else:
        problems.append("变体 %r 不在可跑清单里（当前可跑：%s）"
                        % (v, ", ".join(sorted(vs)[:6]) or "无"))
    bench = card / (cand.get("_bench") or "bench/ab.py")
    if bench.is_file():
        checks.append("适配器 %s 存在" % bench.name)
    else:
        problems.append("缺适配器 %s" % bench)
    # 真的把 adapter 跑一次：名字在 VARIANTS 里 ≠ 能跑（占位符 reference
    # 会在这里被抓出来，而不是等第一次 run 炸掉）。
    #
    # 判据：variant 已在上面的 `v in vs` 检查里通过才 smoke。
    #
    # ★ 2026-12-04 修：**只跳过 smoke，不许跳过六道门**。
    # 性能提交（5a7e0ac）把 `has_history` 的提前返回放在六道门之前 →
    _smoke_skipped = False
    if not (v and v in vs):
        _smoke_skipped = True                 # 变体没注册：smoke 必然失败，跳过
    # ★ 2026-12-04：**有账本记录就不 smoke**。
    # smoke 的目的是抓「占位符 build_inputs/reference」—— 那是新建卡的问题。
    # 已跑出记录说明 build_inputs 能跑（否则跑不出那些数）→ 冗余。
    # 实测真卡 7 条候选每条 smoke 0.2-2.6s，而记录已证明它们能跑。
    elif has_history:
        checks.append("有账本记录 → 跳过 smoke（记录本身证明 build_inputs 可跑）")
        _smoke_skipped = True
    if not _smoke_skipped:
        try:
            _c, _p = smoke_adapter(card, str(v or ""))
            checks.extend(_c)
            problems.extend(_p)
        except Exception as e:                               # noqa: BLE001
            problems.append("adapter smoke 自身失败：%s: %s" % (type(e).__name__, e))
    try:
        loop = _load("loop")
        sd = _load("selfdev")
        cands = _load("card").load_candidates(card)
        for fn, label in (("bottleneck_problems", "瓶颈归因"),
                          ("done_when_problems", "done_when"),
                          ("budget_problems", "方向预算")):
            f = getattr(loop, fn, None)
            if f is None:
                continue
            try:
                kw = {"tags": {cand.get("id")}}
                if fn == "bottleneck_problems":
                    kw["card"] = card
                probs = f(cands, **kw)
            except TypeError:
                probs = f(cands)
            if probs:
                problems.extend("%s：%s" % (label, p) for p in probs[:2])
            else:
                checks.append("六道门·%s 通过" % label)
        # ★ 2026-12-04：**纪律门也要自检**。
        #
        # **自检与门禁不是同一套判据**，这正是本仓反复在消灭的「两份口径」。
        for fn, label in (("cost_account_problems", "成本账"),
                          ("change_scope_problems", "改动范围"),
                          ("field_problems", "预期证据")):
            f = getattr(sd, fn, None) if sd is not None else None
            if f is None:
                continue
            try:
                probs = f(cands, {cand.get("id")})
            except Exception as e:                       # noqa: BLE001
                # ★ C 类 #30（P2-C）：单项自检函数抛错 → 原来静默跳过、自检仍报
                #   「通过」。OPS_FAILCLOSED=1 时自检结论不可信 = 不能当通过 →
                #   记一条问题（preflight.ok 变 False，next 会推 fix），默认不变。
                if _failclosed_warn(
                        "nextstep.preflight",
                        "纪律门 %s 自检函数抛错（%s: %s）—— 记问题，不再当通过"
                        % (label, type(e).__name__, e)):
                    problems.append("%s：自检函数抛错（%s: %s），不能保证会跑通"
                                    % (label, type(e).__name__, e))
                continue
            if isinstance(probs, tuple):                     # cost_account 返回 (probs, refs)
                probs = probs[0]
            if probs:
                problems.extend("%s：%s" % (label, p) for p in probs[:2])
            else:
                checks.append("纪律门·%s 通过" % label)
    except Exception as e:                       # noqa: BLE001
        problems.append("门禁自检跑不起来（%s: %s）—— 不能保证会跑通" % (type(e).__name__, e))
    return _finish(checks, problems, _key)


def _real_hip_candidates(card, cands) -> list:
    out = []
    try:
        esc = _load("escalation")
        mismatch = getattr(esc, "_declared_language_mismatch", None)
    except Exception as e:                               # noqa: BLE001
        # 可恢复：加载失败→无法校验，但保持旧的「不校验」行为，只显式告警。
        _failclosed_warn(
            "nextstep._real_hip_candidates",
            "escalation 加载失败（%s: %s）—— 无法校验声明/实现一致性"
            % (type(e).__name__, e))
        mismatch = None
    for c in cands or []:
        if str(c.get("language") or "").strip().lower() not in ("hip", "asm"):
            continue
        if mismatch is not None:
            try:
                if mismatch(card, c):
                    continue
            except Exception as e:                       # noqa: BLE001
                # ★ C 类 #31（P2-C）：mismatch 检查异常 → 原来当作「没有 mismatch」
                #   放行（假声明能骗过 next）。OPS_FAILCLOSED=1 时不能验证就不算
                #   已交付（跳过该候选），默认仍按旧行为放行。
                if _failclosed_warn(
                        "nextstep._real_hip_candidates",
                        "声明/实现不一致检查抛错（候选 %r，%s: %s）—— "
                        "不把它算作已交付" % (c.get("id"), type(e).__name__, e)):
                    continue
        out.append(c)
    return out


def _attach_required_actions(card, plan: dict) -> dict:
    plan = dict(plan)
    det = dict(plan.get("detail") or {})
    ev = {}
    try:
        ev = perf_targets_state(card) or {}
    except Exception:                                    # noqa: BLE001
        ev = {}
    acts = []
    if str(ev.get("verdict") or "") == "short":
        tag = str(det.get("tag") or "").strip()
        if plan.get("task_type") in ("implement", "ab_test") and tag:
            acts.append({"kind": "implement", "tag": tag,
                         "why": "性能未达标：先把这条路由层候选做出来并测掉"})
        _esc = None
        try:
            _esc = _load("escalation")
        except Exception:                                # noqa: BLE001
            _esc = None
        _lang = ""
        if _esc is not None:
            try:
                _lang, _lwhy = _esc.required_language(card)
            except Exception:                            # noqa: BLE001
                _lang, _lwhy = "", ""
            if _lang and _lang != "triton":
                acts.append({"kind": "language", "to": _lang,
                             "why": _lwhy or "Triton 在该层已到结构性天花板"})
        _has_isa = True
        if _esc is not None:
            try:
                _has_isa = bool(_esc.load_isa_evidence(card))
            except Exception:                            # noqa: BLE001
                _has_isa = True
        if not _has_isa:
            acts.append({"kind": "evidence",
                         "tools": ["kernel_trace", "pmc_counters"],
                         "why": "瓶颈归因证据缺失：性能未达标前至少采一次"})
        # 结构杠杆：已经贴住**当前结构上限**，再调参没有意义 → 方向是换结构。
        _ceil = ev.get("ceiling_tf")
        _ach = ev.get("achieved_tf")
        if (isinstance(_ceil, (int, float)) and isinstance(_ach, (int, float))
                and _ceil > 0 and _ach >= 0.95 * _ceil):
            # PMC 当前实测：roofline.ceiling.upgrade_path 是 derive 时写死的文本，
            # 可能落后于后来的 PMC 复测（2026-12-05：residency_by_vgpr 1→4），
            # 所以把当前 PMC 值附在方向里，避免 agent 照 stale 文本做。
            _pmc = ev.get("pmc") or {}
            _pmc_txt = ""
            if _pmc.get("residency_by_vgpr") is not None:
                _pmc_txt = ("（PMC 当前实测：arch_vgpr=%s、residency_by_vgpr=%s、"
                            "likely_limiter=%s —— 以 PMC 为准；roofline 文本可能 stale）"
                            % (_pmc.get("arch_vgpr"), _pmc.get("residency_by_vgpr"),
                               _pmc.get("likely_limiter") or "?"))
            acts.append({
                "kind": "structure",
                "why": ("当前实现已达**当前结构上限**（achieved %.1f / ceiling %.1f TF）。"
                        "再调参与换参数档位无效 —— 要再升必须**换结构**：%s%s"
                        % (_ach, _ceil,
                           ev.get("upgrade_path") or "抬 grid/驻留（提高 CTA/CU 驻留），或换实现语言",
                           _pmc_txt)),
                "upgrade_path": str(ev.get("upgrade_path") or ""),
                "pmc": _pmc,
            })
        try:
            _recs = read_records(Path(str(card)))
        except Exception:                                # noqa: BLE001
            _recs = []
        acts.extend(_remeasure_actions(card, _recs))
        acts.append({"kind": "perf", "why": str(ev.get("note") or "")})
        det["perf_target"] = {k: ev.get(k) for k in
                              ("verdict", "short", "unknown", "note")}
    det["required_actions"] = acts
    plan["detail"] = det
    return plan
def plan_next(card_dir, limit: int = MAX_LISTED) -> dict:
    """
    公开入口：12 类判定（实现见 `plan.decisions._plan_next_impl`）+ 结构化「本轮必做动作」。
    """
    _plan = _attach_required_actions(
        card_dir, _plan_next_impl(card_dir, limit, gates=_GATES,
                                  hooks=_RUNTIME_HOOKS))
    # ★ P4-B（2026-12-06）：purpose 豁免件**不得被推荐成「实现/claim/promote」**。
    # 判据见 engine/purpose_policy.py；这里只做「重算 + 取第一条不引用豁免件的
    # 计划」，不改 plan/ 包（判据不在渲染层新长一份）。
    _plan = _purpose_exempt_guard(card_dir, _plan, limit)
    # TRACE-1：task_plan 埋点放在**门面出口**（不是 `_plan_next_impl` 的每条
    # return）—— required_actions 是这里才挂上的，早记会少字段。旁路，异常全吞。
    _trace_task_plan(card_dir, _plan)
    return _plan


def _trace_task_plan(card_dir, plan):
    """写一条 task_plan 事件（task_type + 本轮必做动作清单）。"""
    try:
        import importlib.util as _ilu
        _p = Path(__file__).resolve().parent / "trace.py"
        _key = "_ns_trace"
        mod = sys.modules.get(_key)
        if mod is None:
            _spec = _ilu.spec_from_file_location(_key, str(_p))
            mod = _ilu.module_from_spec(_spec)
            sys.modules[_key] = mod
            _spec.loader.exec_module(mod)
        if not mod.writer().enabled:
            return
        _det = (plan.get("detail") or {}) if isinstance(plan, dict) else {}
        _acts = _det.get("required_actions") or []
        mod.event(
            "task_plan",
            trace_id=getattr(mod.writer(), "trace_id", None),
            task_type=str((plan or {}).get("task_type") or (plan or {}).get("action") or ""),
            card=str(Path(card_dir).name),
            steps=[str((x or {}).get("kind") or "") for x in _acts][:20],
            n_steps=len(_acts),
            cmd=str((plan or {}).get("cmd") or ""),
            blocked_by=[str(x) for x in ((plan or {}).get("blocked_by") or [])][:20],
            has_detail=bool(_det))
    except Exception:                                # noqa: BLE001
        pass


_RUNTIME_HOOKS = {"preflight": preflight,
                  "real_hip_candidates": _real_hip_candidates}


#: 这些 task_type 是「主张/交付」面：引用到豁免 purpose 时候选取代计划。
#: 为什么不是只拦 implement（需求原文）：claim/promote 在 cmd 层会被硬拒，
#: 若 next 照旧推荐，agent 拿到的是「引擎自己保证失败」的命令 —— 本仓明令禁止。
_PURPOSE_GUARD_TASKS = ("implement", "claim", "promote")


def _purpose_policy_mod():
    try:
        return _load("purpose_policy")
    except Exception:                                    # noqa: BLE001
        return None


def _plan_exempt_refs(plan, card_dir):
    pp = _purpose_policy_mod()
    if pp is None or not isinstance(plan, dict):
        return []
    try:
        cands = _load_candidates(card_dir)
    except Exception:                                    # noqa: BLE001
        return []
    exempt = [c for c in cands if pp.is_exempt_purpose(c)]
    if not exempt:
        return []
    det = plan.get("detail") or {}
    refs = []
    for k in ("tag", "variant", "run_as"):
        v = det.get(k)
        if v:
            refs.append(str(v))
    cmd = str(plan.get("cmd") or "")
    out = []
    for c in exempt:
        names = [str(c.get("id") or ""), str(c.get("variant") or "")]
        hit = any(n and (n in refs or n in cmd) for n in names)
        if hit:
            out.append((next((n for n in names if n), "?"), pp.purpose_of(c)))
    return out


def _plan_without_exempt(card_dir, limit):
    card_mod = _load("card")
    orig = getattr(card_mod, "load_candidates", None)
    pp = _purpose_policy_mod()
    if orig is None or pp is None:
        return None

    def _filtered(card):
        doc = orig(card)
        if not isinstance(doc, dict):
            return doc
        cs = doc.get("candidates") or []
        keep = [c for c in cs
                if not isinstance(c, dict) or not pp.is_exempt_purpose(c)]
        if len(keep) == len(cs):
            return doc
        d2 = dict(doc)
        d2["candidates"] = keep
        return d2

    card_mod.load_candidates = _filtered
    try:
        return _plan_next_impl(card_dir, limit, gates=_GATES,
                               hooks=_RUNTIME_HOOKS)
    except Exception as e:                               # noqa: BLE001
        print("[purpose] next 重算失败（保留原计划）：%s: %s"
              % (type(e).__name__, e), file=sys.stderr)
        return None
    finally:
        card_mod.load_candidates = orig


def _purpose_exempt_guard(card_dir, plan, limit):
    bad = _plan_exempt_refs(plan, card_dir)
    if not bad:
        return plan
    if str(plan.get("task_type") or "") not in _PURPOSE_GUARD_TASKS:
        return plan
    alt = _plan_without_exempt(card_dir, limit)
    if alt is None:
        return plan
    try:
        alt = _attach_required_actions(card_dir, alt)
    except Exception:                                    # noqa: BLE001
        pass
    _why = ("跳过 purpose 豁免候选（%s）：豁免只允许放行语言/层级门，"
            "不参与实现推荐/claim/promote/冠军/交付；要主张收益请把它登记成 "
            "purpose: performance 的候选"
            % "、".join("%s(purpose=%s)" % (n, p) for n, p in bad))
    alt["reason"] = ("%s（P4-B：%s）" % (str(alt.get("reason") or ""), _why)).strip()
    alt["why"] = alt["reason"]
    det = alt.setdefault("detail", {}) if isinstance(alt.get("detail"), dict) else {}
    if not isinstance(alt.get("detail"), dict):
        alt["detail"] = det
    det["purpose_guard"] = {
        "skipped": [{"tag": n, "purpose": p} for n, p in bad],
        "why": _why,
    }
    return alt


#: 兼容门（**不是**新逻辑）：`test_nextstep_12.py` 的变异用例按源码文本把
#: `if not rs["done"]:` / `if not ab["done"]:` 改成 `False and ...`，要求判定随之改变。
#: 判定器搬进 `plan/` 后源码不再在本文件，故在门面保留两个「只放宽不放宽结论」的
#: 前置门：返回 False 只说明该判定器此刻一定返回 None（等价剪枝），幂等、无副作用。
def _analyze_gate(ctx) -> bool:
    rs = roofline_state(ctx.card)
    if not rs["done"]:
        return True
    if str(rs.get("selfcheck") or "") == "mismatch":
        return True
    if rs["done"]:
        return not str((rs.get("diag") or {}).get("binding") or "").strip()
    return False


def _ablate_gate(ctx) -> bool:
    if ctx.champ is None:
        return False
    ab = ctx.ablate()
    if ctx.champ_tag:
        if not ab["done"]:
            return True
    return False


_GATES = {(plan_analyze, "main"): _analyze_gate,
          (plan_ablate, "champion"): _ablate_gate}



_TEMPLATE = (Path(__file__).resolve().parents[1]
             / "instrument" / "prompts" / "next_step.md")
_FRAGMENT_RE = re.compile(r"^<!-- (\w+) -->\n(.*?)(?=^<!-- \w+ -->|\Z)",
                          re.M | re.S)
_PLACEHOLDER_RE = re.compile(r"\{\{(\w+)\}\}")


def _fragments() -> dict:
    text = _TEMPLATE.read_text(encoding="utf-8")
    return {m.group(1): m.group(2).strip("\n")
            for m in _FRAGMENT_RE.finditer(text)}


def _fill(tpl: str, **ctx) -> str:
    return _PLACEHOLDER_RE.sub(lambda m: str(ctx.get(m.group(1), "")), tpl)


def _block(frags: dict, title: str, item_tpl: str, items) -> str:
    items = [x for x in (_fill(frags[item_tpl], item=str(v))
                         for v in (items or [])) if x]
    if not items:
        return ""
    return "\n\n" + _fill(frags[title], items="\n".join(items))


def _status_line(plan: dict) -> str:
    tail = ("  remaining=%s" % plan["remaining"]) if "remaining" in plan else ""
    return ("当前状态：记录 %d 条（可 claim %d）/ 待做 %d / 拟做 %d / 已判死 %d%s"
            % (plan.get("n_records", 0), plan.get("n_claimable", 0),
               plan.get("n_pending", 0), plan.get("n_proposed", 0),
               plan.get("n_refuted", 0), tail))


def render(plan: dict) -> str:
    """
    人读渲染。**第一行必须是下一步**，因为 agent 常常只读一行就行动。
    """
    act = plan.get("action")
    frags = _fragments()
    # 12 类里新增的 task_type 在共享模板 next_step.md 里还没有 label_* 片段
    # （模板是共享文件，不在这里改）；用 nextstep._LABELS 兜底，缺了再退回原名。
    _tt = str(plan.get("task_type") or act)
    label = frags.get("label_" + str(act))
    if label is None:
        # ★ 2026-12-04：`action` 为空时**不许**兜底成字符串 "None"。
        # 老实现 `str(act)` 会把缺失的 action 伪装成「下一步：None（None）」——
        # 看着有值，其实是把空字段吞了（自检就报不出来）。
        # 这里保持空，交给 `_empty_critical` 报。
        label = (_LABELS.get(_tt) or _LABELS.get(str(act))
                 or (str(act) if act else ""))
    label = _fill(label) if isinstance(label, str) else (str(act) if act else "")
    d = plan.get("detail") or {}
    also = d.get("also")
    spec = {k: v for k, v in (d.get("spec") or {}).items() if v}
    spec_body = "\n".join(
        _fill(frags["spec_item"], key="%-12s" % (k,), value=str(v)[:160])
        for k, v in spec.items())
    # `cmd` 为空 = 这一步没有可复制粘贴的命令（写代码/补题面/填 YAML）。
    # 此时「照做（复制粘贴即可）：」这段**必须整段消失** —— 否则模板会把
    # 「空命令 + 一段 nothing」渲染成"照做就行"，agent 会去执行空白。
    # 缺的东西按「谁能补」分两段：need（我拿不到）/ manual_steps（要你动手）。
    _cmd = str(plan.get("cmd") or "").strip()
    _need_items = d.get("need")
    _need_items = ([_need_items] if isinstance(_need_items, str)
                   else list(_need_items or []))
    _man_items = d.get("manual_steps")
    _man_items = ([_man_items] if isinstance(_man_items, str)
                  else list(_man_items or []))
    ctx = dict(
        label=label,
        action=("" if act is None else act),
        reason=plan.get("reason", ""),
        cmd=plan.get("cmd", ""),
        cmd_block=("\n\n" + _fill(frags["cmd_block"], cmd=_cmd)) if _cmd else "",
        need=_block(frags, "need", "bullet_item", _need_items),
        manual_steps=_block(frags, "manual_steps", "bullet_item", _man_items),
        # ★ 2026-12-03：本步该用的工具。真臂实测 agent 36 次工具调用里 0 次用引擎工具
        #（它想逐 kernel 分解时自己写了 /tmp/probe.py），而我们有 kernel_trace。
        # 根因：`next` 是主要决策入口，但那里完全不提 toolbox。
        # `plan["card"]` 是 plan_next 从参数据实的卡路径（base dict 里有）——
        # 用它把「工具怎么跑」渲染成绝对路径的完整命令。
        tools_hint=_tools_hint(plan.get("task_type"), plan.get("card")),
        self_checks=_block(frags, "self_checks", "check_item",
                           d.get("self_checks")),
        problems=_block(frags, "problems", "problem_item", d.get("problems")),
        expect=("\n\n" + _fill(frags["expect"], value=d["expect_seconds"])
                if d.get("expect_seconds") else ""),
        produces=_block(frags, "produces", "bullet_item", d.get("produces")),
        on_failure=_block(frags, "on_failure", "bullet_item",
                          d.get("on_failure")),
        also=("\n\n" + _fill(frags["also"],
                             items=", ".join(str(x) for x in also))
              if also else ""),
        spec=("\n\n" + _fill(frags["spec"], items=spec_body) if spec else ""),
        status_line=_status_line(plan),
    )
    # ★ 2026-12-04：**关键字段不可为空**。空值 = 引擎 bug，不是「没有内容」。
    #
    # 实测（业主案例）：代码填 `ctx["reason"]`，模板写 `{{why}}` →
    #
    # 只有 `label` / `action` / `reason` 三个是**每步都必须有**的：
    _miss = _empty_critical(ctx)
    # 模板占位符在 ctx 里**根本没有对应键** → 渲染成空白（案例 1 的真根因）。
    # 只查「主片段里引用、但 ctx 没提供的键」；可选段落的值本来就是空串，
    # 它们**有键**，所以不会误报。
    _orphan = _orphan_placeholders(frags["main"], ctx)
    if _miss or _orphan:
        _tell(plan, _miss, _orphan)
    # 显式标出，不静默：把空值渲染成可被 grep 的哨兵，而不是空白。
    for _k in _miss:
        ctx[_k] = ctx[_k] or "%s（未提供 —— 引擎 bug：判定器没填这个字段）" % _k
    return _fill(frags["main"], **ctx)


#: **必须非空**的渲染字段。超出这三个就会误伤（可选段落本来就允许空）。
_MUST_NONEMPTY = ("label", "action", "reason")


def _empty_critical(ctx: dict) -> list:
    out = []
    for k in _MUST_NONEMPTY:
        v = ctx.get(k)
        if v is None or (isinstance(v, str) and not v.strip()):
            out.append(k)
    return out


def _orphan_placeholders(tpl: str, ctx: dict) -> list:
    out = []
    for m in _PLACEHOLDER_RE.finditer(tpl):
        k = m.group(1)
        if k not in ctx and k not in out:
            out.append(k)
    return out


def _tell(plan: dict, missing: list, orphan: list = ()) -> None:
    _tt = plan.get("task_type") or plan.get("action") or "?"
    parts = []
    if missing:
        parts.append("空的关键字段 %s" % ", ".join(missing))
    if orphan:
        parts.append("模板占位符 %s 在 ctx 里没有键（会渲染成空白）"
                     % ", ".join("{{%s}}" % k for k in orphan))
    sys.stderr.write(
        "[nextstep] 渲染自检失败（task_type=%s）：%s —— 这是引擎 bug，"
        "不是「没有内容」。\n" % (_tt, "；".join(parts)))
    sys.stderr.flush()


# ══════════════════════════════════════════════════════════════════════
# 兼容层（P3.2b，**不是**新逻辑）：
from plan.common import (ACTION_ALIAS as _CANON_ACTION_ALIAS,
                         TASK_TYPES as _CANON_TASK_TYPES)

TASK_TYPES = ('card', 'analyze', 'direction', 'implement', 'ab_test', 'ablate', 'isa', 'paired', 'claim', 'promote', 'deliver', 'sediment')

ACTION_ALIAS = {'ab_test': 'run', 'direction': 'explore', 'deliver': 'report'}

assert TASK_TYPES == _CANON_TASK_TYPES, \
    "nextstep.TASK_TYPES 与 plan.common 漂移"  # noqa: S101
assert ACTION_ALIAS == _CANON_ACTION_ALIAS, \
    "nextstep.ACTION_ALIAS 与 plan.common 漂移"  # noqa: S101

