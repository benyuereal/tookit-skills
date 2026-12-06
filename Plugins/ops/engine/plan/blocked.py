# -*- coding: utf-8 -*-
"""
阻塞可解释（P4-C）：`next --json` / `status --json` 的 `blocked` 结构。

**分层**（CODE-GOV 2026-12-07）：

  · 判据（什么时候命中哪个 rule_id）—— 在本文件与产出方；
  · 文案（threshold / how_to_satisfy / retry_hint）—— 在
    `playbooks/blocked_rules.yaml`（B 类渲染文案，改文案不用动 .py）；
  · 人读排版（每条 3–4 行、缩进、可选行）—— 在
    `prompts/renders/blocked_item.md`（模板里 `{{?key}}` 决定这一行出不出）。

本文件只留：字段契约（FIELDS）、rule_id 归类、以及「把结构化阻塞渲染成人读行」。
"""
from __future__ import annotations

import sys
from pathlib import Path

SCHEMA = 1

#: 五字段（顺序即 JSON 里的顺序，快照测试按这个顺序比）。
FIELDS = ("rule_id", "threshold", "current", "how_to_satisfy", "retry_hint")


def _playbooks():
    """加载 `Plugins/ops/playbooks`（渲染表唯一读取器）。

    为什么不用 `from playbooks import ...`：本文件会被 `hooks/ops_gate.py` 与
    若干测试**按路径** spec_from_file_location 加载，那时 `Plugins/ops` 未必在
    sys.path 上。这里自己补路径 + 按名缓存，与 engine 其它模块同一套路。
    加载失败**不吞**：渲染表缺失就是部署坏了，早炸比输出空文案好。
    """
    ops = Path(__file__).resolve().parents[2]
    if str(ops) not in sys.path:
        sys.path.insert(0, str(ops))
    import playbooks as _pb                    # noqa: PLC0415 - 惰性，见 docstring
    return _pb


_PB = _playbooks()

#: 阻塞文案表（B 类：渲染文案，不是判据）。逐字节等同旧字面量，见
#: `playbooks/blocked_rules.yaml` 的 sha256 注释与 `tests/test_render_templates.py`。
_RULE_TEXT = _PB.table("blocked_rules")

#: 通用兜底：未知 rule_id 时也不许输出空话。
_GENERIC = dict(_RULE_TEXT["generic"])

#: 规则目录。每条只放**与代码同源**的判据与满足方式（真臂里出现过的门）。
#: 文案从 `playbooks/blocked_rules.yaml` 取；判据（谁产出该 rule_id）仍在代码里。
RULES = dict(_RULE_TEXT["rules"])


def _clean(value, limit=280):
    if value is None:
        return ""
    text = str(value).replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def entry(rule_id, current="", *, threshold=None, how_to_satisfy=None,
          retry_hint=None):
    """造一条阻塞（五字段，键序固定 = FIELDS）。"""
    rid = str(rule_id or "").strip() or "task.upstream_missing"
    spec = dict(_GENERIC)
    spec.update(RULES.get(rid) or {})
    out = {
        "rule_id": rid,
        "threshold": _clean(threshold if threshold is not None
                            else spec.get("threshold"), 400),
        "current": _clean(current, 400),
        "how_to_satisfy": _clean(how_to_satisfy if how_to_satisfy is not None
                                 else spec.get("how_to_satisfy"), 400),
        "retry_hint": _clean(retry_hint if retry_hint is not None
                             else spec.get("retry_hint"), 400),
    }
    return out


#: 文本 → rule_id 的归类表（按顺序匹配，先具体后泛化）。
#: 只用于把既有的 `blocked_by` 中文文案归档；精确 rule_id 由产出方显式给。
_PATTERNS = (
    ("task.spec_missing", ("题面缺失", "缺题面", "definition.json", "workload.jsonl")),
    ("analyze.roofline_mismatch", ("roofline 自相矛盾", "自相矛盾", "selfcheck=mismatch")),
    ("analyze.binding_missing", ("没有 binding", "binding 缺失", "没有可用的 binding")),
    ("analyze.derive_unavailable", ("derive 命令", "analyze_cmd 为空")),
    ("analyze.inputs_missing", ("shapes.yaml", "roofline.json", "分析层")),
    ("direction.no_proposal", ("出不了题", "explore 现在必然")),
    ("isa.target_missing", ("isa_target", "isa_kernel", "反汇编对象")),
    ("paired.control_missing", ("对照组", "paired 的命令必然失败")),
    ("ablate.debt", ("消融", "methods 不", "归因欠")),
    ("promote.deadlock", ("promote",)),
    ("champ.weak_baseline", ("冠军链", "弱基线", "WEAK_BASELINE", "赢过")),
    ("gate.language.diagnostic_optin", ("diagnostic_only", "--diagnostic", "诊断通道")),
    ("gate.direction_reopen", ("direction-reopen", "方向重开", "重开方向")),
    ("gate.language", ("语言门", "force_language", "换语言")),
    ("gate.direction_sealed", ("方向已封", "已封方向", "方向预算")),
    ("perf.target_not_met", ("性能目标", "达成率", "70%", "不许收工")),
    ("gate.perf_evidence", ("性能证据", "缺**必需的性能证据**", "PMC", "ISA")),
    ("gate.isa_expect", ("ISA 对账", "isa_expect")),
    ("gpu.busy", ("GPU 窗口", "窗口被占", "gpu.busy", "没有干净卡")),
    ("budget.exhausted", ("预算", "到点")),
)


def classify(text, task_type=""):
    """把一条中文阻塞文案归类成 rule_id（匹配不到 → `task.upstream_missing`）。"""
    low = str(text or "")
    for rid, keys in _PATTERNS:
        for k in keys:
            if k.lower() in low.lower():
                return rid
    if str(task_type or "") in ("card", "analyze", "direction", "isa", "paired"):
        return "task.upstream_missing"
    return "task.upstream_missing"


def from_blocked_by(items, task_type=""):
    """`plan["blocked_by"]`（中文串列表）→ 结构化阻塞列表。"""
    out = []
    for raw in items or []:
        if isinstance(raw, dict):
            out.append(entry(raw.get("rule_id"), raw.get("current", ""),
                             threshold=raw.get("threshold"),
                             how_to_satisfy=raw.get("how_to_satisfy"),
                             retry_hint=raw.get("retry_hint")))
            continue
        text = str(raw or "").strip()
        if not text:
            continue
        rid = classify(text, task_type)
        extra = {}
        if rid == "perf.target_not_met":
            extra["current"] = text
        out.append(entry(rid, current=text, **extra))
    return out


def _detail_entries(detail, task_type="", card=None):
    """`detail` 里的兼容字段（ablate/promote/champ blocked_by / perf_gate / language）。

    `card`（可选）：语言门的 `how_to_satisfy` 要按**卡状态**给可执行出路
    （FIX16 三段/诊断/重开）。不传则退回本模块的静态文案 —— 行为不退化，
    但不会按卡算出路。
    """
    det = detail if isinstance(detail, dict) else {}
    out = []
    for key, rid in (("ablate_blocked_by", "ablate.debt"),
                     ("promote_blocked_by", "promote.deadlock"),
                     ("champ_blocked_by", "champ.weak_baseline")):
        txt = str(det.get(key) or "").strip()
        if txt:
            out.append(entry(rid, current=txt))
    if det.get("perf_gate") is not None or det.get("perf_gap"):
        _pt = det.get("perf_targets") or {}
        _targets = _pt.get("targets") or {}
        _actual = _pt.get("actual") or {}
        _tgt = _targets.get("achieved_ratio")
        _act = _actual.get("achieved_ratio")
        threshold = None
        current = str(det.get("perf_gap") or "性能目标未达标")
        if isinstance(_tgt, (int, float)):
            threshold = "achieved_ratio >= %.1f%%（perf_targets 口径）" % (_tgt * 100)
        if isinstance(_act, (int, float)):
            current = "achieved_ratio=%.1f%%（%s）" % (
                _act * 100, _pt.get("verdict") or "short")
        out.append(entry("perf.target_not_met", current=current,
                         threshold=threshold))
    _probs = [str(x) for x in (det.get("problems") or []) if str(x).strip()]
    for _p in _probs[:3]:
        _rid = ("gate.preflight" if not any(
            k in _p for k in ("前提", "cost_account", "硬结论")) else "gate.premise")
        out.append(entry(_rid, current=_p))
    for _pr in (det.get("premise_rejected") or [])[:3]:
        if isinstance(_pr, dict):
            out.append(entry("gate.premise",
                             current="候选 %s：%s" % (
                                 _pr.get("id") or "?",
                                 "；".join(str(x) for x in (_pr.get("problems") or [])[:2]))))
    lang = str(det.get("language") or "").strip()
    if lang:
        # ★ FIX16（attempt-68 死锁）：`how_to_satisfy` 必须是**可执行出路**，
        #   不是「去声明 language」。出口判据在 engine/deadlock.py（唯一实现），
        #   这里只把结构化出口渲染成五字段（next/status/run 三处同一份）。
        _how = _language_how_to_satisfy(card, lang)
        # ★ FIX16：**不新增 blocked 条目** —— 出口折叠进既有 `gate.language` 一条。
        #   为什么（FIX15 首屏行数上限实测）：status 首屏硬上限 60 行，多一条
        #   blocked（4 行渲染）会把一条方向预算 caveat 挤出首屏 —— agent 反而
        #   少看到一条真实约束。出口信息全在 how_to_satisfy/retry_hint 里，
        #   折叠后信息不丢、首屏不变长。
        out.append(entry(
            "gate.language",
            current="要求实现语言 %s；队列里需声明 language: %s 的可实现候选"
                    % (lang, lang),
            how_to_satisfy=_how.get("how_to_satisfy"),
            retry_hint=_how.get("retry_hint"),
            threshold=_how.get("threshold")))
    return out


def _language_how_to_satisfy(card, lang) -> dict:
    """语言门的结构化出路（FIX16）。deadlock 缺失时退回本模块的静态文案。

    返回 `{how_to_satisfy, retry_hint, threshold, branch, diagnostic}`。
    `diagnostic` 只在出口分支为「诊断」时给（把 rule_id + CLI 一起暴露）。
    """
    spec = dict(RULES.get("gate.language") or {})
    out = {"how_to_satisfy": spec.get("how_to_satisfy"),
           "retry_hint": spec.get("retry_hint"),
           "threshold": spec.get("threshold"), "branch": "",
           "diagnostic": None}
    try:
        import importlib.util as _ilu
        import sys as _sys
        _key = "_ops_engine_deadlock"
        _m = _sys.modules.get(_key)
        if _m is None:
            _p = Path(__file__).resolve().parents[1] / "deadlock.py"
            if not _p.is_file():
                return out
            _spec = _ilu.spec_from_file_location(_key, str(_p))
            _m = _ilu.module_from_spec(_spec)
            _sys.modules[_key] = _m
            _spec.loader.exec_module(_m)
        _exit = _m.language_exit(card, "")
    except Exception:                                    # noqa: BLE001
        return out                                 # 判据缺失 → 旧文案（不退化）
    if not _exit:
        return out
    out["branch"] = str(_exit.get("branch") or "")
    # ★ FIX16：**只在真死锁时换掉静态文案**。
    #   - `diagnostic`：HIP 方向全封（attempt-68 的卡态）→ 必须给三选一，旧文案
    #     「去声明 language: hip」在这里是一条死路（HIP 路已经全封了）。
    #   - `segment`：还有可跑的 HIP 分段 → 点名它比「去声明 language」具体得多。
    #   - `swap_library`：HIP 侧还有 open 方向、只是本卡没登记 hip 候选 →
    #     旧文案（实现成 hip 并声明 language）**就是正确答案**，不改。
    #   这样做同时守住 FIX15 的首屏行数上限：没有死锁的卡输出逐字节不变。
    if out["branch"] not in ("diagnostic", "segment"):
        return out
    out["how_to_satisfy"] = _exit.get("how_to_satisfy") or out["how_to_satisfy"]
    out["retry_hint"] = _exit.get("retry_hint") or out["retry_hint"]
    if out["branch"] == "diagnostic":
        opts = (_exit.get("options") or {}).get("diagnostic") or {}
        out["diagnostic"] = {
            "rule_id": _exit.get("rule_id") or "gate.language.diagnostic_optin",
            "current": ("HIP 方向全 exhausted（%s）—— 非 HIP 候选只能走诊断通道"
                        % "/".join(str(d.get("id"))
                                   for d in (_exit.get("hip_directions") or [])[:4])),
            "how_to_satisfy": ("候选写 `purpose: calibration` + `diagnostic_only: true` "
                               "→ `%s`。只产诊断数：不进 claim/bench_std/best，"
                               "不消耗方向 refute" % (opts.get("cli") or "run <tag> --diagnostic")),
            "retry_hint": ("要交付就换成正常的 HIP/新机制候选；诊断数字只能标 [diag]，"
                           "不能当收益主张"),
        }
        # 未试但方向已封的分段：单独一条阻塞（它要先重开方向）
        for _seg in (_exit.get("blocked_segments") or [])[:2]:
            out.setdefault("blocked_segment", []).append({
                "direction": _seg.get("direction"),
                "tag": _seg.get("tag"),
            })
    return out


def merge(*groups):
    """
    合并多组阻塞并去重（**按 rule_id**），保持出现顺序。
    """
    out = []
    index = {}
    for group in groups:
        for item in group or []:
            if not isinstance(item, dict) or not item.get("rule_id"):
                continue
            rid = str(item["rule_id"])
            cur = str(item.get("current") or "")
            if rid in index:
                old = out[index[rid]]
                if len(cur) > len(str(old.get("current") or "")):
                    old["current"] = cur
                continue
            index[rid] = len(out)
            out.append({k: item.get(k, "") for k in FIELDS})
    return out


def language_exit_detail(card) -> dict:
    """FIX16：给 `plan["detail"]["language_exit"]` 用的结构化出口（幂等、纯读）。

    只在**强制语言生效**时非空（卡没有 force_language / 没有 hip 候选 → 空 dict）：
    否则每张卡都会挂一段与它无关的「三条出路」，agent 会以为处处是死锁。
    """
    try:
        from pathlib import Path as _P
        import importlib.util as _ilu
        import sys as _sys
        _key = "_ops_engine_deadlock"
        _m = _sys.modules.get(_key)
        if _m is None:
            _p = _P(__file__).resolve().parents[1] / "deadlock.py"
            if not _p.is_file():
                return {}
            _spec = _ilu.spec_from_file_location(_key, str(_p))
            _m = _ilu.module_from_spec(_spec)
            _sys.modules[_key] = _m
            _spec.loader.exec_module(_m)
        _exit = _m.language_exit(card, "")
    except Exception:                                    # noqa: BLE001
        return {}
    if not _exit:
        return {}
    # 不是死锁场景 ⇒ 不挂：否则每张强制语言卡都多一段与它无关的「三条出路」，
    # agent 会以为处处是死锁，且 FIX15 的首屏/JSON 体积都被无谓放大。
    if not _exit.get("hip_directions"):
        return {}
    if str(_exit.get("branch") or "") not in ("diagnostic", "segment"):
        return {}
    return {
        "branch": _exit.get("branch"),
        "rule_id": _exit.get("rule_id"),
        "how_to_satisfy": _exit.get("how_to_satisfy"),
        "retry_hint": _exit.get("retry_hint"),
        "hip_exhausted": _exit.get("hip_exhausted"),
        "hip_directions": [
            {"id": d.get("id"), "exhausted": d.get("exhausted"),
             "refutes": d.get("refutes"), "status": d.get("status")}
            for d in (_exit.get("hip_directions") or [])],
        "untried_segments": [s.get("tag") for s in (_exit.get("untried_segments") or [])],
        "blocked_segments": [
            {"tag": s.get("tag"), "direction": s.get("direction")}
            for s in (_exit.get("blocked_segments") or [])],
        "diagnostic_cli": (((_exit.get("options") or {}).get("diagnostic") or {})
                           .get("cli")),
        "reopen_cli": (((_exit.get("options") or {}).get("reopen") or {}).get("cli")),
        "segment_cli": (((_exit.get("options") or {}).get("segment") or {})
                        .get("tag")),
    }


def attach(plan, card=None):
    """给 plan 挂 `blocked`（幂等；返回同一个 dict）。

    `card`（可选，FIX16）：语言门出口要按卡状态算（三段/诊断/重开）。
    `next --json` / `status --json` 都从 `plan["card"]` 拿得到卡，调用方
    不传也能工作（只是语言门文案退回静态版）。
    """
    if not isinstance(plan, dict):
        return plan
    task_type = str(plan.get("task_type") or plan.get("action") or "")
    detail = plan.get("detail") or {}
    if card is None:
        card = plan.get("card") or detail.get("card")
    items = merge(plan.get("blocked"),
                  from_blocked_by(plan.get("blocked_by"), task_type),
                  _detail_entries(detail, task_type, card))
    plan["blocked"] = items
    return plan


def render_lines(items, limit=4, indent="  "):
    """
        人读渲染：每条 3–4 行（[rule_id] 满足方式 / 阈值 / 当前 / 重试）。

        排版在 `prompts/renders/blocked_item.md`：可选行由模板里的 `{{?key}}`
        控制存在性，代码只提供值。旧实现是 3 个 `if item.get(k):` + 手工缩进 ——
        增删一行要改代码、且缩进与文案耦合在一处。
    """
    rows = list(items or [])
    lines: list[str] = []
    for item in rows[:limit]:
        lines.extend(_PB.block(
            "blocked_item", indent=indent,
            rule_id=item.get("rule_id"),
            how_to_satisfy=item.get("how_to_satisfy"),
            threshold=item.get("threshold"),
            current=item.get("current"),
            retry_hint=item.get("retry_hint"),
        ))
    rest = len(rows) - limit
    if rest > 0:
        lines.extend(_PB.block("blocked_more", indent=indent, rest=rest))
    return lines


