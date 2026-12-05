#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可疑 INCONCLUSIVE（|Δ|≥1%）必须转成「加采样重测」动作，不许当结论丢掉。

## 为什么（真臂 attempt-21/24/26 实测，2026-12-05）

`impl-fastmath` 多次实测 cand 0.1588~0.1595 vs base 0.1628~0.1645（-2~-3%，
方向一致且从不更慢），但噪声门判 `INCONCLUSIVE` → 每次记一笔放着，不进晋升。
真收益在噪声里被丢掉。判据：INCONCLUSIVE 且 |Δ|≥1% → needs_remeasure +
`next` 给 `remeasure` 动作（带 rounds 建议），重测后再下结论。

| # | 判据 |
|---|---|
| ① | |Δ|≥1% 的 INCONCLUSIVE → 标记 / 动作；<1% 不标记（噪声内无方向性） |
| ② | 若该 tag 之后已有 ACCEPTED/REJECTED 结论 → 不再要求重测 |
| ③ | next 的 required_actions 真的带上 remeasure（含 rounds 建议） |
"""
import importlib.util
import json
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, str(ENGINE / fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loop = _load("_loop_inc_test", "loop.py")
ns = _load("_ns_inc_test", "nextstep.py")


def _case_test_suspect_inconclusive_rule():
    assert loop._is_suspect_inconclusive("INCONCLUSIVE", -2.5)
    assert loop._is_suspect_inconclusive("INCONCLUSIVE", 1.2)
    assert not loop._is_suspect_inconclusive("INCONCLUSIVE", -0.5)
    assert not loop._is_suspect_inconclusive("ACCEPTED", -3.0)
    assert not loop._is_suspect_inconclusive("REJECTED_NO_GAIN", -2.0)
    assert not loop._is_suspect_inconclusive("INCONCLUSIVE", None)


def _rec(tag, decision, delta, iters=50):
    return {"tag": tag, "decision": decision, "delta_pct": delta, "iters": iters}


def _case_test_remeasure_action_for_suspect_inconclusive():
    recs = [_rec("impl-fastmath", "INCONCLUSIVE", -2.5)]
    acts = ns._remeasure_actions(None, recs)
    assert len(acts) == 1, acts
    assert acts[0]["kind"] == "remeasure" and acts[0]["tag"] == "impl-fastmath"
    assert acts[0]["rounds"] == 100, acts[0]


def _case_test_no_remeasure_when_later_conclusive():
    recs = [_rec("impl-fastmath", "INCONCLUSIVE", -2.5),
            _rec("impl-fastmath", "ACCEPTED_NUMERICS_PENDING_E2E", -2.6)]
    assert ns._remeasure_actions(None, recs) == []


def _case_test_no_remeasure_for_small_delta():
    recs = [_rec("x", "INCONCLUSIVE", -0.4)]
    assert ns._remeasure_actions(None, recs) == []


def _case_test_plan_required_actions_include_remeasure():
    plan = {"task_type": "implement", "detail": {"tag": "auto-p1-x"}}
    acts = ns._attach_required_actions  # noqa: F841
    # 直接调内部：monkeypatch 两个输入
    orig_pts, orig_recs = ns.perf_targets_state, ns.read_records
    try:
        ns.perf_targets_state = lambda card: {"verdict": "short", "short": ["achieved_ratio"],
                                              "note": "还差"}
        ns.read_records = lambda card: [_rec("impl-fastmath", "INCONCLUSIVE", -2.5)]
        out = ns._attach_required_actions("/tmp/op-x", plan)
    finally:
        ns.perf_targets_state, ns.read_records = orig_pts, orig_recs
    kinds = [a["kind"] for a in (out.get("detail") or {}).get("required_actions") or []]
    assert "remeasure" in kinds, kinds




def test_module_cases():
    run_function_cases([
        ("test_suspect_inconclusive_rule", _case_test_suspect_inconclusive_rule),
        ("test_remeasure_action_for_suspect_inconclusive", _case_test_remeasure_action_for_suspect_inconclusive),
        ("test_no_remeasure_when_later_conclusive", _case_test_no_remeasure_when_later_conclusive),
        ("test_no_remeasure_for_small_delta", _case_test_no_remeasure_for_small_delta),
        ("test_plan_required_actions_include_remeasure", _case_test_plan_required_actions_include_remeasure),
    ])
