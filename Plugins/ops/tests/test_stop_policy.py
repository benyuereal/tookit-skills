from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
HOOKS = OPS / "hooks"
REAL_CARD = OPS / "skills" / "op-moe-layer-l1"

if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))
from pipeline import blackboard as BB  # noqa: E402
from pipeline import stop_policy as SP  # noqa: E402

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod
perf_targets = _load("_t_sp_pt", ENGINE / "perf_targets.py")
opt_matrix = _load("_t_sp_om", ENGINE / "opt_matrix.py")
escalation = _load("_t_sp_esc", ENGINE / "escalation.py")
loop = _load("_t_sp_loop", ENGINE / "loop.py")
ops_gate = _load("_t_sp_gate", HOOKS / "ops_gate.py")
ops_stop = _load("_t_sp_stop", HOOKS / "ops_stop.py")

def test_thresholds_match_existing_constants():
    T = SP.THRESHOLDS
    assert T["achieved_ratio_target"] == pytest.approx(
        perf_targets.ACHIEVED_RATIO_TARGET)
    assert T["compute_util_max"] == pytest.approx(opt_matrix._COMPUTE_CEILING)
    bw_tiers = dict(opt_matrix._DEFAULT_BW_TIERS)
    assert T["bandwidth_util_max"] == pytest.approx(bw_tiers[32])
    assert T["max_direction_refutes"] == loop.MAX_DIRECTION_REFUTES
    assert T["stagnation_rounds"] == escalation.NOGAIN_STREAK
    assert T["tolerance"] == pytest.approx(perf_targets.TOL)
    assert T["budget_gate_ratio"] == pytest.approx(ops_gate.BUDGET_GATE_RATIO)
    assert T["budget_warn_ratio"] == pytest.approx(ops_gate.BUDGET_WARN_RATIO)
    assert T["budget_wall_s"] > 0
SCENARIOS = [
    dict(id="achieved_by_ratio",
         state={"achieved_ratio": 0.72},
         stop=True, reason="achieved", action="finish", directive="finish"),
    dict(id="achieved_by_verdict",
         state={"perf_verdict": "met"},
         stop=True, reason="achieved", action="finish", directive="finish"),
    dict(id="ceiling_hit",
         state={"ceiling_hit": True, "ceiling_why": "带宽 91%"},
         stop=True, reason="blocked", action="finish", directive="deliver"),
    dict(id="ceiling_verdict",
         state={"perf_verdict": "ceiling"},
         stop=True, reason="blocked", action="finish", directive="deliver"),
    dict(id="ceiling_static_bw",
         state={"bw_util": 0.90},
         stop=True, reason="blocked", directive="deliver",
         warnings_include="静态上限"),
    dict(id="ceiling_static_compute",
         state={"compute_util": 0.90},
         stop=True, reason="blocked", directive="deliver"),
    dict(id="budget_exhausted_ratio",
         state={"remain_ratio": 0.0, "records": 3},
         stop=True, reason="budget", action="finish", directive="deliver"),
    dict(id="budget_exhausted_from_seconds",
         state={"remain_s": -5.0, "budget_s": 900.0},
         stop=True, reason="budget", directive="deliver"),
    dict(id="budget_gate_no_records",
         state={"remain_ratio": 0.45, "records": 0},
         stop=False, action="continue", directive="run_engine_first",
         reasons_include=["budget"]),
    dict(id="budget_warn_only",
         state={"remain_ratio": 0.55, "records": 5},
         stop=False, action="continue", directive="wrap_up",
         reasons_include=["budget"]),
    dict(id="all_dead_required_language",
         state={"all_directions_dead": True, "language": "triton",
                "required_language": "hip",
                "languages_tried": ["triton"]},
         stop=False, action="continue", directive="change_language",
         target_language="hip",
         reasons_include=["all_directions_dead"]),
    dict(id="all_dead_next_language",
         state={"all_directions_dead": True, "language": "triton"},
         stop=False, action="continue", directive="change_language",
         target_language="tilelang"),
    dict(id="all_dead_change_algorithm",
         state={"all_directions_dead": True, "language": "hip",
                "languages_tried": ["triton", "tilelang", "hip"]},
         stop=False, action="continue", directive="change_algorithm",
         target_level="P4"),
    dict(id="all_dead_asm_when_needed",
         state={"all_directions_dead": True, "language": "hip",
                "languages_tried": ["triton", "tilelang", "hip"],
                "asm_needed": True},
         stop=False, action="continue", directive="change_language",
         target_language="asm"),
    dict(id="all_dead_truly_exhausted",
         state={"all_directions_dead": True, "language": "hip",
                "languages_tried": ["triton", "tilelang", "hip"],
                "algorithm_tried": True},
         stop=True, reason="all_directions_dead", action="finish",
         directive="sediment"),
    dict(id="stagnation_route_from_escalation",
         state={"stagnation_rounds": 2, "level": "P2", "route_level": "P3"},
         stop=False, action="continue", directive="change_route",
         target_level="P3", reasons_include=["stagnation"]),
    dict(id="stagnation_p0_fallback",
         state={"stagnation_rounds": 2, "level": "P2", "route_level": "P2"},
         stop=False, action="continue", directive="change_route",
         target_level="P0", reasons_include=["stagnation"]),
    dict(id="direction_refuted",
         state={"direction_refutes": 2, "alive_candidates": 3,
                "perf_verdict": "short"},
         stop=False, action="continue", directive="next_candidate"),
    dict(id="continue_short",
         state={"perf_verdict": "short", "achieved_ratio": 0.42},
         stop=False, action="continue", directive="continue",
         reason="none"),
    dict(id="collect_evidence",
         state={"perf_verdict": "unknown"},
         stop=False, action="continue", directive="collect_evidence",
         warnings_include="缺达成率数据"),
    dict(id="priority_ceiling_over_achieved",
         state={"ceiling_hit": True, "achieved_ratio": 0.95},
         stop=True, reason="blocked"),
    dict(id="priority_achieved_over_budget",
         state={"perf_verdict": "met", "remain_ratio": 0.0},
         stop=True, reason="achieved"),
    dict(id="priority_alldead_over_stagnation",
         state={"all_directions_dead": True, "language": "hip",
                "languages_tried": ["triton", "tilelang", "hip"],
                "stagnation_rounds": 9},
         stop=False, directive="change_algorithm"),
]

@pytest.mark.parametrize("case", SCENARIOS, ids=[c["id"] for c in SCENARIOS])
def test_decide_table(case):
    state = dict(case["state"])
    d = SP.decide(state)
    assert d["stop"] is case["stop"], "%s: stop" % case["id"]
    if "reason" in case:
        assert d["reason"] == case["reason"], "%s: reason" % case["id"]
    for r in case.get("reasons_include", []):
        assert r in d["reasons"], "%s: reasons 缺 %s" % (case["id"], r)
    if "action" in case:
        assert d["action"] == case["action"], "%s: action" % case["id"]
    if "directive" in case:
        assert d["directive"] == case["directive"], "%s: directive" % case["id"]
    if "target_level" in case:
        assert d["target"]["level"] == case["target_level"], case["id"]
    if "target_language" in case:
        assert d["target"]["language"] == case["target_language"], case["id"]
    if "warnings_include" in case:
        assert any(case["warnings_include"] in w for w in d["warnings"]), \
            "%s: warnings=%r" % (case["id"], d["warnings"])
    assert d["shadow"] is True, "必须是影子结果（不接入运行时）"
    assert d["policy"] == SP.POLICY_ID
    assert d["action"] in SP.STOP_ACTIONS
    assert d["reason"] in SP.STOP_REASONS
    assert d["directive"] in SP.DIRECTIVES
    assert all(x in SP.DIRECTIVES for x in d["directives"])
    assert d["detail"] and "\n" not in d["detail"]
    json.loads(json.dumps(d, ensure_ascii=False))       # JSON 往返

def test_actions_are_more_than_stop():
    directives = set()
    for case in SCENARIOS:
        d = SP.decide(dict(case["state"]))
        directives.add(d["directive"])
        directives.update(d["directives"])
    required = {"change_route", "change_language", "change_algorithm",
                "finish", "deliver", "continue", "next_candidate",
                "run_engine_first", "collect_evidence", "sediment"}
    assert required <= directives, "缺动作映射：%s" % (required - directives)
    change_like = {x for x in directives
                   if x in ("change_route", "change_language",
                            "change_algorithm", "next_candidate")}
    assert len(change_like) >= 3

def test_stop_never_uses_continue_action():
    for state in ({"achieved_ratio": 0.9}, {"ceiling_hit": True},
                  {"remain_ratio": -1}, {"all_directions_dead": True,
                                         "language": "hip",
                                         "languages_tried": ["hip"],
                                         "algorithm_tried": True}):
        d = SP.decide(state)
        assert d["stop"] is True
        assert d["action"] in ("finish", "goto_route", "blocked")
        mapped = SP.to_blackboard_stop(d)
        assert mapped["should_stop"] is True
        assert mapped["action"] != "continue"
        assert BB.StopState.from_dict(mapped).validate() == []
SHADOW_HEADER = "影子对账（shadow，不接入运行时）"
