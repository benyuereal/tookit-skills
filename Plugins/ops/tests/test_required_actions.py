import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
CARD = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod
ns = _load("_ns_ra_test", ENGINE / "nextstep.py")

SHORT_EV = {"verdict": "short", "short": ["achieved_ratio"], "unknown": [],
            "note": "还有 1 项硬目标未达标"}

def _plan(monkeypatch, ev):
    monkeypatch.setattr(ns, "perf_targets_state", lambda card: ev)
    return ns.plan_next(CARD)

@pytest.mark.slow
def test_short_yields_actions_with_kind(monkeypatch):
    plan = _plan(monkeypatch, SHORT_EV)
    acts = (plan.get("detail") or {}).get("required_actions")
    assert acts, plan.get("detail")
    assert all(a.get("kind") for a in acts), acts
    kinds = {a["kind"] for a in acts}
    assert "perf" in kinds, "必须有 perf 缺口说明：%r" % kinds

@pytest.mark.slow
def test_short_carries_perf_snapshot(monkeypatch):
    plan = _plan(monkeypatch, SHORT_EV)
    pt = (plan.get("detail") or {}).get("perf_target") or {}
    assert pt.get("verdict") == "short"
    assert pt.get("short") == ["achieved_ratio"]

@pytest.mark.slow
def test_language_is_an_action_when_gate_demands_it(monkeypatch):
    plan = _plan(monkeypatch, SHORT_EV)
    acts = (plan.get("detail") or {}).get("required_actions") or []
    langs = [a for a in acts if a.get("kind") == "language"]
    assert langs, acts
    assert langs[0].get("to") in ("tilelang", "hip", "asm"), langs[0]

@pytest.mark.slow
@pytest.mark.parametrize("ev", [
    {"verdict": "met"},
    {"verdict": "ceiling"},
    {"verdict": "unknown", "unknown": ["缺 achieved_tf"]},
])
def test_non_short_yields_no_actions(monkeypatch, ev):
    plan = _plan(monkeypatch, ev)
    det = plan.get("detail") or {}
    assert det.get("required_actions") == [], det
    assert "perf_target" not in det, "只有 short 才附目标快照"

@pytest.mark.slow
def test_wrapper_does_not_change_decision_fields(monkeypatch):
    monkeypatch.setattr(ns, "perf_targets_state", lambda card: SHORT_EV)
    plan = ns.plan_next(CARD)
    for k in ("task_type", "action", "reason", "why", "cmd"):
        assert k in plan, k
    assert plan["action"] == plan.get("action")
    again = ns.plan_next(CARD)
    assert plan["task_type"] == again["task_type"]
