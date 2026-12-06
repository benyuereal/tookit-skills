import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod
pt = _load("_pt_test", ENGINE / "perf_targets.py")
om = _load("_om_pt_test", ENGINE / "opt_matrix.py")

def _card(tmp_path, *, roofline=None, contract=None, name="op-moe-layer-l1"):
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    if roofline is not None:
        (card / "roofline.json").write_text(
            json.dumps(roofline, ensure_ascii=False), encoding="utf-8")
    if contract is not None:
        import yaml
        (card / "contract.yaml").write_text(
            yaml.safe_dump(contract, allow_unicode=True), encoding="utf-8")
    return card

def _mem_bound(m, *, achieved=89.67, achievable=213.9, bw=None, peak=None):
    r = {"shape": {"M": m, "N": 4096, "K": 2048},
         "bound": "memory",
         "achieved_tf": achieved, "achievable_tf": achievable}
    if bw is not None:
        r["bw_gbs"] = bw
    if peak is not None:
        r["peak_bw_gbs"] = peak
    return r

def test_short_blocks_stop_and_says_how_much(tmp_path):
    card = _card(tmp_path, roofline=_mem_bound(160, bw=800.0, peak=1600.0))
    blocked, why, ev = pt.gate(card)
    assert ev["verdict"] == "short"
    assert blocked is True, "11.95% 就跑赢基线的实现不许当交付"
    assert "achieved_ratio" in ev["short"]
    assert "bw_util" in ev["short"]
    assert "达成率" in why and "差" in why, why
    assert "41.9%" in why, why
    assert "还差" in why, why

def test_short_lists_every_unmet_blocking_metric(tmp_path):
    card = _card(tmp_path, roofline=_mem_bound(160, bw=800.0, peak=1600.0))
    ev = pt.evaluate(card)
    blocking = [m["key"] for m in ev["metrics"]
                if m["applies"] and m["blocks"] and m["actual"] is not None]
    assert set(ev["short"]) == set(blocking), "short 必须与「已知且挡门」的项一一对应"

def test_physical_ceiling_wins_over_short(tmp_path):
    card = _card(tmp_path, roofline=_mem_bound(160, bw=1200.0, peak=1600.0))
    blocked, why, ev = pt.gate(card)
    assert ev["ceiling"]["hit"] is True
    assert ev["verdict"] == "ceiling"
    assert blocked is False
    assert "物理极限" in why, why

def test_gate_blocked_iff_short(tmp_path):
    cases = {
        "short": _mem_bound(160, bw=800.0, peak=1600.0),
        "ceiling": _mem_bound(160, bw=1200.0, peak=1600.0),
        "met": _mem_bound(160, achieved=150.0, achievable=200.0),
        "unknown": {},
    }
    for want, roofline in cases.items():
        card = _card(tmp_path / want, name="op-" + want, roofline=roofline)
        blocked, why, ev = pt.gate(card)
        assert ev["verdict"] == want, (want, ev["verdict"], ev["unknown"])
        assert blocked is (want == "short"), (want, blocked)
        if not blocked:
            assert ev["verdict"] in pt.STOP_REASONS, ev["verdict"]
        assert why, "放行/拦截都必须有一句话，不许空"
