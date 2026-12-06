import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PT_PATH = REPO / "Plugins/ops/engine/perf_targets.py"
BRIEF_PATH = REPO / "scripts/brief.py"
SKILLS = REPO / "Plugins/ops/skills"
MOE = SKILLS / "op-moe-layer-l1"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod
PT = _load("_pt_roofline_consistency", PT_PATH)
BRIEF = _load("_brief_roofline_consistency", BRIEF_PATH)

def _card(tmp_path, roof, inputs=None, name="op-x"):
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    (card / "roofline.json").write_text(
        json.dumps(roof, ensure_ascii=False), encoding="utf-8")
    if inputs is not None:
        (card / "roofline_inputs.json").write_text(
            json.dumps(inputs, ensure_ascii=False), encoding="utf-8")
    return card

def _inputs(tf=213.9, measured_us=95.8, basis="same_shape_measured"):
    return {
        "kwargs": {
            "achievable_tf": tf,
            "achievable_basis": basis,
            "achievable_source": "opt-report: 同形状 dense bf16 GEMM graph replay 实测可达",
        },
        "shapes": {"pub-2048": {"M": 2048, "measured_us": measured_us}},
    }

def test_denominator_priority_inputs_same_shape_first(tmp_path):
    roof = {"shape": "pub-2048", "achieved_tf": 89.67,
            "achievable_tf": 90.0,
            "achievable_tf_dense_reference": 200.0,
            "achievable_tf_pure_compute": 250.0}
    card = _card(tmp_path, roof, inputs=_inputs(tf=213.9))
    v = PT.roofline_view(card)
    assert v["achievable_tf"] == 213.9, v["denominator"]
    assert v["denominator"]["policy_rank"] == 1, v["denominator"]
    assert v["denominator"]["source"] == "roofline_inputs.kwargs.achievable_tf"
    assert v["denominator"]["quality"] == "authoritative"
    assert v["denominator"]["path"]

def test_denominator_priority_dense_reference_second(tmp_path):
    roof = {"shape": "pub-2048", "achieved_tf": 89.67,
            "achievable_tf": 90.0,
            "achievable_tf_dense_reference": 213.9,
            "achievable_tf_pure_compute": 250.0,
            "ceiling": {"max_tf_at_current_grid": 90.0}}
    card = _card(tmp_path, roof)
    v = PT.roofline_view(card)
    assert v["achievable_tf"] == 213.9, v["denominator"]
    assert v["denominator"]["policy_rank"] == 2
    assert v["denominator"]["structure_ceiling_tf"] == 90.0

def test_no_denominator_is_unknown_not_fallback(tmp_path):
    card = _card(tmp_path, {"shape": "pub-2048", "achieved_tf": 89.67})
    v = PT.roofline_view(card)
    assert v["achievable_tf"] is None
    assert v["util"] is None
    assert v["status"] == "unknown"
    assert v["denominator"]["policy_rank"] is None
    assert any("achievable" in u for u in v["unknown"]), v["unknown"]
