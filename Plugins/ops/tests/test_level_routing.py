import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
REFS = REPO / "Plugins" / "ops" / "skills" / "auto-iteration" / "references"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod
esc = _load("_esc_route", ENGINE / "escalation.py")

_DIRS_OK_CACHE = [None]

def _card(root, cands, *, recs=None, roofline=None, bottleneck=None,
          name="op-moe-layer-l1"):
    card = Path(root) / name
    card.mkdir(parents=True, exist_ok=True)
    doc = {"directions": [{"id": "swap-library", "status": "open", "refutes": 0}],
           "candidates": cands}
    if bottleneck is not None:
        doc["bottleneck"] = bottleneck
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    if roofline is not None:
        (card / "roofline.json").write_text(
            json.dumps(roofline, ensure_ascii=False), encoding="utf-8")
    if recs:
        rd = card / "runs" / "loop"
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "20261205.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")
    return card

def _cand(cid, level, direction="occupancy", status="pending", **kw):
    c = {"id": cid, "level": level, "direction": direction, "status": status}
    c.update(kw)
    return c

def _p0_cand(cid="p0-a", **kw):
    c = _cand(cid, "P0", direction="swap-library", library="aiter-ck-moe",
              coverage={"binding_hit": True, "hw_ok": True})
    c.update(kw)
    return c
_REC_N = [0]

def _rec(level, decision="REJECTED_NO_GAIN", tag="r", delta=None):
    _REC_N[0] += 1
    r = {"ts": "2026-12-05T00:00:%02d" % _REC_N[0], "tag": tag,
         "level": level, "decision": decision}
    if delta is not None:
        r["delta_pct"] = delta
    return r

def _five_level_cands():
    return [
        _p0_cand(),
        _cand("p1-layout", "P1", direction="layout-pack"),
        _cand("p2-occ", "P2", direction="occupancy"),
        _cand("p3-isa", "P3", direction="vmem-vector-width"),
        _cand("p4-prec", "P4", direction="precision-drop"),
    ]

def test_memory_bound_large_m_does_not_route_to_compute_layers(tmp_path):
    card = _card(tmp_path, _five_level_cands(), roofline={
        "shape": {"M": 160}, "bound": "memory",
        "bw_gbs": 1000.0, "peak_bw_gbs": 1600.0,
        "achieved_tf": 100.0, "achievable_tf": 200.0,
    })
    r = esc.route_level(card)
    assert r["bottleneck"]["kind"] == "memory", r["bottleneck"]
    assert r["bottleneck"]["m"] == 160, r["bottleneck"]
    assert r["blocked"] is False, r
    assert r["level"] in ("P1", "P2"), "内存瓶颈不该先转算力层：%r" % r
    assert r["level"] not in ("P3", "P4"), "内存瓶颈不该先转算力层：%r" % r
    assert set(r["allowed_classes"]) & {"layout", "memory-path", "residency"}, r
    assert "P0" in [f["level"] for f in r["fallback"]], "回退链最后必须有 P0 兜底"

def test_no_signal_degrades_to_linear_required_level(tmp_path):
    a = _card(tmp_path / "a", [_p0_cand(), _cand("p2", "P2")])
    ra = esc.route_level(a)
    assert ra["bottleneck"]["kind"] == "unknown", ra["bottleneck"]
    assert ra["level"] == esc.required_level(a) == "P0"
    b = _card(tmp_path / "b", [_p0_cand(), _cand("p2", "P2")],
              recs=[_rec("P0", tag="p0-a"), _rec("P0", tag="p0-a")])
    assert esc.required_level(b) == "P2"
    assert esc.route_level(b)["level"] == "P2"
    c = _card(tmp_path / "c", [_p0_cand()],
              recs=[_rec("P0", tag="p0-a"), _rec("P0", tag="p0-a")])
    assert esc.required_level(c) == "P1"
    assert esc.route_level(c)["level"] == "P1"
