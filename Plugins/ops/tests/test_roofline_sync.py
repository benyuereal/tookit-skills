#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""roofline.achieved_tf 跟随账本同步（修「perf gate 永远 short」）。

根因（并行 Claude 缺陷清单 + 真臂史）：perf_targets 分母读 roofline.achieved_tf，
roofline 只在 derive 时写；derive 需要 roofline_inputs.measured_us，而该输入没有
调用点 → 账本 0.15696 从未反映，gate 永远 41.9% short。
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PT = REPO / "Plugins/ops/engine/perf_targets.py"


def _load():
    spec = importlib.util.spec_from_file_location("_pt_sync_test", str(PT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


PTM = _load()


def _card(tmp_path, ms=0.1570, decision="ACCEPTED_NUMERICS_PENDING_E2E"):
    card = tmp_path / "op-x"
    (card / "runs/loop").mkdir(parents=True)
    (card / "roofline.json").write_text(json.dumps({
        "achieved_tf": 89.67, "achievable_tf": 213.9, "flops": 8589934592,
        "ceiling": {"measured_clean_2026_12_05": {"layer_us": 179.4, "tf": 71.8},
                    "measured_tf": 89.67},
    }), encoding="utf-8")
    if decision:
        (card / "runs/loop/x.jsonl").write_text(json.dumps({
            "ts": "2026-12-05T03:56:53", "tag": "impl-kpack",
            "decision": decision, "cand_ms": ms, "base_ms": 0.18,
        }) + "\n", encoding="utf-8")
    return card


def test_sync_scales_achieved_tf(tmp_path):
    card = _card(tmp_path, ms=0.1570)
    r = PTM.sync_achieved_from_ledger(card)
    assert r["status"] == "synced", r
    roof = json.loads((card / "roofline.json").read_text())
    assert abs(roof["achieved_tf"] - 89.67 * 179.4 / 157.0) < 0.1, roof["achieved_tf"]
    assert roof["achieved_tf"] > 100, roof["achieved_tf"]
    assert roof["ceiling"]["measured_tf"] == roof["achieved_tf"]


def test_sync_idempotent(tmp_path):
    card = _card(tmp_path, ms=0.1570)
    PTM.sync_achieved_from_ledger(card)
    r2 = PTM.sync_achieved_from_ledger(card)
    assert r2["status"] == "fresh", r2


def test_ignores_rejected_records(tmp_path):
    card = _card(tmp_path, ms=0.05, decision="REJECTED_NO_GAIN")
    r = PTM.sync_achieved_from_ledger(card)
    assert r["status"] == "no-ledger", r
    roof = json.loads((card / "roofline.json").read_text())
    assert roof["achieved_tf"] == 89.67
