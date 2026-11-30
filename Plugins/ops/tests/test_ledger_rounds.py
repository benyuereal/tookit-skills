#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DISPATCH-10：orchestrator 与 iterate 两个入口都要写 `<卡>/ledger.md`。

scorecard 的 D4 只认这个文件（`### 轮 N` 标题 + adopt/refute/stalled 决策词），
所以任何一条入口漏写，走它的轮次分数就是 0。
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ENG = REPO / "Plugins/ops/engine"
sys.path.insert(0, str(ENG))


def _load(name, key=None):
    spec = importlib.util.spec_from_file_location(key or name, str(ENG / (name + ".py")))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


ledger = _load("ledger", "_ledger_test")


def test_dict_record_writes_round_and_decision(tmp_path):
    ledger.append_round(tmp_path, {"round": 2, "verdict": "KEEP",
                                   "candidate": "c1", "cand_ms": 0.1,
                                   "base_ms": 0.2, "vs_base": 2.0,
                                   "claim": "PASS", "changed_files": ["a.py"]})
    txt = (tmp_path / "ledger.md").read_text(encoding="utf-8")
    assert "### 轮 2" in txt and "adopt" in txt
    assert "c1" in txt


def test_object_record_compatible(tmp_path):
    class R:
        iter, verdict, candidate = 1, "NEUTRAL", "c0"
        changed_files, cand_ms, base_ms, vs_base = [], None, None, None
        claim, noise_floor = "FAIL:evidence", 0.015

    ledger.append_round(tmp_path, R())
    txt = (tmp_path / "ledger.md").read_text(encoding="utf-8")
    assert "### 轮 1" in txt and "stalled" in txt


def test_header_has_no_decision_words(tmp_path):
    ledger.append_round(tmp_path, {"round": 1, "verdict": "NO_WORK"})
    first = (tmp_path / "ledger.md").read_text(encoding="utf-8").split("### ")[0].lower()
    for w in ("adopt", "refute", "stalled"):
        assert w not in first, "表头不许带决策词（会让每张卡白送一个轮次）"


def test_none_card_dir_is_noop():
    ledger.append_round(None, {"round": 1, "verdict": "KEEP"})   # 不抛


def test_workspace_card_maps_to_main_repo(tmp_path):
    """DISPATCH-14：workspace 副本的 ledger 必须写到**主仓**同名卡。

    scorecard 的 D4 只读 <repo>/Plugins/ops/skills/<卡>/ledger.md；
    写进 .artifacts/<...>/workspace/... 等于没写（2026-11-30 实测）。
    """
    main = tmp_path / "Plugins/ops/skills/op-demo"
    main.mkdir(parents=True)
    (main / "contract.yaml").write_text("op: demo\n", encoding="utf-8")
    ws = tmp_path / ".artifacts/driver/run1/workspace/Plugins/ops/skills/op-demo"
    ws.mkdir(parents=True)
    (ws / "contract.yaml").write_text("op: demo\n", encoding="utf-8")

    got = ledger._real_card_dir(ws)
    assert got == main.resolve(), got

    ledger.append_round(ws, {"round": 1, "verdict": "KEEP", "candidate": "c"})
    assert (main / "ledger.md").is_file()
    assert not (ws / "ledger.md").exists()
