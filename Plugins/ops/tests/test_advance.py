import importlib.util
import json
import sys
from pathlib import Path

import pytest

from _case_matrix import run_unittest_cases

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "advance.py"

def _load():
    spec = importlib.util.spec_from_file_location("_advance_under_test", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod
adv = _load()

def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

def make_card(tmp_path, *,
              candidates=None,
              roofline=None,
              surfaces=None):
    card = tmp_path / "op-fixture"
    card.mkdir(parents=True, exist_ok=True)
    if candidates is None:
        candidates = {
            "directions": [{"id": "d1", "status": "open", "refutes": 0}],
            "candidates": [{"id": "c1", "direction": "d1", "status": "pending",
                            "priority": 1, "ev": 0.8}],
            "refuted": [],
        }
    _write(card / "candidates.yaml", json.dumps(candidates))
    if roofline is not None:
        _write(card / "roofline.json", json.dumps(roofline))
    if surfaces is not None:
        _write(tmp_path / "surfaces.yaml", json.dumps(surfaces))
    return card

@pytest.fixture
def surfaces_file(tmp_path, monkeypatch):
    p = tmp_path / "surfaces.yaml"
    _write(p, "[]")
    monkeypatch.setattr(adv, "SURFACES_PATH", p)
    return p

def set_surfaces(tmp_path, rows):
    _write(tmp_path / "surfaces.yaml", json.dumps(rows))

class FakeRunner:
    def __init__(self, precondition_rc=0, loop_rc=0, on_run=None):
        self.precondition_rc = precondition_rc
        self.loop_rc = loop_rc
        self.on_run = on_run
        self.commands = []
        self.runs = []
        self.precondition_calls = 0
    def precondition(self, cmd, cwd):
        adv._guard_no_bench(cmd)          # 与真实 Runner 同一道护栏
        self.precondition_calls += 1
        self.commands.append(cmd)
        rc = self.precondition_rc(cmd) if callable(self.precondition_rc) \
            else self.precondition_rc
        return rc, ""
    def loop_run(self, card, tag):
        cmd = adv.loop_run_cmd(card, tag)
        adv._guard_no_bench(cmd)
        self.commands.append(" ".join(cmd))
        tags = [tag] if isinstance(tag, str) else list(tag)
        self.runs.extend(tags)
        rc = 0
        for t in tags:
            r = self.loop_rc(t) if callable(self.loop_rc) else self.loop_rc
            if r != 0:
                rc = r
                break
        if rc == 0 and self.on_run:
            for t in tags:
                self.on_run(card, t)
        return rc, ""

def _append_record(card, tag, decision):
    p = Path(card) / "runs" / "loop" / "20260101.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"card": Path(card).name, "tag": tag,
                             "decision": decision,
                             "ts": "2026-01-01T00:00:00"}) + "\n")

def _run(card, rounds=1, runner=None, dry_run=False, **kw):
    return adv.advance(card, rounds, runner=runner, dry_run=dry_run,
                           emit=lambda *a, **k: None, **kw)

def test_all_preconditions_fail_blocks_without_run(tmp_path, surfaces_file):
    set_surfaces(tmp_path, [
        {"id": "d1", "expected_gain": "50%", "precondition_check": "check-d1"},
        {"id": "d2", "expected_gain": "40%", "precondition_check": "check-d2"},
    ])
    card = make_card(tmp_path, candidates={
        "directions": [{"id": "d1", "status": "open"}, {"id": "d2", "status": "open"}],
        "candidates": [
            {"id": "c1", "direction": "d1", "status": "pending", "ev": 0.8},
            {"id": "c2", "direction": "d2", "status": "pending", "ev": 0.7},
        ],
        "refuted": [],
    })
    r = FakeRunner(precondition_rc=1)
    rep = _run(card, rounds=3, runner=r)
    assert rep["status"] == "blocked"
    assert rep["rounds"] == 1
    assert r.runs == []                      # 关键：没有进 run
    assert rep["progress_stage"] == "blocked"

def test_dry_run_never_calls_loop(tmp_path, surfaces_file):
    card = make_card(tmp_path)
    r = FakeRunner()
    rep = _run(card, rounds=2, runner=r, dry_run=True)
    assert r.runs == []
    assert not any("engine/loop.py" in c for c in r.commands), r.commands
    assert rep["status"] == "done"

def test_loop_gate_rejection_falls_through_to_next_candidate(tmp_path, surfaces_file):
    card = make_card(tmp_path, candidates={
        "directions": [{"id": "d1", "status": "open"}],
        "candidates": [
            {"id": "c1", "direction": "d1", "status": "pending", "ev": 0.9},
            {"id": "c2", "direction": "d1", "status": "pending", "ev": 0.8},
        ],
        "refuted": [],
    })
    r = FakeRunner(loop_rc=lambda tag: 2 if tag == "c1" else 0,
                   on_run=lambda c, t: _append_record(c, t, "ACCEPTED_BITEXACT"))
    rep = _run(card, rounds=1, runner=r)
    assert r.runs[:2] == ["c1", "c2"]
    assert rep["decisions"] == ["ACCEPTED_BITEXACT"]

def test_all_loop_rejections_block(tmp_path, surfaces_file):
    card = make_card(tmp_path)
    r = FakeRunner(loop_rc=2)
    rep = _run(card, rounds=1, runner=r)
    assert rep["status"] == "blocked"
    assert "六道门" in rep["reason"]

def test_judge_reads_decision_from_loop_output(tmp_path, surfaces_file):
    card = make_card(tmp_path)
    r = FakeRunner(on_run=lambda c, t: _append_record(c, t, "REJECTED_NO_GAIN"))
    rep = _run(card, rounds=1, runner=r)
    assert rep["decisions"] == ["REJECTED_NO_GAIN"]

def test_successful_round_advances_stage_and_records(tmp_path, surfaces_file):
    card = make_card(tmp_path)
    before = len(adv.read_records(card))
    r = FakeRunner(on_run=lambda c, t: _append_record(c, t, "ACCEPTED_BITEXACT"))
    rep = _run(card, rounds=1, runner=r)
    after = len(adv.read_records(card))
    assert after == before + 1
    assert rep["status"] == "done"
    assert rep["progress_stage"] == "replanned"
    prog = json.loads(adv.progress_path(card).read_text())
    assert prog["stage"] == "replanned"
    assert prog["round"] == 1

def test_dry_run_writes_no_state(tmp_path, surfaces_file):
    card = make_card(tmp_path)
    _run(card, rounds=1, runner=FakeRunner(), dry_run=True)
    assert not adv.progress_path(card).exists()

pytestmark = pytest.mark.integration
