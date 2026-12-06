from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

def _load_guard():
    spec = importlib.util.spec_from_file_location(
        "_guard_mod", str(REPO / "Plugins/ops/engine/guard.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

@pytest.fixture(scope="module")
def g():
    return _load_guard()

@pytest.fixture
def card(tmp_path):
    c = tmp_path / "op-test-card"
    c.mkdir()
    (c / "candidates.yaml").write_text("defaults:\n  base: x\n", encoding="utf-8")
    return c

def test_blocks_ledger_write(g, card):
    why = g.engine_artifact_reason(card / "runs" / "loop" / "fake.jsonl")
    assert why, "账本写入必须拦"

def test_blocks_deliverable_write(g, card):
    assert g.engine_artifact_reason(card / "results" / "bench_std.json")

def test_blocks_receipt_write(g, card):
    assert g.engine_artifact_reason(card / "runs" / "receipts" / "x.json")

def test_blocks_baseline_and_knowledge_write(g, card):
    assert g.engine_artifact_reason(card / "baselines" / "base.json")
    assert g.engine_artifact_reason(card / "knowledge" / "best_known.json")

def test_allows_own_probe_script_write(g, card):
    assert not g.engine_artifact_reason(card / "scripts" / "probe_kernels.py")
    assert not g.engine_artifact_reason(card / "report.md")
    assert not g.engine_artifact_reason(card / "runs" / "probe.json")

def test_normalization_blocks_dotdot_bypass(g, card):
    assert g.engine_artifact_reason(card / "runs" / "loop" / ".." / "loop" / "x.jsonl")

def test_blocks_symlink_bypass(g, card, tmp_path):
    (card / "runs" / "loop").mkdir(parents=True)
    alias = card / "runs_alias"
    alias.symlink_to(card / "runs" / "loop")
    assert g.engine_artifact_reason(alias / "x.jsonl"), "符号链接绕过必须拦"

def test_guard_artifact_write_raises(g, card):
    with pytest.raises(g.ArtifactWriteViolation) as ei:
        g.guard_artifact_write(card / "runs" / "loop" / "x.jsonl")
    msg = str(ei.value)
    assert "engine_artifact_write" in msg
    assert "不许伪造" in msg

def test_execution_is_no_longer_blocked(g):
    for cmd in ("python3 Plugins/ops/skills/op-x/bench/ab.py --help",
                "bash -c 'python3 bench/bench.py'",
                "hipcc bench/foo.cu -o /tmp/x",
                "python3 scripts/probe_kernels.py"):
        assert g.guard_no_bench(cmd) is None, "执行不该再被拦：%r" % cmd

def test_no_exec_blacklist_left(g):
    assert not hasattr(g, "_EXEC_TARGETS"), "黑名单已删，不许加回"
if __name__ == "__main__":
    unittest.main()
