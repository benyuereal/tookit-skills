import pytest
import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import yaml  # noqa: F401
    HAVE_YAML = True
except Exception:  # pragma: no cover - 取决于环境
    HAVE_YAML = False
from _case_matrix import run_unittest_cases

REPO = Path(__file__).resolve().parents[3]
LOOP_PY = REPO / "Plugins" / "ops" / "engine" / "loop.py"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
loop = _load("op_loop_under_test", LOOP_PY)

loop.MEMORY_WRITE = False

CARD_YAML = """\
defaults:
  bench: bench/ab.py
  s: 128
  skv: [32768, 131072]
directions:
  - id: split-k
    statement: "把 4 路 KV 切分合并，砍掉重复载入"
    status: open
    refutes: 0
  - id: raise-heads
    statement: "抬 heads/wave 稀释每 wave 重读 KV"
    status: open
    refutes: 0
  - id: shorten-max-chain
    statement: "缩短 online-softmax 的 max 链"
    status: open
    refutes: 0
candidates:
  - id: maxn32
    direction: shorten-max-chain
    parent_surface: cross-lane-fold
    status: pending
    priority: 1
    action_class: pipeline-depth
    hypothesis: "running max 每 32 块更新一次"
    expect: "-11%"
    evidence: "ledger 30"
    change_scope: "test-single-change-maxn32"
    expected_evidence: "测试夹具：预期看到本 tag 的 cand_ms 与 base 并排列（synthetic）"
    precise_target_evidence: "runs/loop 记录里该 tag 的 cand_ms"
    cost_account:
      saves: {bytes_saved: null, kernels_removed: 0, traffic_pct: 0.0}
      adds: {bytes_added: null, kernels_added: 0, notes: "测试夹具：不改流量"}
      fits: {lds_kb: null, vgpr_est: null, cta_per_cu: null}
      verdict: unknown
      basis: "测试夹具（synthetic）：不声称成本收益"
  - id: kv4
    direction: split-k
    priority: 2
    action_class: reduce-bytes
    hypothesis: "kv 切 4 份"
    expect: "-3%"
    change_scope: "test-single-change-kv4"
    expected_evidence: "测试夹具：预期看到本 tag 的 cand_ms 与 base 并排列（synthetic）"
    precise_target_evidence: "runs/loop 记录里该 tag 的 cand_ms"
    cost_account:
      saves: {bytes_saved: null, kernels_removed: 0, traffic_pct: 0.0}
      adds: {bytes_added: null, kernels_added: 0, notes: "测试夹具：不改流量"}
      fits: {lds_kb: null, vgpr_est: null, cta_per_cu: null}
      verdict: unknown
      basis: "测试夹具（synthetic）：不声称成本收益"
refuted:
  - id: merge
    kind: impl
    direction: split-k
    reason: "慢 2.12×，VGPR 256 / spill 30：4 路切分是寄存器生命周期分段，合并后生命周期全程重叠。"
"""

def _record(tag="maxn32", skv=32768, cand_ms=0.69, base_ms=0.78, decision="ACCEPTED_BITEXACT"):
    return {
        "ts": "2026-10-28T10:00:00", "card": "tmp", "tag": tag, "skv": skv,
        "shape": {"s": 128}, "base_ms": base_ms, "base_mad": 0.004,
        "fm_ms": 0.40, "fm_ratio": 0.58, "cand_ms": cand_ms, "mad": 0.003,
        "delta_pct": -11.7, "ratio_vs_base": cand_ms / base_ms,
        "maxdiff": 0.0, "rel": 0.0, "acc": {}, "tolerance": 2e-3,
        "decision": decision, "reason": "显著", "forced": False,
        "evidence_kind": "vendor_library",
    }

class TestDecide(unittest.TestCase):
    base = {"median_ms": 10.0, "mad_ms": 0.2}
    tol = 2e-3
    def _cand(self, ms=8.0, **over):
        c = {"ms": ms, "mad": 0.2, "delta_pct": (ms / 10.0 - 1.0) * 100.0, "maxdiff": 0.0}
        c.update(over)
        return c
    def _case_test_bit_exact_accept(self):
        d, why = loop.decide(self.base, self._cand(), None, None, self.tol, "1", 1.5)
        self.assertEqual(d, "ACCEPTED_BITEXACT", why)
        self.assertIn("逐位一致", why)
    def _case_test_slower_is_rejected_no_gain(self):
        d, why = loop.decide(self.base, self._cand(ms=11.0), None, None, self.tol, "1", 1.5)
        self.assertEqual(d, "REJECTED_NO_GAIN", why)
    def _case_test_error_candidate_short_circuits(self):
        d, why = loop.decide(self.base, {"error": "kernel 编译失败"}, None, None, self.tol, "1", 1.5)
        self.assertEqual(d, "ERROR")
        self.assertIn("编译失败", why)
    def _case_test_primary_qscale_accuracy_is_a_hard_gate(self):
        acc = {"1": {"max_abs": 5e-3, "nonfinite": 0}}
        d, why = loop.decide(self.base, self._cand(), None, acc, self.tol, "1", 1.5)
        self.assertEqual(d, "REJECTED_ACCURACY", why)
        self.assertIn("容差", why)
    def _case_test_nonfinite_at_any_qscale_rejects(self):
        acc = {"1": {"max_abs": 1e-4, "nonfinite": 0}, "10": {"max_abs": 1e-3, "nonfinite": 2}}
        d, why = loop.decide(self.base, self._cand(), None, acc, self.tol, "1", 1.5)
        self.assertEqual(d, "REJECTED_ACCURACY", why)
        self.assertIn("nonfinite", why)
    def test_cases_matrix(self):
        run_unittest_cases(self)

class TestRecords(unittest.TestCase):
    def _case_test_append_and_read_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            card = Path(td)
            self.assertEqual(loop.read_records(card), [])
            loop.append_record(card, _record(tag="a"))
            loop.append_record(card, _record(tag="b", decision="INCONCLUSIVE"))
            recs = loop.read_records(card)
        self.assertEqual([r["tag"] for r in recs], ["a", "b"])
        self.assertEqual(recs[1]["decision"], "INCONCLUSIVE")
    def _case_test_broken_jsonl_line_is_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            card = Path(td)
            d = loop.db_dir(card)
            (d / "20260101.jsonl").write_text('{"tag": "ok", "skv": 1}\nnot-json\n')
            recs = loop.read_records(card)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["tag"], "ok")
    def _case_test_load_candidates_without_file_is_empty(self):
        with tempfile.TemporaryDirectory() as td:
            d = loop.load_candidates(Path(td))
        self.assertEqual(d["candidates"], [])
        self.assertEqual(d["refuted"], [])
        self.assertEqual(d["directions"], [])
    def test_cases_matrix(self):
        run_unittest_cases(self)

@unittest.skipUnless(
    HAVE_YAML,
    "未安装 PyYAML：本用例需先经 candidates.yaml 读出 refuted 清单，无依赖环境下无法构造；"
    "判定与文本改写用例不受影响",
)
class TestRunRefusesRefuted(unittest.TestCase):
    def test_refuted_tag_returns_2_without_running(self):
        with tempfile.TemporaryDirectory() as td:
            card = Path(td)
            (card / "candidates.yaml").write_text(CARD_YAML, encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = loop.cmd_run(SimpleNamespace(card=card, tags=["merge"], force=False))
            out = buf.getvalue()
        self.assertEqual(rc, 2, out)
        self.assertIn("拒绝重跑", out)
        self.assertIn("spill 30", out)
if __name__ == "__main__":
    unittest.main()

pytestmark = pytest.mark.integration
