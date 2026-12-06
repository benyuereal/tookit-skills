import pytest
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HOOK = REPO / "Plugins" / "ops" / "hooks" / "ops_gate.py"
sys.path.insert(0, str(HOOK.parent))
import ops_gate  # noqa: E402

from _case_matrix import run_unittest_cases

CONTRACT = """\
op: demo
version: 1

shapes:
  q: [8, 8, 64]
dtypes:
  q: bfloat16
tolerance:
  vs_fp32_ref:
    max_abs: 1.0e-2
    cosine: 0.999
  variant_vs_variant: bit_exact
invariants:
  - name: determinism
    mode: bit_exact
gates:
  - name: correctness
    script: bench/gate.sh
    required: true
floor:
  metric: hbm_bandwidth
  peak: 1000
  unit: GB/s
  basis: "demo 地板"
  at_floor_threshold: 0.85
manifest:
  required_roles: [source, loaded]
  env_keys: [gfx]
"""

CANDIDATES_OK = """\
directions:
  - id: d1
    statement: "演示用攻击面"
    status: open
    refutes: 0
candidates:
  - id: c1
    direction: d1
    status: pending
    priority: 1
"""

CANDIDATES_NO_DIRECTION = """\
directions:
  - id: d1
    statement: "演示用攻击面"
    status: open
    refutes: 0
candidates:
  - id: c1
    status: pending
    priority: 1
"""

def _sha(p):
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()

def record_manifest(src, loaded, out, op="demo", shape="s", src_older=60.0):
    now = time.time()
    os.utime(src, (now - src_older, now - src_older))
    os.utime(loaded, (now - 10, now - 10))
    man = {
        "schema": "opmanifest/v1",
        "op": op,
        "shape": shape,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
        "artifacts": [
            {"role": "source", "path": str(src), "sha256": _sha(src),
             "bytes": Path(src).stat().st_size, "mtime": Path(src).stat().st_mtime},
            {"role": "loaded", "path": str(loaded), "sha256": _sha(loaded),
             "bytes": Path(loaded).stat().st_size, "mtime": Path(loaded).stat().st_mtime},
        ],
        "env": {"gfx": "gfx938"},
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(man))

class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "scripts").mkdir(exist_ok=True)
        for n in ("opverify.py", "opmanifest.py", "opgate_checks.py"):
            shutil.copy(REPO / "scripts" / n, self.root / "scripts" / n)
        hookdir = self.root / "Plugins" / "ops" / "hooks"
        hookdir.mkdir(parents=True)
        self.hook = hookdir / "ops_gate.py"
        shutil.copy(HOOK, self.hook)
        opt = self.root / "Plugins" / "ops" / "skills" / "auto-iteration"
        opt.mkdir(parents=True)
        shutil.copy(REPO / "Plugins" / "ops" / "skills" / "auto-iteration" / "loop.py",
                    opt / "loop.py")
        for _d in ("engine", "instrument", "tools"):
            shutil.copytree(REPO / "Plugins" / "ops" / _d,
                            self.root / "Plugins" / "ops" / _d,
                            dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        self.card = self.root / "Plugins" / "ops" / "skills" / "op-demo"
        (self.card / "bench").mkdir(parents=True)
        (self.card / "contract.yaml").write_text(CONTRACT, encoding="utf-8")
        (self.card / "bench" / "gate.sh").write_text("#!/bin/sh\nexit 0\n")
        (self.card / "bench" / "ab.py").write_text("print('ab')\n")
        self.src = self.root / "kernel" / "demo_kernel.hip"
        self.src.parent.mkdir(parents=True)
        self.src.write_text("// v1\n")
        self.other_src = self.root / "kernel" / "another.hip"
        self.other_src.write_text("// other\n")
        self.loaded = self.root / "kernel" / "build" / "executable.so"
        self.loaded.parent.mkdir(parents=True)
        self.loaded.write_text("so-v1")
        self.run = self.root / "runs" / "auto-iteration" / "2026-10-28-demo" / "profile"
        self.run.mkdir(parents=True)
        self.result = self.run / "result.json"
        self.result.write_text(json.dumps(
            {"node": "profile", "op": "demo", "fingerprint": {"gfx": "gfx938"}}))
        self.record()
    def record(self, src_older=60.0):
        record_manifest(self.src, self.loaded, self.run / "manifest.json", src_older=src_older)
    def gate(self):
        return ops_gate.Gate(self.root)
    def hook_rc(self, payload):
        cp = subprocess.run([sys.executable, "-I", str(self.hook)],
                            input=json.dumps(payload), capture_output=True,
                            text=True, cwd=str(self.root), timeout=180,
                            env={**os.environ, "OPS_GATE_TOOL_GATE": "off"})
        return cp.returncode, cp.stdout + cp.stderr
    def write_payload(self, path, tool="Edit"):
        return {"tool_name": tool, "tool_input": {"file_path": str(path)},
                "cwd": str(self.root)}
    def bash_payload(self, cmd):
        return {"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": str(self.root)}
    def bench(self, tag="c1"):
        eng = self.root / "Plugins" / "ops" / "engine" / "loop.py"
        return self.hook_rc(self.bash_payload(
            "%s -I %s -C %s run %s"
            % (sys.executable, eng, self.card, tag)))
    def commit(self):
        return self.hook_rc(self.bash_payload("git add -A && git commit -m 'x'"))

class Base(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="opsgate-")
        self.f = Fixture(self.td)
    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

class TestTriggers(Base):
    def test_write_kernel_source_is_gated(self):
        g = self.f.gate()
        self.assertEqual(g.classify(self.f.write_payload(self.f.src))[0], "write_source")
        self.assertEqual(g.classify(self.f.write_payload(self.f.other_src))[0], "write_source")
        perf = Path(self.td) / "tl" / "perf" / "k.py"
        perf.parent.mkdir(parents=True)
        perf.write_text("x = 1\n")
        self.assertEqual(g.classify(self.f.write_payload(perf))[0], "write_source")
    def test_fast_path_skips_ordinary_actions(self):
        self.assertFalse(ops_gate._worth_checking(self.f.bash_payload("ls -l")))
        self.assertFalse(ops_gate._worth_checking(self.f.bash_payload("git status")))
        self.assertFalse(ops_gate._worth_checking(
            self.f.write_payload(self.td + "/notes.txt", "Write")))
        self.assertFalse(ops_gate._worth_checking(
            {"tool_name": "Read", "tool_input": {"file_path": str(self.f.src)}}))
        self.assertTrue(ops_gate._worth_checking(self.f.write_payload(self.f.src)))
        self.assertTrue(ops_gate._worth_checking(self.f.bash_payload("git commit -m x")))
        self.assertTrue(ops_gate._worth_checking(self.f.bash_payload(
            "%s %s" % (sys.executable, self.f.card / "bench" / "ab.py"))))
    def test_bench_and_commit_are_gated(self):
        g = self.f.gate()
        self.assertEqual(g.classify(self.f.bash_payload(
            "%s %s" % (sys.executable, self.f.card / "bench" / "ab.py")))[0], "run_bench")
        self.assertEqual(g.classify(self.f.bash_payload(
            "python3 Plugins/ops/engine/loop.py -C x run c1"))[0], "run_bench")
        self.assertEqual(g.classify(self.f.bash_payload(
            "cd Plugins && git -C . commit -m 'x'"))[0], "git_commit")
        self.assertIsNone(g.classify(self.f.bash_payload(
            "python3 Plugins/ops/engine/loop.py -C x status"))[0])

class TestAcceptance(Base):
    def test_clean_state_passes(self):
        rc, out = self.f.bench()
        self.assertEqual(rc, 0, out)
        rc, out = self.f.commit()
        self.assertEqual(rc, 0, out)
    def test_edit_source_without_rebuild_blocks_bench(self):
        self.f.src.write_text("// v2 改了一行没重建\n")
        rc, out = self.f.bench()
        self.assertEqual(rc, 2, out)
        self.assertIn("sha256 与记录不符", out)
        self.assertIn("改完源码不重建就是这样被拦的", out)
    def test_rebuild_then_pass(self):
        self.f.src.write_text("// v2\n")
        self.assertEqual(self.f.bench()[0], 2)
        self.f.record()          # 重建 + 重新 record
        rc, out = self.f.bench()
        self.assertEqual(rc, 0, out)
    def test_direct_commit_is_checked(self):
        self.f.result.write_text("not json")
        rc, out = self.f.commit()
        self.assertEqual(rc, 2, out)
        self.assertIn("读不出来", out)
    def test_a_node_without_manifest_is_still_checked(self):
        (self.f.run / "manifest.json").unlink()
        self.f.result.write_text(json.dumps({"node": "profile"}))
        rc, out = self.f.commit()
        self.assertEqual(rc, 2, out)
        self.assertIn("缺字段 op, fingerprint", out)
if __name__ == "__main__":
    unittest.main(verbosity=2)

pytestmark = pytest.mark.integration
