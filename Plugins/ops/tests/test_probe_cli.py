#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`loop.py probe` 的 CLI 契约测试（GPU 无关）。

probe 是探索通道：一次 bench 出数，**不进账本、不走六道门、永不可 claim**。
这里用一个假的 `bench/ab.py`（只写固定 JSON，绝不碰 GPU）验证：

  · rc=0，`claimable is False`，variant 数量/名字正确；
  · 不新建 `runs/loop/*.jsonl`（probe 不许污染账本）；
  · `--json` 的 stdout 能被 `json.load` 直接吃（ab.py 的杂音走 stderr）；
  · 缺 `--variants` → rc=2，且错误可读。

被测脚本：<repo>/Plugins/ops/engine/loop.py
"""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
LOOP_PY = REPO / "Plugins" / "ops" / "engine" / "loop.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


loop = _load("op_loop_probe_under_test", LOOP_PY)
loop.MEMORY_WRITE = False

# 假适配器：只按 argv 写固定 JSON，不 import torch、不碰卡。
# 故意往 stdout 打一行杂音，用来证明 --json 时它不会混进 stdout。
FAKE_AB = r'''#!/usr/bin/env python3
import argparse, json, sys
p = argparse.ArgumentParser()
p.add_argument("--json", required=True)
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--shape", default="s0")
p.add_argument("--variants", default="")
a, _unknown = p.parse_known_args()
tags = [t for t in a.variants.split(",") if t]
print("# fake ab noise: this must not reach probe --json stdout")
out = {
    "caliber": {"what": "op_call", "rounds": a.rounds, "timer": "hip_event"},
    "measure_mode": "event_isolated",
    "shape": {"shape": a.shape},
    "runs": [{"skv": 0, "base_ms": 0.2, "base_mad": 0.002,
              "variants": [{"tag": t, "ms": 0.16 + 0.01 * i, "mad": 0.001,
                            "delta_pct": -20.0, "significant": True,
                            "why": "fake"} for i, t in enumerate(tags)]}],
}
open(a.json, "w", encoding="utf-8").write(json.dumps(out))
sys.exit(0)
'''


class TestProbeCli(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.card = Path(self._td.name)
        (self.card / "bench").mkdir()
        (self.card / "bench" / "ab.py").write_text(FAKE_AB, encoding="utf-8")
        # 刻意不写 candidates.yaml：probe 不查候选登记，缺文件也得能跑。

    def tearDown(self):
        self._td.cleanup()

    def _main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch("sys.argv", ["loop.py", "-C", str(self.card), *argv]):
            rc = loop.main()
        return rc, out.getvalue(), err.getvalue()

    def _loop_ledger_files(self):
        d = self.card / "runs" / "loop"
        return list(d.glob("*.jsonl")) if d.exists() else []

    def test_probe_json_contract_and_no_ledger(self):
        rc, out, _err = self._main(
            "probe", "--variants", "a,b", "--shape", "tiny", "--json")
        self.assertEqual(rc, 0)
        doc = json.loads(out)                      # stdout 必须是纯 JSON
        self.assertIs(doc["claimable"], False)
        self.assertEqual([v["name"] for v in doc["variants"]], ["a", "b"])
        self.assertEqual(len(doc["variants"]), 2)
        self.assertEqual(doc["shape"], "tiny")
        self.assertEqual(doc["measure_mode"], "event_isolated")
        self.assertEqual(doc["card"], self.card.name)
        self.assertEqual(self._loop_ledger_files(), [])
        self.assertFalse((self.card / "runs" / "loop").exists())

    def test_missing_variants_is_rc2(self):
        rc, _out, err = self._main("probe", "--shape", "tiny", "--json")
        self.assertEqual(rc, 2)
        self.assertIn("--variants", err)

    def test_stdout_is_pure_json_despite_ab_noise(self):
        rc, out, err = self._main(
            "probe", "--variants", "only", "--shape", "tiny", "--json")
        self.assertEqual(rc, 0)
        doc = json.loads(out)                      # 杂音若混进 stdout 这里会炸
        self.assertEqual(doc["variants"][0]["name"], "only")
        self.assertIn("fake ab noise", err)        # ab.py 的进度走 stderr

    def test_rounds_are_forwarded(self):
        rc, out, _err = self._main(
            "probe", "--variants", "a", "--rounds", "5", "--json")
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        self.assertEqual(doc["variants"][0]["iters"], 5)

    def test_human_mode_prints_table(self):
        rc, out, _err = self._main("probe", "--variants", "a,b")
        self.assertEqual(rc, 0)
        self.assertIn("claimable=false", out)
        self.assertIn("variant", out)
        self.assertIn("a", out)
        self.assertIn("b", out)
        self.assertEqual(self._loop_ledger_files(), [])


if __name__ == "__main__":
    unittest.main()
