#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`scripts/opbench.py::timeit` 发收据的模块化测试（L2a）。

判据绑在**产物**上：官方计时入口返回数字时，必须自己留下一张收据；
调用者写不了收据 —— 这就是「有痕迹才可信」。

    1. 有卡时调用 → `runs/receipts/` 多一张，字段齐（含 measure_mode）
    2. 无卡时调用 → 不写收据，返回 `receipt_skipped: "no card"`（不编假 card）
    3. 写出的收据能被 `receipts.check_number()` 认（ok）
    4. 收据的 `run_stdout_sha256` 与**本次** stdout 一致（换一次 stdout 就对不上）

无 GPU 依赖：计时用例显式用 `wall_clock` 口径。
"""
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


opbench = _load("opbench_receipts_under_test", REPO / "scripts" / "opbench.py")
receipts = _load("opbench_receipts_engine", REPO / "Plugins/ops/engine/receipts.py")

CARD_NAME = "op-test-card"


class TestOpbenchTimeitReceipt(unittest.TestCase):
    """每个用例一张干净的临时卡（含 candidates.yaml = 卡根标记）。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="opbench-rcpt-"))
        self.card = self.tmp / CARD_NAME
        self.card.mkdir()
        (self.card / "candidates.yaml").write_text(
            "defaults:\n  base: impl-a\n  rounds: 1\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _timeit(self, fn=None, **kw):
        kw.setdefault("warmup", 1)
        kw.setdefault("iters", 3)
        kw.setdefault("repeats", 2)
        kw.setdefault("measure_mode", "wall_clock")
        return opbench.timeit(fn or (lambda: sum(range(100))), **kw)

    def _recs(self, card=None):
        d = receipts.receipts_dir(card or self.card)
        return sorted(d.glob("*.json")) if d.is_dir() else []

    def _case_test_1_writes_receipt_with_required_fields(self):
        """防：官方计时入口计时却不发收据（数字因此不可 claim）。

        同时验证「卡从 cwd 往上找」：cwd 在卡的深层子目录、不显式传 card，
        也必须认到上面那张卡并把收据写进它。
        """
        before = len(self._recs())
        nested = self.card / "scratch" / "deep"
        nested.mkdir(parents=True)
        t = self._timeit(cwd=nested, shape="pub-2048",
                         base_variant="impl-a", cand_variant="impl-b")
        self.assertNotIn("receipt_skipped", t)
        self.assertIn("receipt_path", t)
        self.assertEqual(t.get("card"), str(self.card), "必须从 cwd 往上认出这张卡")
        recs = self._recs()
        self.assertEqual(len(recs), before + 1, "有卡时必须新增一张收据")
        rec = json.loads(recs[-1].read_text(encoding="utf-8"))
        for field in receipts.REQUIRED_FIELDS:
            self.assertIn(field, rec, "收据缺必需字段 %s" % field)
        self.assertEqual(rec["measure_mode"], "wall_clock")   # 口径必须写进收据
        self.assertEqual(rec["issued_by"], "opbench.timeit")
        self.assertEqual(rec["card"], CARD_NAME)
        self.assertAlmostEqual(float(rec["cand_ms"]), float(t["median_ms"]),
                               places=12)
        self.assertTrue(rec["run_stdout_sha256"])             # 与本次 stdout 绑定

    def _case_test_2_without_card_skips_receipt(self):
        """防：没卡时编一张假 card / 往随便哪里写收据（必须显式标 diagnostic）。"""
        plain = self.tmp / "plain-dir"
        plain.mkdir()
        t = self._timeit(cwd=plain, card=None)
        self.assertEqual(t.get("receipt_skipped"), "no card")
        self.assertNotIn("receipt_path", t)
        self.assertFalse((plain / "runs").exists(), "不许凭空建收据目录")
        self.assertFalse((plain / "candidates.yaml").exists(), "不许编假卡")
        self.assertEqual(list(plain.rglob("receipts")), [])

    def _case_test_3_receipt_recognized_by_check_number(self):
        """防：timeit 写的收据和 check_number 的判据不是同一套（互相不认）。"""
        t = self._timeit(card=self.card)
        verdict = receipts.check_number(self.card, t["median_ms"],
                                        measure_mode=t["measure_mode"])
        self.assertTrue(verdict["ok"], verdict)
        self.assertEqual(verdict["reason"], "ok")
        self.assertEqual(verdict["receipts"][0]["issued_by"], "opbench.timeit")

    def _case_test_4_receipt_bound_to_this_run_stdout(self):
        """防：借旧收据证新数 —— 指纹必须钉在**这一次** stdout 上。"""
        def fn_printing(text):
            def fn():
                print(text)
                return 1
            return fn

        t1 = self._timeit(fn_printing("stdout-A"), card=self.card, warmup=0,
                          iters=2, repeats=1)
        rec1 = json.loads(Path(t1["receipt_path"]).read_text(encoding="utf-8"))
        self.assertEqual(
            rec1["run_stdout_sha256"],
            hashlib.sha256(t1["stdout"].encode("utf-8")).hexdigest(),
            "收据的 stdout sha 必须等于本次捕获的 stdout")

        t2 = self._timeit(fn_printing("stdout-B"), card=self.card, warmup=0,
                          iters=2, repeats=1)
        rec2 = json.loads(Path(t2["receipt_path"]).read_text(encoding="utf-8"))
        self.assertEqual(
            rec2["run_stdout_sha256"],
            hashlib.sha256(t2["stdout"].encode("utf-8")).hexdigest())
        self.assertNotEqual(rec1["run_stdout_sha256"], rec2["run_stdout_sha256"],
                            "换一次 stdout 收据指纹必须变")
        self.assertNotEqual(
            rec1["run_stdout_sha256"],
            hashlib.sha256(t2["stdout"].encode("utf-8")).hexdigest(),
            "旧收据不得被新一次 stdout 复用")

    def test_cases_matrix(self):
        run_unittest_cases(self)


if __name__ == "__main__":
    unittest.main(verbosity=2)
