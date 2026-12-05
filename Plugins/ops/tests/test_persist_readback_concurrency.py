#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist 读回校验：并发写导致「更新更晚」不算失败。

## 为什么（真臂 attempt-25 实测，2026-12-05 07:48）

仓库卡同时被两个 agent 写：本轮 persist 写 base.ts=21:54:01，另一个 agent 随后
写 21:57:05 → 读回校验判 mismatch → 整轮 `invalid:persist`（其实写回成功且被推进）。
只有「更旧/没写」才说明本轮写回丢了。
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
PERSIST = REPO / "Plugins/ops/engine/persist.py"


def _load():
    spec = importlib.util.spec_from_file_location("_persist_rb_test", str(PERSIST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()


class TestTsAtLeast(unittest.TestCase):
    def _case_test_newer_ok(self):
        assert P._ts_at_least("2026-12-04T21:57:05", "2026-12-03T21:54:01")

    def _case_test_equal_ok(self):
        assert P._ts_at_least("2026-12-04T21:54:01", "2026-12-04T21:54:01")

    def _case_test_older_fails(self):
        assert not P._ts_at_least("2026-12-03T21:54:01", "2026-12-04T21:57:05")

    def _case_test_unparsable_is_strict(self):
        assert P._ts_at_least("abc", "abc")
        assert not P._ts_at_least("abc", "2026-12-04T21:57:05")

    def test_cases_matrix(self):
        run_unittest_cases(self)


class TestReadbackConcurrency(unittest.TestCase):
    def _card(self, tmp, ts):
        card = Path(tmp) / "op-x"
        (card / "baselines").mkdir(parents=True)
        (card / "baselines/base.json").write_text(json.dumps(
            {"base": "impl-x", "ms": 0.1, "ts": ts}), encoding="utf-8")
        return card

    def test_newer_base_ts_accepted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            card = self._card(d, "2026-12-04T21:57:05")
            rb = P.verify_readback(card, expected={"base_ts": "2026-12-03T21:54:01"})
        self.assertTrue(rb.get("ok"), rb)

    def test_older_base_ts_flagged(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            card = self._card(d, "2026-12-02T00:00:00")
            rb = P.verify_readback(card, expected={"base_ts": "2026-12-03T21:54:01"})
        self.assertFalse(rb.get("ok"), rb)


if __name__ == "__main__":
    unittest.main()
