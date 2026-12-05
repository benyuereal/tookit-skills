#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L3「输出默认机器可读」的契约守卫。

两条规则：
  1. 带 `--json` 时，stdout 的**最后一行**必须能被 `json.loads`；
     写命令（impl-broken / direction-refuted / stalled / refute / verify /
     adopt）的末行统一是 `{ok, action, tag, why}`。
  2. `--json` 时 stdout **前面不允许有非 JSON 行**（日志走 stderr）。
     所以 `... --json | tail -1 | python3 -m json.tool` 永远能用。

被测入口：<repo>/Plugins/ops/engine/loop.py（`python3 -I` 直跑）。
GPU 无关：只调用会在起子进程之前返回的命令（enumerate/status/next/record/
claim 的拒绝路径、verify 的拒绝路径）。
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

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins" / "ops" / "engine" / "loop.py"


def _load_loop():
    spec = importlib.util.spec_from_file_location("_loop_json_contract", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_loop_json_contract"] = mod
    spec.loader.exec_module(mod)
    # 测试**不许**往真实 memory/ 写（与 test_loop.py 同一纪律）。
    mod.MEMORY_WRITE = False
    return mod


loop = _load_loop()

CARD_YAML = """\
directions:
  - id: occupancy
    statement: t
    status: open
    refutes: 0
candidates:
  - id: c1
    direction: occupancy
    status: pending
    priority: 1
refuted: []
"""


class TestJsonContract(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.card = Path(self._td.name)
        (self.card / "candidates.yaml").write_text(CARD_YAML, encoding="utf-8")

    def tearDown(self):
        self._td.cleanup()

    # ---------------------------------------------------------------- helpers
    def _main(self, *argv, card=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch("sys.argv",
                           ["loop.py", "-C", str(card or self.card), *argv]):
            rc = loop.main()
        return rc, out.getvalue(), err.getvalue()

    def _last(self, out):
        lines = [ln for ln in out.splitlines() if ln.strip()]
        self.assertTrue(lines, "stdout 是空的，没有契约行")
        return json.loads(lines[-1])

    def _fresh_card(self):
        d = Path(tempfile.mkdtemp())
        (d / "candidates.yaml").write_text(CARD_YAML, encoding="utf-8")
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        return d

    # ---------------------------------------------------------------- 只读命令
    def _case_test_next_json_is_last_line_and_pure(self):
        rc, out, _err = self._main("next", "--json")
        self.assertIn(rc, (0, 1))
        # 纯净性：首行就是 JSON，不能有中文日志前缀。
        self.assertTrue(out.splitlines()[0].startswith("{"),
                        "next --json 的 stdout 首行不是 '{': %r" % out[:80])
        doc = self._last(out)
        self.assertEqual(doc["card"], self.card.name)
        self.assertIn("action", doc)

    def _case_test_status_json_is_last_line_and_pure(self):
        rc, out, _err = self._main("status", "--json")
        self.assertEqual(rc, 0)
        self.assertTrue(out.splitlines()[0].startswith("{"))
        doc = self._last(out)
        self.assertEqual(doc["card"], self.card.name)
        self.assertIn("candidates", doc)

    def _case_test_enumerate_json_shape(self):
        rc, out, _err = self._main("enumerate", "--json")
        self.assertEqual(rc, 0)
        self.assertTrue(out.splitlines()[0].startswith("{"))
        doc = self._last(out)
        self.assertEqual(doc["card"], self.card.name)
        self.assertTrue(doc["surfaces"], "surfaces 不能为空（surfaces.yaml 有 17 条）")
        self.assertTrue(doc["scenarios"], "scenarios 不能为空")
        for s in doc["surfaces"]:
            self.assertEqual(
                {"id", "statement", "class", "cost", "law",
                 "status", "sealed", "dead_end", "refutes", "note"} - set(s), set())
        # 场景内的 surfaces 有真实优先序（scenarios.yaml 的书写顺序）。
        for sc in doc["scenarios"]:
            for item in sc["surfaces"]:
                self.assertIsInstance(item["priority"], int)
        # 已实测判死的攻击面必须如实标出，不能被当成推荐。
        dead = [s for s in doc["surfaces"] if s["id"] == "prefetch-depth-isa"]
        self.assertTrue(dead and dead[0]["dead_end"] is True)

    def _case_test_enumerate_json_marks_sealed_direction(self):
        card = self._fresh_card()
        (card / "candidates.yaml").write_text(
            "directions:\n"
            "  - {id: split-k, statement: t, status: open, refutes: 99}\n"
            "candidates: []\n"
            "refuted: []\n", encoding="utf-8")
        rc, out, _err = self._main("enumerate", "--json", card=card)
        self.assertEqual(rc, 0)
        doc = self._last(out)
        sealed = [s for s in doc["surfaces"] if s["id"] == "split-k"]
        self.assertTrue(sealed and sealed[0]["sealed"] is True)
        self.assertEqual(sealed[0]["status"], "SEALED")

    def _case_test_claim_json_without_tag_still_emits_line(self):
        # 验收命令就是 `claim --json`（不带 --tag）：stdout 仍须有契约行。
        rc, out, _err = self._main("claim", "--json")
        self.assertNotEqual(rc, 0)
        doc = self._last(out)
        self.assertFalse(doc["found"])
        self.assertEqual(doc["verdict"], "NO_RECORD")

    # ---------------------------------------------------------------- record
    def _case_test_record_json_path_exists(self):
        with mock.patch.object(loop._MODS["actions"], "_env_fingerprint",
                               return_value={"torch": "stub", "device": "cpu"}):
            rc, out, _err = self._main(
                "record", "--tag", "c1", "--impl", "bench/ab.py:f",
                "--ms", "1.25", "--command", "python3 bench/ab.py", "--json")
        self.assertEqual(rc, 0)
        doc = self._last(out)
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["tag"], "c1")
        self.assertEqual(doc["decision"], "RECORDED_EXTERNAL")
        p = Path(doc["path"])
        self.assertFalse(p.is_absolute(), "path 约定是相对路径")
        self.assertTrue((self.card / p).is_file(),
                        "record --json 的 path 指向的文件必须真的存在：%s" % p)

    def _case_test_record_json_reports_refusal(self):
        # 空 --command 会被硬拒（rc=2），失败也要给 {ok:false, why}。
        rc, out, _err = self._main(
            "record", "--tag", "c1", "--impl", "bench/ab.py:f",
            "--ms", "1.25", "--command", "", "--json")
        self.assertEqual(rc, 2)
        doc = self._last(out)
        self.assertFalse(doc["ok"])
        self.assertIn("command", doc["reason"])

    # ---------------------------------------------------------------- 写命令
    def _case_test_write_commands_emit_structured_last_line(self):
        cases = [
            (("impl-broken", "c1", "--reason", "算错"), "impl-broken", True),
            (("stalled", "c1", "--reason", "慢", "--what-changed", "换了 tile"),
             "stalled", True),
            (("refute", "c1"), "refute", False),
            (("verify", "--tag", "c1"), "verify", False),
            (("adopt", "c1"), "adopt", False),
        ]
        for argv, action, ok in cases:
            with self.subTest(action=action):
                card = self._fresh_card()
                rc, out, _err = self._main(*argv, "--json", card=card)
                doc = self._last(out)
                self.assertEqual(doc["action"], action)
                self.assertEqual(doc["tag"], "c1")
                self.assertEqual(doc["ok"], ok)
                self.assertIsInstance(doc["reason"], str)
                self.assertEqual(rc == 0, ok)
                # 纯净性：日志在 stderr，stdout 只有一行契约。
                self.assertTrue(out.splitlines()[0].startswith("{"))

    def _case_test_verify_success_json(self):
        """done_when 返回 0 时，末行必须是 {ok:true, action:'verify', tag}。"""
        card = self._fresh_card()
        (card / "candidates.yaml").write_text(
            "directions:\n"
            "  - {id: occupancy, statement: t, status: open, refutes: 0}\n"
            "candidates:\n"
            "  - id: c1\n"
            "    direction: occupancy\n"
            "    status: pending\n"
            "    priority: 1\n"
            "    done_when: 'exit 0'\n"
            "refuted: []\n", encoding="utf-8")
        rc, out, _err = self._main(
            "verify", "--tag", "c1", "--allow-no-record", "--json", card=card)
        self.assertEqual(rc, 0)
        doc = self._last(out)
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["action"], "verify")
        self.assertEqual(doc["tag"], "c1")

    def _case_test_run_child_output_does_not_reach_stdout(self):
        """`run --json` 的 bench 子进程是继承 fd 的；它的日志也必须走 stderr。"""
        card = self._fresh_card()
        ab = card / "_ab.json"
        script = card / "_noise.py"
        script.write_text(
            "import json, sys\n"
            "print('RUN-CHILD-NOISE')\n"
            "json.dump({'runs': []}, open(sys.argv[1], 'w'))\n",
            encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        # P3.3：--json 状态的真源在 engine/loop_output.py（loop.py 只是门面）
        loop._MODS["output"]._JSON_MODE = True
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                doc = loop.repeat_measure(
                    [sys.executable, str(script), str(ab)], ab, card, 1,
                    dict(**__import__("os").environ))
        finally:
            loop._MODS["output"]._JSON_MODE = False
        self.assertEqual(doc, {"runs": []})
        self.assertNotIn("RUN-CHILD-NOISE", out.getvalue())

    def _case_test_direction_refuted_emits_structured_last_line(self):
        card = self._fresh_card()
        rc, out, _err = self._main(
            "direction-refuted", "c1", "--reason", "不行", "--json",
            "--evidence", "kernel:单 kernel −0.84%",
            "--evidence", "e2e:端到端 +3.2%", card=card)
        self.assertEqual(rc, 0)
        doc = self._last(out)
        self.assertEqual(doc["action"], "direction-refuted")
        self.assertTrue(doc["ok"])

    def test_cases_matrix(self):
        run_unittest_cases(self)


if __name__ == "__main__":
    unittest.main()
