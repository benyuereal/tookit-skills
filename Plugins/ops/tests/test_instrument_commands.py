#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""命令模板（playbook）的接受标准：占位符、转义、缺参报错。"""
import importlib.util
import sys
import unittest
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]


def _load():
    spec = importlib.util.spec_from_file_location(
        "_instr_cmd", str(REPO / "Plugins/ops/instrument/__init__.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestCommandTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load()

    def _case_test_status_quotes_paths_with_spaces(self):
        got = self.m.command("status", loop="/a b/loop.py", card="/c")
        self.assertEqual(got, "python3 -I '/a b/loop.py' -C /c status")

    def _case_test_run_appends_raw_extra(self):
        got = self.m.command("run", loop="/l.py", card="/c", tag="t",
                             extra=" --bench-std /x/y.json")
        self.assertEqual(got, "python3 -I /l.py -C /c run t --bench-std /x/y.json")

    def _case_test_explore(self):
        got = self.m.command("explore", repo="/r", card="/c")
        self.assertEqual(got, "python3 -I /r/scripts/tools/explore.py --card /c --apply")

    def _case_test_missing_key_is_loud(self):
        with self.assertRaises(KeyError):
            self.m.command("run", loop="/l.py", card="/c", tag="t")

    def _case_test_unknown_template_is_loud(self):
        with self.assertRaises(KeyError):
            self.m.command("no-such-command")

    def test_cases_matrix(self):
        run_unittest_cases(self)


class TestRenderTemplates(unittest.TestCase):
    """`render` 的约定：带后缀按原名读、只换 `{{key}}`（普通 `{}` 原样）、缺键空串。"""

    @classmethod
    def setUpClass(cls):
        cls.m = _load()

    def _case_test_suffix_template_is_read_as_is(self):
        # judge 的生成物源码：`{}` 是 Python 字面量，不能吞掉
        text = self.m.render("judge_runner.py", card="/c", repo="/r",
                             engine="/e", evidence="vendor_library")
        self.assertIn('CARD = Path(r"/c")', text)
        self.assertIn("or {}", text)
        self.assertNotIn("{{", text)

    def _case_test_missing_key_renders_empty(self):
        out = self.m.render("explore")          # 不传任何上下文
        self.assertNotIn("{{", out, "缺键必须渲染成空串，不能把占位符留在文本里")

    def _case_test_every_evidence_kind_has_a_note_template(self):
        """judge 的结论句模板按证据种类选；文件名里的 `-` 要换掉。

        2026-11-28 实测：`self-consistent-only` 少换一次就成了不存在的文件名，
        judge 在写完 judge.py 之后崩掉（只有 vendor 卡能跑）。
        """
        prompts = REPO / "Plugins/ops/instrument/prompts"
        for kind in ("self-consistent-only", "vendor_library"):
            f = prompts / ("calibration_note_%s.md" % kind.replace("-", "_"))
            self.assertTrue(f.is_file(), "缺结论句模板：%s" % f)
            self.m.render("calibration_note_" + kind.replace("-", "_"))

    def test_cases_matrix(self):
        run_unittest_cases(self)
