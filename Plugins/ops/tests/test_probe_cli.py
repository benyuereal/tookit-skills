#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`loop.py probe` 的 CLI 契约测试（GPU 无关）。

probe 是探索通道：一次 bench 出数，**不进账本、不走六道门、永不可 claim**。
这里用一个假的 `bench/ab.py`（只写固定 JSON，绝不碰 GPU）验证：

  · rc=0，`claimable is False`，variant 数量/名字正确；
  · 不新建 `runs/loop/*.jsonl`（probe 不许污染账本）；
  · `--json` 的 stdout 能被 `json.load` 直接吃（ab.py 的杂音走 stderr）；
  · 缺 `--variants` → rc=2，且错误可读；
  · **请求 N 个只回来 M 个时，N−M 个进 `skipped` 且原因非空**（不许静默丢）；
  · 一个都没测到 → rc=2，`variants==[]`，`skipped` 列全。

被测脚本：<repo>/Plugins/ops/engine/loop.py
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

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
# 用两个环境变量控制「返回哪些变体」与「怎么解释跳过」：
#   FAKE_AB_RETURN=     只返回这些 tag（不设=全返回；设为空=一个都不返回）
#   FAKE_AB_SKIP_NOTE=  对没返回的 tag 往 stderr 打 `variant=<t> 跳过: <note>`
FAKE_AB = r'''#!/usr/bin/env python3
import argparse, json, os, sys
p = argparse.ArgumentParser()
p.add_argument("--json", required=True)
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--shape", default="s0")
p.add_argument("--variants", default="")
a, _unknown = p.parse_known_args()
tags = [t for t in a.variants.split(",") if t]
print("# fake ab noise: this must not reach probe --json stdout")
only = os.environ.get("FAKE_AB_RETURN")
if only is not None:
    keep = {t for t in only.split(",") if t}
    note = os.environ.get("FAKE_AB_SKIP_NOTE")
    for t in tags:
        if t not in keep and note:
            print("variant=%s 跳过: %s" % (t, note), file=sys.stderr)
    tags = [t for t in tags if t in keep]
out = {
    "caliber": {"what": "op_call", "rounds": a.rounds, "timer": "hip_event"},
    "measure_mode": "event_isolated",
    "shape": {"shape": a.shape},
    "runs": [{"skv": 0, "base_ms": 0.2, "base_mad": 0.002,
              "variants": [{"tag": t, "ms": 0.16 + 0.01 * i, "mad": 0.001,
                            "delta_pct": -20.0, "significant": True,
                            "reason": "fake"} for i, t in enumerate(tags)]}],
}
open(a.json, "w", encoding="utf-8").write(json.dumps(out))
sys.exit(0 if tags else 1)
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

    def _case_test_probe_json_contract_and_no_ledger(self):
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

    def _case_test_missing_variants_is_rc2(self):
        rc, _out, err = self._main("probe", "--shape", "tiny", "--json")
        self.assertEqual(rc, 2)
        self.assertIn("--variants", err)

    def _case_test_stdout_is_pure_json_despite_ab_noise(self):
        rc, out, err = self._main(
            "probe", "--variants", "only", "--shape", "tiny", "--json")
        self.assertEqual(rc, 0)
        doc = json.loads(out)                      # 杂音若混进 stdout 这里会炸
        self.assertEqual(doc["variants"][0]["name"], "only")
        self.assertIn("fake ab noise", err)        # ab.py 的进度走 stderr

    def _case_test_rounds_are_forwarded(self):
        rc, out, _err = self._main(
            "probe", "--variants", "a", "--rounds", "5", "--json")
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        self.assertEqual(doc["variants"][0]["iters"], 5)

    def _case_test_human_mode_prints_table(self):
        rc, out, _err = self._main("probe", "--variants", "a,b")
        self.assertEqual(rc, 0)
        self.assertIn("claimable=false", out)
        self.assertIn("variant", out)
        self.assertIn("a", out)
        self.assertIn("b", out)
        self.assertEqual(self._loop_ledger_files(), [])

    # ------------------------------------------------ 薄不能丢信息（skipped）

    def _main_env(self, env, *argv):
        with mock.patch.dict(os.environ, {k: str(v) for k, v in env.items()}):
            return self._main(*argv)

    def _case_test_partial_return_reports_missing_with_reason(self):
        """请求 a,b，ab 只回 a → skipped 恰有 b，reason 非空，rc=0。"""
        rc, out, _err = self._main_env(
            {"FAKE_AB_RETURN": "a"},
            "probe", "--variants", "a,b", "--shape", "tiny", "--json")
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        self.assertEqual([v["name"] for v in doc["variants"]], ["a"])
        self.assertEqual([s["name"] for s in doc["skipped"]], ["b"])
        self.assertTrue(doc["skipped"][0]["reason"].strip())

    def _case_test_all_missing_is_rc2_and_lists_every_name(self):
        """ab 一个都不回 → rc=2，variants==[]，skipped 名字齐全。"""
        rc, out, err = self._main_env(
            {"FAKE_AB_RETURN": ""},
            "probe", "--variants", "a,b", "--shape", "tiny", "--json")
        self.assertEqual(rc, 2)
        doc = json.loads(out)
        self.assertEqual(doc["variants"], [])
        self.assertEqual([s["name"] for s in doc["skipped"]], ["a", "b"])
        self.assertTrue(all(s["reason"].strip() for s in doc["skipped"]))
        self.assertIn("一个都没测到", err)

    def _case_test_skipped_field_is_empty_list_when_all_returned(self):
        """全部回来时 `skipped` 字段恒在，值为 []（不省略）。"""
        rc, out, _err = self._main(
            "probe", "--variants", "a", "--shape", "tiny", "--json")
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        self.assertIn("skipped", doc)
        self.assertEqual(doc["skipped"], [])

    def _case_test_skip_reason_prefers_ab_stderr_note(self):
        """ab.py 自己在 stderr 说的跳过原因，原样带上。"""
        note = "缺 kernels/mr4.so —— 先编译"
        rc, out, _err = self._main_env(
            {"FAKE_AB_RETURN": "a", "FAKE_AB_SKIP_NOTE": note},
            "probe", "--variants", "a,b", "--shape", "tiny", "--json")
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        self.assertEqual(doc["skipped"], [{"name": "b", "reason": note}])

    def _case_test_missing_so_reason_from_hip_variants(self):
        """ab.py 没说明时，按 `_common.py` 的 HIP_VARIANTS 判 .so 缺失。"""
        (self.card / "_common.py").write_text(
            "HIP_VARIANTS = {'a': ('a.so', 'fused_a')}\n", encoding="utf-8")
        (self.card / "kernels").mkdir()
        rc, out, _err = self._main_env(
            {"FAKE_AB_RETURN": ""},
            "probe", "--variants", "a", "--shape", "tiny", "--json")
        self.assertEqual(rc, 2)
        doc = json.loads(out)
        self.assertEqual(doc["skipped"][0]["name"], "a")
        self.assertIn("a.so", doc["skipped"][0]["reason"])
        self.assertIn("不存在", doc["skipped"][0]["reason"])

    def _case_test_human_mode_prints_skipped_line(self):
        note = "kernels/mr4.so 不存在（需先编译）"
        rc, out, _err = self._main_env(
            {"FAKE_AB_RETURN": "a", "FAKE_AB_SKIP_NOTE": note},
            "probe", "--variants", "a,b")
        self.assertEqual(rc, 0)
        self.assertIn("跳过 1 个：b —— %s" % note, out)

    @unittest.skipUnless(
        os.environ.get("OPS_PROBE_REAL_GPU") == "1",
        "真实卡回归要跑 GPU；设 OPS_PROBE_REAL_GPU=1 启用（仓库默认不跑 GPU）")
    def test_real_card_mr4_missing_is_reported(self):
        """真卡上 mr4.so 缺失时，probe 必须把 fa-rms-mr4 列进 skipped。"""
        card = REPO / "Plugins" / "ops" / "skills" / "op-fused-add-rmsnorm"
        if (card / "kernels" / "mr4.so").is_file():
            self.skipTest("mr4.so 已存在（mr4 能跑）：本断言不适用")
        out_, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out_), contextlib.redirect_stderr(err), \
                mock.patch("sys.argv", [
                    "loop.py", "-C", str(card), "probe",
                    "--variants", "fa-rms-mr2,fa-rms-mr4",
                    "--shape", "decode-m32", "--rounds", "1", "--json"]):
            rc = loop.main()
        doc = json.loads(out_.getvalue())
        self.assertIn("fa-rms-mr4", [s["name"] for s in doc["skipped"]])
        self.assertIn("fa-rms-mr2", [v["name"] for v in doc["variants"]])

    def test_cases_matrix(self):
        run_unittest_cases(self)


if __name__ == "__main__":
    unittest.main()
