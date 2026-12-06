#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""性能交付门的守卫：**claim 必须对「性能未达标」说 FAIL**。

## 为什么（一次真实失败）

真 Claude 臂 `attempt-8`（2026-12-05 20:50，budget 2400s 只用了 1068s）：
引擎已经按业主口径在 `loop.py next` 首屏打出

    性能目标  带宽 19.1%/70%（下界）  算力 41.9%/75%  达成率 41.9%/70%  → 未达标，还有 1 项

可 agent 仍然在踩过 `must_beat`（0.1824 / 0.2880）后收工，最后一句话是
「两档都超过了 impl-a 的目标线…已完成」，而 `loop.py claim --tag impl-hip`
给的是 **PASS**。根因不是 agent 不听话，是**这道门只做到「显示」，没做到「拦截」**：
`claim` 是「这条记录能不能算数」的唯一机器裁决，而它根本不知道性能目标存在。

所以本文件守四条：

| # | 判据 | 反例 |
|---|---|---|
| ① | 性能 `short` → claim **FAIL** | attempt-8：41.9% 也 PASS |
| ② | **没有例外开关**：旧 `--allow-short` 参数传进来也必须 FAIL | attempt-11：agent 读源码翻出后门自写理由绕过 |
| ③ | CLI 不再接受 `--allow-short` / `--short-reason` | 参数还在就等于门还在 |
| ④ | `unknown` / 模块不可用 → **不阻断** | 把缺数据的卡永久锁死 |

外加一条契约：**不许新增 check 行**。`checks` 的 key 集合是既有契约
（五项 + `stamp`），性能结论走 `reasons`（与 `claim_gate` 失败同一机制）。
"""
import contextlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins/ops/engine/loop.py"
REAL_CARD = REPO / "Plugins/ops/skills/op-moe-layer-l1"

GOOD_CALIBER = {"what": "op_call", "alloc": "false", "state": "hot",
                "shape": "s128k32768", "device": "gfx938"}

#: 五项阻断判据 + stamp 的 key 集合（**既有契约**，本文件反向钉死它）。
CHECK_KEYS = {"caliber", "reproducible", "impl", "env", "evidence"}


def _load_loop():
    spec = importlib.util.spec_from_file_location("_loop_perf_gate", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_loop_perf_gate"] = mod
    spec.loader.exec_module(mod)
    return mod


def _record(**over):
    r = {"ts": "2026-12-05T00:00:00", "card": "tmp", "tag": "impl-hip",
         "skv": 32768, "base_ms": 0.1848, "base_mad": 0.004,
         "cand_ms": 0.16272, "mad": 0.003, "delta_pct": -11.95,
         "decision": "ACCEPTED_BITEXACT", "reason": "显著",
         "caliber": dict(GOOD_CALIBER), "significant": True, "acc_ok": True,
         "evidence_kind": "vendor_library",
         "measure_mode": "event_batched",
         "command": "python3 -I skill/Plugins/ops/engine/loop.py -C <卡> run impl-hip",
         "impl": "baselines/impl-hip.py:moe_layer",
         "env": {"torch": "2.4.0", "hip": "6.0", "device": "gfx938"}}
    r.update(over)
    return r


def _card(root, roofline, record=None):
    card = Path(root) / "op-moe-layer-l1"
    (card / "runs" / "loop").mkdir(parents=True, exist_ok=True)
    (card / "roofline.json").write_text(
        json.dumps(roofline, ensure_ascii=False), encoding="utf-8")
    (card / "runs" / "loop" / "20261205.jsonl").write_text(
        json.dumps(record or _record(), ensure_ascii=False) + "\n",
        encoding="utf-8")
    return card


#: 真卡 clone 的 roofline（数值取自 attempt-7/8 实测：达成率 41.9% → short）
SHORT_ROOF = {"shape": {"M": 160, "N": 4096, "K": 2048}, "bound": "memory",
              "achieved_tf": 89.67, "achievable_tf": 213.9,
              "bw_gbs": 800.0, "peak_bw_gbs": 1600.0}
#: 达标：达成率 75% ≥ 70%，且未触顶
MET_ROOF = {"shape": {"M": 160}, "bound": "mixed",
            "achieved_tf": 150.0, "achievable_tf": 200.0}
#: 不可判定：只有结构性字段，没有任何实测
UNKNOWN_ROOF = {"layer": "implementation", "binding": "occupancy",
                "bound": "mixed"}


class TestClaimPerfGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = _load_loop()

    def _claim(self, card, tag="impl-hip", **kw):
        kw.setdefault("json", True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.loop.cmd_claim(SimpleNamespace(card=card, tag=tag, **kw))
        out = json.loads(buf.getvalue().strip().splitlines()[-1])
        return rc, out

    # ── ① short → FAIL ────────────────────────────────────────────────
    def _case_test_short_perf_fails_claim_on_real_card_clone(self):
        """真卡克隆（达成率 41.9%）+ 五项齐全的记录 → 仍须 FAIL。"""
        tmp = Path(tempfile.mkdtemp(prefix="claimperf-"))
        try:
            card = tmp / "op-moe-layer-l1"
            shutil.copytree(REAL_CARD, card)
            # 真卡 `<卡>/runs/` 是**活数据**（别的实验会往里写）→ 拷进来后清掉，
            # 只留本用例自己写的这一条，避免「取 recs[-1] 拿到别人的记录」的脆性。
            for old_rec in (card / "runs" / "loop").glob("*.jsonl"):
                old_rec.unlink()
            (card / "roofline.json").write_text(json.dumps(SHORT_ROOF),
                                                encoding="utf-8")
            (card / "runs" / "loop").mkdir(parents=True, exist_ok=True)
            # ★ P4-B（2026-12-06）：真卡里的 `impl-hip` 是 purpose=calibration
            # 的豁免件 —— claim 现在会被 purpose 硬拒（豁免件不参与主张面）。
            # 本用例测的是**性能门**，不是 purpose，所以换一条 performance 候选
            # 的 tag（`impl-fastmath`），让五项照旧全过、FAIL 只能来自性能门。
            (card / "runs" / "loop" / "20261205.jsonl").write_text(
                json.dumps(_record(tag="impl-fastmath"), ensure_ascii=False) + "\n",
                encoding="utf-8")
            ev = self.loop._engine("perf_targets").evaluate(card)
            self.assertEqual(ev["verdict"], "short", ev)     # 前置：真是 short
            rc, out = self._claim(card, tag="impl-fastmath")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        self.assertEqual(out["verdict"], "FAIL", out)
        self.assertNotEqual(rc, 0)
        self.assertIn("perf_target_not_met", out["reasons"])
        # 五项本身是过的 —— 说明 FAIL 的来源确实是性能门，不是别的项
        failed = [c["key"] for c in out["checks"] if not c["passed"] and c.get(
            "blocking", True)]
        self.assertEqual(failed, [], "五项本就该过，否则这条用例测不出性能门")
        # 契约：checks 的 key 集合仍是五项 + stamp（**不许加新行**）
        self.assertEqual({c["key"] for c in out["checks"]} - {"stamp"}, CHECK_KEYS)

    # ── ② 没有例外通道：旧参数传进来也必须 FAIL ─────────────────────
    def _case_test_short_cannot_be_bypassed_by_legacy_allow_attrs(self):
        """旧调用方若还传 allow_short/short_reason，**必须**照样 FAIL。

        真臂 attempt-11 实测：agent 读 `loop.py` 源码翻出 `--allow-short`，
        自写一句理由就绕过性能门 → 业主裁定删掉该通道。这条用例是**回归锁**：
        即使有人把旧参数塞进 Namespace，也不能让 `short` 变 PASS。
        """
        tmp = Path(tempfile.mkdtemp(prefix="claimperf-"))
        try:
            card = _card(tmp, SHORT_ROOF)
            rc, out = self._claim(card, allow_short=True,
                                  short_reason="我赶时间，先交了")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(out["verdict"], "FAIL", out)
        self.assertNotEqual(rc, 0)
        self.assertIn("perf_target_not_met", out["reasons"])
        self.assertEqual(
            [r for r in out["reasons"] if "perf_short" in str(r)], [],
            "不许再出现 perf_short_accepted / perf_short_requires_reason")

    # ── ③ CLI 层面也必须没有这两个参数 ──────────────────────────────
    def _case_test_claim_cli_rejects_allow_short(self):
        """`claim --allow-short` 必须 argparse 直接拒绝（rc=2）。"""
        p = subprocess.run(
            [sys.executable, "-I", str(LOOP), "-C", "/tmp",
             "claim", "--tag", "x", "--allow-short"],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("unrecognized arguments", p.stderr + p.stdout)

    # ── ④ met / unknown / 模块不可用 → 不阻断 ────────────────────────
    def _case_test_met_perf_passes_without_perf_reason(self):
        tmp = Path(tempfile.mkdtemp(prefix="claimperf-"))
        try:
            card = _card(tmp, MET_ROOF)
            # 前置：夹具必须真的是 met，否则这条用例在验别的东西（假绿）
            ev = self.loop._engine("perf_targets").evaluate(card)
            self.assertEqual(ev["verdict"], "met", ev)
            rc, out = self._claim(card)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(out["verdict"], "PASS", out)
        self.assertEqual([r for r in out["reasons"] if "perf" in str(r)], [])

    def _case_test_unknown_perf_passes_not_blocked(self):
        """缺数据 ≠ 未达标：不许把缺 roofline 实测的卡永久锁死。"""
        tmp = Path(tempfile.mkdtemp(prefix="claimperf-"))
        try:
            card = _card(tmp, UNKNOWN_ROOF)
            ev = self.loop._engine("perf_targets").evaluate(card)
            self.assertEqual(ev["verdict"], "unknown", ev)
            rc, out = self._claim(card)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(out["verdict"], "PASS", out)
        self.assertEqual([r for r in out["reasons"] if "perf" in str(r)], [])

    def _case_test_missing_perf_targets_module_does_not_block(self):
        """模块不可用 → 保持原行为（不阻断、也不抛）。"""
        tmp = Path(tempfile.mkdtemp(prefix="claimperf-"))
        try:
            card = _card(tmp, SHORT_ROOF)
            # P3.3：cmd_claim 搬到 engine/loop_actions.py，补丁要打在实现模块上
            with mock.patch.object(self.loop._MODS["actions"], "_engine",
                                   lambda name: None):
                rc, out = self._claim(card)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(out["verdict"], "PASS", out)
        self.assertEqual([r for r in out["reasons"] if "perf" in str(r)], [])

    def test_cases_matrix(self):
        run_unittest_cases(self)


if __name__ == "__main__":
    unittest.main()
