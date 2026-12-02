#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可问责边界（L1–L4）的验收测试。

业主定的判据：**不是"工具跑出数了吗"，是"工具真的参与了判定，还是被绕过了"**。
三个变异必须分别变红：假收据 / 删收据目录 / 口径不一致。

| 层 | 机制 | 本文件覆盖 |
|---|---|---|
| L1 | 写权边界（执行自由、伪造不自由）| `TestL1WriteBoundary` |
| L2 | 引擎发收据 | `TestL2Receipts` |
| L3 | 三出口溯源（`receipts_missing` / `unbacked_number` / `caliber_mismatch`）| `TestL3Exit` |
| L4 | 按时间拦的进度门 | `TestL4BudgetGate` |
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
HOOKS = REPO / "Plugins" / "ops" / "hooks"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def receipts():
    return _load(ENGINE / "receipts.py", "_acct_receipts")


@pytest.fixture(scope="module")
def guard():
    return _load(ENGINE / "guard.py", "_acct_guard")


@pytest.fixture(scope="module")
def gate():
    return _load(HOOKS / "ops_gate.py", "_acct_gate")


@pytest.fixture
def card(tmp_path):
    c = tmp_path / "op-acct-card"
    c.mkdir()
    (c / "candidates.yaml").write_text("defaults:\n  base: x\n", encoding="utf-8")
    return c


def _mk_receipt(receipts, card, **kw):
    d = dict(issued_by="loop.py::run", card=card.name,
             measure_mode="event_batched", base_ms=0.1521, cand_ms=0.1483,
             iters=70, warmup=10, shape="pub-2048",
             base_variant="impl-a", cand_variant="impl-b",
             run_stdout="stdout-1")
    d.update(kw)
    r = receipts.build(**d)
    receipts.write(card, r)
    return r


# ═══════════════════════════════════════════════════════════ L1 写权边界
class TestL1WriteBoundary:
    def test_blocks_ledger_write(self, guard, card):
        """防：伪造账本（=伪造"引擎测过"）。"""
        assert guard.engine_artifact_reason(card / "runs" / "loop" / "x.jsonl")

    def test_blocks_deliverable_write(self, guard, card):
        """防：手写 bench_std.json 冒充交付物。"""
        assert guard.engine_artifact_reason(card / "results" / "bench_std.json")

    def test_blocks_receipt_write(self, guard, card):
        """防：伪造收据（收据是"这数可信"的唯一凭证）。"""
        assert guard.engine_artifact_reason(card / "runs" / "receipts" / "x.json")

    def test_allows_own_script_write(self, guard, card):
        """**关键回归**：写自己的分析脚本必须放行（业主否掉了"脚本白名单"）。"""
        assert not guard.engine_artifact_reason(card / "scripts" / "probe_kernels.py")

    def test_allows_running_probe_script(self, guard):
        """**关键回归**：执行不再被拦（旧黑名单只拦 ab.py/acc_probe.py，绕得过）。"""
        assert guard.guard_no_bench("python3 scripts/probe_kernels.py") is None
        assert guard.guard_no_bench("python3 bench/ab.py --help") is None

    def test_no_exec_blacklist(self, guard):
        """防：有人把 `_EXEC_TARGETS` 黑名单加回来。"""
        assert not hasattr(guard, "_EXEC_TARGETS")

    def test_normalization_blocks_bypass(self, guard, card):
        """防：`runs/loop/../loop/x.jsonl` 归一化绕过。"""
        assert guard.engine_artifact_reason(
            card / "runs" / "loop" / ".." / "loop" / "x.jsonl")

    def test_hook_blocks_artifact_write(self, gate, card):
        """真 hook 路径：写引擎产物 → BLOCK。"""
        payload = {"tool_name": "Write",
                   "tool_input": {"file_path": str(card / "runs/loop/x.jsonl")}}
        rc, why = gate._guard_artifact_write(payload)
        assert rc == gate.BLOCK and "engine_artifact_write" in why

    def test_hook_allows_probe_write(self, gate, card):
        """真 hook 路径：写自己的脚本 → 放行。"""
        payload = {"tool_name": "Write",
                   "tool_input": {"file_path": str(card / "scripts/probe.py")}}
        rc, _ = gate._guard_artifact_write(payload)
        assert rc == gate.ALLOW


# ═══════════════════════════════════════════════════════════ L2 发收据
class TestL2Receipts:
    def test_write_and_load(self, receipts, card):
        """防：收据写不出/读不回（那 L3 全部误报 receipts_missing）。"""
        _mk_receipt(receipts, card)
        recs, problems = receipts.load_all(card)
        assert len(recs) == 1 and not problems
        assert recs[0]["measure_mode"] == "event_batched"

    def test_receipt_binds_stdout(self, receipts, card):
        """防：借旧收据证新数 —— 收据与当次 stdout 绑定。"""
        a = receipts.build(issued_by="x", card="c", measure_mode="event_batched",
                           cand_ms=0.1, run_stdout="A")
        b = receipts.build(issued_by="x", card="c", measure_mode="event_batched",
                           cand_ms=0.1, run_stdout="B")
        assert a["run_stdout_sha256"] != b["run_stdout_sha256"]

    def test_required_fields_enforced(self, receipts, card):
        """防：残缺收据被当有效。"""
        with pytest.raises(ValueError):
            receipts.write(card, {"schema": 1, "receipt_id": "x"})

    def test_directory_digest(self, receipts, card):
        """防：收据目录被悄悄改动（指纹可发现）。"""
        _mk_receipt(receipts, card)
        d1 = receipts.directory_digest(card)
        _mk_receipt(receipts, card, cand_ms=0.1470)
        d2 = receipts.directory_digest(card)
        assert d1["count"] == 1 and d2["count"] == 2
        assert d1["sha256"] != d2["sha256"]


# ═══════════════════════════════════════════════════════ L3 三出口溯源
class TestL3Exit:
    def test_ok_when_backed(self, receipts, card):
        """正例：有收据 → ok。"""
        _mk_receipt(receipts, card)
        r = receipts.check_number(card, 0.1483, measure_mode="event_batched")
        assert r["ok"] and r["reason"] == "ok"

    def test_receipts_missing(self, receipts, card):
        """**变异 2**：删掉收据目录/没有任何收据 → `receipts_missing`。"""
        r = receipts.check_number(card, 0.1483, measure_mode="event_batched")
        assert not r["ok"] and r["reason"] == "receipts_missing"

    def test_unbacked_number(self, receipts, card):
        """**变异 1 的一半**：数没有对应收据 → `unbacked_number`。"""
        _mk_receipt(receipts, card)
        r = receipts.check_number(card, 0.9, measure_mode="event_batched")
        assert not r["ok"] and r["reason"] == "unbacked_number"

    def test_caliber_mismatch(self, receipts, card):
        """**变异 3**：收据口径与声明口径不同 → `caliber_mismatch`（不可混比）。"""
        _mk_receipt(receipts, card, measure_mode="event_isolated")
        r = receipts.check_number(card, 0.1483, measure_mode="event_batched")
        assert not r["ok"] and r["reason"] == "caliber_mismatch"

    def test_corrupt_receipt_not_ok(self, receipts, card):
        """**变异 1**：假收据（字段缺）→ 不得返回 ok。"""
        d = receipts.receipts_dir(card)
        d.mkdir(parents=True, exist_ok=True)
        (d / "fake.json").write_text('{"schema": 1}', encoding="utf-8")
        r = receipts.check_number(card, 0.1483, measure_mode="event_batched")
        assert not r["ok"], "假收据不能支撑任何数"

    def test_extract_skips_diag(self, receipts):
        """防：诊断数被当成 claimable（`[diag]` 行必须跳过）。"""
        txt = ("pub-2048 median 0.1483 ms\n"
               "[diag] 探针测到 95.8 µs\n"
               "参考基线 0.1521 ms")
        got = receipts.extract_timing_numbers(txt)
        vals = [v for _, v, _ in got]
        assert 0.1483 in vals and 0.1521 in vals
        assert 0.0958 not in vals, "[diag] 行不该被抽进来"


# ═══════════════════════════════════════════════════════ L4 进度门
class TestL4BudgetGate:
    def _payload(self, cmd, card):
        return {"tool_name": "Bash", "tool_input": {"command": cmd},
                "cwd": str(card)}

    def _set_budget(self, remain_ratio, budget=1200):
        os.environ["OPBENCH_BUDGET_S"] = str(budget)
        os.environ["OPBENCH_DEADLINE_TS"] = str(int(time.time() + remain_ratio * budget))

    def _clear(self):
        os.environ.pop("OPBENCH_DEADLINE_TS", None)
        os.environ.pop("OPBENCH_BUDGET_S", None)

    def test_blocks_long_cmd_when_ledger_empty(self, gate, card):
        """**L4 核心**：45% + 账本 0 + 长命令 → 拦。"""
        self._set_budget(0.45)
        try:
            rc, why = gate._budget_gate(self._payload("timeout 300 python3 p.py", card))
            assert rc == gate.BLOCK and "budget_gate" in why
        finally:
            self._clear()

    def test_allows_engine_run(self, gate, card):
        """唯一无条件放行：引擎实验入口。"""
        self._set_budget(0.45)
        try:
            rc, _ = gate._budget_gate(
                self._payload("python3 loop.py -C card run t", card))
            assert rc == gate.ALLOW
        finally:
            self._clear()

    def test_allows_when_ledger_has_records(self, gate, card):
        """**有账本就不拦** —— 之后写探针是正当工作。"""
        d = card / "runs" / "loop"
        d.mkdir(parents=True, exist_ok=True)
        (d / "x.jsonl").write_text('{"tag":"a"}\n', encoding="utf-8")
        self._set_budget(0.45)
        try:
            rc, _ = gate._budget_gate(self._payload("timeout 300 python3 p.py", card))
            assert rc == gate.ALLOW
        finally:
            self._clear()

    def test_short_cmd_not_blocked(self, gate, card):
        """短命令不拦（宁松勿误伤）。"""
        self._set_budget(0.45)
        try:
            rc, _ = gate._budget_gate(self._payload("timeout 30 python3 p.py", card))
            assert rc == gate.ALLOW
        finally:
            self._clear()

    def test_early_budget_not_blocked(self, gate, card):
        """还没到 50% 不拦。"""
        self._set_budget(0.70)
        try:
            rc, _ = gate._budget_gate(self._payload("timeout 300 python3 p.py", card))
            assert rc == gate.ALLOW
        finally:
            self._clear()

    def test_no_budget_env_no_gate(self, gate, card):
        """不在跑批环境（没有预算 env）→ 不判。"""
        self._clear()
        rc, _ = gate._budget_gate(self._payload("timeout 300 python3 p.py", card))
        assert rc == gate.ALLOW
