#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""guard —— **执行自由、伪造不自由**。

## 2026-12-02 语义反转（本文件随之重写）

旧版 `guard_no_bench` 拦「直接跑 bench/ab.py / acc_probe.py」（黑名单）。
它被证伪了两次：

1. **黑名单绕过**：agent 新建 `scripts/probe_kernels.py` / `probe_b2b.py` 跑了 4 次测量，
   `guard` 一次没响。
2. **拦错了对象**：模型自己写分析脚本是**正当需求**（per-kernel 归因、PMC 复现、扫参）。
   一刀切会把正当工作拦死。

新判据绑在**产物**上（`engine_artifact_reason`）：
- 跑任何脚本 → 允许（包括 ab.py；但跑出来的数没有收据，不可 claim）
- **写引擎产物** → 拒绝（账本 / 交付物 / 基线 / 知识 / 收据）

## 为什么保留 `guard_no_bench`

它已无调用者（只有旧测试）。保留成 no-op 是为了让**外部遗留调用点**不炸；
新代码不该用它，用 `guard_artifact_write`。
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]


def _load_guard():
    spec = importlib.util.spec_from_file_location(
        "_guard_mod", str(REPO / "Plugins/ops/engine/guard.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def g():
    return _load_guard()


@pytest.fixture
def card(tmp_path):
    """一张临时卡：只要 candidates.yaml 在，guard 就能认出卡根。"""
    c = tmp_path / "op-test-card"
    c.mkdir()
    (c / "candidates.yaml").write_text("defaults:\n  base: x\n", encoding="utf-8")
    return c


# ────────────────────────────────── 写权边界（新语义）
def test_blocks_ledger_write(g, card):
    """防：agent 直接伪造账本（那等于伪造"引擎测过"）。"""
    why = g.engine_artifact_reason(card / "runs" / "loop" / "fake.jsonl")
    assert why, "账本写入必须拦"


def test_blocks_deliverable_write(g, card):
    """防：手写 bench_std.json 冒充引擎产物。"""
    assert g.engine_artifact_reason(card / "results" / "bench_std.json")


def test_blocks_receipt_write(g, card):
    """防：伪造收据（收据是"这数可信"的唯一凭证）。"""
    assert g.engine_artifact_reason(card / "runs" / "receipts" / "x.json")


def test_blocks_baseline_and_knowledge_write(g, card):
    """防：直接改基线与知识（绕过 promote / distill）。"""
    assert g.engine_artifact_reason(card / "baselines" / "base.json")
    assert g.engine_artifact_reason(card / "knowledge" / "best_known.json")


def test_allows_own_probe_script_write(g, card):
    """**关键回归**：写自己的分析脚本必须放行（业主明确要求：不能拦死正当工作）。"""
    assert not g.engine_artifact_reason(card / "scripts" / "probe_kernels.py")
    assert not g.engine_artifact_reason(card / "report.md")
    assert not g.engine_artifact_reason(card / "runs" / "probe.json")


def test_normalization_blocks_dotdot_bypass(g, card):
    """防：`runs/loop/../loop/x.jsonl` 这类归一化绕过。"""
    assert g.engine_artifact_reason(card / "runs" / "loop" / ".." / "loop" / "x.jsonl")


def test_blocks_symlink_bypass(g, card, tmp_path):
    """防：`ln -s runs/loop runs_alias` 再写 `runs_alias/x.jsonl`（词法看不出来）。

    acct-l1l2 实测指出的真缺口：只做 `..` 词法折叠挡不住符号链接。
    """
    (card / "runs" / "loop").mkdir(parents=True)
    alias = card / "runs_alias"
    alias.symlink_to(card / "runs" / "loop")
    assert g.engine_artifact_reason(alias / "x.jsonl"), "符号链接绕过必须拦"


def test_guard_artifact_write_raises(g, card):
    """对外契约：命中就抛 ArtifactWriteViolation，且提示语说清"不许伪造"。"""
    with pytest.raises(g.ArtifactWriteViolation) as ei:
        g.guard_artifact_write(card / "runs" / "loop" / "x.jsonl")
    msg = str(ei.value)
    assert "engine_artifact_write" in msg
    assert "不许伪造" in msg


# ────────────────────────────────── 执行不再拦（旧语义已废弃）
def test_execution_is_no_longer_blocked(g):
    """**语义反转的钉子**：跑 ab.py 不再被拦（它只是拿不到收据）。

    业主否掉的第一版修法就是"脚本白名单/黑名单"——这条测试守着那个错误不再回来。
    """
    for cmd in ("python3 Plugins/ops/skills/op-x/bench/ab.py --help",
                "bash -c 'python3 bench/bench.py'",
                "hipcc bench/foo.cu -o /tmp/x",
                "python3 scripts/probe_kernels.py"):
        assert g.guard_no_bench(cmd) is None, "执行不该再被拦：%r" % cmd


def test_no_exec_blacklist_left(g):
    """防：有人把 `_EXEC_TARGETS` 黑名单加回来。"""
    assert not hasattr(g, "_EXEC_TARGETS"), "黑名单已删，不许加回"


if __name__ == "__main__":
    unittest.main()
