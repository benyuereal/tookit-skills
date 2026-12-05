#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1 · 端到端转正通道的判据测试（2026-12-04）。

## 这个文件守什么

`ACCEPTED_NUMERICS_PENDING_E2E` 是「微基准数对了、端到端还没测」。它的危险在于
**看起来像赢**：冠军判定认它、报告里 Δ 是负的，但没有任何证据说端到端也成立。
A2 的 promote 门已经拒绝它晋升，可如果没有转正通道，冠军就永远卡死
（实测真卡：`plan_next` 反复推 `deliver`，而 deliver 只重跑微基准，判定不变）。

本文件守三条：
  ① **有 e2e 且 rc=0** → 转 ACCEPTED（唯一合法转正路径）
  ② **有 e2e 且 rc≠0** → 转 REJECTED_ACCURACY（失败也要落一个确定判定）
  ③ **没给 e2e** → 原判一字不改（不许把「没测」读成「过了」）

外加两个读取口径：命令来自 `contract.yaml::e2e`，其次是
`candidates.yaml::defaults.e2e`；都没有就给空串，让调用方去推 fix。
"""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loop = _load("_loop_a1_e2e", ENGINE / "loop.py")
decisions = _load("_decisions_a1_e2e", ENGINE / "decisions.py")
cardmod = _load("_card_a1_e2e", ENGINE / "card.py")

PENDING = decisions.PENDING_E2E
VERIFIED = decisions.E2E_VERIFIED


@pytest.fixture()
def tmpcard(tmp_path):
    c = tmp_path / "op-a1test"
    c.mkdir()
    return c


# ---------------------------------------------------------------- 转正三态

def test_e2e_pass_converts_pending_to_accepted(tmpcard):
    """① rc=0 → ACCEPTED（且 info 里留下可复核的命令与 rc）。"""
    d, info, suffix = loop.apply_e2e_decision(PENDING, "true", tmpcard, variant="v1")
    assert d == VERIFIED == "ACCEPTED"
    assert info is not None
    assert info["rc"] == 0 and info["ok"] is True
    assert info["cmd"] == "true"
    assert "通过" in suffix


def test_e2e_fail_marks_rejected_accuracy(tmpcard):
    """② rc≠0 → REJECTED_ACCURACY（失败必须落确定判定，不能停在 PENDING）。"""
    d, info, suffix = loop.apply_e2e_decision(PENDING, "false", tmpcard)
    assert d == "REJECTED_ACCURACY"
    assert info is not None and info["rc"] != 0 and info["ok"] is False
    assert "失败" in suffix


def test_no_e2e_never_converts(tmpcard):
    """③ 没给命令 → 原判不变，info=None。这是最容易被放松的一条。"""
    d, info, suffix = loop.apply_e2e_decision(PENDING, "", tmpcard)
    assert d == PENDING
    assert info is None and suffix == ""


def test_whitespace_only_cmd_is_treated_as_absent(tmpcard):
    d, info, _ = loop.apply_e2e_decision(PENDING, "   ", tmpcard)
    assert d == PENDING and info is None


@pytest.mark.parametrize("dec", [
    "ACCEPTED", "ACCEPTED_BITEXACT", "ACCEPTED_NO_NUMERICS",
    "REJECTED_NO_GAIN", "INCONCLUSIVE", "ACCEPTED_VS_TASK_BASELINE",
])
def test_non_pending_decisions_untouched(tmpcard, dec):
    """非 PENDING_E2E 的判定一律不动 —— 转正通道只管那一类。"""
    d, info, suffix = loop.apply_e2e_decision(dec, "true", tmpcard)
    assert d == dec and info is None and suffix == ""


def test_timeout_counts_as_failure(tmpcard, monkeypatch):
    """超时按失败算（rc=124）—— 「跑不完」不能读成「通过」。"""
    # P3.3：e2e 门随动作命令搬到 engine/loop_actions.py（loop.py 只做 re-export）
    monkeypatch.setattr(loop._MODS["actions"], "VERIFY_TIMEOUT_S", 1)
    d, info, _ = loop.apply_e2e_decision(PENDING, "sleep 5", tmpcard)
    assert d == "REJECTED_ACCURACY"
    assert info["rc"] == 124


def test_e2e_env_vars_exposed_to_command(tmpcard):
    """命令能拿到 OPS_CARD / OPS_REPO_ROOT / OPS_VARIANT（否则卡级脚本没法定位）。"""
    cmd = ("python3 -c \"import os,sys;"
           "sys.exit(0 if all(os.environ.get(k) for k in "
           "('OPS_CARD','OPS_REPO_ROOT','OPS_VARIANT')) else 3)\"")
    d, info, _ = loop.apply_e2e_decision(PENDING, cmd, tmpcard, variant="impl-x")
    assert d == "ACCEPTED", info
    assert info["rc"] == 0


# ---------------------------------------------------------------- 命令来源

def test_e2e_cmd_from_contract(tmpcard):
    (tmpcard / "contract.yaml").write_text(
        "op: x\ne2e: \"python3 -c pass\"\n", encoding="utf-8")
    assert cardmod.e2e_cmd(tmpcard) == "python3 -c pass"


def test_e2e_cmd_from_candidates_defaults(tmpcard):
    (tmpcard / "candidates.yaml").write_text(
        "defaults:\n  e2e: \"echo hi\"\n", encoding="utf-8")
    assert cardmod.e2e_cmd(tmpcard) == "echo hi"


def test_contract_wins_over_candidates(tmpcard):
    (tmpcard / "contract.yaml").write_text("e2e: from-contract\n", encoding="utf-8")
    (tmpcard / "candidates.yaml").write_text(
        "defaults:\n  e2e: from-candidates\n", encoding="utf-8")
    assert cardmod.e2e_cmd(tmpcard) == "from-contract"


def test_e2e_cmd_empty_when_undeclared(tmpcard):
    """没声明就返回空 —— 引擎**不编造**端到端判据（编一个假门比没门更糟）。"""
    assert cardmod.e2e_cmd(tmpcard) == ""


# ---------------------------------------------------------------- 判定体系自洽

def test_verified_decision_is_accepted_not_pending():
    """ACCEPTED 必须：被 is_accepted 认、不被 is_pending_e2e 认。"""
    assert decisions.is_accepted(VERIFIED) is True
    assert decisions.is_pending_e2e(VERIFIED) is False
    assert decisions.is_pending_e2e(PENDING) is True
    assert decisions.is_accepted(PENDING) is True   # PENDING 也算 accepted（数是对的）


def test_accepted_is_in_cmd_run_order_table():
    """`order.index(decision)` 遇到表外值会 ValueError —— ACCEPTED 必须在表里。"""
    import inspect
    src = inspect.getsource(loop.cmd_run)
    assert '"ACCEPTED",' in src or '"ACCEPTED"' in src, (
        "cmd_run 的 order 表里必须有 ACCEPTED，否则 order.index() 会 ValueError")
