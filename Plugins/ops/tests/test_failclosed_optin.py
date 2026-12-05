# -*- coding: utf-8 -*-
"""P2-C：C 类静默宽异常 fail-closed（opt-in）测试。

开关契约（P2-C 全轨统一）：
· 未设 / 非真值 → **旧行为逐字节不变**（不打印、不改返回值）；
· ``OPS_FAILCLOSED=1/true/yes/on`` → 显式 stderr ``[FAILCLOSED] ...``；
  证据链断的点（``isa_status``）返回 ``ok=False``；自检/声明核对类改记问题或
  不再计为已交付；会动判停/交付语义的点只告警、不改判据（P2-C 约束）。

覆盖 ``docs/design/SILENT-EXCEPT-AUDIT.md`` §6 的 C 类 10 处。
本文件只做静态/函数级验证：无 GPU、无子进程、不改真实卡。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(REPO / "Plugins" / "ops"))
sys.path.insert(0, str(REPO / "scripts"))

FC_ENV = "OPS_FAILCLOSED"


def _load(name, filename):
    """按路径加载 engine 模块（--import-mode=importlib 兼容，同其他测试写法）。"""
    spec = importlib.util.spec_from_file_location(name, str(ENGINE / filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pe = _load("_fc_perf_evidence", "perf_evidence.py")
ns = _load("_fc_nextstep", "nextstep.py")


def _fc_on(monkeypatch):
    monkeypatch.setenv(FC_ENV, "1")


def _fc_off(monkeypatch):
    monkeypatch.delenv(FC_ENV, raising=False)


# ══════════════════════════════════════════════════════════════════
# 开关语义（全轨统一：只有 1/true/yes/on 是真值；其余 = 旧行为）
# ══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("value,expected", [
    ("1", True), ("true", True), ("YES", True), ("on", True),
    ("0", False), ("off", False), ("", False), ("  ", False),
])
def test_flag_value_semantics(monkeypatch, value, expected):
    monkeypatch.setenv(FC_ENV, value)
    for mod in (pe, ns):
        assert mod.FAILCLOSED_ENV == FC_ENV
        assert mod._failclosed_warn("test", "msg") is expected


def test_flag_unset_is_legacy(monkeypatch):
    _fc_off(monkeypatch)
    for mod in (pe, ns):
        assert mod._failclosed_warn("test", "msg") is False


# ══════════════════════════════════════════════════════════════════
# #37 perf_evidence.isa_status：sidecar 扫描异常 → 开关开拒绝退回 mtime
# ══════════════════════════════════════════════════════════════════

def _isa_card(tmp_path):
    card = tmp_path / "op-fixture"
    d = card / "runs" / "isa"
    d.mkdir(parents=True)
    (d / "k.ISA").write_text("s_branch\nv_mfma_f32_16x16x16_bf16\n", encoding="utf-8")
    (d / "k.json").write_text(json.dumps({
        "kind": "isa", "isa_file": "runs/isa/k.ISA",
        "isa_sha256": "deadbeef" * 8}), encoding="utf-8")
    return card


def _break_sha(monkeypatch):
    def _boom(_path):
        raise RuntimeError("sha boom")
    monkeypatch.setattr(pe, "_sha", _boom)


def test_isa_status_failclosed_on(monkeypatch, tmp_path, capsys):
    card = _isa_card(tmp_path)
    _break_sha(monkeypatch)
    _fc_on(monkeypatch)
    st = pe.isa_status(card)
    assert st["ok"] is False
    assert "OPS_FAILCLOSED" in st["why"]
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "isa_status" in err


def test_isa_status_legacy_off(monkeypatch, tmp_path, capsys):
    card = _isa_card(tmp_path)
    _break_sha(monkeypatch)
    _fc_off(monkeypatch)
    st = pe.isa_status(card)
    # 旧行为：扫描异常静默 → 退回 mtime 旧路径，仍判 ok
    assert st["ok"] is True
    assert "mtime" in st["why"]
    assert "[FAILCLOSED]" not in capsys.readouterr().err


# ══════════════════════════════════════════════════════════════════
# #30 nextstep.preflight：单项自检抛错 → 开关开记问题（不再当通过）
# ══════════════════════════════════════════════════════════════════

class _FakeCard:
    @staticmethod
    def load_candidates(card):
        return [{"id": "c1", "variant": "v1"}]


class _FakeSelfdev:
    @staticmethod
    def cost_account_problems(cands, tags):
        raise RuntimeError("cost boom")

    @staticmethod
    def change_scope_problems(cands, tags):
        return []

    @staticmethod
    def field_problems(cands, tags):
        return []


class _FakeLoop:
    @staticmethod
    def bottleneck_problems(cands, card=None, tags=None):
        return []

    @staticmethod
    def done_when_problems(cands, tags=None):
        return []

    @staticmethod
    def budget_problems(cands, tags=None):
        return []


_FAKES = {"loop": _FakeLoop, "selfdev": _FakeSelfdev, "card": _FakeCard}


def _preflight_fixture(monkeypatch):
    monkeypatch.setattr(ns, "_load", lambda name: _FAKES[name])
    monkeypatch.setattr(ns, "implementable_variants", lambda card: [])
    monkeypatch.setattr(ns, "_preflight_fingerprint", lambda card: "fp-fc")
    ns._PREFLIGHT_CACHE.clear()


def _run_preflight(tmp_path):
    return ns.preflight(tmp_path / "op-fixture",
                        {"id": "c1", "variant": "v1"}, has_history=True)


def test_preflight_selfcheck_error_failclosed_on(monkeypatch, tmp_path, capsys):
    _preflight_fixture(monkeypatch)
    _fc_on(monkeypatch)
    res = _run_preflight(tmp_path)
    assert res["ok"] is False
    assert any("自检函数抛错" in p for p in res["problems"]), res["problems"]
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "preflight" in err


def test_preflight_selfcheck_error_legacy_off(monkeypatch, tmp_path, capsys):
    _preflight_fixture(monkeypatch)
    _fc_off(monkeypatch)
    res = _run_preflight(tmp_path)
    # 旧行为：抛错项静默跳过，不产生「成本账」问题
    assert not any("成本账" in p for p in res["problems"]), res["problems"]
    assert "[FAILCLOSED]" not in capsys.readouterr().err


# ══════════════════════════════════════════════════════════════════
# #31 nextstep._real_hip_candidates：mismatch 检查异常 → 开关开不算已交付
# ══════════════════════════════════════════════════════════════════

class _BoomEsc:
    @staticmethod
    def _declared_language_mismatch(card, cand):
        raise RuntimeError("mismatch boom")


def test_real_hip_candidates_failclosed_on(monkeypatch, capsys):
    monkeypatch.setattr(ns, "_load", lambda name: _BoomEsc)
    _fc_on(monkeypatch)
    cands = [{"id": "hip-x", "language": "hip"}]
    assert ns._real_hip_candidates(None, cands) == []
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "hip-x" in err


def test_real_hip_candidates_legacy_off(monkeypatch, capsys):
    monkeypatch.setattr(ns, "_load", lambda name: _BoomEsc)
    _fc_off(monkeypatch)
    cands = [{"id": "hip-x", "language": "hip"}]
    # 旧行为：mismatch 异常被吞，当作「没有 mismatch」放行
    assert ns._real_hip_candidates(None, cands) == cands
    assert "[FAILCLOSED]" not in capsys.readouterr().err
