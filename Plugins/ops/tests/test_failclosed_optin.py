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
deliv = _load("_fc_deliverable", "deliverable.py")
esc = _load("_fc_escalation", "escalation.py")
pt = _load("_fc_perf_targets", "perf_targets.py")
loop = _load("_fc_loop", "loop.py")
loop.MEMORY_WRITE = False                    # 防回归：临时卡记录不许灌进真实 memory/ledger

_ALL_MODS = (pe, ns, deliv, esc, pt, loop)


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
    for mod in _ALL_MODS:
        assert mod.FAILCLOSED_ENV == FC_ENV
        assert mod._failclosed_warn("test", "msg") is expected


def test_flag_unset_is_legacy(monkeypatch):
    _fc_off(monkeypatch)
    for mod in _ALL_MODS:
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


# ══════════════════════════════════════════════════════════════════
# #6 deliverable._impl_from_variant_runner：反射失败 → 开关开显式告警
#    （交付语义不改：仍跳过 + 走调用方兜底，只让「impl 退化」可见）
# ══════════════════════════════════════════════════════════════════

def _common_card(tmp_path):
    card = tmp_path / "op-fixture"
    card.mkdir()
    (card / "_common.py").write_text(
        "def get_runner(name):\n    raise RuntimeError('runner boom')\n",
        encoding="utf-8")
    return card


def test_impl_from_variant_runner_failclosed_on(monkeypatch, tmp_path, capsys):
    card = _common_card(tmp_path)
    _fc_on(monkeypatch)
    assert deliv._impl_from_variant_runner(card, ["v1"]) == (None, None)
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "v1" in err


def test_impl_from_variant_runner_legacy_off(monkeypatch, tmp_path, capsys):
    card = _common_card(tmp_path)
    _fc_off(monkeypatch)
    assert deliv._impl_from_variant_runner(card, ["v1"]) == (None, None)
    assert "[FAILCLOSED]" not in capsys.readouterr().err


# ══════════════════════════════════════════════════════════════════
# #7 escalation._utilization：utilizations() 失败 → 开关开显式告警
#    （不改返回值/不改升级判据）
# ══════════════════════════════════════════════════════════════════

class _BoomUtilOM:
    @staticmethod
    def utilizations(roof):
        raise RuntimeError("util boom")


def _install_util_boom(monkeypatch):
    monkeypatch.setattr(esc, "_opt_matrix", lambda: _BoomUtilOM())
    monkeypatch.setattr(esc, "_perf_view", lambda roof, card: {})


def test_utilization_failclosed_on(monkeypatch, capsys):
    _install_util_boom(monkeypatch)
    _fc_on(monkeypatch)
    out = esc._utilization({}, None)
    assert out == {"bw_util": None, "compute_util": None, "achieved_ratio": None}
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "utilizations" in err


def test_utilization_legacy_off(monkeypatch, capsys):
    _install_util_boom(monkeypatch)
    _fc_off(monkeypatch)
    out = esc._utilization({}, None)
    assert out == {"bw_util": None, "compute_util": None, "achieved_ratio": None}
    assert "[FAILCLOSED]" not in capsys.readouterr().err


# ══════════════════════════════════════════════════════════════════
# #8 escalation._bottleneck：物理天花板判定失败 → 开关开显式告警
#    （不改判据/不改判停语义：仍按「未触顶」）
# ══════════════════════════════════════════════════════════════════

class _BoomCeilOM:
    @staticmethod
    def parse_m(doc, roof, card):
        raise RuntimeError("ceiling boom")

    @staticmethod
    def utilizations(roof):
        return {"bw_util": 0.11, "compute_util": 0.22}


def _ceiling_card(tmp_path):
    card = tmp_path / "op-fixture"
    card.mkdir()
    (card / "roofline.json").write_text(
        json.dumps({"binding": "memory"}), encoding="utf-8")
    return card


def _install_ceil_boom(monkeypatch):
    monkeypatch.setattr(esc, "_opt_matrix", lambda: _BoomCeilOM())
    monkeypatch.setattr(esc, "_perf_view", lambda roof, card: {})


def test_bottleneck_failclosed_on(monkeypatch, tmp_path, capsys):
    card = _ceiling_card(tmp_path)
    _install_ceil_boom(monkeypatch)
    _fc_on(monkeypatch)
    out = esc._bottleneck(card, doc={}, recs=[])
    assert out["kind"] == "memory"
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "物理天花板" in err


def test_bottleneck_legacy_off(monkeypatch, tmp_path, capsys):
    card = _ceiling_card(tmp_path)
    _install_ceil_boom(monkeypatch)
    _fc_off(monkeypatch)
    out = esc._bottleneck(card, doc={}, recs=[])
    assert out["kind"] == "memory"
    assert "[FAILCLOSED]" not in capsys.readouterr().err


# ══════════════════════════════════════════════════════════════════
# #26 loop._bump_direction_refutes：回写校验失败 → 开关开显式告警
#    （回写语义不变：仍跳过该方向）
# ══════════════════════════════════════════════════════════════════

class _BoomYaml:
    @staticmethod
    def safe_load(text):
        raise RuntimeError("yaml boom")


def _refute_card(tmp_path):
    card = tmp_path / "op-fixture"
    card.mkdir()
    (card / "candidates.yaml").write_text(
        "directions:\n  - id: native-kernel\n    refutes: 0\n"
        "candidates: []\n", encoding="utf-8")
    return card


def _install_refute(monkeypatch, tmp_path):
    card = _refute_card(tmp_path)
    monkeypatch.setattr(
        loop, "_bump_direction_in_text",
        lambda text, direction, maxn: (text + "\n# bumped\n", 1, False, True))
    monkeypatch.setitem(sys.modules, "yaml", _BoomYaml)
    declared = {"c1": {"direction": "native-kernel", "level": "P2",
                       "variant": "v1"}}
    recs = {"v1": [{"decision": "REJECTED_NO_GAIN"}]}
    return card, declared, recs


def test_bump_direction_refutes_failclosed_on(monkeypatch, tmp_path, capsys):
    card, declared, recs = _install_refute(monkeypatch, tmp_path)
    _fc_on(monkeypatch)
    assert loop._bump_direction_refutes(card, {}, declared, recs, ["v1"]) == []
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "回写校验失败" in err


def test_bump_direction_refutes_legacy_off(monkeypatch, tmp_path, capsys):
    card, declared, recs = _install_refute(monkeypatch, tmp_path)
    _fc_off(monkeypatch)
    assert loop._bump_direction_refutes(card, {}, declared, recs, ["v1"]) == []
    assert "[FAILCLOSED]" not in capsys.readouterr().err


# ══════════════════════════════════════════════════════════════════
# #38 perf_targets._leb_bw_from_ledger：loop.db_dir 取不到 → 开关开告警
# #40 perf_targets._ledger_best_us：同上（账本 best 缺失）
#    （分母/返回值语义不变：仍退回卡内 runs/loop）
# ══════════════════════════════════════════════════════════════════

def _no_loop_import(monkeypatch):
    """让函数内 `import loop` 抛 ImportError（None in sys.modules）。"""
    monkeypatch.setitem(sys.modules, "loop", None)


def test_leb_bw_from_ledger_failclosed_on(monkeypatch, tmp_path, capsys):
    card = tmp_path / "op-fixture"
    card.mkdir()
    _no_loop_import(monkeypatch)
    _fc_on(monkeypatch)
    assert pt._leb_bw_from_ledger(card, {"bytes_denominator_mb": 4.0}) == (None, "")
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "loop.db_dir" in err


def test_leb_bw_from_ledger_legacy_off(monkeypatch, tmp_path, capsys):
    card = tmp_path / "op-fixture"
    card.mkdir()
    _no_loop_import(monkeypatch)
    _fc_off(monkeypatch)
    assert pt._leb_bw_from_ledger(card, {"bytes_denominator_mb": 4.0}) == (None, "")
    assert "[FAILCLOSED]" not in capsys.readouterr().err


def test_ledger_best_us_failclosed_on(monkeypatch, tmp_path, capsys):
    card = tmp_path / "op-fixture"
    card.mkdir()
    _no_loop_import(monkeypatch)
    _fc_on(monkeypatch)
    assert pt._ledger_best_us(card) is None
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "loop.db_dir" in err


def test_ledger_best_us_legacy_off(monkeypatch, tmp_path, capsys):
    card = tmp_path / "op-fixture"
    card.mkdir()
    _no_loop_import(monkeypatch)
    _fc_off(monkeypatch)
    assert pt._ledger_best_us(card) is None
    assert "[FAILCLOSED]" not in capsys.readouterr().err


# ══════════════════════════════════════════════════════════════════
# #43 perf_targets.gate：achieved_tf 账本同步失败 → 开关开告警
#    （判据/返回值语义不变：仍用旧 achieved_tf）
# ══════════════════════════════════════════════════════════════════

def _install_gate_boom(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pt, "sync_achieved_from_ledger",
        lambda card: (_ for _ in ()).throw(RuntimeError("sync boom")))
    ev = {"verdict": "unknown"}
    monkeypatch.setattr(pt, "evaluate", lambda card: ev)
    monkeypatch.setattr(pt, "brief", lambda e: "brief")
    return ev


def test_gate_sync_failclosed_on(monkeypatch, tmp_path, capsys):
    ev = _install_gate_boom(monkeypatch, tmp_path)
    _fc_on(monkeypatch)
    blocked, reason, out = pt.gate(tmp_path)
    assert (blocked, reason) == (False, "brief") and out is ev
    err = capsys.readouterr().err
    assert "[FAILCLOSED]" in err and "achieved_tf" in err


def test_gate_sync_legacy_off(monkeypatch, tmp_path, capsys):
    ev = _install_gate_boom(monkeypatch, tmp_path)
    _fc_off(monkeypatch)
    blocked, reason, out = pt.gate(tmp_path)
    assert (blocked, reason) == (False, "brief") and out is ev
    assert "[FAILCLOSED]" not in capsys.readouterr().err
