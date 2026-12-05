import pytest
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stop 钩子的性能硬门（`ops_stop._perf_gate_reason` + `check()` 接线）。

## 为什么（真臂 attempt-11 实测，2026-12-05）

性能门原来只在 `claim` 里执法。agent 读源码发现 `--allow-short` 后自写理由绕过，
直接收工；`nextstep` 给的三条方向它一条没做。**方向不配强制 = 等于没给。**

本文件守三条：
| # | 判据 |
|---|---|
| ① | 性能 `short` → Stop 必须 block，且 reason 里带「不许收工」+ 结构化方向 |
| ② | `met` / `ceiling` / `unknown` → 不拦（`unknown` 是判不出，不是达标） |
| ③ | `check()` 真的把这条判据接进 Stop 流程（有交付物时） |
"""
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
HOOK = REPO / "Plugins" / "ops" / "hooks" / "ops_stop.py"
REAL_CARD = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"

SHORT_ROOF = {"shape": {"M": 160, "N": 4096, "K": 2048}, "bound": "memory",
              "achieved_tf": 89.67, "achievable_tf": 213.9,
              "bw_gbs": 800.0, "peak_bw_gbs": 1600.0}
MET_ROOF = {"shape": {"M": 160}, "bound": "mixed",
            "achieved_tf": 150.0, "achievable_tf": 200.0}
UNKNOWN_ROOF = {"layer": "implementation", "binding": "occupancy",
                "bound": "mixed"}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


stop = _load("_ops_stop_test", HOOK)


def _card(tmp_path, roofline):
    card = tmp_path / "op-moe-layer-l1"
    shutil.copytree(REAL_CARD, card)
    # 真卡 runs/ 是活数据（别的实验会写）→ 清掉，保证用例确定
    shutil.rmtree(card / "runs", ignore_errors=True)
    (card / "roofline.json").write_text(json.dumps(roofline), encoding="utf-8")
    return card


def _with_engine(monkeypatch):
    """把卡内引擎目录指回本仓（克隆卡在 tmp，向上找不到仓库根）。"""
    monkeypatch.setattr(stop, "_engine_dir", lambda card: ENGINE)


@pytest.mark.slow
def test_short_blocks_with_directions(tmp_path, monkeypatch):
    _with_engine(monkeypatch)
    card = _card(tmp_path, SHORT_ROOF)
    why = stop._perf_gate_reason(card)
    assert why, "short 必须拦"
    assert "不许收工" in why
    assert "达成率" in why, "理由里必须带具体缺口：%r" % why[:200]
    assert "方向" in why, "必须把引擎给的方向列出来"


@pytest.mark.slow
def test_met_ceiling_allow(tmp_path, monkeypatch):
    _with_engine(monkeypatch)
    assert stop._perf_gate_reason(_card(tmp_path / "met", MET_ROOF)) == ""


@pytest.mark.slow
def test_unknown_allows(tmp_path, monkeypatch):
    _with_engine(monkeypatch)
    assert stop._perf_gate_reason(_card(tmp_path / "unk", UNKNOWN_ROOF)) == ""


@pytest.mark.slow
def test_check_wires_the_perf_gate(tmp_path, monkeypatch):
    """`check(cwd)` 在有交付物时必须走性能门（不能只做了个孤儿 helper）。"""
    _with_engine(monkeypatch)
    card = _card(tmp_path, SHORT_ROOF)
    cwd = tmp_path / "attempt"
    (cwd / "results").mkdir(parents=True)
    (cwd / "results" / "bench_std.json").write_text(json.dumps({
        "detail": {"delivered_by": "loop.py run --deliver",
                   "card": card.name},
        "shapes": [{"uuid": "pub-2048", "median_ms": 0.16}],
    }), encoding="utf-8")
    (cwd / "report.md").write_text("# r\n", encoding="utf-8")

    monkeypatch.setattr(stop, "_find_card", lambda c: card)
    monkeypatch.setattr(stop, "_agent_scripts", lambda p: [])
    rc, why = stop.check(str(cwd))
    assert rc == stop.BLOCK, (rc, why)
    assert "不许收工" in why


@pytest.mark.slow
def test_check_allows_when_met(tmp_path, monkeypatch):
    _with_engine(monkeypatch)
    card = _card(tmp_path, MET_ROOF)
    cwd = tmp_path / "attempt"
    (cwd / "results").mkdir(parents=True)
    (cwd / "results" / "bench_std.json").write_text(json.dumps({
        "detail": {"delivered_by": "loop.py run --deliver",
                   "card": card.name},
    }), encoding="utf-8")
    (cwd / "report.md").write_text("# r\n", encoding="utf-8")
    monkeypatch.setattr(stop, "_find_card", lambda c: card)
    monkeypatch.setattr(stop, "_agent_scripts", lambda p: [])
    rc, why = stop.check(str(cwd))
    assert rc == stop.ALLOW, (rc, why)


# ══════════════════════════════════════════════════════════════════
# ④ 卡解析：必须以**交付物声明的卡**为准（2026-12-05 仿真发现的真 bug）
# ══════════════════════════════════════════════════════════════════
#
# 臂内副本把所有卡的 `runs/` 都拷进来了（有状态设计）→ 旧实现「有账本=用过」
# 对每张卡都成立，退化成按字母序选第一张。实测 attempt-11 里选成了
# `op-fused-add-rmsnorm`（那张 roofline 不 short）→ Stop 性能门放行。
# 现在第一判据是 `bench_std.detail.card`，它写着本轮到底交了哪张卡。

def _bundle(tmp_path, cards, declared, *, mtimes=None):
    """造一个臂内 bundle：<cwd>/skill/Plugins/ops/skills/<card>。"""
    cwd = tmp_path / "attempt"
    base = cwd / "skill" / "Plugins" / "ops" / "skills"
    for name in cards:
        card = base / name
        card.mkdir(parents=True)
        (card / "candidates.yaml").write_text("candidates: []\n", encoding="utf-8")
        (card / "runs" / "loop").mkdir(parents=True)
        rec = card / "runs" / "loop" / "20261205.jsonl"
        rec.write_text("{}\n", encoding="utf-8")
        if mtimes and name in mtimes:
            import os
            os.utime(rec, (mtimes[name], mtimes[name]))
    if declared:
        (cwd / "results").mkdir(parents=True)
        (cwd / "results" / "bench_std.json").write_text(json.dumps({
            "detail": {"card": declared, "delivered_by": "loop.py run --deliver"},
        }), encoding="utf-8")
        (cwd / "report.md").write_text("# r\n", encoding="utf-8")
    return cwd


@pytest.mark.slow
def test_find_card_prefers_declared_card(tmp_path):
    """交付物写了哪张卡，Stop 门就必须查哪张 —— 即使别的卡也带 runs/。"""
    cwd = _bundle(tmp_path, ["op-aaa-noise", "op-moe-layer-l1"],
                  declared="op-moe-layer-l1")
    got = stop._find_card(str(cwd))
    assert got is not None
    assert got.name == "op-moe-layer-l1", got


@pytest.mark.slow
def test_declared_card_missing_falls_back_to_newest(tmp_path):
    """交付物没写卡名时，退化成「账本最近有写入」的那张（不是字母序）。"""
    cwd = _bundle(tmp_path, ["op-aaa-old", "op-zzz-new"], declared=None,
                  mtimes={"op-aaa-old": 1_700_000_000, "op-zzz-new": 1_800_000_000})
    got = stop._find_card(str(cwd))
    assert got is not None
    assert got.name == "op-zzz-new", got


# ══════════════════════════════════════════════════════════════════
# ⑤ 计数式防自锁：不许因 stop_hook_active 只拦一次
# ══════════════════════════════════════════════════════════════════
#
# 真臂 attempt-12 实测：旧实现看到 `stop_hook_active` 就放行 → 整轮只拦 1 次
# （`.claude/ops_stop_blocks`=1），agent 第二次收工被静默放行，仍在 short 交付。

class _In:
    def __init__(self, payload):
        self.payload = json.dumps(payload)

    def read(self):
        return self.payload


def _run_main(monkeypatch, payload):
    import io as _io
    import sys as _sys
    buf = _io.StringIO()
    monkeypatch.setattr(_sys, "stdin", _In(payload))
    import contextlib
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(_io.StringIO()):
        rc = stop.main()
    return rc, buf.getvalue()


@pytest.mark.slow
def test_stop_blocks_even_when_stop_hook_active(tmp_path, monkeypatch):
    cwd = tmp_path / "attempt"
    cwd.mkdir()
    monkeypatch.setattr(stop, "check", lambda c: (stop.BLOCK, "x 不许收工"))
    monkeypatch.setattr(stop, "_read_blocks", lambda c: 0)
    monkeypatch.setattr(stop, "_bump_blocks", lambda c: None)
    rc, out = _run_main(monkeypatch, {
        "hook_event_name": "Stop", "cwd": str(cwd),
        "stop_hook_active": True})
    assert rc == stop.BLOCK, (rc, out)
    assert '"decision": "block"' in out


@pytest.mark.slow
def test_stop_allows_after_max_blocks(tmp_path, monkeypatch):
    cwd = tmp_path / "attempt"
    cwd.mkdir()
    monkeypatch.setattr(stop, "check", lambda c: (stop.BLOCK, "x"))
    monkeypatch.setattr(stop, "_read_blocks", lambda c: stop.MAX_BLOCKS_PER_ATTEMPT)
    rc, out = _run_main(monkeypatch, {
        "hook_event_name": "Stop", "cwd": str(cwd),
        "stop_hook_active": False})
    assert rc == stop.ALLOW, (rc, out)


@pytest.mark.slow
def test_stop_counter_increments_across_stops(tmp_path, monkeypatch):
    """连续两次 Stop 都要拦，且计数真的 +2（不再是一次性门）。"""
    cwd = tmp_path / "attempt"
    cwd.mkdir()
    monkeypatch.setattr(stop, "check", lambda c: (stop.BLOCK, "x"))
    for _ in range(2):
        rc, _out = _run_main(monkeypatch, {
            "hook_event_name": "Stop", "cwd": str(cwd),
            "stop_hook_active": True})
        assert rc == stop.BLOCK
    assert stop._read_blocks(str(cwd)) == 2
