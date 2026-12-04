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


def test_short_blocks_with_directions(tmp_path, monkeypatch):
    _with_engine(monkeypatch)
    card = _card(tmp_path, SHORT_ROOF)
    why = stop._perf_gate_reason(card)
    assert why, "short 必须拦"
    assert "不许收工" in why
    assert "达成率" in why, "理由里必须带具体缺口：%r" % why[:200]
    assert "方向" in why, "必须把引擎给的方向列出来"


def test_met_ceiling_allow(tmp_path, monkeypatch):
    _with_engine(monkeypatch)
    assert stop._perf_gate_reason(_card(tmp_path / "met", MET_ROOF)) == ""


def test_unknown_allows(tmp_path, monkeypatch):
    _with_engine(monkeypatch)
    assert stop._perf_gate_reason(_card(tmp_path / "unk", UNKNOWN_ROOF)) == ""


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


def test_find_card_prefers_declared_card(tmp_path):
    """交付物写了哪张卡，Stop 门就必须查哪张 —— 即使别的卡也带 runs/。"""
    cwd = _bundle(tmp_path, ["op-aaa-noise", "op-moe-layer-l1"],
                  declared="op-moe-layer-l1")
    got = stop._find_card(str(cwd))
    assert got is not None
    assert got.name == "op-moe-layer-l1", got


def test_declared_card_missing_falls_back_to_newest(tmp_path):
    """交付物没写卡名时，退化成「账本最近有写入」的那张（不是字母序）。"""
    cwd = _bundle(tmp_path, ["op-aaa-old", "op-zzz-new"], declared=None,
                  mtimes={"op-aaa-old": 1_700_000_000, "op-zzz-new": 1_800_000_000})
    got = stop._find_card(str(cwd))
    assert got is not None
    assert got.name == "op-zzz-new", got
