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
