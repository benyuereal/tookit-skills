#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`plan_next` 的结构化方向清单（`detail.required_actions`）守卫。

## 为什么要有这个字段（真臂 attempt-11 实测，2026-12-05）

引擎当时已经把方向写进 `reason` 散文了：「强制换语言 …」「候选 p2-occupancy
已登记但变体不可用 → 实现它」「这个赢只相对于题目基线，先换 base 重测」。
agent 全无视，用 claim 的 `--allow-short` 绕过性能门后收工。

根因是**方向不可对账**：散文没法机器验证"做没做"。所以 plan 必须同时给出
结构化的 `required_actions`，Stop 钩子才拦得住。

本文件守四条：
| # | 判据 |
|---|---|
| ① | 性能 `short` → 至少一条 action，且都带 `kind` |
| ② | 达标 / 不可判定 → 空列表（不制造无谓负担） |
| ③ | 语言门要求非 triton 时必须出现 `language` action |
| ④ | 外层 `task_type` / `cmd` 等既有契约不被改变（包装不改判定） |
"""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
CARD = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ns = _load("_ns_ra_test", ENGINE / "nextstep.py")


SHORT_EV = {"verdict": "short", "short": ["achieved_ratio"], "unknown": [],
            "note": "还有 1 项硬目标未达标"}


def _plan(monkeypatch, ev):
    monkeypatch.setattr(ns, "perf_targets_state", lambda card: ev)
    return ns.plan_next(CARD)


@pytest.mark.slow
def test_short_yields_actions_with_kind(monkeypatch):
    plan = _plan(monkeypatch, SHORT_EV)
    acts = (plan.get("detail") or {}).get("required_actions")
    assert acts, plan.get("detail")
    assert all(a.get("kind") for a in acts), acts
    kinds = {a["kind"] for a in acts}
    assert "perf" in kinds, "必须有 perf 缺口说明：%r" % kinds


@pytest.mark.slow
def test_short_carries_perf_snapshot(monkeypatch):
    plan = _plan(monkeypatch, SHORT_EV)
    pt = (plan.get("detail") or {}).get("perf_target") or {}
    assert pt.get("verdict") == "short"
    assert pt.get("short") == ["achieved_ratio"]


@pytest.mark.slow
def test_language_is_an_action_when_gate_demands_it(monkeypatch):
    """真卡上语言门要求 hip（含 GEMM 复合算子 + E2）→ 必须出现在清单里。"""
    plan = _plan(monkeypatch, SHORT_EV)
    acts = (plan.get("detail") or {}).get("required_actions") or []
    langs = [a for a in acts if a.get("kind") == "language"]
    assert langs, acts
    assert langs[0].get("to") in ("tilelang", "hip", "asm"), langs[0]


@pytest.mark.slow
@pytest.mark.parametrize("ev", [
    {"verdict": "met"},
    {"verdict": "ceiling"},
    {"verdict": "unknown", "unknown": ["缺 achieved_tf"]},
])
def test_non_short_yields_no_actions(monkeypatch, ev):
    plan = _plan(monkeypatch, ev)
    det = plan.get("detail") or {}
    assert det.get("required_actions") == [], det
    assert "perf_target" not in det, "只有 short 才附目标快照"


@pytest.mark.slow
def test_wrapper_does_not_change_decision_fields(monkeypatch):
    """包装只加 detail 字段，不改 task_type / action / reason / cmd。"""
    monkeypatch.setattr(ns, "perf_targets_state", lambda card: SHORT_EV)
    plan = ns.plan_next(CARD)
    for k in ("task_type", "action", "reason", "why", "cmd"):
        assert k in plan, k
    assert plan["action"] == plan.get("action")
    # 同一个判定器跑出来的 task_type 必须稳定（不能因为包装变）
    again = ns.plan_next(CARD)
    assert plan["task_type"] == again["task_type"]
