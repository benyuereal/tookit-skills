#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`ACCEPTED` 降级判据：真打赢 knowledge 最强就不许降级。

## 为什么（真臂 attempt-22 实测，2026-12-05）

`impl-kpack` 实测 pub-2048 **0.15712 ms**（比冠军 impl-hip 0.16272 快 **-3.4%**、
比 knowledge 记录的 impl-a 0.1824 快 **-13.9%**），却被判
`ACCEPTED_VS_TASK_BASELINE` 降级 —— 因为：
  ① `knowledge/best_known.json` 是 **12-02 的 stale 数据**（还写 impl-a 0.1824）；
  ② base=impl-hip（promoted）≠ knowledge.variant=impl-a → `base_is_best=False`；
  ③ 降级逻辑只看 base 是否最强，**不看候选是否已打赢 known best**。

真实 -3~-4% 的成果因此丢失（且实现没被 persist 记住）。

| # | 判据 |
|---|---|
| ① | 候选 ms < knowledge 最强 → 不降级（它就是新最强） |
| ② | 候选 ms ≥ knowledge 最强 → 仍降级（防「只赢弱参照」的假胜利） |
| ③ | promoted base 的 ms 不差于 stale knowledge → base_is_best=True |
| ④ | base_is_best=True / 非 ACCEPTED → 不降级 |
"""
import importlib.util
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins" / "ops" / "engine" / "loop.py"


def _load():
    spec = importlib.util.spec_from_file_location("_loop_dg_test", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load()
KNOWN = {"variant": "impl-a", "ms": 0.1824}
BASE_META = {"base_is_best": False, "base_known_best": KNOWN,
             "base_variant": "impl-hip", "base_provenance": "promoted-base"}


# ── ① 真赢不降级 ────────────────────────────────────────────────
def _case_test_genuine_win_not_downgraded():
    assert L._should_downgrade("ACCEPTED_NUMERICS_PENDING_E2E",
                               BASE_META, 0.15712) is False


def _case_test_slower_than_known_still_downgraded():
    assert L._should_downgrade("ACCEPTED_NUMERICS_PENDING_E2E",
                               BASE_META, 0.19) is True


# ── ③ promoted base 压过 stale knowledge ────────────────────────
def _res(**kw):
    r = {"base": "impl-hip", "provenance": L.BASE_PROVENANCE_PROMOTED,
         "injectable": True, "ms": 0.16272,
         "known": {"pub-2048": KNOWN}}
    r.update(kw)
    return r


def _case_test_promoted_base_supersedes_stale_knowledge():
    meta = L._base_record_fields(_res(), "pub-2048")
    assert meta["base_is_best"] is True, meta
    assert meta["base_known_best"]["variant"] == "impl-a", "审计用的旧值仍保留"


def _case_test_promoted_base_worse_than_known_is_not_best():
    meta = L._base_record_fields(_res(ms=0.19), "pub-2048")
    assert meta["base_is_best"] is False


def _case_test_non_promoted_base_does_not_supersede():
    r = _res(provenance="agent-override")
    meta = L._base_record_fields(r, "pub-2048")
    assert meta["base_is_best"] is False


# ── ④ 既有语义不变 ──────────────────────────────────────────────
def _case_test_base_is_best_never_downgrades():
    assert L._should_downgrade("ACCEPTED_NUMERICS_PENDING_E2E",
                               {"base_is_best": True,
                                "base_known_best": KNOWN}, 0.19) is False


def _case_test_non_accepted_never_downgraded():
    assert L._should_downgrade("REJECTED_NO_GAIN", BASE_META, 0.19) is False


def _case_test_no_known_best_still_downgrades():
    assert L._should_downgrade("ACCEPTED_NUMERICS_PENDING_E2E",
                               {"base_is_best": False,
                                "base_known_best": None}, 0.157) is True


def test_module_cases():
    run_function_cases([
        ("test_genuine_win_not_downgraded", _case_test_genuine_win_not_downgraded),
        ("test_slower_than_known_still_downgraded", _case_test_slower_than_known_still_downgraded),
        ("test_promoted_base_supersedes_stale_knowledge", _case_test_promoted_base_supersedes_stale_knowledge),
        ("test_promoted_base_worse_than_known_is_not_best", _case_test_promoted_base_worse_than_known_is_not_best),
        ("test_non_promoted_base_does_not_supersede", _case_test_non_promoted_base_does_not_supersede),
        ("test_base_is_best_never_downgrades", _case_test_base_is_best_never_downgrades),
        ("test_non_accepted_never_downgraded", _case_test_non_accepted_never_downgraded),
        ("test_no_known_best_still_downgrades", _case_test_no_known_best_still_downgrades),
    ])
