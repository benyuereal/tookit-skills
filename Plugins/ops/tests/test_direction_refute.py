#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""① 方向证伪回写：`run` 的 REJECTED_* → `direction.refutes += 1`，达上限封方向。

## 为什么（2026-12-05 真臂实证）

`moe-layer-l1-opt` 上 P2 的两个方向（occupancy/grid-tail）被 `REJECTED_NO_GAIN`
证伪 **9 次**，但 `candidates.yaml` 的 `directions[].refutes` 一直是 **0**、
`refuted` 段是空的 —— 于是 `budget_problems` 从不封方向，路由一直重试 P2。

| # | 判据 |
|---|---|
| ① | 内联/块式两种 direction 写法都能 +1；注释与其它段逐字节不动 |
| ② | 达到 `MAX_DIRECTION_REFUTES` → `status: exhausted`（budget_problems 会拒） |
| ③ | 同一 tag 的多 shape 记录只 +1（一次实验，不是两次） |
| ④ | 有 ACCEPTED/INCONCLUSIVE 的 tag 不封；baseline（无 level）方向不计预算 |
"""
import importlib.util
import sys
from pathlib import Path

import yaml

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins" / "ops" / "engine" / "loop.py"


def _load():
    spec = importlib.util.spec_from_file_location("_loop_dirref_test", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load()

INLINE = """\
# 这张卡的候选（注释必须保住）
bottleneck:
  bound: mixed

directions:
  - {id: occupancy, level: P2, class: residency, status: open, refutes: 0}
  - {id: grid-tail, level: P2, class: residency, status: open, refutes: 1}
  - {id: baseline, status: open, refutes: 0}

candidates:
  - {id: p2-occupancy, level: P2, direction: occupancy, status: pending}
  - {id: impl-hip, direction: baseline, status: pending}
"""

BLOCK = """\
directions:
  - id: occupancy
    level: P2
    class: residency
    status: open
    refutes: 0
  - id: baseline
    status: open
    refutes: 0
candidates: []
"""


def _doc(text):
    return yaml.safe_load(text)


# ── ① 文本级：两种写法都 +1，其它不动 ─────────────────────────────
def _case_test_inline_direction_bump():
    new, n, sealed, changed = L._bump_direction_in_text(INLINE, "occupancy", 2)
    assert changed and n == 1 and not sealed
    d = _doc(new)
    assert d["directions"][0]["refutes"] == 1
    assert d["directions"][1]["refutes"] == 1, "别的方向不许动"
    assert "# 这张卡的候选" in new, "注释被吃掉"
    assert "grid-tail" in new and "impl-hip" in new


def _case_test_inline_direction_seals_at_max():
    t1, n1, s1, _ = L._bump_direction_in_text(INLINE, "occupancy", 2)
    t2, n2, s2, _ = L._bump_direction_in_text(t1, "occupancy", 2)
    assert (n1, s1) == (1, False)
    assert (n2, s2) == (2, True)
    d = _doc(t2)
    assert d["directions"][0]["status"] == "exhausted", d["directions"][0]
    assert d["directions"][0]["refutes"] == 2


def _case_test_block_direction_bump_and_seal():
    t1, n1, s1, _ = L._bump_direction_in_text(BLOCK, "occupancy", 2)
    assert (n1, s1) == (1, False)
    t2, n2, s2, _ = L._bump_direction_in_text(t1, "occupancy", 2)
    assert (n2, s2) == (2, True)
    d = _doc(t2)
    assert d["directions"][0]["refutes"] == 2
    assert d["directions"][0]["status"] == "exhausted"


def _case_test_unknown_direction_is_noop():
    new, n, sealed, changed = L._bump_direction_in_text(INLINE, "no-such", 2)
    assert (changed, n, sealed) == (False, 0, False)
    assert new == INLINE


# ── ② 记账级：一次实验只 +1；非证伪不封；baseline 不计 ────────────
def _card(tmp_path, text=INLINE):
    card = tmp_path / "op-x"
    card.mkdir()
    (card / "candidates.yaml").write_text(text, encoding="utf-8")
    return card


def _declared(text=INLINE):
    d = _doc(text)
    return {c["id"]: c for c in d["candidates"]}


def _recs(tag, decisions):
    return {tag: [{"decision": x} for x in decisions]}


def test_multi_shape_counts_once(tmp_path):
    card = _card(tmp_path)
    got = L._bump_direction_refutes(
        card, _doc(INLINE), _declared(), _recs("auto-p2-occupancy",
                                               ["REJECTED_NO_GAIN", "REJECTED_NO_GAIN"]),
        ["auto-p2-occupancy"])
    assert got == [("occupancy", 1, False)], got
    d = _doc((card / "candidates.yaml").read_text(encoding="utf-8"))
    assert d["directions"][0]["refutes"] == 1


def test_mixed_decision_does_not_seal(tmp_path):
    card = _card(tmp_path)
    got = L._bump_direction_refutes(
        card, _doc(INLINE), _declared(),
        _recs("auto-p2-occupancy", ["REJECTED_NO_GAIN", "ACCEPTED"]),
        ["auto-p2-occupancy"])
    assert got == [], "有 ACCEPTED 就不算证伪"


def test_baseline_direction_not_counted(tmp_path):
    card = _card(tmp_path)
    declared = {"impl-hip": {"id": "impl-hip", "direction": "baseline"}}
    got = L._bump_direction_refutes(
        card, _doc(INLINE), declared,
        _recs("impl-hip", ["REJECTED_NO_GAIN"]), ["impl-hip"])
    assert got == [], "baseline 无 level，不参与方向预算"


def test_sealed_direction_blocks_budget(tmp_path):
    card = _card(tmp_path)
    for _ in range(L.MAX_DIRECTION_REFUTES):
        L._bump_direction_refutes(
            card, _doc((card / "candidates.yaml").read_text(encoding="utf-8")),
            _declared(),
            _recs("auto-p2-occupancy", ["REJECTED_NO_GAIN"]),
            ["auto-p2-occupancy"])
    doc = _doc((card / "candidates.yaml").read_text(encoding="utf-8"))
    assert doc["directions"][0]["status"] == "exhausted"
    probs = L.budget_problems(doc, tags={"p2-occupancy"})
    assert probs and any("已证伪" in str(p) or "exhausted" in str(p) for p in probs), probs


def test_bump_matches_variant_name_when_tag_is_candidate_id(tmp_path):
    """`a.tags` 是候选 id，`recs_by_tag` 按**变体名**索引 —— 也要能回写。

    真臂 attempt-18 实测：run `p0-swap-aiter-ck-grouped-gemm-moe`（候选 id），
    记录 tag 是变体名 `aiter-ck-grouped-gemm-moe`；只遍历 a.tags 时一条都匹配不到，
    方向回写永远为空。
    """
    text = """\
directions:
  - {id: swap-library, level: P0, class: tier, status: open, refutes: 0}
  - {id: occupancy, level: P2, class: residency, status: open, refutes: 0}
candidates:
  - {id: p0-swap-aiter-ck-grouped-gemm-moe, level: P0, direction: swap-library, status: pending, variant: aiter-ck-grouped-gemm-moe}
"""
    card = _card(tmp_path, text)
    declared = {"p0-swap-aiter-ck-grouped-gemm-moe": {
        "id": "p0-swap-aiter-ck-grouped-gemm-moe", "level": "P0",
        "direction": "swap-library", "library": "aiter",
        "variant": "aiter-ck-grouped-gemm-moe"}}
    recs = {"aiter-ck-grouped-gemm-moe": [
        {"decision": "REJECTED_NO_GAIN"}, {"decision": "REJECTED_NO_GAIN"}]}
    got = L._bump_direction_refutes(
        card, {}, declared, recs, ["p0-swap-aiter-ck-grouped-gemm-moe"])
    assert got == [("swap-library", 1, False)], got
    doc = _doc((card / "candidates.yaml").read_text(encoding="utf-8"))
    sw = [x for x in doc["directions"] if x.get("id") == "swap-library"][0]
    assert sw["refutes"] == 1
    assert doc["directions"][1]["refutes"] == 0, "别的方向不许动"


def test_module_cases():
    run_function_cases([
        ("test_inline_direction_bump", _case_test_inline_direction_bump),
        ("test_inline_direction_seals_at_max", _case_test_inline_direction_seals_at_max),
        ("test_block_direction_bump_and_seal", _case_test_block_direction_bump_and_seal),
        ("test_unknown_direction_is_noop", _case_test_unknown_direction_is_noop),
    ])
