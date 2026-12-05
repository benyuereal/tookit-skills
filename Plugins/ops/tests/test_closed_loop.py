#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""闭环四查（scripts/tools/check_closed_loop.py）的判据测试。

判据本身要能被反例推翻：每条都至少给一个"应该失败"的用例，
否则"0/4 通过"这种结论就没有意义。
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
from tools import check_closed_loop as C  # noqa: E402


def _bench(tmp, unit="C", name="task-x", shapes=(0.0443,), **kw):
    d = tmp / "arm-C" / name / "attempt-1" / "results"
    d.mkdir(parents=True, exist_ok=True)
    doc = {"task": name, "impl": kw.get("impl", "scripts/x.py:fn"),
           "shapes": [{"uuid": "s0", "median_ms": shapes[0]}],
           "detail": kw.get("detail", {})}
    (d / "bench_std.json").write_text(json.dumps(doc), encoding="utf-8")
    return d


# ---------------------------------------------------------------- ③ 可追溯

def test_traceable_accepts_generated_by(tmp_path):
    d = _bench(tmp_path, detail={"generated_by": "Plugins/ops/engine/loop.py::write_bench_std"})
    r = C.check_deliverable_traceable(globs=(str(d / "bench_std.json"),))
    assert r["ok"], r


def test_traceable_accepts_impl_plus_command(tmp_path):
    """A/D 臂没有我们的引擎 —— `impl + 复跑命令` 也算可追溯，不能只认 generated_by。"""
    d = _bench(tmp_path, detail={"command": "python3 scripts/bench.py"})
    r = C.check_deliverable_traceable(globs=(str(d / "bench_std.json"),))
    assert r["ok"], r


def test_traceable_rejects_bare_numbers(tmp_path):
    d = _bench(tmp_path, detail={})           # 只有 impl，没有命令、没有生成者
    r = C.check_deliverable_traceable(globs=(str(d / "bench_std.json"),))
    assert not r["ok"] and r["violations"], r


# ---------------------------------------------------------------- ② KEEP 落点

def _rec(tmp, name, verdict="KEEP", **kw):
    p = tmp / name
    p.write_text(json.dumps(dict(verdict=verdict, iter=1, **kw), ensure_ascii=False) + "\n",
                 encoding="utf-8")
    return p


def test_keep_touching_common_passes(tmp_path):
    rec = _rec(tmp_path, "iterate-a.jsonl",
               changed_files=["Plugins/ops/skills/op-demo/_common.py"])
    r = C.check_keep_lands([rec])
    assert r["ok"], r


def test_keep_with_registered_variant_passes(tmp_path):
    card = tmp_path / "Plugins/ops/skills/op-demo"
    card.mkdir(parents=True)
    (card / "_common.py").write_text('VARIANTS = ("v1", "v2")\n', encoding="utf-8")
    rec = _rec(tmp_path, "iterate-b.jsonl", candidate="v2",
               changed_files=["Plugins/ops/skills/op-demo/kernels/build.sh"])
    old = C.REPO
    C.REPO = tmp_path
    try:
        r = C.check_keep_lands([rec])
    finally:
        C.REPO = old
    assert r["ok"], r


def test_keep_without_landing_point_is_a_violation(tmp_path):
    card = tmp_path / "Plugins/ops/skills/op-demo"
    card.mkdir(parents=True)
    (card / "_common.py").write_text('VARIANTS = ("v1",)\n', encoding="utf-8")
    rec = _rec(tmp_path, "iterate-c.jsonl", candidate="v9",
               changed_files=["Plugins/ops/skills/op-demo/kernels/build.sh"])
    old = C.REPO
    C.REPO = tmp_path
    try:
        r = C.check_keep_lands([rec])
    finally:
        C.REPO = old
    assert not r["ok"] and r["violations"], r


def test_keep_without_candidate_is_undecidable_not_violation(tmp_path):
    """早期记录没有 candidate 字段 —— 判"不可判"，不许当违规（否则误伤旧 KEEP）。"""
    rec = _rec(tmp_path, "iterate-d.jsonl",
               changed_files=["Plugins/ops/skills/op-demo/kernels/build.sh"])
    r = C.check_keep_lands([rec])
    assert r["ok"] and r["undecidable"], r


# ---------------------------------------------------------------- ④ 自量 vs 引擎

def test_self_vs_engine_same_variant_within_tol(tmp_path):
    d = _bench(tmp_path, shapes=(0.0300,))
    (d / "engine_bench_std.json").write_text(json.dumps({
        "impl": "card/bench/ab.py:_measure  —  变体 entryA（loop.py 调起）",
        "shapes": [{"median_ms": 0.0310}]}), encoding="utf-8")
    r = C.check_self_vs_engine(globs=(str(d / "bench_std.json"),))
    # 交付 impl 里没有变体名 → 判"不可比"，不能拿两个不同变体比
    assert r["checked"] == 0 and not r["ok"], r


def test_self_vs_engine_different_variant_is_skipped(tmp_path):
    d = _bench(tmp_path, shapes=(0.0443,), impl="scripts/gating_topk.py:gating_topk  —  交付入口")
    (d / "engine_bench_std.json").write_text(json.dumps({
        "impl": "card/bench/ab.py:_measure  —  变体 aiter-topk-softmax（loop.py 调起）",
        "shapes": [{"median_ms": 0.0269}]}), encoding="utf-8")
    r = C.check_self_vs_engine(globs=(str(d / "bench_std.json"),))
    assert r["checked"] == 0 and r["skipped"], r
    # 关键：不能把 65% 的差当成"不信引擎"——那时两个变体
    assert not r["ok"], r


def test_self_vs_engine_flags_big_gap_on_same_variant(tmp_path):
    d = _bench(tmp_path, shapes=(0.0500,),
               impl="scripts/x.py:fn  —  变体 entryA（交付入口）")
    (d / "engine_bench_std.json").write_text(json.dumps({
        "impl": "card/bench/ab.py:_measure  —  变体 entryA（loop.py 调起）",
        "shapes": [{"median_ms": 0.0300}]}), encoding="utf-8")
    r = C.check_self_vs_engine(globs=(str(d / "bench_std.json"),))
    assert r["checked"] == 1 and not r["ok"], r


# ---------------------------------------------------------------- ① prompt 携带 record

def test_prompt_carries_record_fields():
    r = C.check_prompt_carries_record()
    assert r["ok"], r
