#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`scripts/tools/card_doctor.py` 的守卫：它必须能红，也必须对已知好卡保持绿。

反向优先：先造一张「缺胶水」的卡，证明 doctor 会报出来；再断言
op-moe-gating-curated（已经补全的那张）零 FAIL —— 这样它既不是空测试，
也不会因为别人改卡而无声失效。
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from tools import card_doctor as D  # noqa: E402


def _fails(items):
    return [x for x in items if x[1] is False]


def test_curated_card_is_clean():
    card = REPO / "Plugins/ops/skills/op-moe-gating-curated"
    items = D.check_card(card)
    bad = _fails(items)
    assert not bad, "curated 卡应零 FAIL，实际: %s" % [(i, w) for i, _, w in bad]


def test_bad_card_reports_missing_glue(tmp_path):
    card = tmp_path / "op-bad"
    (card / "bench").mkdir(parents=True)
    (card / "contract.yaml").write_text("op: bad\n", encoding="utf-8")
    (card / "shapes.yaml").write_text("s0:\n  params: {M: 8}\n", encoding="utf-8")
    (card / "_common.py").write_text('VARIANTS = ("ref-heavy",)\n', encoding="utf-8")
    # ab.py 只有不可 claim 的口径；没有 variants.yaml / candidates.yaml / acc_probe
    (card / "bench" / "ab.py").write_text(
        'out = {"measure_mode": "back-to-back, no per-iter sync"}\n', encoding="utf-8")

    items = D.check_card(card)
    fails = {i for i, ok, _ in items if ok is False}
    assert "有独立证据源（vendor 角色）" in fails
    assert "candidates.yaml 存在" in fails
    assert "ab.py 有可 claim 的测量模式" in fails
    assert "有 bench/acc_probe.py" in fails


def test_doctor_exit_code_is_nonzero_on_failures(tmp_path, monkeypatch):
    """有 FAIL 时 CI 要能直接靠退出码拦截。"""
    monkeypatch.setattr(D, "SKILLS", tmp_path)
    card = tmp_path / "op-bad2"
    card.mkdir()
    (card / "contract.yaml").write_text("op: bad2\n", encoding="utf-8")
    rc = D.main(["--card", "op-bad2"])
    assert rc != 0


def _card_with_bench_std(root, doc):
    import json
    card = root / "op-stamped"
    (card / "bench").mkdir(parents=True)
    (card / "results").mkdir()
    (card / "contract.yaml").write_text("op: stamped\n", encoding="utf-8")
    (card / "shapes.yaml").write_text("s0:\n  params: {M: 8}\n", encoding="utf-8")
    (card / "_common.py").write_text('VARIANTS = ("ref-heavy",)\n', encoding="utf-8")
    (card / "bench" / "ab.py").write_text("x = 1\n", encoding="utf-8")
    (card / "results" / "bench_std.json").write_text(
        json.dumps(doc), encoding="utf-8")
    return card


def test_doctor_flags_missing_caliber_block(tmp_path):
    """§6 V4：删掉 bench_std 的 caliber 字段后，doctor 必须红。"""
    doc = {"shapes": [{"uuid": "s", "median_ms": 1.0}],
           "code": {"impl_sha256": "x"}, "env": {"sclk_mhz": 1200},
           "window": {"contention": "clean"},
           "denominator": {"variant": "v"}}
    card = _card_with_bench_std(tmp_path, doc)
    items = dict((i, ok) for i, ok, _ in D.check_card(card))
    assert items.get("bench_std 有完整五元组") is False


def test_doctor_accepts_complete_stamp(tmp_path):
    doc = {"caliber": {"mode": "event_batched", "iters": 50, "sha256": "z"},
           "code": {"impl_sha256": "x"}, "env": {"sclk_mhz": 1200},
           "window": {"contention": "clean"},
           "denominator": {"variant": "v"}}
    card = _card_with_bench_std(tmp_path, doc)
    items = dict((i, ok) for i, ok, _ in D.check_card(card))
    assert items.get("bench_std 有完整五元组") is True


# ------------------------------------- --shapes 绑定题面（DISPATCH27 §3）
def _card_with_shapes(tmp_path, keys, bench_shapes):
    card = tmp_path / "op-bind"
    (card / "bench").mkdir(parents=True)
    (card / "contract.yaml").write_text("op: bind\n", encoding="utf-8")
    (card / "shapes.yaml").write_text(
        "".join("%s:\n  params: {M: 8}\n" % k for k in keys), encoding="utf-8")
    (card / "candidates.yaml").write_text(
        "defaults:\n  bench_args: [--shapes, %s]\n" % bench_shapes, encoding="utf-8")
    return card


def _shapes_item(items):
    for i, ok, why in items:
        if i == "--shapes 与某道题面一致":
            return ok, why
    raise AssertionError("没有跑这条检查")


def test_shapes_binding_matching_task_passes(tmp_path, monkeypatch):
    tasks = tmp_path / "toolkit-opbench" / "tasks"
    (tasks / "t1").mkdir(parents=True)
    (tasks / "t1" / "workload.jsonl").write_text(
        '{"uuid": "pub-1", "axes": {"M": 1}}\n{"uuid": "pub-2", "axes": {"M": 2}}\n',
        encoding="utf-8")
    monkeypatch.setattr(D, "TASKS_DIR", tasks)
    card = _card_with_shapes(tmp_path, ["pub-1", "pub-2"], "pub-1,pub-2")
    ok, why = _shapes_item(D.check_card(card))
    assert ok is True and "t1" in why


def test_shapes_binding_mismatch_is_warn_not_fail(tmp_path, monkeypatch):
    """对不上是 WARN（ok=None），不是 FAIL：写死本身没错，错的是复用时没人看见。"""
    tasks = tmp_path / "toolkit-opbench" / "tasks"
    (tasks / "t1").mkdir(parents=True)
    (tasks / "t1" / "workload.jsonl").write_text(
        '{"uuid": "pub-1", "axes": {"M": 1}}\n', encoding="utf-8")
    monkeypatch.setattr(D, "TASKS_DIR", tasks)
    card = _card_with_shapes(tmp_path, ["pub-decode-128"], "pub-decode-128")
    ok, why = _shapes_item(D.check_card(card))
    assert ok is None, "必须 WARN 而不是 FAIL，否则会误伤所有绑定题面的卡"
    assert "invalid:deliverable_schema" in why
