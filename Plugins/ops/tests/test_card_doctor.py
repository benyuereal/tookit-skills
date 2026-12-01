#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`scripts/card_doctor.py` 的守卫：它必须能红，也必须对已知好卡保持绿。

反向优先：先造一张「缺胶水」的卡，证明 doctor 会报出来；再断言
op-moe-gating-curated（已经补全的那张）零 FAIL —— 这样它既不是空测试，
也不会因为别人改卡而无声失效。
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

import card_doctor as D  # noqa: E402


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
