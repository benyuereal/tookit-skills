# -*- coding: utf-8 -*-
"""P0/P1（2026-12-05）：脏分母硬阻断 + 弱基线例外收紧。

审计背景（174 条账本）：
  · 4 条 `base_health.ok=False` 仍判 ACCEPTED，分母偏离 5%~207%；
  · 66 条 ACCEPTED 里 27 条（41%）`base_is_best=False`。
根因：`_base_health()` 只被写进记录，**没有任何一处读它做阻断**。

这里锁住两条铁律：
  ① 分母不可信 ⇒ 不产出任何可声称结论（强制 INCONCLUSIVE）；
  ② 没有 known best 参照 ⇒ 无法证明「打赢最强」⇒ 必须降级。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import loop as L  # noqa: E402

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases


# ── P1：known 缺失必须降级（显式，不靠隐式 fallthrough）────────────
def _case_test_missing_known_best_forces_downgrade():
    meta = {"base_is_best": False, "base_known_best": None}
    assert L._should_downgrade("ACCEPTED_NUMERICS_PENDING_E2E", meta, 0.10) is True


def _case_test_missing_known_best_forces_downgrade_even_if_very_fast():
    """cand 再快也不能证明打赢最强 —— 没有参照物。"""
    meta = {"base_is_best": False, "base_known_best": {}}
    assert L._should_downgrade("ACCEPTED_NUMERICS_PENDING_E2E", meta, 0.001) is True


def _case_test_known_present_and_cand_wins_keeps_accepted():
    """例外口子仍然保留：真的打赢 known 就不降级。"""
    meta = {"base_is_best": False, "base_known_best": {"ms": 0.18, "variant": "impl-a"}}
    assert L._should_downgrade("ACCEPTED_NUMERICS_PENDING_E2E", meta, 0.157) is False


def _case_test_known_present_but_cand_slower_downgrades():
    meta = {"base_is_best": False, "base_known_best": {"ms": 0.18, "variant": "impl-a"}}
    assert L._should_downgrade("ACCEPTED_NUMERICS_PENDING_E2E", meta, 0.19) is True


def _case_test_base_is_best_never_downgrades():
    """base 就是最强时，任何降级都是错的。"""
    meta = {"base_is_best": True, "base_known_best": {"ms": 0.18}}
    assert L._should_downgrade("ACCEPTED_NUMERICS_PENDING_E2E", meta, 0.30) is False


def _case_test_non_accepted_never_downgraded():
    meta = {"base_is_best": False, "base_known_best": None}
    assert L._should_downgrade("REJECTED_NO_GAIN", meta, 0.19) is False


# ── P0：脏分母判定本身仍要能算出 ok=False ─────────────────────────
def test_base_health_flags_slow_denominator(tmp_path):
    """分母比历史最好慢 >3% ⇒ ok=False 且带偏离量。"""
    card = tmp_path / "card"
    runs = card / "runs" / "loop"
    runs.mkdir(parents=True)
    import json
    rec = {"shape": "pub-2048", "base_ms": 0.2307}
    (runs / "20261205.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    bh = L._base_health(str(card), "pub-2048", 0.2442)  # 慢 5.8%
    assert bh["ok"] is False, bh
    assert bh["deviation_pct"] > 3.0
    assert "脏窗口" in bh["reason"]


def test_base_health_ok_when_within_tolerance(tmp_path):
    card = tmp_path / "card"
    runs = card / "runs" / "loop"
    runs.mkdir(parents=True)
    import json
    (runs / "20261205.jsonl").write_text(
        json.dumps({"shape": "pub-2048", "base_ms": 0.2307}) + "\n", encoding="utf-8")

    bh = L._base_health(str(card), "pub-2048", 0.2310)  # 慢 0.13%
    assert bh["ok"] is True, bh


def test_base_health_no_history_is_ok(tmp_path):
    """没有历史最好时不许误伤（fail-open）。"""
    card = tmp_path / "card"
    (card / "runs" / "loop").mkdir(parents=True)
    bh = L._base_health(str(card), "pub-2048", 0.5)
    assert bh["ok"] is True, bh


def test_module_cases():
    run_function_cases([
        ("test_missing_known_best_forces_downgrade", _case_test_missing_known_best_forces_downgrade),
        ("test_missing_known_best_forces_downgrade_even_if_very_fast", _case_test_missing_known_best_forces_downgrade_even_if_very_fast),
        ("test_known_present_and_cand_wins_keeps_accepted", _case_test_known_present_and_cand_wins_keeps_accepted),
        ("test_known_present_but_cand_slower_downgrades", _case_test_known_present_but_cand_slower_downgrades),
        ("test_base_is_best_never_downgrades", _case_test_base_is_best_never_downgrades),
        ("test_non_accepted_never_downgraded", _case_test_non_accepted_never_downgraded),
    ])
