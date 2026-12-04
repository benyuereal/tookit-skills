#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`engine/attribution.py` 的判据测试：**什么样的归因表不许当结论**。

## 守什么

这份模块只做一件事：把「归因」和「消融」变成**可核的账本行**，并给出
「这张账本能不能进报告」的机器判据。所以测试盯的不是数据结构长什么样，
而是**判据会不会被绕过**：

| 判据 | 反例（会被抓住的错） |
|---|---|
| 归因表可加：各项之和 ≈ 实测（≤5%） | 拆出来四段加起来对不上，还照样宣布「访存占 62%」 |
| 不可加的东西不许加 | 把消融边际 Δ 加进归因表，得出「总耗时」 |
| 显著才叫结论 | 在置信区间内的 Δ 当收益报 |
| 有消融必须有口径指纹 | 跨窗口/跨 sclk 的两次数直接相减 |
| 缺数据必须显式记 `missing` | 字段空着，读的人以为「没这项开销」 |

后两条来自真实事故口径：`ablate` 的 `attribution=None` 曾经一路混到报告里。
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


A = _load("_attr_test", ENGINE / "attribution.py")


def _ledger(**kw):
    """一张干净的 gemm 账本：四段和 = measured（100us）。"""
    d = dict(card="op-gemm", family="gemm", shape="s0", measured_us=100.0,
             caliber="sha256:" + "a" * 64)
    d.update(kw)
    att = A.Attribution(**d)
    if "parts" not in kw:
        for stage, us in (("launch", 5.0), ("prologue", 10.0),
                          ("kloop", 70.0), ("store", 15.0)):
            att.add_part(stage, us, method="stamp")
    return att


# ══════════════════════════════════════════════════════════════════
# ① 归因表可加：加总对账
# ══════════════════════════════════════════════════════════════════

def test_reconcile_ok_within_tolerance():
    rec = _ledger().reconcile()
    assert rec["ok"] is True, rec
    assert rec["deviation_pct"] == 0.0
    assert rec["residual_us"] == 0.0


def test_reconcile_flags_sum_off_beyond_tolerance():
    """对不上 5% 就判「实验被污染」，不许拿去算占比。"""
    att = _ledger(measured_us=100.0)
    att.add_part("kloop", 10.0)          # 加总 110 vs 实测 100 → 10%
    rec = att.reconcile()
    assert rec["ok"] is False
    assert rec["reason"] == "sum_off"
    assert rec["deviation_pct"] == 10.0
    assert rec["tolerance_pct"] == A.RECONCILE_TOL_PCT


def test_reconcile_missing_measured_is_not_zero():
    """没有实测值 ≠ 实测 0：必须给 missing_measured，不能算出「偏差 100%」。"""
    att = A.Attribution(card="c", family="gemm")
    att.add_part("kloop", 70.0)
    rec = att.reconcile()
    assert rec["ok"] is False
    assert rec["reason"] == "missing_measured"


def test_reconcile_rejects_bad_measured():
    att = _ledger(measured_us=0.0)
    assert att.reconcile()["reason"] == "bad_measured"


# ══════════════════════════════════════════════════════════════════
# ② check()：这张账本能不能当结论
# ══════════════════════════════════════════════════════════════════

def test_clean_ledger_passes():
    res = _ledger().check()
    assert res["ok"] is True, res["problems"]
    assert res["problems"] == []


def test_no_parts_is_a_problem():
    """只有消融表不能称「归因」—— 归因是「拆总耗时」，不是「列边际」。"""
    att = A.Attribution(card="c", family="gemm", measured_us=100.0,
                        caliber="x", missing=["probe-skipped"])
    att.add_ablation("stage-depth", "3", "2", delta_us=5.0, ci_us=1.0,
                     verdict="measured", numerics="max_abs=0")
    res = att.check()
    assert res["ok"] is False
    assert any("没有归因表" in p for p in res["problems"]), res["problems"]


def test_sum_off_blocks_conclusion():
    att = _ledger()
    att.add_part("kloop", 40.0)          # 加总 140 vs 100
    res = att.check()
    assert res["ok"] is False
    assert any("加总对不上" in p for p in res["problems"]), res["problems"]


def test_ablation_without_caliber_is_untrustworthy():
    """跨窗口（sclk/模式不同）的数不能相减 → 缺口径指纹就不许当结论。"""
    att = _ledger(caliber="")
    att.add_ablation("stage-depth", "3", "2", delta_us=5.0, ci_us=1.0,
                     verdict="measured", numerics="max_abs=0")
    res = att.check()
    assert res["ok"] is False
    assert any("口径指纹" in p for p in res["problems"]), res["problems"]


def test_missing_data_must_be_recorded_explicitly():
    """既没有 measured 也没记 missing → 读的人不知道漏了什么。"""
    att = A.Attribution(card="c", family="gemm")
    att.add_part("kloop", 70.0)
    res = att.check()
    assert res["ok"] is False
    assert any("missing" in p for p in res["problems"]), res["problems"]


# ══════════════════════════════════════════════════════════════════
# ③ 消融行自身的矛盾必须显式红
# ══════════════════════════════════════════════════════════════════

def test_measured_without_delta_is_contradiction():
    att = _ledger()
    att.add_ablation("split-k", "6", "8", delta_us=None, verdict="measured",
                     numerics="ok")
    res = att.check()
    assert any("没有 delta" in p for p in res["problems"]), res["problems"]


def test_measured_without_numerics_is_contradiction():
    """性能数据没有数值校验 = 数字无效（图快但是错的）。"""
    att = _ledger()
    att.add_ablation("split-k", "6", "8", delta_us=3.0, ci_us=1.0,
                     verdict="measured", numerics="")
    res = att.check()
    assert any("数值校验" in p for p in res["problems"]), res["problems"]


def test_inconclusive_must_not_carry_a_number():
    """落在置信区间内还报数字，等于把噪声当收益。"""
    att = _ledger()
    att.add_ablation("b-cache-hint", "default", "slc", delta_us=0.2, ci_us=1.0,
                     verdict="inconclusive", numerics="ok")
    res = att.check()
    assert any("置信区间内却报了数字" in p for p in res["problems"]), \
        res["problems"]


# ══════════════════════════════════════════════════════════════════
# ④ 显著性：|Δ| 必须真的超过 CI
# ══════════════════════════════════════════════════════════════════

def test_significant_requires_exceeding_ci():
    a = A.Ablation(axis="x", from_level="3", to_level="2",
                   delta_us=1.0, ci_us=1.0, verdict="measured")
    assert a.significant() is False, "|Δ| == CI 是边界，不算显著"
    b = A.Ablation(axis="x", from_level="3", to_level="2",
                   delta_us=1.5, ci_us=1.0, verdict="measured")
    assert b.significant() is True


def test_no_ci_means_only_measured_counts():
    """没给 CI 时，只有 verdict=measured 才算显著 —— 不能默认显著。"""
    a = A.Ablation(axis="x", from_level="3", to_level="2", delta_us=9.0)
    assert a.significant() is False
    b = A.Ablation(axis="x", from_level="3", to_level="2", delta_us=9.0,
                   verdict="measured")
    assert b.significant() is True


def test_conclusive_excludes_planned_and_failed():
    att = _ledger()
    att.add_ablation("a", "1", "0", delta_us=5.0, ci_us=1.0, verdict="measured",
                     numerics="ok")
    att.add_ablation("b", "1", "0", delta_us=5.0, ci_us=1.0, verdict="planned")
    att.add_ablation("c", "1", "0", delta_us=5.0, ci_us=1.0,
                     verdict="failed_numerics", numerics="max_abs=3")
    assert [x.axis for x in att.conclusive()] == ["a"]


# ══════════════════════════════════════════════════════════════════
# ⑤ 占比与序列化
# ══════════════════════════════════════════════════════════════════

def test_shares_and_top_stages_use_part_sum_as_denominator():
    att = _ledger()
    shares = att.shares()
    assert abs(sum(shares.values()) - 1.0) < 1e-9
    top = att.top_stages(2)
    assert [t["stage"] for t in top] == ["kloop", "store"]
    assert top[0]["pct"] == 0.7


def test_roundtrip_preserves_parts_and_ablations(tmp_path):
    att = _ledger()
    att.add_ablation("split-k", "6", "8", delta_us=3.0, ci_us=1.0,
                     verdict="measured", numerics="ok")
    p = att.write(tmp_path / "runs" / "attribution" / "s0.json")
    back = A.Attribution.read(p)
    assert back.card == att.card and back.family == att.family
    assert len(back.parts) == len(att.parts)
    assert back.ablations[0].delta_us == 3.0
    assert back.reconcile()["ok"] is True


# ══════════════════════════════════════════════════════════════════
# ⑥ 族注册表的自洽性（分段/轴不能指向不存在的阶段）
# ══════════════════════════════════════════════════════════════════

def test_every_axis_points_to_an_existing_stage():
    for name, fam in A.FAMILIES.items():
        stage_ids = {s.id for s in fam.stages}
        for ax in fam.axes:
            assert ax.stage in stage_ids, (name, ax.id, ax.stage, stage_ids)


def test_stage_and_axis_ids_unique_within_family():
    for name, fam in A.FAMILIES.items():
        sids = [s.id for s in fam.stages]
        assert len(sids) == len(set(sids)), (name, sids)
        aids = [a.id for a in fam.axes]
        assert len(aids) == len(set(aids)), (name, aids)


def test_family_aliases_resolve_to_real_families():
    """op-atlas 的族名要能查进来；查不到返回 None（**不编造分段**）。"""
    for alias, target in A._ALIAS.items():
        assert A.family(alias) is not None, alias
        assert A.family(alias).family == target, (alias, target)
    assert A.family("no-such-family") is None


def test_coverage_reports_missing_explicitly():
    cov = A.coverage(["gemm", "attention", "no-such-family"])
    assert "no-such-family" in cov["missing"]
    assert set(cov["covered"]) == {"gemm", "attention"}
    assert cov["pct"] == round(2 / 3 * 100, 1)
