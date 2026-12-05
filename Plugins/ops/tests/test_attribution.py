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

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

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

def _case_test_reconcile_ok_within_tolerance():
    rec = _ledger().reconcile()
    assert rec["ok"] is True, rec
    assert rec["deviation_pct"] == 0.0
    assert rec["residual_us"] == 0.0


def _case_test_reconcile_flags_sum_off_beyond_tolerance():
    """对不上 5% 就判「实验被污染」，不许拿去算占比。"""
    att = _ledger(measured_us=100.0)
    att.add_part("kloop", 10.0)          # 加总 110 vs 实测 100 → 10%
    rec = att.reconcile()
    assert rec["ok"] is False
    assert rec["reason"] == "sum_off"
    assert rec["deviation_pct"] == 10.0
    assert rec["tolerance_pct"] == A.RECONCILE_TOL_PCT


def _case_test_reconcile_missing_measured_is_not_zero():
    """没有实测值 ≠ 实测 0：必须给 missing_measured，不能算出「偏差 100%」。"""
    att = A.Attribution(card="c", family="gemm")
    att.add_part("kloop", 70.0)
    rec = att.reconcile()
    assert rec["ok"] is False
    assert rec["reason"] == "missing_measured"


def _case_test_reconcile_rejects_bad_measured():
    att = _ledger(measured_us=0.0)
    assert att.reconcile()["reason"] == "bad_measured"


# ══════════════════════════════════════════════════════════════════
# ② check()：这张账本能不能当结论
# ══════════════════════════════════════════════════════════════════

def _case_test_clean_ledger_passes():
    res = _ledger().check()
    assert res["ok"] is True, res["problems"]
    assert res["problems"] == []


def _case_test_no_parts_is_a_problem():
    """只有消融表不能称「归因」—— 归因是「拆总耗时」，不是「列边际」。"""
    att = A.Attribution(card="c", family="gemm", measured_us=100.0,
                        caliber="x", missing=["probe-skipped"])
    att.add_ablation("stage-depth", "3", "2", delta_us=5.0, ci_us=1.0,
                     verdict="measured", numerics="max_abs=0")
    res = att.check()
    assert res["ok"] is False
    assert any("没有归因表" in p for p in res["problems"]), res["problems"]


def _case_test_sum_off_blocks_conclusion():
    att = _ledger()
    att.add_part("kloop", 40.0)          # 加总 140 vs 100
    res = att.check()
    assert res["ok"] is False
    assert any("加总对不上" in p for p in res["problems"]), res["problems"]


def _case_test_ablation_without_caliber_is_untrustworthy():
    """跨窗口（sclk/模式不同）的数不能相减 → 缺口径指纹就不许当结论。"""
    att = _ledger(caliber="")
    att.add_ablation("stage-depth", "3", "2", delta_us=5.0, ci_us=1.0,
                     verdict="measured", numerics="max_abs=0")
    res = att.check()
    assert res["ok"] is False
    assert any("口径指纹" in p for p in res["problems"]), res["problems"]


def _case_test_missing_data_must_be_recorded_explicitly():
    """既没有 measured 也没记 missing → 读的人不知道漏了什么。"""
    att = A.Attribution(card="c", family="gemm")
    att.add_part("kloop", 70.0)
    res = att.check()
    assert res["ok"] is False
    assert any("missing" in p for p in res["problems"]), res["problems"]


# ══════════════════════════════════════════════════════════════════
# ③ 消融行自身的矛盾必须显式红
# ══════════════════════════════════════════════════════════════════

def _case_test_measured_without_delta_is_contradiction():
    att = _ledger()
    att.add_ablation("split-k", "6", "8", delta_us=None, verdict="measured",
                     numerics="ok")
    res = att.check()
    assert any("没有 delta" in p for p in res["problems"]), res["problems"]


def _case_test_measured_without_numerics_is_contradiction():
    """性能数据没有数值校验 = 数字无效（图快但是错的）。"""
    att = _ledger()
    att.add_ablation("split-k", "6", "8", delta_us=3.0, ci_us=1.0,
                     verdict="measured", numerics="")
    res = att.check()
    assert any("数值校验" in p for p in res["problems"]), res["problems"]


def _case_test_inconclusive_keeps_numbers_for_audit():
    """★ 业主口径 2026-12-05：**不显著也要留数以便审计**。

    落在 CI 内是「噪声内」，不是「不存在」。抹掉数字只剩一句「无显著差异」，
    下一个人就分不清是「真没差」还是「测法太糙」——所以 Δ 和 CI 都必须留着，
    只是不许进 `conclusive()`（不许当结论）。
    """
    att = _ledger()
    att.add_ablation("b-cache-hint", "default", "slc", delta_us=0.2, ci_us=1.0,
                     verdict="inconclusive", numerics="ok")
    res = att.check()
    assert not any("置信区间" in p for p in res["problems"]), res["problems"]
    a = att.ablations[0]
    assert a.delta_us == 0.2 and a.ci_us == 1.0, "数字必须留在账本里供审计"
    assert att.conclusive() == [], "不显著的不许当结论"


def _case_test_inconclusive_without_numbers_is_a_problem():
    """不显著**不是**丢数字的理由：没记 Δ/CI 就没法复核「为什么算不显著」。"""
    att = _ledger()
    att.add_ablation("b-cache-hint", "default", "slc", delta_us=None,
                     ci_us=None, verdict="inconclusive")
    res = att.check()
    assert any("不显著也要留数" in p for p in res["problems"]), res["problems"]


def _case_test_measured_but_not_significant_is_contradiction():
    """标 measured 就必须真的显著；噪声内标 measured 比 inconclusive 更糟。"""
    att = _ledger()
    att.add_ablation("split-k", "6", "8", delta_us=0.2, ci_us=1.0,
                     verdict="measured", numerics="ok")
    res = att.check()
    assert any("应记 inconclusive" in p for p in res["problems"]), res["problems"]


# ══════════════════════════════════════════════════════════════════
# ④ 显著性：|Δ| 必须真的超过 CI
# ══════════════════════════════════════════════════════════════════

def _case_test_significant_requires_exceeding_ci():
    a = A.Ablation(axis="x", from_level="3", to_level="2",
                   delta_us=1.0, ci_us=1.0, verdict="measured")
    assert a.significant() is False, "|Δ| == CI 是边界，不算显著"
    b = A.Ablation(axis="x", from_level="3", to_level="2",
                   delta_us=1.5, ci_us=1.0, verdict="measured")
    assert b.significant() is True


def _case_test_no_ci_means_only_measured_counts():
    """没给 CI 时，只有 verdict=measured 才算显著 —— 不能默认显著。"""
    a = A.Ablation(axis="x", from_level="3", to_level="2", delta_us=9.0)
    assert a.significant() is False
    b = A.Ablation(axis="x", from_level="3", to_level="2", delta_us=9.0,
                   verdict="measured")
    assert b.significant() is True


def _case_test_conclusive_excludes_planned_and_failed():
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

def _case_test_shares_and_top_stages_use_part_sum_as_denominator():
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

def _case_test_every_axis_points_to_an_existing_stage():
    for name, fam in A.FAMILIES.items():
        stage_ids = {s.id for s in fam.stages}
        for ax in fam.axes:
            assert ax.stage in stage_ids, (name, ax.id, ax.stage, stage_ids)


def _case_test_stage_and_axis_ids_unique_within_family():
    for name, fam in A.FAMILIES.items():
        sids = [s.id for s in fam.stages]
        assert len(sids) == len(set(sids)), (name, sids)
        aids = [a.id for a in fam.axes]
        assert len(aids) == len(set(aids)), (name, aids)


def _case_test_family_aliases_resolve_to_real_families():
    """op-atlas 的族名要能查进来；查不到返回 None（**不编造分段**）。"""
    for alias, target in A._ALIAS.items():
        assert A.family(alias) is not None, alias
        assert A.family(alias).family == target, (alias, target)
    assert A.family("no-such-family") is None


def _case_test_coverage_reports_missing_explicitly():
    cov = A.coverage(["gemm", "attention", "no-such-family"])
    assert "no-such-family" in cov["missing"]
    assert set(cov["covered"]) == {"gemm", "attention"}
    assert cov["pct"] == round(2 / 3 * 100, 1)


# ══════════════════════════════════════════════════════════════════
# ⑦ 菜单裁剪（`select_axes`）：代码筛菜单，agent 做菜，代码验菜
# ══════════════════════════════════════════════════════════════════

def _case_test_select_axes_respects_round_limit():
    """一轮最多派 N 条轴 —— 同时改多处会让 Δ 无法归属。"""
    fam = A.family("gemm")
    picked = A.select_axes(fam, limit=2)
    assert len(picked["keep"]) <= 2
    assert picked["keep"], "不能把轴全砍掉"
    total = len(picked["keep"]) + len(picked["deferred"]) + len(picked["drop"])
    assert total == len(fam.axes), (total, len(fam.axes))


def _case_test_select_axes_puts_compute_stage_first_on_compute_bound():
    fam = A.family("gemm")
    picked = A.select_axes(fam, bound="compute")
    assert picked["keep"][0]["stage"] == "kloop", picked["keep"][0]


def _case_test_select_axes_demotes_known_traps_when_ceiling_hit():
    """已到顶/已证伪的同类轴要降权，别把 agent 推回死路。"""
    fam = A.family("gemm")
    picked = A.select_axes(fam, bound="compute", ceiling_hit=True)
    demoted = {r["axis"] for r in picked["drop"]}
    assert demoted & {"b-cache-hint", "prefetch-depth"}, (
        "ceiling 命中时这两个轴应被降权/砍掉，实得 drop=%r" % demoted)


def _case_test_unwired_reports_axes_pointing_at_unknown_methods():
    """轴挂在不存在的方法上 = 派出去也落不了地。传全量 id 时必须干净。"""
    all_wired = {ax.wired for fam in A.FAMILIES.values() for ax in fam.axes
                 if ax.wired}
    assert all_wired, "夹具失效：没有任何轴声明 wired"
    bad = A.unwired(sorted(all_wired), [])
    assert bad == [], bad
    n_axes_with_wired = sum(1 for fam in A.FAMILIES.values()
                            for ax in fam.axes if ax.wired)
    assert len(A.unwired([], [])) == n_axes_with_wired


def _case_test_prompt_from_signals_renders_and_refuses_unknown_family():
    got = A.prompt_from_signals("/tmp/op-gemm-bf16", "gemm", bound="compute")
    assert got["ok"] is True
    assert "gemm" in got["prompt"] and "kloop" in got["prompt"], got["prompt"][:400]
    miss = A.prompt_from_signals("/tmp/x", "no-such-family")
    assert miss["ok"] is False and miss["reason"] == "family_not_defined"
    assert "gemm" in miss["known"]


def _case_test_attribution_prompt_mentions_menu_and_card():
    fam = A.family("moe")
    picked = A.select_axes(fam, bound="mixed")
    txt = A.attribution_prompt("/x/op-moe-layer-l1", fam, picked)
    assert "op-moe-layer-l1" in txt, txt[:300]
    assert "本轮该试的轴" in txt


def test_module_cases():
    run_function_cases([
        ("test_reconcile_ok_within_tolerance", _case_test_reconcile_ok_within_tolerance),
        ("test_reconcile_flags_sum_off_beyond_tolerance", _case_test_reconcile_flags_sum_off_beyond_tolerance),
        ("test_reconcile_missing_measured_is_not_zero", _case_test_reconcile_missing_measured_is_not_zero),
        ("test_reconcile_rejects_bad_measured", _case_test_reconcile_rejects_bad_measured),
        ("test_clean_ledger_passes", _case_test_clean_ledger_passes),
        ("test_no_parts_is_a_problem", _case_test_no_parts_is_a_problem),
        ("test_sum_off_blocks_conclusion", _case_test_sum_off_blocks_conclusion),
        ("test_ablation_without_caliber_is_untrustworthy", _case_test_ablation_without_caliber_is_untrustworthy),
        ("test_missing_data_must_be_recorded_explicitly", _case_test_missing_data_must_be_recorded_explicitly),
        ("test_measured_without_delta_is_contradiction", _case_test_measured_without_delta_is_contradiction),
        ("test_measured_without_numerics_is_contradiction", _case_test_measured_without_numerics_is_contradiction),
        ("test_inconclusive_keeps_numbers_for_audit", _case_test_inconclusive_keeps_numbers_for_audit),
        ("test_inconclusive_without_numbers_is_a_problem", _case_test_inconclusive_without_numbers_is_a_problem),
        ("test_measured_but_not_significant_is_contradiction", _case_test_measured_but_not_significant_is_contradiction),
        ("test_significant_requires_exceeding_ci", _case_test_significant_requires_exceeding_ci),
        ("test_no_ci_means_only_measured_counts", _case_test_no_ci_means_only_measured_counts),
        ("test_conclusive_excludes_planned_and_failed", _case_test_conclusive_excludes_planned_and_failed),
        ("test_shares_and_top_stages_use_part_sum_as_denominator", _case_test_shares_and_top_stages_use_part_sum_as_denominator),
        ("test_every_axis_points_to_an_existing_stage", _case_test_every_axis_points_to_an_existing_stage),
        ("test_stage_and_axis_ids_unique_within_family", _case_test_stage_and_axis_ids_unique_within_family),
        ("test_family_aliases_resolve_to_real_families", _case_test_family_aliases_resolve_to_real_families),
        ("test_coverage_reports_missing_explicitly", _case_test_coverage_reports_missing_explicitly),
        ("test_select_axes_respects_round_limit", _case_test_select_axes_respects_round_limit),
        ("test_select_axes_puts_compute_stage_first_on_compute_bound", _case_test_select_axes_puts_compute_stage_first_on_compute_bound),
        ("test_select_axes_demotes_known_traps_when_ceiling_hit", _case_test_select_axes_demotes_known_traps_when_ceiling_hit),
        ("test_unwired_reports_axes_pointing_at_unknown_methods", _case_test_unwired_reports_axes_pointing_at_unknown_methods),
        ("test_prompt_from_signals_renders_and_refuses_unknown_family", _case_test_prompt_from_signals_renders_and_refuses_unknown_family),
        ("test_attribution_prompt_mentions_menu_and_card", _case_test_attribution_prompt_mentions_menu_and_card),
    ])
