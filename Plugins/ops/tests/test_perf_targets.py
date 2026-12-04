#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""性能目标门（`engine/perf_targets.py`）的判据测试。

## 为什么要有这个文件

2026-12-04 真臂失败：`op-moe-layer-l1` 第 7 轮用 1232s/2400s、76 轮只落 2 条实测，
以「交付完成」收工，而同一份 roofline 上 `achieved_tf/achievable_tf = 41.9%`。
根因是**收工判据里没有「性能够不够」这一项**。`perf_targets` 补的就是这项，
所以本文件守的是**判据纪律**，不是数字好看：

| # | 判据 | 反例（会被这个文件抓住的错） |
|---|---|---|
| ① | 未达标必须挡住 stop，且说清差几个 pt | 只说「继续优化」，agent 无法判断还差多少 |
| ② | 物理触顶优先于未达标 | roofline 已声明到极限，还逼 agent 继续调 |
| ③ | 未知 ≠ 未达标，也 ≠ 达标 | 缺数据的卡被永久锁死在 `next` 里 |
| ④ | 阈值必须来自 `opt_matrix` 分档 | 在 `perf_targets` 里写死 0.95/0.70 |
| ⑤ | 只报告项不计入收工门 | `latency_tail` / 下界带宽 / 同口径算力被重复计数 |
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pt = _load("_pt_test", ENGINE / "perf_targets.py")
om = _load("_om_pt_test", ENGINE / "opt_matrix.py")


# ------------------------------------------------------------------ 造卡

def _card(tmp_path, *, roofline=None, contract=None, name="op-moe-layer-l1"):
    """造一张只含 `roofline.json`（+可选 `contract.yaml`）的卡。

    只给的字段就是引擎能看到的全部 —— 缺的字段会走 `unknown` 分支，
    这正是要测的东西，所以**不补默认值**。
    """
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    if roofline is not None:
        (card / "roofline.json").write_text(
            json.dumps(roofline, ensure_ascii=False), encoding="utf-8")
    if contract is not None:
        import yaml
        (card / "contract.yaml").write_text(
            yaml.safe_dump(contract, allow_unicode=True), encoding="utf-8")
    return card


def _mem_bound(m, *, achieved=89.67, achievable=213.9, bw=None, peak=None):
    """内存 bound 的 roofline 骨架（数值取自真卡 attempt-7）。"""
    r = {"shape": {"M": m, "N": 4096, "K": 2048},
         "bound": "memory",
         "achieved_tf": achieved, "achievable_tf": achievable}
    if bw is not None:
        r["bw_gbs"] = bw
    if peak is not None:
        r["peak_bw_gbs"] = peak
    return r


# ══════════════════════════════════════════════════════════════════
# ① 未达标 → 挡住 stop，且必须说清差多少
# ══════════════════════════════════════════════════════════════════

def test_short_blocks_stop_and_says_how_much(tmp_path):
    """真卡 attempt-7 的数据：达成率 41.9%、带宽 50% → 必须挡住收工。"""
    card = _card(tmp_path, roofline=_mem_bound(160, bw=800.0, peak=1600.0))
    blocked, why, ev = pt.gate(card)

    assert ev["verdict"] == "short"
    assert blocked is True, "11.95% 就跑赢基线的实现不许当交付"
    assert "achieved_ratio" in ev["short"]
    assert "bw_util" in ev["short"]
    # 文案里必须有具体数字，否则 agent 不知道往哪压
    assert "达成率" in why and "差" in why, why
    assert "41.9%" in why, why
    assert "还差" in why, why


def test_short_lists_every_unmet_blocking_metric(tmp_path):
    """未达标项不许只报一项（漏报会让 agent 以为只差一个指标）。"""
    card = _card(tmp_path, roofline=_mem_bound(160, bw=800.0, peak=1600.0))
    ev = pt.evaluate(card)
    blocking = [m["key"] for m in ev["metrics"]
                if m["applies"] and m["blocks"] and m["actual"] is not None]
    assert set(ev["short"]) == set(blocking), "short 必须与「已知且挡门」的项一一对应"


# ══════════════════════════════════════════════════════════════════
# ② 物理触顶优先于未达标
# ══════════════════════════════════════════════════════════════════

def test_physical_ceiling_wins_over_short(tmp_path):
    """roofline 已声明触顶 → 允许停，即使还有目标项没满足。

    优先级是刻意的：触顶来自卡片自己的数据（M 分档带宽上限），是硬止损；
    在物理上不可能更快的地方逼 agent 继续调，只会逼它编数字。
    """
    card = _card(tmp_path, roofline=_mem_bound(160, bw=1200.0, peak=1600.0))
    blocked, why, ev = pt.gate(card)

    assert ev["ceiling"]["hit"] is True
    assert ev["verdict"] == "ceiling"
    assert blocked is False
    assert "物理极限" in why, why


def test_bandwidth_exactly_at_tier_is_not_ceiling(tmp_path):
    """恰好等于分档阈值不算触顶（触顶用严格 `>`）—— 边界上不虚报胜利。"""
    card = _card(tmp_path, roofline=_mem_bound(
        160, achieved=150.0, achievable=200.0, bw=1120.0, peak=1600.0))
    ev = pt.evaluate(card)

    assert ev["actual"]["bw_util"] == pytest.approx(0.70)
    assert ev["ceiling"]["hit"] is False
    assert ev["verdict"] == "met"


# ══════════════════════════════════════════════════════════════════
# ③ 未知 ≠ 未达标，也 ≠ 达标
# ══════════════════════════════════════════════════════════════════

def test_empty_card_is_unknown_not_short(tmp_path):
    """空卡（什么都没测）→ 不可判定，**不许**当成未达标把流程锁死。"""
    card = _card(tmp_path, name="op-empty")
    blocked, why, ev = pt.gate(card)

    assert ev["verdict"] == "unknown"
    assert blocked is False, "缺数据的卡被永久锁死比漏判更糟"
    assert ev["unknown"], "必须写出缺哪个字段"
    assert "不可判定" in why, why


def test_unknown_never_counts_as_met(tmp_path):
    """也没有「缺数据 ⇒ 达标」：文案必须写明不可判定，不许说达标。"""
    card = _card(tmp_path, name="op-empty")
    ev = pt.evaluate(card)

    assert ev["met"] == []
    assert "达标" not in pt.headline(ev) or "不可判定" in pt.headline(ev)


def test_bad_values_never_raise(tmp_path):
    """坏值（字符串/None/NaN 混进 roofline）不许抛，只能降级成 unknown。"""
    roofline = {"shape": {"M": 160}, "achieved_tf": "很快",
                "achievable_tf": None, "bw_gbs": float("nan"), "peak_bw_gbs": 1600}
    card = _card(tmp_path, roofline=roofline)
    blocked, why, ev = pt.gate(card)

    assert ev["verdict"] == "unknown"
    assert blocked is False


# ══════════════════════════════════════════════════════════════════
# ④ 阈值来自 opt_matrix 分档，不是写死的常数
# ══════════════════════════════════════════════════════════════════

def test_bandwidth_target_comes_from_opt_matrix_tiers(tmp_path):
    """M=1 → 95%，M=160 → 70%；且数值必须等于 `opt_matrix.bw_ceiling_for_m`。"""
    targets = {}
    for m in (1, 160):
        card = _card(tmp_path / ("m%d" % m), name="op-m%d" % m,
                     roofline=_mem_bound(m, achieved=150.0, achievable=200.0))
        targets[m] = pt.evaluate(card)["targets"]["bw_util"]

    assert targets[1] == pytest.approx(om.bw_ceiling_for_m(1))
    assert targets[160] == pytest.approx(om.bw_ceiling_for_m(160))
    assert targets[1] == pytest.approx(0.95)
    assert targets[160] == pytest.approx(0.70)


def test_unparseable_m_marks_bandwidth_unknown(tmp_path):
    """解析不出 M 时，带宽目标必须是 unknown，**不许**拿最保守的 95% 糊过去。"""
    card = _card(tmp_path, name="op-nom", roofline={"achieved_tf": 150.0,
                                                   "achievable_tf": 200.0})
    ev = pt.evaluate(card)

    assert ev["targets"]["bw_util"] is None
    assert any("M" in u for u in ev["unknown"]), ev["unknown"]


# ══════════════════════════════════════════════════════════════════
# ⑤ 只报告项绝不计入收工门
# ══════════════════════════════════════════════════════════════════

def test_latency_tail_never_blocks(tmp_path):
    """尾部开销来自 `roofline.gaps`（卡片自述 advisory）→ 只显示，不判收工。"""
    roofline = _mem_bound(160, achieved=150.0, achievable=200.0)
    roofline["gaps"] = {"latency": 0.9, "compute": 0.1, "memory": 0.1}
    card = _card(tmp_path, roofline=roofline)
    ev = pt.evaluate(card)

    lat = [m for m in ev["metrics"] if m["key"] == "latency_tail"][0]
    assert lat["actual"] == pytest.approx(0.9)
    assert lat["met"] is False
    assert lat["blocks"] is False
    assert "latency_tail" not in ev["short"]
    assert ev["verdict"] == "met"


def test_pmc_lower_bound_bandwidth_never_blocks(tmp_path):
    """PMC 只计读带宽 ⇒ 是**下界**，下界证明不了「未达标」。"""
    roofline = _mem_bound(160, achieved=150.0, achievable=200.0)
    roofline["gap_evidence"] = {"memory": {"measured": {"read_gbs": 300.0},
                                          "denominator": {"gbps": 1000.0}}}
    card = _card(tmp_path, roofline=roofline)
    ev = pt.evaluate(card)

    bw = [m for m in ev["metrics"] if m["key"] == "bw_util"][0]
    assert bw["lower_bound"] is True
    assert bw["blocks"] is False
    assert "bw_util" not in ev["short"]
    assert ev["verdict"] == "met"
    assert any("下界" in n for n in pt.notes(ev)), pt.notes(ev)


def test_compute_util_not_double_counted_with_ratio(tmp_path):
    """roofline 没给硬件峰值时，算力利用率与达成率同口径 → 只按达成率计一项。"""
    card = _card(tmp_path, roofline=_mem_bound(160, achieved=150.0, achievable=200.0))
    ev = pt.evaluate(card)

    cu = [m for m in ev["metrics"] if m["key"] == "compute_util"][0]
    assert cu["basis"] == "same_shape_achievable"
    assert cu["blocks"] is False
    known_blocking = [m["key"] for m in ev["metrics"]
                      if m["applies"] and m["blocks"] and m["actual"] is not None]
    assert known_blocking == ["achieved_ratio"], known_blocking


# ══════════════════════════════════════════════════════════════════
# 与 stop 的契约
# ══════════════════════════════════════════════════════════════════

def test_gate_blocked_iff_short(tmp_path):
    """`blocked` 只由 `verdict == "short"` 决定，且放行的理由都在 `STOP_REASONS` 里。"""
    cases = {
        "short": _mem_bound(160, bw=800.0, peak=1600.0),
        "ceiling": _mem_bound(160, bw=1200.0, peak=1600.0),
        "met": _mem_bound(160, achieved=150.0, achievable=200.0),
        "unknown": {},
    }
    for want, roofline in cases.items():
        card = _card(tmp_path / want, name="op-" + want, roofline=roofline)
        blocked, why, ev = pt.gate(card)
        assert ev["verdict"] == want, (want, ev["verdict"], ev["unknown"])
        assert blocked is (want == "short"), (want, blocked)
        if not blocked:
            assert ev["verdict"] in pt.STOP_REASONS, ev["verdict"]
        assert why, "放行/拦截都必须有一句话，不许空"


def test_describe_shape_is_stable(tmp_path):
    """`describe()` 是给测试/报告用的稳定形状 —— 字段不许悄悄改名。"""
    card = _card(tmp_path, roofline=_mem_bound(160, bw=800.0, peak=1600.0))
    d = pt.describe(pt.evaluate(card))
    for k in ("status", "verdict", "m", "targets", "actual", "short", "unknown",
              "headline", "gap", "brief"):
        assert k in d, k
    assert d["m"] == 160
    assert set(d["targets"]) == set(pt.TARGET_KEYS)
