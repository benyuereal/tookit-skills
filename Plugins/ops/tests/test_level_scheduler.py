#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""level 调度器 + P0 换库通道的判据测试（2026-12-04）。

## 守什么

业主 B3 判据：
  · 生成 P2/P3 前检查该卡 P0/P1 记录；没试过可以给，但 why 必须写「跳过 Pn，理由：___」
  · 同层连续 2 次 NO_GAIN → 强制提一层

改前：`nextstep` **零引用 level** —— P 层只是标记，不是调度。
候选按 priority 排，一上来就可能调 Triton 参数（P2），把最便宜的换库（P0）永远跳过。

本文件守三层：
  ① 等级序与排序键（P0 最前、未标层最后、走完的层最后）
  ② 连击判定（只数 REJECTED_NO_GAIN；INCONCLUSIVE 不算，否则「没测准」会被判死）
  ③ P0 换库通道（候选没有 variant 时给换库配方，而不是笼统的「实现变体」）
"""
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ns = _load("_ns_levelsched", ENGINE / "nextstep.py")


# ---------------------------------------------------------------- ① 等级序

def _case_test_level_order_low_to_high():
    """P0 最便宜先做，P4 最激进最后。顺序错了整条策略就反了。"""
    assert ns.LEVEL_ORDER == ("P0", "P1", "P2", "P3", "P4")


def _case_test_level_of_does_not_guess():
    """没标层必须返回空串 —— 「不许用推断代替记录」（交接文档 §6 硬约束 1）。"""
    assert ns._level_of({"level": "P0"}) == "P0"
    assert ns._level_of({"level": "p3"}) == "P3", "大小写要归一"
    assert ns._level_of({}) == "", "没标层不能猜成 P2"
    assert ns._level_of({"level": "P9"}) == "", "非法值不能当有效层"


def _case_test_level_rank_puts_unmarked_last():
    """未标层排**最后**（不是最前）：没标层的候选不该抢在 P0 前面。"""
    ranks = [ns._level_rank({"level": lv}) for lv in ns.LEVEL_ORDER]
    assert ranks == [0, 1, 2, 3, 4]
    assert ns._level_rank({}) > ns._level_rank({"level": "P4"})


# ---------------------------------------------------------------- ② 连击判定

def _rec(level, decision):
    return {"level": level, "decision": decision}


def _case_test_nogain_streak_two_marks_exhausted():
    """同层连续 2 次 NO_GAIN → 该层走完（业主判据）。"""
    recs = [_rec("P0", "REJECTED_NO_GAIN"), _rec("P0", "REJECTED_NO_GAIN")]
    assert ns._level_nogain_streak(recs, "P0") == 2
    assert ns._level_exhausted(recs, "P0") is True


def _case_test_one_nogain_not_exhausted():
    assert ns._level_exhausted([_rec("P0", "REJECTED_NO_GAIN")], "P0") is False


def _case_test_inconclusive_breaks_streak():
    """INCONCLUSIVE 是「没测准」不是「试过没用」—— 不能判死该层。

    否则一层只试了 2 次没测准就被标记走完，等于用噪声关掉一整层。
    """
    recs = [_rec("P0", "REJECTED_NO_GAIN"), _rec("P0", "INCONCLUSIVE")]
    assert ns._level_exhausted(recs, "P0") is False


def _case_test_other_levels_do_not_break_streak():
    """中间夹着别的层的记录，不打断本层连击（各层独立计）。"""
    recs = [_rec("P0", "REJECTED_NO_GAIN"),
            _rec("P2", "ACCEPTED"),
            _rec("P0", "REJECTED_NO_GAIN")]
    assert ns._level_exhausted(recs, "P0") is True


def _case_test_missing_level_in_record_is_skipped():
    """记录没写 level 就跳过不计 —— 不猜它属于哪层。"""
    recs = [{"decision": "REJECTED_NO_GAIN"}, {"decision": "REJECTED_NO_GAIN"}]
    assert ns._level_exhausted(recs, "P0") is False


# ---------------------------------------------------------------- ③ 排序键

def _case_test_sort_key_prefers_low_level():
    cands = [{"id": "p2", "level": "P2", "priority": 1},
             {"id": "p0", "level": "P0", "priority": 99}]
    order = [c["id"] for c in sorted(cands, key=lambda c: ns._candidate_sort_key(c, []))]
    assert order == ["p0", "p2"], "P0 必须排在 P2 前，哪怕 priority 更差"


def _case_test_sort_key_pushes_exhausted_level_last():
    """P0 走完后，P0 候选要排到最后，让引擎自然抬层。"""
    cands = [{"id": "p0", "level": "P0"}, {"id": "p1", "level": "P1"}]
    recs = [_rec("P0", "REJECTED_NO_GAIN"), _rec("P0", "REJECTED_NO_GAIN")]
    order = [c["id"] for c in sorted(cands, key=lambda c: ns._candidate_sort_key(c, recs))]
    assert order == ["p1", "p0"]


def _case_test_sort_key_priority_within_same_level():
    cands = [{"id": "b", "level": "P1", "priority": 5},
             {"id": "a", "level": "P1", "priority": 1}]
    order = [c["id"] for c in sorted(cands, key=lambda c: ns._candidate_sort_key(c, []))]
    assert order == ["a", "b"]


# ---------------------------------------------------------------- ④ 跳级说明

def _case_test_skip_note_when_lower_level_untried():
    """选了 P2 而池里有 P0 → why 必须写明「跳过 P0」。"""
    p2 = {"id": "c2", "level": "P2"}
    p0 = {"id": "c0", "level": "P0"}
    note = ns._skip_level_note([p2, p0], p2, [], all_cands=[p2, p0])
    assert "跳过 P0" in note, note


def _case_test_skip_note_mentions_exhausted_reason():
    p2 = {"id": "c2", "level": "P2"}
    p0 = {"id": "c0", "level": "P0"}
    recs = [_rec("P0", "REJECTED_NO_GAIN"), _rec("P0", "REJECTED_NO_GAIN")]
    note = ns._skip_level_note([p2], p2, recs, all_cands=[p2, p0])
    assert "跳过 P0" in note and "NO_GAIN" in note, note


def _case_test_no_skip_note_when_already_lowest():
    p0 = {"id": "c0", "level": "P0"}
    assert ns._skip_level_note([p0], p0, [], all_cands=[p0]) == ""


# ---------------------------------------------------------------- ⑤ 集成：P0 换库配方

_ADAPTER = '''VARIANTS = ("v1",)


def build_inputs(p, **k):
    return {}


def get_runner(n, **k):
    return lambda *a, **kw: None
'''


def _mkcard(tmp_path, cands, level=None):
    card = tmp_path / "op-p0test"
    (card / "bench").mkdir(parents=True)
    (card / "shapes.yaml").write_text("pub-2048:\n  params:\n    M: 2048\n", encoding="utf-8")
    (card / "contract.yaml").write_text(
        "op: t\ntolerance:\n  vs_fp32_ref:\n    mode: tolerance\n    max_abs: 0.05\n",
        encoding="utf-8")
    (card / "_common.py").write_text(_ADAPTER, encoding="utf-8")
    (card / "bench" / "ab.py").write_text("# stub\n", encoding="utf-8")
    (card / "variants.yaml").write_text("variants: []\n", encoding="utf-8")
    (card / "roofline.json").write_text(
        '{"binding": "occupancy", "bound": "mixed", "layer": "implementation",'
        ' "achieved_tf": 90.0, "achievable_tf": 214.0, "gap": 2.38,'
        ' "layer_why": "VGPR 占满", "pmc_crosscheck": {"likely_limiter": "VGPR",'
        ' "residency": "vgpr"}}', encoding="utf-8")
    doc = {"directions": [{"id": "occupancy", "statement": "x",
                           "status": "open", "refutes": 0},
                          {"id": "swap-library", "statement": "y",
                           "status": "open", "refutes": 0}],
           "candidates": cands, "methods": []}
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return card


def _discipline(cid: str, scope: str) -> dict:
    """`run` 的四项纪律字段（2026-12-04：next 与 run 共用同一套门）。

    夹具原来是逐个手补 `change_scope`，现在四项都要带 —— 补齐才是**如实模拟
    真实卡**（`op_bootstrap.build_candidates_yaml` 已同步产出这四项）。
    要测「缺字段」请显式传 `cost_account=None` 覆盖。
    """
    return {
        "cost_account": {"saves": "夹具：省一次访存", "adds": "夹具：无",
                         "fits": "夹具：放得下", "verdict": "net_positive",
                         "basis": "夹具构造，非实测"},
        "change_scope": scope,
        "expected_evidence": "runs/loop 里该 tag 的 cand_ms 低于 base",
        "precise_target_evidence": "runs/loop/*.jsonl tag=%s 的 cand_ms 字段" % cid,
    }


def _p0_cand():
    return {"id": "p0-aiter", "level": "P0", "direction": "swap-library",
            "status": "pending", "priority": 9, "library": "aiter-ck-moe",
            "means": "整层换 aiter", "expect": "-3%",
            "coverage": {"binding_hit": True, "hw_ok": True, "not_for_clear": True},
            **_discipline("p0-aiter", "换库：aiter")}


def _p2_cand():
    return {"id": "p2-tile", "level": "P2", "direction": "occupancy",
            "status": "pending", "priority": 1, "variant": "v1",
            "means": "降 VGPR", "expect": "-3%",
            **_discipline("p2-tile", "occupancy")}


def test_p0_candidate_gets_library_recipe(tmp_path):
    """P0 候选（无 variant）→ implement 必须给**换库配方**，不是笼统「实现变体」。"""
    card = _mkcard(tmp_path, [_p0_cand()])
    p = ns.plan_next(card)
    assert p["task_type"] == "implement", p
    why = str(p.get("why") or p.get("reason") or "")
    assert "P0" in why or "换库" in why, why
    det = p.get("detail") or {}
    steps = " ".join(str(x) for x in (det.get("manual_steps") or []))
    assert "scaffold_p0_variant.py" in steps, "要指向脚手架脚本：%s" % steps
    assert (det.get("library") or "") == "aiter-ck-moe"


def test_routed_level_beats_low_level_priority(tmp_path):
    """瓶颈路由命中时（mixed → P2），**routed 层优先于低层的 priority 优势**。

    ★ 2026-12-05 改期望（原用例名 `test_p0_preferred_over_p2_despite_worse_priority`）：
    原期望锁的是路由之前的语义「P0 永远先做」。mixed bound 下 required_level=P2，
    P0 < P2 → `run` 的强制晋升门**一定拒** —— 原期望等于让 nextstep 给一条自己
    会拒绝的指令（「next 派 P0、run 拒 P0」的死锁）。
    现在的前提是：**低层可跑（>= req）才优先**；低于 req 的候选不许当下一步。
    夹具/判据没动，只改期望。
    """
    card = _mkcard(tmp_path, [_p2_cand(), _p0_cand()])
    p = ns.plan_next(card)
    det = p.get("detail") or {}
    route = det.get("route") or {}
    assert route.get("level") == "P2", "mixed bound 应路由到 P2：%r" % (route,)
    assert str(det.get("tag")) != "p0-aiter", (
        "P0 低于路由层 P2，run 会拒，不能当下一步：%r" % (det,))
    # 给的是 routed 层的东西：P2 的 v1 已实现且没跑过 → ab_test
    assert p["task_type"] == "ab_test", p
    assert str(det.get("tag")) == "p2-tile", det
    p_axis = [x for x in ns._load("escalation").gate_problems(card, "p2-tile")
              if str(x).startswith("【P 轴")]
    assert not p_axis, "next 点名的候选被 P 轴强制门拒：%r" % (p_axis,)


def test_exhausted_p0_moves_to_next_level(tmp_path):
    """P0 连续 2 次 NO_GAIN → 不再推 P0，抬到 P1/P2。"""
    card = _mkcard(tmp_path, [_p2_cand(), _p0_cand()])
    rd = card / "runs" / "loop"
    rd.mkdir(parents=True)
    # 两条记录的 ts 必须不同：`read_records` 按整条 JSON 去重（防镜像重复），
    # 两条完全相同的记录会被合并成 1 条 —— 那不是引擎的 bug，是畸形输入。
    with (rd / "20261204.jsonl").open("w", encoding="utf-8") as f:
        for _i in range(2):
            f.write('{"ts": "2026-12-04T00:00:0%d", "tag": "p0-x", "level": "P0",'
                    ' "shape": "pub-2048", "decision": "REJECTED_NO_GAIN",'
                    ' "cand_ms": 0.2, "base_ms": 0.19}\n' % (_i + 1))
    p = ns.plan_next(card)
    det = p.get("detail") or {}
    # P0 已实现（variant 在适配器里没有，但 P2 的 v1 可跑）→ 应该转到 ab_test 或至少不选 P0
    assert str(det.get("tag")) != "p0-aiter", (
        "P0 已连续 2 次 NO_GAIN，不该继续推它：%r" % p)


def test_module_cases():
    run_function_cases([
        ("test_level_order_low_to_high", _case_test_level_order_low_to_high),
        ("test_level_of_does_not_guess", _case_test_level_of_does_not_guess),
        ("test_level_rank_puts_unmarked_last", _case_test_level_rank_puts_unmarked_last),
        ("test_nogain_streak_two_marks_exhausted", _case_test_nogain_streak_two_marks_exhausted),
        ("test_one_nogain_not_exhausted", _case_test_one_nogain_not_exhausted),
        ("test_inconclusive_breaks_streak", _case_test_inconclusive_breaks_streak),
        ("test_other_levels_do_not_break_streak", _case_test_other_levels_do_not_break_streak),
        ("test_missing_level_in_record_is_skipped", _case_test_missing_level_in_record_is_skipped),
        ("test_sort_key_prefers_low_level", _case_test_sort_key_prefers_low_level),
        ("test_sort_key_pushes_exhausted_level_last", _case_test_sort_key_pushes_exhausted_level_last),
        ("test_sort_key_priority_within_same_level", _case_test_sort_key_priority_within_same_level),
        ("test_skip_note_when_lower_level_untried", _case_test_skip_note_when_lower_level_untried),
        ("test_skip_note_mentions_exhausted_reason", _case_test_skip_note_mentions_exhausted_reason),
        ("test_no_skip_note_when_already_lowest", _case_test_no_skip_note_when_already_lowest),
    ])
