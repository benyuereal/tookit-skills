#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`engine/ledger.py` 类型化返回值的行为守卫 —— **序列化逐字节等价**。

## 为什么这个文件必须存在（2026-12-04 业主指出「很多地方返回裸 dict」）

业主要求「按面向对象 / 上下文的方式重构」。这类重构**最大的风险不是写错类**，
而是**顺手改了序列化形状**：`json.dumps` 少一个键、键顺序变了、`None` 被写成
空串 —— 都会让 `report["replan"]`、`next --json` 的下游静默变化，而单元测试
往往只断言某几个键，测不出来。

所以这个文件只守三件事，全部是**机器可验的硬断言**：

  ① `to_dict()` 与**改类之前**的裸 dict **逐字节相同**（`json.dumps` 字符串相等，
     含键顺序）；
  ② 读协议（`r["action"]` / `r.get(...)` / `in` / `==`）保持兼容 —— 业主的
     硬约束是「不许为让测试通过而改测试期望值」，所以老读法必须能活；
  ③ 拒绝不可逆的字段漂移：`Citation` 的**两个来源键序不同**是旧实现的既成
     事实（候选自带 cites vs runs/loop 记录），重构必须原样保留，而不是"统一
     成更整齐的顺序"。

## 这条基线从哪来

`_BEFORE` 常量里的字符串是**改类之前**在本机用下面的脚本实测的（不是手写
想象出来的）：

    python3 -I -c "... ledger.replan(...) ... json.dumps(r, ensure_ascii=False)"

每个用例的注释里都写了它对应的旧实现分支（见 `ledger.replan` 的五个分支）。
"""
import importlib.util
import json
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
LEDGER = REPO / "Plugins/ops/engine/ledger.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ledger_types", str(LEDGER))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ledger = _load()
Cand = ledger.Cand
Top = ledger.Top


def _dump(obj):
    """序列化器：对类型化对象走 `to_dict()`，对 dict 原样 dump。"""
    if hasattr(obj, "to_dict"):
        obj = obj.to_dict()
    return json.dumps(obj, ensure_ascii=False)


# ---------------------------------------------------------------- ① 逐字节等价

#: `replan()` 五个分支的**改类之前**实测输出（键顺序在内）。
#: 来源：ledger.replan 的 return dict 字面量，用 json.dumps(..., ensure_ascii=False)。
_BEFORE = {
    "no_new_direction": '{"action": "STOP", "reason": "无可挖方向"}',
    "ev_collapse": '{"action": "STOP", "reason": "EV 塌缩到 0.3 以下"}',
    "ev_halved": '{"action": "STOP", "reason": "EV 掉了一半以上"}',
    "same_top": '{"action": "CONTINUE_SAME", "reason": "top1 未变"}',
    "stalled": '{"action": "STALLED", "reason": "没拉开差距，可能是抖动"}',
    # CONTINUE_SWITCH 是**唯一带 cited 键**的分支（旧实现只有这里放 cited）
    "switch_cited_ledger": (
        '{"action": "CONTINUE_SWITCH", "reason": "换向", "cited": '
        '{"card": "x", "ts": "2026-01-01T00:00:00", "tag": "a", '
        '"verdict": "REJECTED_NO_GAIN"}}'),
    "switch_cited_rejected": (
        '{"action": "CONTINUE_SWITCH", "reason": "换向", "cited": '
        '{"tag": "a", "verdict": "cited-by-candidate", "card": null, "ts": null}}'),
    "switch_no_citation": (
        '{"action": "CONTINUE_SWITCH", "reason": "换向", "cited": null}'),
}

#: `ledger_cites()` 直接调用的**改类之前**实测输出。两个来源的键序不同 ——
#: 这是旧实现的既成事实，必须原样保留（见 Citation._order 的注释）。
_CITES_BEFORE = {
    "from_rejected": ('{"tag": "a", "verdict": "cited-by-candidate", '
                      '"card": null, "ts": null}'),
    "from_ledger": ('{"card": "x", "ts": "2026-01-01T00:00:00", "tag": "a", '
                    '"verdict": "REJECTED_NO_GAIN"}'),
}

_LEDGER = [{"card": "x", "ts": "2026-01-01T00:00:00", "tag": "a",
            "decision": "REJECTED_NO_GAIN"}]


def _case_test_replan_serialization_is_byte_identical():
    """五个分支 + 三种 citation 形态的序列化与改类前**逐字节相同**。"""
    prev = Top([Cand("a", "a", 0.5)])
    cases = {
        "no_new_direction": (Top([Cand("a", "a", 0.8)]), Top([]), None),
        "ev_collapse": (Top([Cand("a", "a", 0.8)]), Top([Cand("b", "b", 0.29)]), None),
        "ev_halved": (Top([Cand("a", "a", 0.8)]), Top([Cand("b", "b", 0.39)]), None),
        "same_top": (Top([Cand("a", "a", 0.5)]), Top([Cand("a", "a", 0.5)]), None),
        "stalled": (Top([Cand("a", "a", 0.5)]),
                    Top([Cand("b", "b", 0.5), Cand("c", "c", 0.4)]), None),
        "switch_cited_ledger": (
            prev, Top([Cand("b", "b", 0.9), Cand("c", "c", 0.2)], ledger=_LEDGER),
            _LEDGER),
        "switch_cited_rejected": (
            prev,
            Top([Cand("b", "b", 0.9), Cand("c", "c", 0.2)],
                rejected=ledger.RejectedList(
                    [Cand("z", "z", 0.1, raw={"id": "z", "cites": ["a"]})])),
            []),
        "switch_no_citation": (
            prev, Top([Cand("d", "d", 0.9), Cand("e", "e", 0.2)]), []),
    }
    for name, (p, n, led) in cases.items():
        got = _dump(ledger.replan(p, n, ledger=led))
        assert got == _BEFORE[name], (
            "%s 的序列化变了（这是**对外契约**，不许改）：\n  改前: %s\n  改后: %s"
            % (name, _BEFORE[name], got))


def _case_test_ledger_cites_serialization_is_byte_identical():
    """两个来源的 citation 键序各自保留（旧实现就这样，不是笔误）。"""
    rejected = ledger.RejectedList(
        [Cand("z", "z", 0.1, raw={"id": "z", "cites": ["a"]})])
    got = _dump(ledger.ledger_cites(rejected, Cand("a", "a", 0.5), ledger=[]))
    assert got == _CITES_BEFORE["from_rejected"], got

    got = _dump(ledger.ledger_cites([], Cand("a", "a", 0.5), ledger=_LEDGER))
    assert got == _CITES_BEFORE["from_ledger"], got

    assert ledger.ledger_cites([], Cand("a", "a", 0.5), ledger=[]) is None


def _case_test_replan_only_switch_branch_has_cited_key():
    """`cited` 键**只在 CONTINUE_SWITCH** 出现 —— 多一个键就改了 JSON 形状。"""
    stop = ledger.replan(Top([Cand("a", "a", 0.8)]), Top([]))
    assert list(stop.to_dict().keys()) == ["action", "reason"]
    same = ledger.replan(Top([Cand("a", "a", 0.5)]), Top([Cand("a", "a", 0.5)]))
    assert "cited" not in same
    switch = ledger.replan(Top([Cand("a", "a", 0.5)]),
                           Top([Cand("b", "b", 0.9), Cand("c", "c", 0.2)]), ledger=[])
    assert list(switch.to_dict().keys()) == ["action", "reason", "cited"]


# ---------------------------------------------------------------- ② 读协议兼容


def _case_test_attribute_access_is_the_recommended_way():
    """属性访问是推荐写法（有补全、拼错立刻 AttributeError）。"""
    r = ledger.replan(Top([Cand("a", "a", 0.5)]), Top([Cand("a", "a", 0.5)]))
    assert r.action == "CONTINUE_SAME"
    assert r.reason == "top1 未变"
    assert r.is_switch is False
    assert r.should_stop is False
    assert r.is_stalled is False


def _case_test_mapping_protocol_keeps_old_readers_alive():
    """老读法（`r["action"]` / `.get` / `in` / `len`）仍然可用。

    理由：硬约束「不许为让测试通过而改测试期望值」——老读法不是期望值，
    但它被大量测试与脚本使用；重构不该逼所有读侧同时改。
    """
    r = ledger.replan(Top([Cand("a", "a", 0.5)]), Top([Cand("a", "a", 0.5)]))
    assert r["action"] == "CONTINUE_SAME"
    assert r.get("reason") == "top1 未变"
    assert r.get("nope", "dflt") == "dflt"
    assert "action" in r and "nope" not in r
    assert set(r.keys()) == {"action", "reason"}
    assert len(r) == 2
    assert dict(r.items()) == {"action": "CONTINUE_SAME", "reason": "top1 未变"}
    assert list(r) == ["action", "reason"]


def _case_test_equality_with_plain_dict():
    """`r == {...}` 与 `{...} == r` 都按序列化形状比。"""
    r = ledger.replan(Top([Cand("a", "a", 0.5)]), Top([Cand("a", "a", 0.5)]))
    expected = {"action": "CONTINUE_SAME", "reason": "top1 未变"}
    assert r == expected
    assert expected == r


def _case_test_dict_unpacking_uses_to_dict():
    """`{**r}` 得到的是**序列化形状**（不是 dataclass 的字段布局）。

    这保证 `{"round": n, **r}` 这种老写法写进报告的内容与改类前一致。
    """
    r = ledger.replan(Top([Cand("a", "a", 0.5)]), Top([Cand("b", "b", 0.9),
                                                      Cand("c", "c", 0.2)]), ledger=[])
    assert {**r} == {"action": "CONTINUE_SWITCH", "reason": "换向", "cited": None}


def _case_test_from_dict_roundtrips_and_preserves_key_order():
    """`from_dict()` 读旧数据后再 `to_dict()`，**键序原样还原**。"""
    old = {"card": "x", "ts": "t", "tag": "a", "verdict": "V"}
    c = ledger.Citation.from_dict(old)
    assert json.dumps(c.to_dict()) == json.dumps(old)
    rd = ledger.ReplanDecision.from_dict(
        {"action": "CONTINUE_SWITCH", "reason": "换向", "cited": old})
    assert json.dumps(rd.to_dict()) == json.dumps(
        {"action": "CONTINUE_SWITCH", "reason": "换向", "cited": old})


def _case_test_from_dict_tolerates_garbage():
    """读不懂的历史数据**返回 None**，而不是抛（账本字段是开放的）。"""
    assert ledger.Citation.from_dict(None) is None
    assert ledger.Citation.from_dict([]) is None
    assert ledger.Citation.from_dict({}) is None          # 缺 tag
    assert ledger.ReplanDecision.from_dict("x") is None
    assert ledger.ReplanDecision.from_dict({}) is None    # 缺 action


# ---------------------------------------------------------------- ③ judge


def test_judge_serialization_and_none_decision(tmp_path):
    """`judge()` 的 `to_dict()` 键序 = decision / records / reason。

    `decision is None` 是合法值（「本轮没有新增记录」），必须与
    「字段拼错读不到」区分 —— 这是它从裸 dict 改成类的直接理由。
    """
    card = tmp_path / "op-j"
    (card / "runs" / "loop").mkdir(parents=True)
    (card / "runs" / "loop" / "a.jsonl").write_text(
        json.dumps({"decision": "ACCEPTED_BITEXACT", "tag": "v", "cand_ms": 0.1})
        + "\n", encoding="utf-8")
    j = ledger.judge(card, 0)
    assert j.decision == "ACCEPTED_BITEXACT"
    assert j.reason == "读自 runs/loop"
    assert json.dumps(j.to_dict(), ensure_ascii=False) == json.dumps(
        {"decision": "ACCEPTED_BITEXACT",
         "records": [{"decision": "ACCEPTED_BITEXACT", "tag": "v",
                      "cand_ms": 0.1}],
         "reason": "读自 runs/loop"}, ensure_ascii=False)

    empty = tmp_path / "op-empty"
    empty.mkdir()
    j0 = ledger.judge(empty, 0)
    assert j0.decision is None
    assert j0.records == []
    assert list(j0.to_dict().keys()) == ["decision", "records", "reason"]
    # 老读法仍可用
    assert j0["decision"] is None


def test_module_cases():
    run_function_cases([
        ("test_replan_serialization_is_byte_identical", _case_test_replan_serialization_is_byte_identical),
        ("test_ledger_cites_serialization_is_byte_identical", _case_test_ledger_cites_serialization_is_byte_identical),
        ("test_replan_only_switch_branch_has_cited_key", _case_test_replan_only_switch_branch_has_cited_key),
        ("test_attribute_access_is_the_recommended_way", _case_test_attribute_access_is_the_recommended_way),
        ("test_mapping_protocol_keeps_old_readers_alive", _case_test_mapping_protocol_keeps_old_readers_alive),
        ("test_equality_with_plain_dict", _case_test_equality_with_plain_dict),
        ("test_dict_unpacking_uses_to_dict", _case_test_dict_unpacking_uses_to_dict),
        ("test_from_dict_roundtrips_and_preserves_key_order", _case_test_from_dict_roundtrips_and_preserves_key_order),
        ("test_from_dict_tolerates_garbage", _case_test_from_dict_tolerates_garbage),
    ])
