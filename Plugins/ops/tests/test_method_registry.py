#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""方法目录（method_registry / method_catalog / method_options）的契约测试。

## 防什么回归

这套东西是「从瓶颈轴走到具体方法」的那一步。它坏掉的表现很隐蔽：
- registry 少了字段 → `method_options` 排序静默错（不报错，只是排错）
- 耦合组引用了不存在的方法 id → 归因去重失效
- 跳过码不是枚举 → 「从没被触发的方法」统计不出来
- 出处丢了 → MIT 归属丢失（法律问题，不是风格问题）

## 来源

`method_registry.json` 借用自 cuda-optimized-skill（MIT, Copyright (c) 2026 aa24aa），
原样搬入 + 加 `_provenance`。`method_catalog.md` 是对应的人读版。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

ROOT = Path(__file__).resolve().parents[3]          # 仓库根
REF = ROOT / "Plugins" / "ops" / "references"
REG = REF / "method_registry.json"
CAT = REF / "method_catalog.md"
SKILL = ROOT / "Plugins" / "ops" / "skills" / "auto-iteration" / "SKILL.md"
OPTS = ROOT / "scripts" / "tools/method_options.py"

AXES = ("compute", "memory", "latency")
DIRECTIONS = ("low_is_bad", "high_is_bad", "manual")
SKIP_CODES = {"already_selected", "arch_incompatible", "feature_unavailable",
              "skip_condition", "no_trigger"}
REQUIRED_FIELDS = ("axis", "priority", "name", "trigger_metric",
                   "trigger_direction", "evidence_scope")


@pytest.fixture(scope="module")
def reg() -> dict:
    assert REG.is_file(), "method_registry.json 丢了（来源：cuda-optimized-skill, MIT）"
    return json.loads(REG.read_text(encoding="utf-8"))


# ─────────────────────────── registry 结构 ───────────────────────────

def test_registry_parses_and_has_methods(reg):
    """防：registry 被写成空对象 / 结构被改名。"""
    assert isinstance(reg.get("methods"), dict)
    assert len(reg["methods"]) >= 30, "方法数掉了（当前 %d，原先 31）" % len(reg["methods"])


def test_every_method_has_required_fields(reg):
    """防：新增方法时漏字段 → method_options 排序静默错（不报错）。"""
    missing = []
    for mid, m in reg["methods"].items():
        for f in REQUIRED_FIELDS:
            if f not in m:
                missing.append("%s 缺 %s" % (mid, f))
    assert not missing, "方法缺字段：\n  " + "\n  ".join(missing)


def test_axis_is_known_enum(reg):
    """防：造出新轴（如 'misc'）→ 按轴过滤时不出现，等于该方法隐身。"""
    bad = {m["axis"] for m in reg["methods"].values()} - set(AXES)
    assert not bad, "未知 axis：%s" % bad


def test_trigger_direction_is_known_enum(reg):
    """防：direction 拼错（如 low_is_bad 写成 low）→ 触发判断永远 False。"""
    bad = {m["trigger_direction"] for m in reg["methods"].values()} - set(DIRECTIONS)
    assert not bad, "未知 trigger_direction：%s" % bad


def test_priority_is_positive_int(reg):
    """防：priority 写成字符串 → 排序时 TypeError 或字典序（'10' < '9'）。"""
    bad = [mid for mid, m in reg["methods"].items()
           if not isinstance(m["priority"], int) or m["priority"] < 1]
    assert not bad, "priority 非正整数：%s" % bad


# ─────────────────────────── 耦合 / 跳过 / 反作弊 ───────────────────────────

def test_coupled_methods_only_reference_existing_ids(reg):
    """防：耦合组引用不存在的方法 id → 归因去重失效（两个方法各算一份收益）。"""
    all_ids = set(reg["methods"])
    bad = []
    for grp in reg.get("coupled_methods") or []:
        for mid in grp.get("ids") or []:
            if mid not in all_ids:
                bad.append(mid)
    assert not bad, "耦合组引用了不存在的方法：%s" % bad


def test_coupled_groups_have_at_least_two_and_a_note(reg):
    """防：耦合组只有 1 个 id（等于没耦合）或没有 note（不知道为什么耦合）。"""
    bad = []
    for i, grp in enumerate(reg.get("coupled_methods") or []):
        if len(grp.get("ids") or []) < 2:
            bad.append("第 %d 组只有 %d 个 id" % (i, len(grp.get("ids") or [])))
        if not (grp.get("note") or "").strip():
            bad.append("第 %d 组没有 note" % i)
    assert not bad, "\n  ".join(bad)


def test_skip_reason_codes_match_enum(reg):
    """防：跳过码写成自由文本 → 「哪些方法从没被触发」统计不出来。"""
    got = set(reg.get("skip_reason_codes") or [])
    assert got, "skip_reason_codes 空了"
    assert got == SKIP_CODES, "跳过码枚举变了：多了 %s，少了 %s" % (
        got - SKIP_CODES, SKIP_CODES - got)


def test_unsupported_assumptions_present(reg):
    """防：4 条反作弊假设被删（它们是"看起来对但实际错"的陷阱，比方法本身值钱）。"""
    ua = reg.get("unsupported_assumptions") or []
    assert len(ua) >= 4, "反作弊假设少于 4 条（当前 %d）" % len(ua)
    joined = " ".join(ua).lower()
    # 至少覆盖两个关键点：AMD 助记符不等于 Hygon 证据 / 不要只看 __has_builtin
    assert "mfma" in joined or "amd" in joined, "缺『AMD 名字不等于 Hygon 证据』那条"
    assert "__has_builtin" in joined, "缺『不要只信 __has_builtin』那条"


def test_provenance_preserved(reg):
    """防：MIT 归属丢失 —— 这是法律问题，不是风格问题。"""
    p = reg.get("_provenance") or {}
    assert p.get("source"), "缺 _provenance.source"
    assert "cuda-optimized-skill" in p["source"]
    assert "MIT" in (p.get("license") or "").upper()
    assert p.get("borrowed_at")


# ─────────────────────────── 人读文档与接线 ───────────────────────────

def test_catalog_lists_every_method(reg):
    """防：registry 加了方法但目录没同步 → agent 读目录时看不到。"""
    if not CAT.is_file():
        pytest.fail("method_catalog.md 丢了")
    text = CAT.read_text(encoding="utf-8")
    missing = [mid for mid in reg["methods"] if mid not in text]
    assert not missing, "目录缺这些方法：%s" % missing


def _case_test_catalog_states_hard_rules():
    """防：四条硬纪律（每轮 1..3 项 / 不为预算凑数 / 不伪造方法 ID / 缺证据记未验证）被删。"""
    text = CAT.read_text(encoding="utf-8")
    for kw in ("1..3", "不为预算凑数", "不伪造方法 ID", "未验证"):
        assert kw in text, "目录缺硬纪律关键词：%s" % kw


def _case_test_skill_md_points_to_catalog():
    """防：目录存在但 SKILL.md 不指路 → agent 不知道有这东西（今天的教训）。"""
    text = SKILL.read_text(encoding="utf-8")
    assert "method_catalog.md" in text, "auto-iteration/SKILL.md 没链接方法目录"


# ─────────────────────────── method_options 消费 ───────────────────────────

def _opts():
    import importlib.util
    spec = importlib.util.spec_from_file_location("method_options", OPTS)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_options_returns_all_when_axis_is_none(reg):
    """防：不加 --axis 时返回空 —— 那等于这个工具默认没用。"""
    m = _opts()
    rows = m.options(registry=reg)
    assert len(rows) == len(reg["methods"])


def test_options_filters_by_axis(reg):
    """防：--axis 过滤失效（返回别的轴的方法）。"""
    m = _opts()
    rows = m.options(axis="memory", registry=reg)
    assert rows, "memory 轴无候选"
    assert {r["axis"] for r in rows} == {"memory"}


def _case_test_binding_maps_to_expected_axes():
    """防：roofline binding → 方法轴的映射写错（occupancy 是最关键的映射）。"""
    m = _opts()
    assert m.BINDING_TO_AXES["occupancy"] == ["latency", "compute"]
    assert m.BINDING_TO_AXES["memory"] == ["memory"]
    # 未知 binding 不许炸，要退化成全部轴
    assert m.BINDING_TO_AXES.get("不存在的binding", m.AXES) == m.AXES


def test_known_refuted_marks_blocked(reg):
    """防：已知死路没被排除 → agent 又去试 persistent/split-K（本卡实测已否）。"""
    m = _opts()
    rows = m.options(axis="latency", registry=reg,
                     known_refuted={"latency.persistent_scheduler"})
    hit = [r for r in rows if r["method_id"] == "latency.persistent_scheduler"]
    assert hit, "该方法的条目丢了"
    assert not hit[0]["applicable"], "已知死路仍被标为 applicable"
    assert hit[0]["blocked_by"], "已知死路没有 blocked_by 说明"


def test_trigger_hit_uses_direction(reg):
    """防：触发方向算反（high_is_bad 却用低值命中）。"""
    m = _opts()
    # compute.mixed_precision_fp8_bf8 的 trigger 是 SQ_INSTS_VALU_F32(high_is_bad)
    hi = m.options(axis="compute", registry=reg,
                   metrics={"SQ_INSTS_VALU_F32": 0.9})
    row = [r for r in hi if r["method_id"] == "compute.mixed_precision_fp8_bf8"][0]
    assert row["trigger_hit"] is True, "高值应该命中 high_is_bad"
    lo = m.options(axis="compute", registry=reg,
                   metrics={"SQ_INSTS_VALU_F32": 0.1})
    row2 = [r for r in lo if r["method_id"] == "compute.mixed_precision_fp8_bf8"][0]
    assert row2["trigger_hit"] is False, "低值不该命中 high_is_bad"


def test_coupled_info_surfaced(reg):
    """防：耦合信息没带出来 → agent 不知道要一起改，归因时重复计数。"""
    m = _opts()
    rows = m.options(axis="compute", registry=reg)
    row = [r for r in rows if r["method_id"] == "compute.mmac_tensor_core"][0]
    assert row["coupled"], "mmac_tensor_core 应该带耦合组"
    assert any("ds_read_matrix_layout" in w
               for c in row["coupled"] for w in c["with"]), \
        "耦合信息里没有 ds_read_matrix_layout：%r" % row["coupled"]


def _case_test_options_cli_json_contract():
    """防：CLI 的 --json 输出结构漂移（编排侧读它）。"""
    m = _opts()
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = m.main(["--axis", "memory", "--json", "--limit", "3"])
    assert rc in (0, 1)
    payload = json.loads(buf.getvalue())
    assert payload.get("ok") is True
    assert isinstance(payload.get("rows"), list)
    assert payload["rows"], "--axis memory 应该有候选"
    for r in payload["rows"]:
        assert "method_id" in r and "applicable" in r


def test_module_cases():
    run_function_cases([
        ("test_catalog_states_hard_rules", _case_test_catalog_states_hard_rules),
        ("test_skill_md_points_to_catalog", _case_test_skill_md_points_to_catalog),
        ("test_binding_maps_to_expected_axes", _case_test_binding_maps_to_expected_axes),
        ("test_options_cli_json_contract", _case_test_options_cli_json_contract),
    ])
