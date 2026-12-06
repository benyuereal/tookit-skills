# -*- coding: utf-8 -*-
"""P4-C：prompt / brief / Claude 模板硬规则的回归护栏。

## 为什么要有这组用例

attempt-64 的 agent **拿到了** CLAUDE.md、session_start 注入、brief 顶部行动块，
仍然花 10 次工具调用去 `grep engine/loop.py` / `escalation.py` 反推门禁，最后拿
读到的「例外条款」（`purpose: ablation/calibration`、`OPS_GATE_PERF_EVIDENCE=off`）
去绕门。也就是说：**规则写了，但没写成「判据从哪来」**。

P4-C 要求把三条硬规则写进所有 agent 会读的模板：

    「不要读 engine/ 内部实现来推断规则；用 next --json / tools 获取判据；
      若被阻，报告 rule_id，不要尝试绕门」

本文件逐个锚定这些模板（session_start / student / blocked 阶段 / brief / CLAUDE），
防止以后改文案时又把这条删了。
"""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
PLUGIN = REPO / "Plugins" / "ops"
PROMPTS = PLUGIN / "prompts"
INSTRUMENT_PROMPTS = PLUGIN / "instrument" / "prompts"

#: 三条硬规则的最小语义锚点（任一措辞变体命中即可）。
ANCHORS = {
    "no_engine_archaeology": ("不要读 `engine/`", "不要读 engine/", "不要逆向门禁",
                              "不许拿来反推门禁"),
    "use_next_json": ("next --json",),
    "report_rule_id": ("rule_id",),
    "no_bypass": ("不要绕门", "不要尝试绕过", "都算绕门"),
}


def _instrument_render():
    sys.path.insert(0, str(PLUGIN))
    import instrument  # noqa: PLC0415
    return instrument


def _all_hit(text, keys):
    return any(k in text for k in keys)


def _assert_hard_rules(text, where):
    for name, anchors in ANCHORS.items():
        assert _all_hit(text, anchors), (
            "%s 缺硬规则锚点 %r（P4-C：被阻信息必须从产物/rule_id 来）" % (where, name))


# ---------------------------------------------------------------- 运行时会读的模板
def test_session_start_prompt_contains_hard_rules():
    """SessionStart hook 注入的上下文（每个 arm 开局必读）。"""
    text = _instrument_render().render(
        "session_start",
        loop_py="<plugin>/engine/loop.py",
        bootstrap_py="<repo>/scripts/op_bootstrap.py")
    _assert_hard_rules(text, "instrument/prompts/session_start.md")
    assert "blocked[]" in text, "必须点名 blocked[]（否则 agent 不知道去哪拿判据）"


def test_student_prompt_contains_hard_rule():
    text = (INSTRUMENT_PROMPTS / "student.md").read_text(encoding="utf-8")
    assert "engine/" in text and "rule_id" in text, (
        "student.md 必须写：不要读 engine/ 源码推规则；被拒按 rule_id 报告")
    assert "next --json" in text or "status --json" in text


def test_blocked_stage_template_contains_rule_id_guidance():
    text = (PROMPTS / "stages" / "blocked.md").read_text(encoding="utf-8")
    assert "rule_id" in text
    assert "blocked" in text
    assert "不要读" in text or "不要逆向" in text
    assert re.search(r"不要(绕|去绕)|算绕门", text), "blocked 模板必须明确「绕门」是禁止项"


def test_brief_faststart_source_contains_hard_rules():
    """brief「⚡ 本轮第一件事」生成器：硬规则 + blocked 必须钉在顶部。

    这里做**静态**断言（`persist/brief.py::_render_faststart` 会跑 plan_next，
    依赖真卡/GPU，不适合放进单元测试）；模板内容的动态渲染由 `next --json` 的
    快照（test_p4c_blocked.py）覆盖。
    """
    src = (PLUGIN / "engine" / "persist" / "brief.py").read_text(encoding="utf-8")
    assert "硬规则·被阻时" in src
    assert "blocked" in src and "rule_id" in src
    assert "不要读 engine/" in src or "不要读 engine/ 源码" in src
    assert "绕门" in src


def test_claude_template_snippet_is_present_and_actionable():
    """CLAUDE 模板段（harness 的 CLAUDE.md 由外部仓生成，这里给出可粘贴文本）。"""
    p = PROMPTS / "CLAUDE-HARD-RULES.md"
    assert p.is_file(), "缺 CLAUDE 硬规则段（P4-C 交付物）"
    text = p.read_text(encoding="utf-8")
    _assert_hard_rules(text, "prompts/CLAUDE-HARD-RULES.md")
    assert "harness/arms/c.py" in text, "必须写清 harness 侧注入位置（可执行）"


# ---------------------------------------------------------------- 门文案（拒绝时）
def test_perf_evidence_block_message_has_rule_id_and_satisfy():
    """性能证据门的拒绝文案：带 rule_id + 满足方式，且**不再宣传逃生口**。"""
    sys.path.insert(0, str(PLUGIN / "engine"))
    spec = importlib.util.spec_from_file_location(
        "_p4c_perf_evidence", str(PLUGIN / "engine" / "perf_evidence.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    problems = [{"kind": "pmc", "rule_id": mod.rule_id_for("pmc"),
                 "why": "卡里没有任何 PMC 记录（runs/pmc/ 空）",
                 "hint": "调用 MCP 工具 pmc_counters", "soft": False}]
    msg = mod.block_message("impl-kpack", "native-kernel", problems)
    assert "[gate.perf_evidence.pmc]" in msg
    assert "满足方式：" in msg
    assert "rule_id" in msg
    assert "OPS_GATE_PERF_EVIDENCE=off" not in msg, (
        "P4-C：拒绝文案不许再告诉 agent 用环境变量关掉门（attempt-64 后门来源）")


def test_stage_gate_failure_reason_has_rule_id_prefix():
    """pipeline stage 出口门：失败 reason 带 `[rule_id]` + 满足方式。"""
    sys.path.insert(0, str(PLUGIN))
    import pipeline.stage_registry as mod  # noqa: PLC0415
    res = mod._fail("stage.s5_target", "性能目标未达标：achieved/achievable=41.9% < 70%")
    assert res.ok is False
    assert res.reasons[0].startswith("[stage.s5_target]")
    assert "满足方式：" in res.reasons[0]
    assert res.rule_ids == ("stage.s5_target",)
    assert res.how_to_satisfy


def test_stage_rule_help_matches_engine_catalog():
    """stage_registry 的本地满足方式必须与 engine/plan/blocked.py 的目录一致。

    两处分居是分层要求（pipeline 不 import engine），但**文案不能漂移** ——
    漂了就等于给 agent 两套「怎么解」。这里做同源断言。
    """
    sys.path.insert(0, str(PLUGIN))
    import pipeline.stage_registry as mod  # noqa: PLC0415
    spec2 = importlib.util.spec_from_file_location(
        "_p4c_blocked2", str(PLUGIN / "engine" / "plan" / "blocked.py"))
    catalog = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(catalog)
    for rid, how in mod._GATE_HOW.items():
        assert rid in catalog.RULES, "engine 目录缺 stage 规则 %r" % (rid,)
        want = str(catalog.RULES[rid]["how_to_satisfy"])
        assert want == how, (
            "stage 规则 %r 的满足方式与 engine 目录漂移：\n  pipeline: %r\n  engine  : %r"
            % (rid, how, want))


def test_ops_gate_rejection_prefix_helper():
    """hooks 拒绝文案：`[rule_id]` 前缀 + 满足方式/重试，幂等。"""
    sys.path.insert(0, str(PLUGIN / "hooks"))
    spec = importlib.util.spec_from_file_location(
        "_p4c_ops_gate", str(PLUGIN / "hooks" / "ops_gate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    once = mod._with_rule_id("gate.identity", "执行身份漂了")
    assert once.startswith("[gate.identity] 执行身份漂了")
    assert "满足方式" in once and "不要绕门" in once
    assert "重试：" in once
    twice = mod._with_rule_id("gate.identity", once)
    assert twice.count("[gate.identity]") == 1, "重复包装必须幂等"
