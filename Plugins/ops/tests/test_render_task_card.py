#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5-C 验收：prompt 渲染器（``pipeline/render.py``）+ ``global.md`` + 5 状态模板。

锁七件事（缺一件，prompt 就退化成「12×5 手抄模板」）：

1. **三层组装 + 行数预算**：``global.md`` ≤20 行 / 每份状态模板 ≤40 行 /
   任务卡 ≤40 行 / 整轮 prompt ≤100 行（设计 v2 §5.1）；
2. **prompt_key 优先级**：``stop > blocked > has_champion > has_candidate >
   no_candidate``；只读 Blackboard、**不建 CardState**；与 P5-A
   ``task_registry.prompt_key`` 同源（不复制优先级表）；
3. **5 状态 × 12 task 全量渲染**：四段顺序固定、幂等（纯函数）、mock Blackboard 下逐次一致；
4. **任务卡字段齐全**：task_type/phase/upstream 缺口(rule_id)/downstream/tools(required)/
   gate 阈值/command/retry_hint；``Decision.blocked`` 的 rule_id/threshold/current/
   how_to_satisfy 必须原样透出；
5. **禁止词**：``2>/dev/null``、``OPS_GATE_PERF_EVIDENCE=off``、教绕门的措辞不得出现在
   global/states 文件与任何渲染结果里；
6. **快照**：5 状态 × 3 个抽样 task 的渲染结构（首行/段标题/行数/任务卡行数）冻结；
7. **边界**：render 不 import engine、不 print、不写文件（AST）；``global_path`` 可覆盖、
   ``include_instrument=False`` 可关第 3 层。
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import contracts as C  # noqa: E402
from pipeline import render  # noqa: E402
from pipeline import task_registry as TR  # noqa: E402

TASK_VALUES = tuple(member.value for member in TR.TaskType)
TASK_SPECS = {value: TR.TASKS[TR.TaskType(value)] for value in TASK_VALUES}
#: 状态模板必须讲清的三个问题（该做什么 / 别做什么 / 何时算完成）。
STATE_SECTIONS = ("该做", "别做", "完成判据")
#: 任务卡固定字段（设计 v2 §5.1）的渲染标签。
CARD_LABELS = (
    "本步任务",
    "phase=",
    "目标：",
    "上游：",
    "下游（完成判据）：",
    "工具（required）：",
    "gate：",
    "gate 阈值",
    "命令：",
    "重试：",
)
SAMPLE_TASKS = ("card", "implement", "deliver")


# ---------------------------------------------------------------------------
# mock Blackboard：5 个 prompt_key 各造一份最小事实（dict 值故意用 object()）
# ---------------------------------------------------------------------------
def _kind(raw) -> str:
    return str(getattr(raw, "value", raw)).strip().lower()


def _all_artifacts() -> dict[str, object]:
    """12 task 的 upstream ∪ downstream（让正常渲染无 upstream 缺口）。"""
    kinds: set[str] = set()
    for spec in TR.TASKS.values():
        kinds.update(_kind(item) for item in spec.upstream)
        kinds.update(_kind(item) for item in spec.downstream)
    return {kind: object() for kind in sorted(kinds)}


def _problem() -> NS:
    return NS(
        rule_id="perf_evidence.freshness.pmc",
        threshold="pmc_age ≤ 24h",
        current="30h",
        how_to_satisfy="等安静窗口重跑 pmc_counters 后重新 next",
    )


def _blackboard(key: str = "no_candidate", *, evidence="all", card="op-demo", shape="pub-2048"):
    """按 prompt_key 造一份 duck-typed Blackboard（字段名/形状与真实 Blackboard 对齐）。"""
    if evidence == "all":
        evidence_map = _all_artifacts()
    elif evidence is None:
        evidence_map = {}
    else:
        evidence_map = dict(evidence)
    bb = NS(
        spec=NS(card=card, shapes=(shape,),
                path="Plugins/ops/skills/%s" % card),
        evidence=evidence_map,
        candidates=[],
        best=None,
        stop=NS(should_stop=False, reason="none", action="continue"),
        next_action=None,
        tag="",
    )
    if key == "has_candidate":
        bb.candidates = [NS(id="c1", status="todo", level="l3")]
    elif key == "has_champion":
        bb.best = NS(tag="impl-a", shape=shape, ms=0.1824)
    elif key == "blocked":
        bb.stop = NS(should_stop=False, reason="blocked", action="blocked")
        bb.next_action = NS(blocked=(_problem(),), retry_hint="等 GPU 空闲后重测 base")
    elif key == "stop":
        bb.stop = NS(should_stop=True, reason="achieved", action="finish")
    elif key != "no_candidate":
        raise AssertionError("未知 prompt_key：%r" % key)
    return bb


# ---------------------------------------------------------------------------
# 1. 文件存在 + 行数预算 + 模板结构
# ---------------------------------------------------------------------------
def test_global_and_state_files_cover_five_keys():
    assert render.prompt_key  # 模块导入即生效
    assert (render.PROMPTS_ROOT / "global.md").is_file()
    stems = {path.stem for path in render.STATES_ROOT.glob("*.md")}
    assert stems == set(render.PROMPT_KEYS) == set(TR.PROMPT_KEYS)
    assert render.PROMPT_KEYS == TR.PROMPT_KEYS == (
        "stop",
        "blocked",
        "has_champion",
        "has_candidate",
        "no_candidate",
    )


def test_prompt_file_line_budgets():
    global_text = (render.PROMPTS_ROOT / "global.md").read_text(encoding="utf-8")
    assert 1 <= len(global_text.splitlines()) <= render.MAX_GLOBAL_LINES
    for key in render.PROMPT_KEYS:
        text = (render.STATES_ROOT / ("%s.md" % key)).read_text(encoding="utf-8")
        lines = text.splitlines()
        assert 1 <= len(lines) <= render.MAX_STATE_LINES, (key, len(lines))
        for section in STATE_SECTIONS:
            assert section in text, (key, section)


# ---------------------------------------------------------------------------
# 2. prompt_key：5 状态 / 优先级 / mapping 兼容 / 与 P5-A 同源
# ---------------------------------------------------------------------------
def test_prompt_key_five_states():
    assert render.prompt_key(_blackboard("no_candidate")) == "no_candidate"
    assert render.prompt_key(_blackboard("has_candidate")) == "has_candidate"
    assert render.prompt_key(_blackboard("has_champion")) == "has_champion"
    assert render.prompt_key(_blackboard("blocked")) == "blocked"
    assert render.prompt_key(_blackboard("stop")) == "stop"


def test_prompt_key_priority():
    # 冠军 > 候选；blocked > 冠军；stop > 一切
    champion_with_candidate = NS(
        stop=NS(should_stop=False, reason="none", action="continue"),
        candidates=[NS(status="todo")],
        best=NS(tag="v1"),
        next_action=None,
    )
    assert render.prompt_key(champion_with_candidate) == "has_champion"
    blocked_with_champion = NS(
        stop=NS(should_stop=False, reason="blocked", action="blocked"),
        candidates=[NS(status="todo")],
        best=NS(tag="v1"),
        next_action=None,
    )
    assert render.prompt_key(blocked_with_champion) == "blocked"
    stopped_with_everything = NS(
        stop=NS(should_stop=True, reason="achieved", action="finish"),
        candidates=[NS(status="todo")],
        best=NS(tag="v1"),
        next_action=NS(blocked=(_problem(),)),
    )
    assert render.prompt_key(stopped_with_everything) == "stop"
    # 只有 next_action.blocked（无 stop 判停）也算 blocked
    assert render.prompt_key(NS(next_action=NS(blocked=(_problem(),)))) == "blocked"


def test_prompt_key_accepts_mapping_and_matches_registry():
    assert render.prompt_key({}) == "no_candidate"
    assert render.prompt_key({"candidates": [{"status": "todo"}]}) == "has_candidate"
    assert render.prompt_key({"best": {"tag": "v1"}}) == "has_champion"
    assert render.prompt_key({"stop": {"should_stop": True}}) == "stop"
    for key in render.PROMPT_KEYS:
        bb = _blackboard(key)
        assert render.prompt_key(bb) == TR.prompt_key(bb) == key


# ---------------------------------------------------------------------------
# 3/4. 5 状态 × 12 task：段序、预算、字段、幂等
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", render.PROMPT_KEYS)
@pytest.mark.parametrize("task", TASK_VALUES)
def test_five_states_x_twelve_tasks(key, task):
    spec = TASK_SPECS[task]
    bb = _blackboard(key)
    text = render.render_prompt(bb, spec)
    lines = text.split("\n")
    assert len(lines) <= render.MAX_PROMPT_LINES, (key, task, len(lines))
    headings = [line for line in lines if line.startswith("## ")]
    assert headings[0] == "## 1. 全局硬规则"
    assert headings[1] == "## 2. 状态：%s" % key
    assert headings[2].startswith("## 3. 本步任务：%s（phase=" % task)
    assert headings[3] == "## 4. 任务卡（Blackboard × TaskSpec 自动渲染）"
    assert len(headings) == 4
    assert render.render_prompt(bb, spec) == text  # 纯函数：同输入同输出

    card = render.render_task_card(bb, spec)
    assert len(card.split("\n")) <= render.MAX_CARD_LINES, (key, task)
    for label in CARD_LABELS:
        assert label in card, (key, task, label)
    # 任务卡里的 task_type / phase 与 TaskSpec 一致
    assert "本步任务：%s（phase=%s）" % (task, spec.phase.value) in card


def test_task_card_upstream_gap_has_rule_id():
    """FIX4 P0-2：缺口 rule_id 用统一命名 ``upstream.<签名谓词>``（无 .missing 后缀）。

    implement 的 upstream=(route_decision, plan) 两个 kind 都映射同一签名谓词
    ``has_pending_candidates`` ⇒ 只报一条（同一缺口不许按 kind 重复计数）。
    """
    spec = TASK_SPECS["implement"]
    card = render.render_task_card(_blackboard(evidence=None), spec)
    assert "rule_id=upstream.has_pending_candidates" in card
    assert "how_to_satisfy" in card
    # plan 的产出工具来自 TaskSpec.tools（collects 对齐）
    assert "derive_hip_plan" in card


def test_task_card_blocked_problems_passthrough():
    spec = TASK_SPECS["implement"]
    bb = _blackboard("blocked")
    assert render.prompt_key(bb) == "blocked"
    card = render.render_task_card(bb, spec)
    for token in (
        "rule_id=perf_evidence.freshness.pmc",
        "threshold=pmc_age ≤ 24h",
        "current=30h",
        "how_to_satisfy：等安静窗口重跑 pmc_counters 后重新 next",
    ):
        assert token in card
    # 重试提示优先用 Decision.retry_hint
    assert "等 GPU 空闲后重测 base" in card
    assert "等 GPU 空闲后重测 base" in render.render_prompt(bb, spec)


def test_task_card_renders_contracts_action_blocked_field():
    """FIX1（P5-F 报告 S2）：blocked 是 contracts.Action 的契约字段，任务卡直接显示。"""
    action = C.Action(
        kind=C.ActionKind.BLOCKED,
        reason="缺 perf evidence 新鲜度",
        task_type="implement",
        blocked=(
            C.GateProblem(
                rule_id="perf_evidence.freshness.pmc",
                threshold="pmc_age ≤ 24h",
                current="30h",
                how_to_satisfy="等安静窗口重跑 pmc_counters 后重新 next",
            ),
        ),
    )
    bb = _blackboard("no_candidate")
    bb.next_action = action
    assert render.prompt_key(bb) == "blocked"
    card = render.render_task_card(bb, TASK_SPECS["implement"])
    for token in (
        "rule_id=perf_evidence.freshness.pmc",
        "threshold=pmc_age ≤ 24h",
        "current=30h",
        "how_to_satisfy：等安静窗口重跑 pmc_counters 后重新 next",
    ):
        assert token in card, token


def test_task_card_kind_blocked_without_details_is_still_shown():
    """旧形态 next_action.kind=blocked（无 blocked 明细）也必须显示「阻塞」。"""
    bb = _blackboard("no_candidate")
    bb.next_action = C.Action(kind=C.ActionKind.BLOCKED, reason="缺 roofline 证据")
    assert render.prompt_key(bb) == "blocked"
    card = render.render_task_card(bb, TASK_SPECS["implement"])
    assert "阻塞：" in card
    assert "无 blocked 时以 gate 判定为准" not in card


def test_card_task_card_shows_external_inputs_when_upstream_empty():
    """FIX1（P5-F 报告 S3）：card.upstream=()，任务卡用 external_inputs 讲清入口。"""
    spec = TASK_SPECS["card"]
    assert spec.upstream == ()
    card = render.render_task_card(_blackboard("no_candidate"), spec)
    assert "上游：（无 artifact；外部输入：task.md, reference）" in card


def test_task_card_command_uses_blackboard_vars():
    """FIX4 P1-1：{card} 渲染成**绝对路径**（与 decision/executor 同一口径）。"""
    spec = TASK_SPECS["ab_test"]
    card = render.render_task_card(_blackboard(evidence=None, card="op-moe-layer-l1"), spec)
    assert "loop.py" in card
    assert "op-moe-layer-l1" in card  # {card} 已由 Blackboard.spec.path 填充
    assert "{card}" not in card
    assert "run {tag}" in card or "run <tag>" in card, "运行期占位（tag）应保留由调用方填"


# ---------------------------------------------------------------------------
# 5. 禁止词
# ---------------------------------------------------------------------------
def test_forbidden_tokens_absent_from_files_and_renders():
    files = [render.PROMPTS_ROOT / "global.md"] + [
        render.STATES_ROOT / ("%s.md" % key) for key in render.PROMPT_KEYS
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for token in render.FORBIDDEN_TOKENS:
            assert token not in text, (path.name, token)
    for key in render.PROMPT_KEYS:
        for task in TASK_VALUES:
            text = render.render_prompt(_blackboard(key), TASK_SPECS[task])
            for token in render.FORBIDDEN_TOKENS:
                assert token not in text, (key, task, token)


# ---------------------------------------------------------------------------
# 6. 渲染结构快照（5 状态 × 3 抽样 task）
# ---------------------------------------------------------------------------
def _snapshot(key: str, task: str) -> dict:
    spec = TASK_SPECS[task]
    text = render.render_prompt(_blackboard(key), spec)
    lines = text.split("\n")
    return {
        "header": lines[0],
        "sections": tuple(line for line in lines if line.startswith("## ")),
        "lines": len(lines),
        "card_lines": len(render.render_task_card(_blackboard(key), spec).split("\n")),
    }


#: 冻结快照：prompt 内容变化但结构/预算不应漂移（行数变化 = 预算被吃掉，需 review）。
EXPECTED_SNAPSHOT: dict = {
    ("stop", "card"): {"lines": 56, "card_lines": 9},
    ("stop", "implement"): {"lines": 56, "card_lines": 9},
    ("stop", "deliver"): {"lines": 55, "card_lines": 9},
    ("blocked", "card"): {"lines": 58, "card_lines": 11},
    ("blocked", "implement"): {"lines": 58, "card_lines": 11},
    ("blocked", "deliver"): {"lines": 57, "card_lines": 11},
    ("has_champion", "card"): {"lines": 55, "card_lines": 9},
    ("has_champion", "implement"): {"lines": 55, "card_lines": 9},
    ("has_champion", "deliver"): {"lines": 54, "card_lines": 9},
    ("has_candidate", "card"): {"lines": 56, "card_lines": 9},
    ("has_candidate", "implement"): {"lines": 56, "card_lines": 9},
    ("has_candidate", "deliver"): {"lines": 55, "card_lines": 9},
    ("no_candidate", "card"): {"lines": 56, "card_lines": 9},
    ("no_candidate", "implement"): {"lines": 56, "card_lines": 9},
    ("no_candidate", "deliver"): {"lines": 55, "card_lines": 9},
}


def test_render_snapshot_sampled():
    """5 状态 × 3 抽样 task 的渲染结构快照（行数预算是产品契约，漂移必须 review）。"""
    actual = {
        (key, task): {
            "lines": _snapshot(key, task)["lines"],
            "card_lines": _snapshot(key, task)["card_lines"],
        }
        for key in render.PROMPT_KEYS
        for task in SAMPLE_TASKS
    }
    assert actual == EXPECTED_SNAPSHOT


def test_assemble_trims_state_template_to_budget():
    """总长超预算时先裁状态模板（设计 v2 §5.1），且永远不超过上限。"""
    blocks = [
        ["# title"],
        ["## 1"] + ["rule %d" % i for i in range(10)],
        ["## 2"] + ["state %d" % i for i in range(20)],
        ["## 3"] + ["inst %d" % i for i in range(5)],
        ["## 4"] + ["card %d" % i for i in range(5)],
    ]
    text = render._assemble(blocks, 30, trimmable=(2, 3))
    lines = text.split("\n")
    assert len(lines) <= 30
    assert "预算截断" in text
    assert lines[0] == "# title"
    assert all("rule %d" % i in text for i in range(10))  # 全局硬规则不裁

# ---------------------------------------------------------------------------
# 7. 边界：只读/无 engine/可覆盖
# ---------------------------------------------------------------------------
def test_render_module_is_pure_and_engine_free():
    source = (OPS / "pipeline" / "render.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    assert "engine" not in {name.split(".")[0] for name in imports}
    for forbidden in ("loop", "nextstep", "persist", "hooks", "decision", "scheduler"):
        assert not any(forbidden in name for name in imports), (forbidden, imports)
    assert "print(" not in source
    identifiers = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    identifiers |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "CardState" not in identifiers  # 说明性文档可提，代码里不得建状态枚举
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"open", "exec", "eval"}, node.func.id


def test_global_path_override_and_instrument_toggle(tmp_path):
    custom = tmp_path / "global.md"
    custom.write_text("1. 自定义规则：先看 next --json。\n", encoding="utf-8")
    spec = TASK_SPECS["implement"]
    bb = _blackboard("has_candidate")
    text = render.render_prompt(bb, spec, global_path=custom)
    assert "自定义规则" in text
    assert "门禁不可规避" not in text  # 默认 global.md 被覆盖
    without_instrument = render.render_prompt(bb, spec, include_instrument=False)
    assert "## 3." not in without_instrument
    assert "## 4. 任务卡" in without_instrument
    assert len(without_instrument.split("\n")) <= render.MAX_PROMPT_LINES
