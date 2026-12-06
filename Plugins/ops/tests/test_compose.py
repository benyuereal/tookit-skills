#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5-F 验收：组合层 ``pipeline.compose.plan_next``（**纯新增、不接运行时**）。

## 这个文件守什么

``pipeline/compose.py`` 是 v2 设计里「状态 → 路由 → 执行 → prompt」的**组合层**，
它自己不产生新语义，只把 P5-B/C/E 的既有真源接成一条影子流水线。测试分六层：

1. **12 TaskSpec 全链路**：12 个状态各走一遍
   ``signature → next_task → plan_execution → render_prompt``，断言
   task / ``ExecutionPlan.kind`` / prompt 行数预算 / 各派发方式必备字段。
2. **blocked 三段一致**：缺 upstream 时 ``decision.blocked``、
   ``execution.blocked``、``prompt`` 都必须带 ``rule_id``（不许静默吞）。
3. **纯函数**：前后黑板不变、无 print、两次调用 ``to_json()`` 相等；
   ``compose.py`` 的 AST 不许 import engine/os/subprocess、不许 print/open/写盘。
4. **降级不抛**：缺 prompt 模板 / renderer 抛错 / renderer 返回空串 /
   注册表坏了 / 任务卡渲染失败 → 返回 ``ComposeResult``（prompt 空 + notes；
   agent 类追加 ``compose.prompt.missing`` 阻塞项），绝不抛。
5. **真实卡对账**：``shadow.build_blackboard(真实卡) → compose.plan_next`` 与
   ``nextstep.plan_next`` 比 3 卡 × 2 维 = 6 条（task_type + blocked）；
   门槛 **≥4 match / ≤2 explained**（task-76 口径），explained 必须写清为什么。
6. **跨分支接线**：``Decision.task``（最小契约）→ P5-A ``TaskSpec`` 的解析、
   ``Decision.blocked`` → P5-C ``bb.next_action.blocked`` 的只读视图桥接。

说明：真实卡对账是活文档断言（不写死 ms/候选数），单卡 ``plan_next`` 2–6s，
已打 ``slow`` marker（默认全量仍跑，快速道 ``-m "not env and not slow"`` 会跳过）。
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
COMPOSE = OPS / "pipeline" / "compose.py"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import compose as CP  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import decision as D  # noqa: E402
from pipeline import executor as EX  # noqa: E402
from pipeline import render as R  # noqa: E402
from pipeline import shadow  # noqa: E402
from pipeline import task_registry as TR  # noqa: E402

#: 假卡指纹（CardSpec.validate 要求 64 位小写十六进制；只用于构造黑板）。
SHA = "a" * 64

#: 真实卡对账的三张卡（与 P5-B test_decision_table.py 同一批 fixture）。
CARDS = ("op-moe-layer-l1", "op-flash-mla", "op-silu-mul")


# ---------------------------------------------------------------------------
# fixtures：合成黑板（flags 与 StateSignature 布尔同名）
# ---------------------------------------------------------------------------
def _ref(kind: C.ArtifactKind) -> BB.ArtifactRef:
    return BB.ArtifactRef(kind=kind, path="runs/%s.json" % kind.value)


def _make_bb(**flags: object) -> BB.Blackboard:
    """按「想让它算出哪些 signature 布尔」构造黑板。

    证据（``bb.evidence``）与签名谓词**同步**放：P5-E 校验的是 evidence 存在性，
    P5-B 校验的是签名谓词，两者对齐才能真实还原「上游齐/不齐」。
    ``flags`` 除 11 个 signature 布尔外，另接受 ``cand_isa_expect``（候选声明
    ISA 期望）与 ``stop``（``BB.StopState``）。
    """
    has = {
        name: bool(flags.get(name, False))
        for name in (
            "has_spec",
            "has_baseline",
            "has_roofline",
            "has_pending_candidates",
            "has_impl",
            "has_isa",
            "has_records",
            "has_verdict",
            "has_champion",
        )
    }
    spec = BB.CardSpec(
        card="op-demo",
        shapes=("pub-2048",),
        sha256=SHA if has["has_spec"] else "",
        path="Plugins/ops/skills/op-demo",
    )
    evidence: dict[C.ArtifactKind, BB.ArtifactRef] = {}
    if has["has_spec"]:
        evidence[C.ArtifactKind.SPEC] = _ref(C.ArtifactKind.SPEC)
    if has["has_roofline"]:
        evidence[C.ArtifactKind.ROOFLINE_SNAPSHOT] = _ref(C.ArtifactKind.ROOFLINE_SNAPSHOT)
        evidence[C.ArtifactKind.PMC] = _ref(C.ArtifactKind.PMC)
    if has["has_pending_candidates"]:
        evidence[C.ArtifactKind.ROUTE_DECISION] = _ref(C.ArtifactKind.ROUTE_DECISION)
        evidence[C.ArtifactKind.PLAN] = _ref(C.ArtifactKind.PLAN)
    if has["has_impl"]:
        evidence[C.ArtifactKind.IMPL_CODE] = _ref(C.ArtifactKind.IMPL_CODE)
        evidence[C.ArtifactKind.BUILD] = _ref(C.ArtifactKind.BUILD)
    if has["has_isa"]:
        evidence[C.ArtifactKind.ISA_SIDECAR] = _ref(C.ArtifactKind.ISA_SIDECAR)
    if has["has_records"]:
        evidence[C.ArtifactKind.RECEIPTS] = _ref(C.ArtifactKind.RECEIPTS)
        evidence[C.ArtifactKind.BENCH] = _ref(C.ArtifactKind.BENCH)
    if has["has_verdict"]:
        evidence[C.ArtifactKind.VERDICT] = _ref(C.ArtifactKind.VERDICT)
    if has["has_baseline"]:
        evidence[C.ArtifactKind.BASELINE_RECEIPT] = _ref(C.ArtifactKind.BASELINE_RECEIPT)

    candidates = []
    if has["has_pending_candidates"]:
        candidates.append(
            BB.CandidateState(
                id="c1",
                status="todo",
                direction="probe",
                isa_expect=("mfma>=1",) if flags.get("cand_isa_expect") else (),
            )
        )
    total = 1 if has["has_records"] else 0
    accepted = 1 if has["has_verdict"] else 0
    roofline = (
        BB.RooflineSnapshot(binding="compute", denominator_policy="unknown")
        if has["has_roofline"]
        else None
    )
    best = (
        BB.BestKnown(tag="impl-a", shape="pub-2048", ms=0.1)
        if has["has_champion"]
        else None
    )
    return BB.Blackboard(
        spec=spec,
        stage=C.StageId.S0_INTAKE,
        roofline=roofline,
        evidence=evidence,
        candidates=candidates,
        ledger=BB.LedgerSummary(
            total=total, rounds=total, accepted=accepted, other=total - accepted
        ),
        best=best,
        stop=flags.get("stop") or BB.StopState(),
    )


#: 12 类 task 各自的构造状态（flags）与预期 Plan.kind。
#: kind 的**真源**是 P5-A ``TaskSpec.executor``；这里的常量只做交叉断言。
CHAIN_CASES: tuple[tuple[str, dict[str, object], str], ...] = (
    ("card", dict(has_spec=False), "auto"),
    ("analyze", dict(has_spec=True), "auto"),
    ("direction", dict(has_spec=True, has_roofline=True), "agent"),
    (
        "implement",
        dict(has_spec=True, has_roofline=True, has_pending_candidates=True),
        "agent",
    ),
    (
        "isa",
        dict(
            has_spec=True,
            has_roofline=True,
            has_pending_candidates=True,
            cand_isa_expect=True,
            has_impl=True,
        ),
        "mcp",
    ),
    (
        "ab_test",
        dict(has_spec=True, has_roofline=True, has_pending_candidates=True, has_impl=True),
        "auto",
    ),
    (
        "ablate",
        dict(
            has_spec=True,
            has_roofline=True,
            has_impl=True,
            has_records=True,
            has_champion=True,
        ),
        "auto",
    ),
    (
        "paired",
        dict(has_spec=True, has_roofline=True, has_impl=True, has_records=True),
        "auto",
    ),
    (
        "claim",
        dict(
            has_spec=True,
            has_roofline=True,
            has_impl=True,
            has_records=True,
            has_verdict=True,
        ),
        "auto",
    ),
    (
        "promote",
        dict(
            has_spec=True,
            has_roofline=True,
            has_impl=True,
            has_records=True,
            has_verdict=True,
            has_champion=True,
        ),
        "auto",
    ),
    (
        "deliver",
        dict(
            has_spec=True,
            has_roofline=True,
            has_pending_candidates=True,
            has_impl=True,
            has_records=True,
            has_verdict=True,
            has_champion=True,
            has_baseline=True,
        ),
        "auto",
    ),
    (
        "sediment",
        dict(
            has_spec=True,
            has_roofline=True,
            has_impl=True,
            has_records=True,
            has_verdict=True,
            has_champion=True,
            has_baseline=True,
        ),
        "mcp",
    ),
)


# ---------------------------------------------------------------------------
# 1. 12 TaskSpec 全链路
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "task,flags,want_kind", CHAIN_CASES, ids=[case[0] for case in CHAIN_CASES]
)
def test_twelve_taskspec_full_chain(task, flags, want_kind):
    """signature → next_task → plan_execution → render_prompt 每一类 task 都走通。"""
    bb = _make_bb(**flags)
    result = CP.plan_next(bb)

    # 状态层：signature 与 P5-B 同源（组合层不重算）
    assert result.signature == D.signature(bb)

    # 路由层：12 类 task 精确命中；执行/渲染用的是 P5-A TaskSpec 而不是最小契约
    assert result.decision.task_type == task
    assert result.task_type == task
    spec = TR.TASKS[TR.TaskType(task)]
    assert result.task_spec is spec, "组合层必须注入 P5-A TaskSpec（Decision.task 缺工具/instrument）"

    # 执行层：kind 与 TaskSpec.executor 同源
    plan = result.execution
    assert plan.task_type == spec.task_type.value
    assert plan.kind == want_kind == spec.executor.value
    assert plan.expected_downstream == tuple(kind.value for kind in spec.downstream)

    # 渲染层：prompt 非空、≤100 行、带 task 名
    assert result.prompt.strip(), "整轮 prompt 不能为空"
    assert 0 < result.prompt_lines <= CP.MAX_PROMPT_LINES
    assert "task=%s" % task in result.prompt
    assert result.prompt_key in R.PROMPT_KEYS

    # 各派发方式必备字段（mcp/auto 允许 prompt 为空，但 command/tool 必须有）
    if want_kind == EX.KIND_AUTO:
        assert plan.command.strip(), "auto 模式必须有 command 模板"
    elif want_kind == EX.KIND_MCP:
        assert plan.tool is not None and plan.tool.tool, "mcp 模式必须有 tool"
        assert plan.command == "", "mcp 的 command 不能当子进程命令（executor 约定）"
    else:
        assert plan.prompt.strip(), "agent 模式必须有任务级 prompt"
        assert plan.command.strip()

    # to_json 可 JSON 往返（不含不可序列化对象）
    payload = json.loads(json.dumps(result.to_json(), ensure_ascii=False))
    assert payload["decision"]["task_type"] == task
    assert payload["execution"]["kind"] == want_kind
    assert payload["task_spec"]["task_type"] == task
    assert payload["prompt"]["available"] is True
    assert payload["prompt"]["lines"] == result.prompt_lines

    # FIX1（P5-F 报告 S3）：card 的 upstream 已按设计附录 A 改为空（SPEC 是产物不是
    # 前置，task.md/reference 登记为不参与 evidence 校验的 external_inputs）——
    # 无卡状态不再被自己的产物卡死，12/12 在构造状态下都必须完全无阻塞。
    assert result.decision.blocked == (), (task, result.blocked_rule_ids)
    assert result.execution.blocked == (), (task, result.blocked_rule_ids)
    assert result.executable is True


def test_twelve_kinds_match_p5a_executor_contract():
    """12 个 task 的派发方式必须与 P5-A TaskSpec.executor 逐条一致（防两套真源）。"""
    assert {case[0] for case in CHAIN_CASES} == {task.value for task in TR.TaskType}
    for task, _flags, want_kind in CHAIN_CASES:
        spec = TR.TASKS[TR.TaskType(task)]
        assert spec.executor.value == want_kind, task
    counts: dict[str, int] = {}
    for _task, _flags, want_kind in CHAIN_CASES:
        counts[want_kind] = counts.get(want_kind, 0) + 1
    assert counts == {"auto": 8, "agent": 2, "mcp": 2}


def test_prompt_has_four_sections_and_budget():
    """prompt 四层结构完整（global/state/instrument/任务卡），且 ≤100 行。"""
    result = CP.plan_next(_make_bb(**dict(CHAIN_CASES[3][1])))  # implement
    prompt = result.prompt
    for section in ("## 1. 全局硬规则", "## 2. 状态：", "## 3. 本步任务：", "## 4. 任务卡"):
        assert section in prompt, section
    assert result.prompt_lines <= CP.MAX_PROMPT_LINES
    assert "instrument：" in prompt or "objective：" in prompt


# ---------------------------------------------------------------------------
# 2. blocked：缺 upstream 时 decision / execution / prompt 都带 rule_id
# ---------------------------------------------------------------------------
def test_blocked_missing_upstream_has_rule_ids_in_all_layers():
    """ab_test 在「实现已存在但候选耗尽」时缺 upstream=PLAN：三层都要可解释。"""
    bb = _make_bb(has_spec=True, has_roofline=True, has_impl=True)
    result = CP.plan_next(bb)

    assert result.decision.task_type == "ab_test"
    assert result.executable is False

    # ① decision 层：GateProblem 必须带 rule_id + how_to_satisfy，command 必须为空
    decision_rows = list(result.decision.blocked)
    assert decision_rows and all(p.rule_id and p.how_to_satisfy for p in decision_rows)
    assert "upstream.has_pending_candidates" in [p.rule_id for p in decision_rows]
    assert result.decision.command == ""

    # ② execution 层：入口 upstream 缺口同样带 rule_id
    execution_rows = list(result.execution.blocked)
    assert execution_rows and all(p.rule_id and p.how_to_satisfy for p in execution_rows)
    assert all(row.rule_id.startswith("executor.upstream.missing.") for row in execution_rows)

    # ③ prompt 层：决策层 rule_id 经视图桥接进任务卡；渲染层自己的缺口 rule_id 也在
    for row in decision_rows:
        assert "rule_id=%s" % row.rule_id in result.prompt
    assert "rule_id=upstream.plan.missing" in result.prompt

    # 汇总 blocked 带 source（decision/execution 分得清，不混成一种）
    sources = {row["source"] for row in result.blocked}
    assert {"decision", "execution"} <= sources
    assert all(row["rule_id"] for row in result.blocked)
    assert all(row["how_to_satisfy"] or row["source"] == "compose" for row in result.blocked)


def test_stop_state_routes_deliver_and_prompt_key_stop():
    """stop 最优先：仍走 deliver；状态模板必须选 stop，且 prompt 非空。"""
    stop = BB.StopState(should_stop=True, reason="budget", action="finish", detail="预算耗尽")
    bb = _make_bb(
        has_spec=True,
        has_roofline=True,
        has_impl=True,
        has_records=True,
        has_verdict=True,
        stop=stop,
    )
    result = CP.plan_next(bb)
    assert result.decision.task_type == "deliver"
    assert result.decision.blocked == ()
    assert result.prompt_key == "stop"
    assert "## 2. 状态：stop" in result.prompt
    assert result.prompt_lines <= CP.MAX_PROMPT_LINES


# ---------------------------------------------------------------------------
# 3. 纯函数 / 无副作用 / AST 护栏
# ---------------------------------------------------------------------------
def test_plan_next_is_pure_and_deterministic(monkeypatch, capsys):
    bb = _make_bb(**dict(CHAIN_CASES[3][1]))  # implement
    before = copy.deepcopy(bb.to_dict())

    first = CP.plan_next(bb)
    second = CP.plan_next(bb)

    # 入参黑板一字节不变；两次输出完全一致（含 prompt 摘要 sha256）
    assert bb.to_dict() == before
    assert first.to_json() == second.to_json()

    # 不 print（print 换成炸弹也不炸；capsys 同时兜底）
    monkeypatch.setattr(
        "builtins.print",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("compose 不许 print")),
    )
    CP.plan_next(bb)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_plan_next_rejects_non_blackboard():
    """编程错误不吞：非 Blackboard 输入由 decision 层显式拒绝。"""
    with pytest.raises(TypeError):
        CP.plan_next({"spec": "not-a-blackboard"})
    with pytest.raises(TypeError):
        CP.plan_next(None)


def test_compose_module_is_shadow_only_by_ast():
    """compose.py 静态护栏：不 import engine/IO 模块、不 print/open/写盘、注册表惰性。"""
    tree = ast.parse(COMPOSE.read_text(encoding="utf-8"))
    forbidden_modules = {"engine", "os", "subprocess", "shutil", "socket", "io", "pathlib"}
    forbidden_calls = {"print", "open", "exec", "eval", "compile", "__import__", "input"}
    forbidden_attr_calls = {
        "write_text",
        "write_bytes",
        "mkdir",
        "makedirs",
        "unlink",
        "remove",
        "rename",
        "system",
        "popen",
        "run",
    }
    lazy_modules = {"task_registry", "render"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]
            assert module not in forbidden_modules, node.module
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, node.func.id
            elif isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_attr_calls, node.func.attr

    # 惰性 import 必须在函数体内（模块级 import render/task_registry 会在 import 期读文件）
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[-1] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [alias.name for alias in node.names] + [
                (node.module or "").split(".")[-1]
            ]
        else:
            continue
        assert not (set(names) & lazy_modules), "task_registry/render 必须惰性 import：%r" % names


def test_max_prompt_lines_single_source():
    assert CP.MAX_PROMPT_LINES == R.MAX_PROMPT_LINES == 100


# ---------------------------------------------------------------------------
# 4. 降级：缺 prompt / renderer 出错 → 不抛
# ---------------------------------------------------------------------------
def test_missing_prompt_files_degrade_for_auto_task(tmp_path):
    """缺 prompt 模板目录：auto 类 task 允许空 prompt，但 command 必须还在。"""
    bb = _make_bb(**dict(CHAIN_CASES[5][1]))  # ab_test（auto）
    result = CP.plan_next(bb, renderer=lambda view, spec: R.render_prompt(view, spec, prompts_root=tmp_path))
    assert result.prompt == ""
    assert result.render_error.startswith("prompt_file_missing")
    assert any("prompt_unavailable" in note for note in result.notes)
    assert result.execution.kind == EX.KIND_AUTO
    assert result.execution.command.strip()
    assert result.problems == ()
    assert result.executable is True, "auto 模式缺 prompt 不算派发阻塞"


def test_missing_prompt_on_agent_task_becomes_compose_blocked(tmp_path):
    """agent 类 task 空 prompt 不许派发：记 compose.prompt.missing 阻塞项（仍不抛）。"""
    bb = _make_bb(**dict(CHAIN_CASES[3][1]))  # implement（agent）

    def _boom(view, spec):
        return R.render_prompt(view, spec, prompts_root=tmp_path)

    result = CP.plan_next(bb, renderer=_boom)
    assert result.prompt == "" and result.render_error
    assert [problem.rule_id for problem in result.problems] == ["compose.prompt.missing"]
    assert "compose.prompt.missing" in result.blocked_rule_ids
    assert result.executable is False
    # 执行层自己的 prompt 仍可用（instrument/任务卡回退），不因整轮 prompt 失败而陪葬
    assert result.execution.prompt.strip()


def test_empty_renderer_output_degrades_without_raising():
    bb = _make_bb(**dict(CHAIN_CASES[3][1]))  # implement（agent）
    result = CP.plan_next(bb, renderer=lambda view, spec: "")
    assert result.prompt == ""
    assert result.prompt_source == "injected"
    assert result.problems and result.problems[0].rule_id == CP.RULE_PROMPT_MISSING
    assert any("shadow_only" in note for note in result.notes)


def test_renderer_returning_non_str_degrades():
    bb = _make_bb(**dict(CHAIN_CASES[1][1]))  # analyze（auto）
    result = CP.plan_next(bb, renderer=lambda view, spec: 123)  # noqa: ARG005
    assert result.prompt == ""
    assert "not_str" in result.render_error
    assert result.problems == ()


def test_card_renderer_failure_falls_back_to_instrument(monkeypatch):
    """P5-E 任务卡渲染器坏了：执行契约退回 instrument+command 回退文本，不抛。"""
    bb = _make_bb(**dict(CHAIN_CASES[3][1]))  # implement（agent）

    def _boom(view, spec):
        raise RuntimeError("card renderer down")

    result = CP.plan_next(bb, card_renderer=_boom)
    assert result.execution.kind == EX.KIND_AGENT
    assert result.execution.prompt.strip()
    assert any("card_renderer_fallback" in note for note in result.notes)


def test_task_registry_unavailable_falls_back_to_decision_task(monkeypatch):
    """P5-A 注册表坏了：路由退 DEFAULT_TASKS，执行/渲染用 Decision.task 兜底 + notes。"""
    monkeypatch.setattr(
        CP,
        "_load_tasks",
        lambda: (None, None, "task_registry_unavailable: RuntimeError: boom"),
    )
    bb = _make_bb(**dict(CHAIN_CASES[3][1]))  # implement
    result = CP.plan_next(bb)
    assert result.decision.task_type == "implement"
    assert any("task_registry_unavailable" in note for note in result.notes)
    assert any("task_spec_fallback" in note for note in result.notes)
    assert result.task_spec is result.decision.task
    assert result.prompt.strip(), "兜底路径也应能渲染出 prompt（instrument 层降级为指针）"
    assert result.prompt_lines <= CP.MAX_PROMPT_LINES


# ---------------------------------------------------------------------------
# 5. 跨分支接线：Decision 视图 / TaskSpec 解析 / to_json 契约
# ---------------------------------------------------------------------------
def test_view_bridges_decision_into_next_action():
    """FIX1：Action 已有 blocked 字段；视图只补 retry_hint/reasons，不再伪造 Action。"""
    bb = _make_bb(has_spec=True, has_roofline=True, has_impl=True)  # ab_test blocked
    captured = {}

    def _capture(view, spec):
        captured["view"] = view
        captured["spec"] = spec
        return "# probe\n"

    result = CP.plan_next(bb, renderer=_capture)
    view = captured["view"]
    next_action = view["next_action"]
    assert captured["spec"] is result.task_spec
    # 真 contracts.Action：blocked 明细进契约字段（P5-F S2 的修复点）
    assert isinstance(next_action, CP._DecisionActionView)
    assert isinstance(next_action.action, C.Action)
    assert next_action.action.blocked == result.decision.blocked
    assert all(isinstance(problem, C.GateProblem) for problem in next_action.blocked)
    assert next_action.blocked == result.decision.blocked
    assert next_action.kind == "blocked"
    assert next_action.task_type == result.decision.task_type
    assert next_action.retry_hint == result.decision.retry_hint
    assert next_action.reasons == result.decision.reasons
    assert view["spec"] is bb.spec
    # 只读视图：原黑板 next_action 未被写
    assert bb.next_action is None
    assert result.prompt == "# probe\n"


def test_card_upstream_empty_declares_external_inputs():
    """FIX1：无卡状态 card 可执行；不消费 artifact，材料是 external_inputs。"""
    bb = _make_bb(has_spec=False)
    result = CP.plan_next(bb)

    assert result.decision.task_type == "card"
    assert result.decision.blocked == () and result.execution.blocked == ()
    assert result.executable is True
    assert "upstream_overlap=card:spec" not in " ".join(result.notes)

    spec = result.task_spec
    assert spec.upstream == ()
    assert spec.external_inputs == ("task.md", "reference")
    payload = result.to_json()["task_spec"]
    assert payload["upstream"] == []
    assert payload["external_inputs"] == ["task.md", "reference"]
    # 任务卡必须把「上游」这一行讲清楚（外部输入），不能消失
    assert "外部输入：task.md, reference" in result.prompt


def test_task_spec_resolution_matches_registry():
    """每个 task 的 TaskSpec 都从注册表解析（不是 Decision.task 的 duck 类型兜底）。"""
    for task, flags, _kind in CHAIN_CASES:
        result = CP.plan_next(_make_bb(**flags))
        assert result.task_spec is TR.TASKS[TR.TaskType(task)], task
        assert "task_spec_fallback" not in " ".join(result.notes), task


def test_compose_result_field_types_aligned():
    """FIX1：组合层三分支输出类型对齐（Decision.task ≠ TaskSpec，Action 用唯一映射表）。"""
    result = CP.plan_next(_make_bb(**dict(CHAIN_CASES[3][1])))  # implement
    assert isinstance(result.signature, D.StateSignature)
    assert isinstance(result.decision, D.Decision)
    assert isinstance(result.execution, EX.ExecutionPlan)
    assert isinstance(result.task_spec, TR.TaskSpec)
    # Decision.task 是 P5-B 最小契约，不是 TaskSpec（组合层是唯一映射点）
    assert isinstance(result.decision.task, D.Task)
    assert not isinstance(result.decision.task, TR.TaskSpec)
    # Action.task_type 来自 contracts.ACTION_KIND_BY_TASK 唯一映射，不另建词表
    action = result.decision.to_action()
    assert action.task_type == result.decision.task.task_type
    assert action.kind is C.ACTION_KIND_BY_TASK[result.decision.task.task_type]


def test_to_json_contract_and_roundtrip():
    result = CP.plan_next(_make_bb(**dict(CHAIN_CASES[3][1])))  # implement
    payload = result.to_json()
    assert set(payload) == {
        "policy_id",
        "signature",
        "decision",
        "execution",
        "task_spec",
        "prompt",
        "blocked",
        "executable",
        "notes",
        "render_error",
    }
    assert payload["policy_id"] == CP.POLICY_ID
    assert set(payload["signature"]) == set(D.SIGNATURE_FIELDS)
    assert payload["executable"] is True and payload["blocked"] == []
    assert payload["prompt"] == {
        "key": "has_candidate",
        "source": "pipeline.render.render_prompt",
        "available": True,
        "lines": result.prompt_lines,
        "chars": len(result.prompt),
        "sha256": payload["prompt"]["sha256"],
    }
    assert len(payload["prompt"]["sha256"]) == 64
    assert "prompt_text" not in payload["prompt"], "prompt 只给摘要，正文留在 .prompt"
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload


def test_compose_result_dataclass_is_frozen():
    result = CP.plan_next(_make_bb(**dict(CHAIN_CASES[1][1])))  # analyze
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.prompt = "mutated"  # type: ignore[misc]
    assert result.prompt_lines > 0


# ---------------------------------------------------------------------------
# 6. 与 nextstep.plan_next 对账（3 卡 × 2 维 = 6 条；≥4 match / ≤2 explained）
# ---------------------------------------------------------------------------
_BUILT: dict[str, dict] = {}
_PLAN: dict[str, dict] = {}


def _card(name: str) -> Path:
    return OPS / "skills" / name


def _engine(name: str):
    """按路径加载 engine 兄弟模块（与 test_decision_table.py 同一口径，只读）。"""
    if "_loader" not in sys.modules:
        spec = importlib.util.spec_from_file_location("_loader", str(ENGINE / "_loader.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["_loader"] = module
        spec.loader.exec_module(module)
    return sys.modules["_loader"].sibling(name)


def _fixture(card_name: str) -> dict:
    if card_name not in _BUILT:
        card = _card(card_name)
        if not (card / "roofline.json").is_file() or not (card / "candidates.yaml").is_file():
            pytest.skip("卡不完整：%s" % card)
        bb = shadow.build_blackboard(card)
        _BUILT[card_name] = {"card": card, "bb": bb, "result": CP.plan_next(bb)}
    return _BUILT[card_name]


def _plan(card_name: str) -> dict:
    if card_name not in _PLAN:
        _PLAN[card_name] = _engine("nextstep").plan_next(_card(card_name))
    return _PLAN[card_name]


#: 期望（task_type 维；blocked 维三卡都应为 match —— 两边都无阻塞）。
EXPECTED_TASK_DIFF: dict[str, tuple[str, str, str]] = {
    "op-moe-layer-l1": ("implement", "implement", "match"),
    "op-flash-mla": ("implement", "implement", "match"),
    "op-silu-mul": (
        "implement",
        "fix",
        "explained：nextstep 的 fix 是「预检可修」异常分支，v2 的 12 类 TaskSpec "
        "没有 fix；该问题在 v2 由 GateProblem/blocked 表达（P4-C 接真实问题后由 "
        "next_task 的 blocked[] 返回），11 个签名字段里看不到预检细节，所以按主链给 implement。",
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", CARDS)
def test_reconcile_with_nextstep(name):
    item = _fixture(name)
    result = item["result"]
    plan = _plan(name)
    plan_task = str(plan.get("task_type") or plan.get("action") or "")
    expected, plan_expected, status = EXPECTED_TASK_DIFF[name]

    assert result.decision.task_type == expected, (
        "%s 的组合层决策变了：ours=%r expected=%r" % (name, result.decision.task_type, expected)
    )
    assert plan_task == plan_expected, (
        "%s 的 nextstep.plan_next 变了：plan=%r expected=%r（卡数据被改动？）"
        % (name, plan_task, plan_expected)
    )
    if status == "match":
        assert result.decision.task_type == plan_task
    else:
        assert status.startswith("explained") and len(status) > len("explained")
        assert result.decision.task_type != plan_task
    # 组合层对真实卡也必须产出可读 prompt（≤100 行）
    assert result.prompt.strip() and result.prompt_lines <= CP.MAX_PROMPT_LINES


@pytest.mark.slow
def test_reconcile_six_comparisons_counts():
    """6 条比较（3 卡 × task_type/blocked）：≥4 match，其余必须 explained 且写清原因。"""
    rows: list[dict] = []
    for name in CARDS:
        item = _fixture(name)
        result = item["result"]
        plan = _plan(name)
        plan_task = str(plan.get("task_type") or plan.get("action") or "")
        ours_blocked = [problem.rule_id for problem in result.decision.blocked]
        plan_blocked = [str(entry) for entry in (plan.get("blocked_by") or [])]
        rows.append(
            {
                "card": name,
                "key": "task_type",
                "ours": result.decision.task_type,
                "plan": plan_task,
                "status": "match" if result.decision.task_type == plan_task else "explained",
                "explain": ""
                if result.decision.task_type == plan_task
                else EXPECTED_TASK_DIFF[name][2],
            }
        )
        rows.append(
            {
                "card": name,
                "key": "blocked",
                "ours": ours_blocked,
                "plan": plan_blocked,
                "status": "match" if (not ours_blocked) == (not plan_blocked) else "explained",
                "explain": ""
                if (not ours_blocked) == (not plan_blocked)
                else "blocked 口径不同：nextstep 的 blocked_by 是任务不可达的补上游操作，"
                "Decision.blocked 是 GateProblem(rule_id/how_to_satisfy)",
            }
        )

    assert len(rows) == 6, "对账必须 6 条（3 卡 × 2 维）"
    matched = [row for row in rows if row["status"] == "match"]
    explained = [row for row in rows if row["status"] == "explained"]
    assert len(matched) >= 4, "match 少于 4 条（task-76 门槛）：%r" % (rows,)
    assert len(explained) <= 2, "explained 多于 2 条：%r" % (rows,)
    assert len(matched) + len(explained) == 6
    for row in explained:
        assert row["explain"].strip(), "不一致但没解释：%r" % (row,)
    # 当前基线：5 match / 1 explained（silu 的 fix vs implement），优于 4/2 门槛
    assert len(matched) == 5 and len(explained) == 1, rows
