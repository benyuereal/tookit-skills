#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stage_registry —— 7 个 **StageSpec** 的唯一注册表（P2-B，影子，不接 loop）。

## 这个文件解决什么

P0-D 只交付了 ``contracts.StageSpec`` 这个**形状**，没有任何实例；P1-B 的
``shadow_compare()`` 因此把 ``stage_spec_source`` 记成硬缺口：「stage 视图的
入口/出口 artifact、门、模板只能由调用方传入」。本文件就是那个缺失的注册表：

| StageId | 职责 | 入口（requires） | 出口（produces） | 出口门 |
|---|---|---|---|---|
| S0 intake        | 接手卡 + 首条可 claim 基线 | spec | spec, baseline_receipt | ``s0_intake_gate`` |
| S1 profile       | 冻结瓶颈画像（三数 + 归因证据） | baseline_receipt | roofline_snapshot, pmc | ``s1_profile_gate`` |
| S2 route         | 按 binding 出候选（过滤已封方向） | roofline_snapshot | route_decision | ``s2_route_gate`` |
| S3 select_plan   | 选一条候选 + 可证伪计划 | roofline_snapshot | design, plan | ``s3_select_plan_gate`` |
| S4 implement     | 实现/变体 + ISA 对账 | roofline_snapshot | impl_code, build, isa_sidecar | ``s4_implement_gate`` |
| S5 verify        | 复测口径 + 性能达标 + 证据链 | baseline_receipt, roofline_snapshot | receipts, verdict | ``s5_verify_gate`` |
| S6 sediment      | 蒸馏 knowledge / 封死方向 | receipts | knowledge_update, sediment | ``s6_sediment_gate`` |

## 三条单一来源约束（测试逐条锁）

1. **工具 id 不许手写**：每条 ``StageSpec.tools`` 全部由
   ``Plugins/ops/tools/registry.py::stage_tools()`` 按流水线别名生成
   （S3 = ``select`` + ``plan`` 两半合并去重）。``registry.py`` 才是 20 条
   ToolSpec 的真源，本文件只做「stage → 工具 id」的装配。
2. **gate 只存 id**（``contracts.StageSpec`` 的 JSON 契约要求）：id → 纯谓词
   在 ``GATES`` 里解析。谓词**不是**真正的 hook 门（那些会拦命令、读环境、
   有副作用，归 ``hooks/ops_gate.py``）；这里是影子的「出口是否可达」判定，
   到 P2 接线时由 ``HOOK_GATE_HINTS`` 指到对应的真门再统一。
3. **prompt 模板必须是仓库里真实存在的文件**：影子复用现有的 5 份状态模板
   （``prompts/stages/{no_candidate,has_candidate,has_champion}.md``），7 个
   stage 按语义映射过去。**没有**新造 7 份 per-stage 模板 —— 那样会和
   ``engine/stage_prompt.py`` 的现行渲染（同一批模板）形成第二套真源；拆成
   per-stage 是 stage_prompt 接入 scheduler 时的一次性动作（见 P2-B-NOTES）。

## 与 P0-D/P2-A 的边界

- 只 import ``pipeline.contracts`` / ``pipeline.blackboard`` / ``tools/registry``；
  **不 import engine**（与 P0-D 的边界一致），也不读卡/账本（纯声明表）。
- 只有 ``validate()`` / ``prompt_path()`` 会碰文件系统（存在性检查），
  其余函数是纯函数。
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

from . import contracts as C
from .blackboard import CardSpec, MAX_STAGE_CONTEXT_LINES

#: 影子版本（写进 scheduler 报告，便于对账）。
POLICY_ID = "P2-B/stage-registry-v0"


# ---------------------------------------------------------------------------
# 依赖：工具注册表（按路径加载，与仓库 engine/_loader.py 同一口径）
# ---------------------------------------------------------------------------
def _load_tools_registry():
    """加载 ``Plugins/ops/tools/registry.py``（key 固定，重复 import 不重复 exec）。

    为什么按路径：``Plugins/ops`` 不是可安装包（见 ``tools/__init__.py``），
    测试/脚本用 ``python3 -I`` 跑时包名不可靠；engine 侧也全是按路径加载。
    """
    key = "_ops_tools_registry"
    if key in sys.modules:
        return sys.modules[key]
    path = Path(__file__).resolve().parents[1] / "tools" / "registry.py"
    spec = importlib.util.spec_from_file_location(key, str(path))
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError("无法按路径加载工具注册表：%s" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[key]
        raise
    return module


TOOLS = _load_tools_registry()

#: 仓库根（prompt 模板存在性检查用；按 `.git` 定位，与 engine/_loader.py 同法）。
REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
    Path(__file__).resolve().parents[3],
)

#: prompt 模板在仓库内的相对目录（存进 StageSpec 的必须是**仓库相对路径**，
#: 这样 Blackboard/报告换机器也能追溯）。
PROMPT_DIR = "Plugins/ops/prompts/stages"


# ---------------------------------------------------------------------------
# stage → 工具注册表的流水线别名
# ---------------------------------------------------------------------------
#: ``tools/registry.py::STAGES`` 是 8 个别名（select/plan 是 S3 的两半）；
#: 本表把 7 个 StageId 映过去。测试断言这 8 个别名**全部**被使用（不许漏工具）。
STAGE_TOOL_ALIASES: dict[C.StageId, tuple[str, ...]] = {
    C.StageId.S0_INTAKE: ("intake",),
    C.StageId.S1_PROFILE: ("profile",),
    C.StageId.S2_ROUTE: ("route",),
    C.StageId.S3_SELECT_PLAN: ("select", "plan"),
    C.StageId.S4_IMPLEMENT: ("implement",),
    C.StageId.S5_VERIFY: ("verify",),
    C.StageId.S6_SEDIMENT: ("sediment",),
}

#: 工具注册表的流水线别名 → StageId（``contracts.validate_stage_specs`` 的反查）。
REGISTRY_STAGE_TO_ID: dict[str, C.StageId] = {}
for _sid, _aliases in STAGE_TOOL_ALIASES.items():
    for _alias in _aliases:
        REGISTRY_STAGE_TO_ID[_alias] = _sid
del _sid, _aliases, _alias


def tools_for_stage(stage: C.StageId | str) -> tuple[str, ...]:
    """某 stage 的**全部**工具 id（按 ``tools/registry.py`` 声明顺序，去重）。

    唯一来源：``stage_tools(alias)``。本函数不做任何手写清单/白名单。
    """
    sid = stage if isinstance(stage, C.StageId) else C.StageId.parse(stage, where="stage")
    aliases = STAGE_TOOL_ALIASES.get(sid, ())
    seen: list[str] = []
    for alias in aliases:
        for tool_id in TOOLS.stage_tools(alias):
            if tool_id not in seen:
                seen.append(tool_id)
    return tuple(seen)


def primary_tool(stage: C.StageId | str) -> str:
    """该 stage 的**首个**工具 id（scheduler 的 analyze 动作用它）。

    空工具列表返回空串（调用方决定 blocked；不在这里编一个工具）。
    """
    tools = tools_for_stage(stage)
    return tools[0] if tools else ""


# ---------------------------------------------------------------------------
# stage → 旧 nextstep task_type（P2 与 plan_next 对账的桥）
# ---------------------------------------------------------------------------
#: 每个 stage 在 **nextstep 12 类 task_type** 里的规范名。
#: 注意是「多对一」：S3/S4 都是 ``implement``（plan+implement 在 plan_next 里
#: 是一个 task_type），S6 的 claim/promote/deliver/sediment 都收口到 ``claim``。
#: 用 ``tools/registry.py::TASK_STAGE`` 反查可校验一致性（见 scheduler）。
STAGE_TO_TASK_TYPE: dict[C.StageId, str] = {
    C.StageId.S0_INTAKE: "card",
    C.StageId.S1_PROFILE: "analyze",
    C.StageId.S2_ROUTE: "direction",
    C.StageId.S3_SELECT_PLAN: "implement",
    C.StageId.S4_IMPLEMENT: "implement",
    C.StageId.S5_VERIFY: "ab_test",
    C.StageId.S6_SEDIMENT: "claim",
}


def task_type_for_stage(stage: C.StageId | str) -> str:
    """stage → nextstep 规范 task_type（影子对账用；不改 nextstep）。"""
    sid = stage if isinstance(stage, C.StageId) else C.StageId.parse(stage, where="stage")
    return STAGE_TO_TASK_TYPE[sid]


def stage_by_registry_alias(alias: str) -> C.StageId | None:
    """``tools/registry.py::TASK_STAGE`` 的 stage 别名 → StageId；未知返回 None。"""
    return REGISTRY_STAGE_TO_ID.get(str(alias or "").strip())


def successor(stage: C.StageId | str) -> C.StageId:
    """拓扑后继；S6 是终点，返回自身（没有「S7」）。"""
    sid = stage if isinstance(stage, C.StageId) else C.StageId.parse(stage, where="stage")
    order = C.STAGE_ORDER
    index = order.index(sid)
    return order[index + 1] if index + 1 < len(order) else sid


# ---------------------------------------------------------------------------
# 出口门：gate id → 纯谓词
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GateResult:
    """一个 stage 的出口判定（影子：不拦命令、不读环境、不写文件）。

    - ``ok``：出口是否可达（达标/证据齐）。
    - ``reasons``：单行理由（人读；进 scheduler 报告，不 print）。
    - ``back_edge``：出口**结构性不可达**时该回哪个 stage（如 S5 发现性能
      未达标却缺实现 → 回 S4）。``None`` = 原地继续本 stage。
    """

    ok: bool
    reasons: tuple[str, ...]
    back_edge: C.StageId | None = None
    #: P4-C：稳定规则号（`gate.*` / `stage.*`）—— 消费方（scheduler/agent）报告它，
    #: 不要靠读 engine/ 源码推规则。空 tuple = 通过。
    rule_ids: tuple[str, ...] = ()
    #: P4-C：怎么满足这条门（可执行动作）；空串 = 通过/无文案。
    how_to_satisfy: str = ""

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.ok, bool):
            problems.append("ok 必须是布尔")
        if not self.reasons or not all(isinstance(x, str) and x.strip() for x in self.reasons):
            problems.append("reasons 必须是非空单行字符串列表")
        elif any("\n" in x for x in self.reasons):
            problems.append("reasons 必须单行")
        if self.back_edge is not None and not isinstance(self.back_edge, C.StageId):
            problems.append("back_edge 必须是 StageId 或 None")
        return problems


#: stage 出口的 rule_id → 满足方式（P4-C）。**本文件是独立层，不 import engine**
#: （`test_registry_source_does_not_import_engine` 守这条），所以文案在本地维护；
#: 与 `engine/plan/blocked.py::RULES["stage.*"]` 保持一致（改一处要同步，测试锚点
#: 在 tests/test_p4c_blocked.py::test_stage_rule_help_matches_catalog）。
_GATE_HOW = {
    "stage.s0_cardspec": "按 reasons 补 contract/candidates 卡面字段，或先 op_bootstrap 建卡",
    "stage.s0_baseline": "先跑 `loop.py run <tag>` 落一条基线记录（引擎发收据）",
    "stage.s1_roofline": "补 roofline_inputs.json 后重跑 derive；缺实测分母先采 PMC",
    "stage.s1_evidence": "调 pmc_counters / isa_probe / kernel_trace 真采（会落 runs/ 产物）",
    "stage.s2_pool": "跑 explore/route 出题，或在 candidates.yaml 登记候选（direction+expect）",
    "stage.s3_plan": "select 一条候选并写 expect/means；缺字段按 reasons 补",
    "stage.s4_impl": "把剩余 todo/doing 实现成变体并 `loop.py run`；不要只测不实现",
    "stage.s5_target": "改实现（grid/驻留/语言）；确认目标本身不可达就修卡内数据，不要绕门",
    "stage.s6_sediment": "按 S4/S5 完成剩余候选，或把负结论写进 refuted/knowledge",
    "stage.unknown_gate": "把 gate id 改成已注册的 stage gate（s0_intake_gate…s6_sediment_gate）",
}


def _rule_help(rule_id: str) -> str:
    """rule_id → 满足方式（本地目录；未知返回空串，不影响门判定）。"""
    return str(_GATE_HOW.get(str(rule_id)) or "")


def _fail(rule_id: str, reasons, *, how: str = "", back_edge=None) -> "GateResult":
    """失败出口：**第一条 reason 带 `[rule_id]`，并附满足方式**（P4-C 统一文案）。

    所有 stage 出口的 False 都走这里 —— 漏一个出口就少一条可解释的阻塞，
    而 agent 只会看到「被 stage 拒了」然后回去读源码。
    """
    items = [str(x) for x in (reasons if isinstance(reasons, (list, tuple)) else (reasons,))]
    items = [x for x in items if x.strip()] or ["未给出理由（引擎 bug）"]
    rid = str(rule_id or "stage.unknown")
    items[0] = "[%s] %s" % (rid, items[0])
    tip = str(how or _rule_help(rid) or "")
    if tip:
        items[-1] = items[-1] + "（满足方式：%s）" % tip
    return GateResult(False, tuple(items), back_edge=back_edge,
                      rule_ids=(rid,), how_to_satisfy=tip)


def _have(bb, kind: C.ArtifactKind) -> bool:
    """Blackboard 上某类 artifact 是否**可用**（SPEC/ROOFLINE 由字段承载）。"""
    if kind is C.ArtifactKind.SPEC:
        return bb.spec is not None
    if kind is C.ArtifactKind.ROOFLINE_SNAPSHOT:
        return bb.roofline is not None
    return kind in bb.evidence


def _ratio(bb) -> float | None:
    """achieved/achievable（可及率）；缺分母返回 ``None`` —— 不拿别的数凑。"""
    roof = bb.roofline
    if roof is None:
        return None
    achieved, achievable = roof.achieved_tf, roof.achievable_tf
    if achieved is None or achievable is None:
        return None
    try:
        achieved_f, achievable_f = float(achieved), float(achievable)
    except (TypeError, ValueError):
        return None
    if achievable_f <= 0:
        return None
    return achieved_f / achievable_f


_TARGET_CACHE: dict[str, float | None] = {}


def achieved_ratio_target() -> float | None:
    """达标阈值：``pipeline.stop_policy.THRESHOLDS["achieved_ratio_target"]``。

    单源：P1-A 已把该值从 ``engine/perf_targets.py::ACHIEVED_RATIO_TARGET``
    读出来并记了出处；本文件**不再抄一个 0.70**。读不到返回 ``None``，
    由 gate fail-closed（显式报「阈值不可用」，不悄悄当成达标/未达标）。
    """
    key = "achieved_ratio_target"
    if key in _TARGET_CACHE:
        return _TARGET_CACHE[key]
    value: float | None
    try:
        from . import stop_policy  # noqa: PLC0415  延迟导入：只在判 S5 出口时用
        value = float(stop_policy.THRESHOLDS[key])
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        value = None
    _TARGET_CACHE[key] = value
    return value


def s0_intake_gate(bb) -> GateResult:
    """S0 出口：卡面合法 + 有可 claim 的基线（收据或首条账本记录）。"""
    spec = bb.spec
    problems = spec.validate() if isinstance(spec, CardSpec) else ["缺 CardSpec"]
    if problems:
        return _fail("stage.s0_cardspec",
                     "卡面非法：%s" % "；".join(problems[:2]))
    if _have(bb, C.ArtifactKind.BASELINE_RECEIPT):
        return GateResult(True, ("基线收据已就绪（baselines/base.json）",))
    if bb.history:
        return GateResult(True, ("账本已有 %d 条基线记录" % len(bb.history),))
    return _fail(
        "stage.s0_baseline",
        "还没有可 claim 的基线：先跑 baseline-ref / loop.py run 落首条记录",
    )


def s1_profile_gate(bb) -> GateResult:
    """S1 出口：roofline 三数可判 + 至少一类归因证据（PMC/ISA/TRACE）。"""
    roof = bb.roofline
    if roof is None:
        return _fail("stage.s1_roofline", "缺 roofline 快照：先冻结瓶颈画像")
    if roof.denominator_policy == "unknown":
        return _fail(
            "stage.s1_roofline",
            "分母口径 unknown（achievable 缺失）：画像不可判，先补 roofline_inputs",
        )
    if roof.achieved_tf is None or roof.achievable_tf is None:
        return _fail(
            "stage.s1_roofline",
            "roofline 缺 achieved/achievable：不许拿别的数充数，先重算",
        )
    evidence = [
        kind.value for kind in (C.ArtifactKind.PMC, C.ArtifactKind.ISA, C.ArtifactKind.TRACE)
        if _have(bb, kind)
    ]
    if not evidence:
        return _fail(
            "stage.s1_evidence",
            "只有 roofline 数字、没有 PMC/ISA/TRACE 归因证据：先 pmc_counters/isa_probe",
        )
    return GateResult(
        True,
        ("画像可判：binding=%s achieved=%.2f/achievable=%.2f TF；证据=%s"
         % (roof.binding, float(roof.achieved_tf), float(roof.achievable_tf),
            "/".join(evidence)),),
    )


def s2_route_gate(bb) -> GateResult:
    """S2 出口：候选池里有能做的（todo/doing）—— 出题完成。"""
    if not bb.candidates:
        return _fail("stage.s2_pool",
                     "候选池空：先 route 出题（explore/method_options）")
    pending = [c for c in bb.candidates if c.status in ("todo", "doing")]
    if not pending:
        return _fail(
            "stage.s2_pool",
            "候选池无 todo/doing（%d 条全部 refuted/dead/stalled）：需换路线或该停"
            % len(bb.candidates),
        )
    return GateResult(True, ("有可做候选 %d 条（todo/doing）" % len(pending),))


def s3_select_plan_gate(bb) -> GateResult:
    """S3 出口：选中一条候选（doing）且 ``expect`` 可证伪。"""
    doing = [c for c in bb.candidates if c.status == "doing"]
    if not doing:
        return _fail(
            "stage.s3_plan",
            "还没有选中的候选（status=doing）：先 select 一条并登记",
        )
    planned = [c for c in doing if c.expect and c.expect.strip()]
    if not planned:
        return _fail(
            "stage.s3_plan",
            "选中候选缺 expect（可证伪预期）：先 check_expect / check_means",
        )
    return GateResult(
        True,
        ("已选 %s 且 expect 可证伪：%s" % (planned[0].id, planned[0].expect[:48]),),
    )


def s4_implement_gate(bb) -> GateResult:
    """S4 出口：候选都实现完 + 账本里有可追溯的实测记录。"""
    pending = [c for c in bb.candidates if c.status in ("todo", "doing")]
    if pending:
        return _fail(
            "stage.s4_impl",
            "还有 %d 条候选未实现（todo/doing）：继续 implement" % len(pending),
        )
    if not bb.history:
        return _fail("stage.s4_impl",
                     "无实测记录：实现后必须 loop.py run 落账本")
    measured = [trial for trial in bb.history if trial.candidate_id]
    if not measured:
        return _fail(
            "stage.s4_impl",
            "账本记录缺 candidate_id：无法确认哪个候选被实现/测量",
        )
    return GateResult(
        True,
        ("候选均已实现且实测可追溯（最近 %d 条）" % len(measured),),
    )


def s5_verify_gate(bb) -> GateResult:
    """S5 出口：**性能目标达标**（或停判已确认达标）才允许进 S6。

    未达标时不是「原地再测」：verify 出口的结构性缺口在实现侧（当前 grid/
    算法到顶 → 要改实现），所以 ``back_edge = S4``，由 scheduler 显式报
    「回 S4 继续实现」，而不是让 agent 反复复测同一实现。
    """
    if bb.stop.reason == "achieved":
        return GateResult(True, ("停判已确认达标（stop.reason=achieved）",))
    ratio = _ratio(bb)
    target = achieved_ratio_target()
    if ratio is None:
        return _fail(
            "stage.s5_target",
            "无法判达标：roofline achieved/achievable 缺失（分母不可追溯）",
            back_edge=C.StageId.S4_IMPLEMENT,
        )
    if target is None:
        return _fail(
            "stage.s5_target",
            "达标阈值不可用（pipeline.stop_policy.THRESHOLDS 读不到）：fail-closed",
        )
    if ratio + 1e-9 >= target:
        return GateResult(
            True,
            ("性能目标达标：achieved/achievable=%.1f%% ≥ %.0f%%"
             % (ratio * 100.0, target * 100.0),),
        )
    reason = ("性能目标未达标：achieved/achievable=%.1f%% < %.0f%%"
              % (ratio * 100.0, target * 100.0))
    roof = bb.roofline
    if (roof is not None and roof.ceiling_tf and roof.achieved_tf
            and roof.ceiling_tf > 0
            and float(roof.achieved_tf) / float(roof.ceiling_tf) >= 0.99):
        reason += ("；已触当前配置天花板（%.2f/%.2f TF）→ 只能改 grid/实现"
                   % (float(roof.achieved_tf), float(roof.ceiling_tf)))
    return _fail(
        "stage.s5_target", reason + " ⇒ 回 S4 继续实现新候选",
        back_edge=C.StageId.S4_IMPLEMENT,
    )


def s6_sediment_gate(bb) -> GateResult:
    """S6 出口：有冠军且候选池收口 → 可交付/沉淀（终态；通过即收工）。"""
    if bb.best is None:
        return _fail("stage.s6_sediment",
                     "还没有冠军：无可沉淀内容")
    pending = [c for c in bb.candidates if c.status in ("todo", "doing")]
    if pending:
        return _fail(
            "stage.s6_sediment",
            "还有 %d 条候选未收口：先完成 S4/S5 再沉淀" % len(pending),
        )
    return GateResult(
        True,
        ("冠军 %s=%.4f ms（%s）且候选池已收口：可沉淀/交付"
         % (bb.best.tag, float(bb.best.ms), bb.best.shape),),
    )


#: gate id → 纯谓词（``GateResult``）。**stage 的出口门只在这里解析**。
GATES: dict[str, callable] = {
    "s0_intake_gate": s0_intake_gate,
    "s1_profile_gate": s1_profile_gate,
    "s2_route_gate": s2_route_gate,
    "s3_select_plan_gate": s3_select_plan_gate,
    "s4_implement_gate": s4_implement_gate,
    "s5_verify_gate": s5_verify_gate,
    "s6_sediment_gate": s6_sediment_gate,
}

#: 影子 gate → **真实 hook 门**（``hooks/ops_gate.py`` 里的函数名）。
#: 本文件不 import hooks（P2-B 边界）；P2 接线时按这张表把出口判定换成真门。
HOOK_GATE_HINTS: dict[str, tuple[str, ...]] = {
    "s0_intake_gate": ("_fake_card_gate", "_read_loop_gate"),
    "s1_profile_gate": ("_perf_evidence_gate", "_evidence_gate"),
    "s2_route_gate": ("_derive_gate", "_library_swap_gate"),
    "s3_select_plan_gate": ("_derive_gate", "_masked_stderr_gate"),
    "s4_implement_gate": ("_tool_gate", "_perf_evidence_gate"),
    "s5_verify_gate": ("_t2_gate", "_t4_report_gate", "_evidence_gate"),
    "s6_sediment_gate": ("_sediment_gate",),
}


def evaluate_gate(gate_id: str, bb) -> GateResult:
    """按 gate id 执行出口门；未注册的 gate 显式报错（不静默放行）。"""
    fn = GATES.get(str(gate_id or ""))
    if fn is None:
        return _fail("stage.unknown_gate",
                     "未注册的 gate id：%r" % (gate_id,))
    result = fn(bb)
    problems = result.validate()
    if problems:
        raise AssertionError("gate %s 返回非法结果：%s" % (gate_id, "；".join(problems)))
    return result


# ---------------------------------------------------------------------------
# prompt 模板（复用现有 5 份状态模板；不新造第二套真源）
# ---------------------------------------------------------------------------
#: stage → 模板文件名（都在 ``Plugins/ops/prompts/stages/`` 下）。
#: 映射是**语义近似**：现有模板按「有没有候选/冠军」三态切，stage 接入
#: ``stage_prompt`` 后再按 stage 拆（见 P2-B-NOTES 的残留项）。
PROMPT_BY_STAGE: dict[C.StageId, str] = {
    C.StageId.S0_INTAKE: "no_candidate.md",
    C.StageId.S1_PROFILE: "no_candidate.md",
    C.StageId.S2_ROUTE: "no_candidate.md",
    C.StageId.S3_SELECT_PLAN: "has_candidate.md",
    C.StageId.S4_IMPLEMENT: "has_candidate.md",
    C.StageId.S5_VERIFY: "has_champion.md",
    C.StageId.S6_SEDIMENT: "has_champion.md",
}


def prompt_path(stage: C.StageId | str) -> str:
    """stage → 仓库相对模板路径（``StageSpec.prompt_template`` 的真值）。"""
    sid = stage if isinstance(stage, C.StageId) else C.StageId.parse(stage, where="stage")
    name = PROMPT_BY_STAGE[sid]
    return "%s/%s" % (PROMPT_DIR, name)


# ---------------------------------------------------------------------------
# 7 个 StageSpec（声明顺序 = STAGE_ORDER）
# ---------------------------------------------------------------------------
SPECS: tuple[C.StageSpec, ...] = (
    C.StageSpec(
        id=C.StageId.S0_INTAKE,
        purpose="接手卡：确认卡面/形状/基线可 claim，产出首条可复核基线",
        requires=(C.ArtifactKind.SPEC,),
        tools=tools_for_stage(C.StageId.S0_INTAKE),
        produces=(C.ArtifactKind.SPEC, C.ArtifactKind.BASELINE_RECEIPT),
        gate="s0_intake_gate",
        fallback=C.Fallback(retry_max=1, stop=True),
        prompt_template=prompt_path(C.StageId.S0_INTAKE),
    ),
    C.StageSpec(
        id=C.StageId.S1_PROFILE,
        purpose="给瓶颈画像：冻结 achieved/achievable/binding 与 PMC/ISA/TRACE 归因证据",
        requires=(C.ArtifactKind.BASELINE_RECEIPT,),
        tools=tools_for_stage(C.StageId.S1_PROFILE),
        produces=(C.ArtifactKind.ROOFLINE_SNAPSHOT, C.ArtifactKind.PMC),
        gate="s1_profile_gate",
        fallback=C.Fallback(
            retry_max=1,
            goto=C.StageId.S0_INTAKE,
            mark_refuted=False,
        ),
        prompt_template=prompt_path(C.StageId.S1_PROFILE),
    ),
    C.StageSpec(
        id=C.StageId.S2_ROUTE,
        purpose="按绑定选路线：从设计空间/方法库出候选（过滤已判死方向）",
        requires=(C.ArtifactKind.ROOFLINE_SNAPSHOT,),
        tools=tools_for_stage(C.StageId.S2_ROUTE),
        produces=(C.ArtifactKind.ROUTE_DECISION,),
        gate="s2_route_gate",
        fallback=C.Fallback(retry_max=2),
        prompt_template=prompt_path(C.StageId.S2_ROUTE),
    ),
    C.StageSpec(
        id=C.StageId.S3_SELECT_PLAN,
        purpose="选候选并写可证伪计划：tile/驻留/预期收益，产出可验收预算",
        requires=(C.ArtifactKind.ROOFLINE_SNAPSHOT,),
        tools=tools_for_stage(C.StageId.S3_SELECT_PLAN),
        produces=(C.ArtifactKind.DESIGN, C.ArtifactKind.PLAN),
        gate="s3_select_plan_gate",
        fallback=C.Fallback(retry_max=1),
        prompt_template=prompt_path(C.StageId.S3_SELECT_PLAN),
    ),
    C.StageSpec(
        id=C.StageId.S4_IMPLEMENT,
        purpose="实现候选：写代码/变体并落 ISA 对账证据，直到有可测量实现",
        requires=(C.ArtifactKind.ROOFLINE_SNAPSHOT,),
        tools=tools_for_stage(C.StageId.S4_IMPLEMENT),
        produces=(
            C.ArtifactKind.IMPL_CODE,
            C.ArtifactKind.BUILD,
            C.ArtifactKind.ISA_SIDECAR,
        ),
        gate="s4_implement_gate",
        fallback=C.Fallback(
            retry_max=1,
            goto=C.StageId.S2_ROUTE,
            mark_refuted=True,
        ),
        prompt_template=prompt_path(C.StageId.S4_IMPLEMENT),
    ),
    C.StageSpec(
        id=C.StageId.S5_VERIFY,
        purpose="验证：复测口径一致、性能目标达标、证据链闭合，产出 verdict",
        requires=(
            C.ArtifactKind.BASELINE_RECEIPT,
            C.ArtifactKind.ROOFLINE_SNAPSHOT,
        ),
        tools=tools_for_stage(C.StageId.S5_VERIFY),
        produces=(C.ArtifactKind.RECEIPTS, C.ArtifactKind.VERDICT),
        gate="s5_verify_gate",
        fallback=C.Fallback(retry_max=1),
        prompt_template=prompt_path(C.StageId.S5_VERIFY),
    ),
    C.StageSpec(
        id=C.StageId.S6_SEDIMENT,
        purpose="沉淀：蒸馏最好成绩/封死方向进 knowledge，交给下一轮或交付",
        requires=(C.ArtifactKind.RECEIPTS,),
        tools=tools_for_stage(C.StageId.S6_SEDIMENT),
        produces=(C.ArtifactKind.KNOWLEDGE_UPDATE, C.ArtifactKind.SEDIMENT),
        gate="s6_sediment_gate",
        fallback=C.Fallback(retry_max=0),
        prompt_template=prompt_path(C.StageId.S6_SEDIMENT),
    ),
)

BY_ID: dict[C.StageId, C.StageSpec] = {spec.id: spec for spec in SPECS}


# ---------------------------------------------------------------------------
# 查询 API
# ---------------------------------------------------------------------------
def ids() -> tuple[C.StageId, ...]:
    """7 个 stage 的声明顺序。"""
    return tuple(spec.id for spec in SPECS)


def get_spec(stage: C.StageId | str) -> C.StageSpec | None:
    """P2-A 影子桥约定的取值入口（``pipeline/shadow._stage_spec`` 优先找它）：
    stage → StageSpec；未知返回 ``None``（不猜）。等价于 :func:`by_id`。"""
    return by_id(stage)


def by_id(stage: C.StageId | str) -> C.StageSpec | None:
    """按 StageId / 字符串取 StageSpec；未知返回 ``None``（不猜）。"""
    try:
        sid = stage if isinstance(stage, C.StageId) else C.StageId.parse(stage, where="stage")
    except (TypeError, ValueError):
        return None
    return BY_ID.get(sid)


def gate(gate_id: str):
    """按 gate id 取纯谓词；未知返回 ``None``。"""
    return GATES.get(str(gate_id or ""))


def stage_tools(stage: C.StageId | str) -> tuple[str, ...]:
    """某 stage 的 ToolSpec.tools（= ``tools_for_stage`` 的别名，测试用）。"""
    return tools_for_stage(stage)


def stage_summary() -> str:
    """一行摘要（handoff / status 用）。"""
    return ("stage %d 个 / gate %d 个 / 工具 id 全部来自 tools/registry（%d 个）"
            % (len(SPECS), len(GATES), len(TOOLS.ids())))


# ---------------------------------------------------------------------------
# 自检（测试与 `python3 -m` 都调；返回问题清单，空 = 合法）
# ---------------------------------------------------------------------------
def validate() -> list[str]:
    """全量自检：7 stage 完整性 + 工具/模板/门/fallback 契约。

    失败返回问题清单（不抛），测试断言 ``== []``；``--check`` 用它做退出码。
    """
    problems: list[str] = []

    if len(SPECS) != 7:
        problems.append("StageSpec 必须 7 条，当前 %d" % len(SPECS))
    if ids() != tuple(C.StageId):
        problems.append("stage 顺序/枚举漂了：%r != %r" % (ids(), tuple(C.StageId)))

    seen_gates: set[str] = set()
    for spec in SPECS:
        label = "stage[%s]" % spec.id.value
        problems.extend("%s.%s" % (label, item) for item in spec.validate())
        if not spec.tools:
            problems.append("%s.tools 为空（stage 必须能指到工具）" % label)
        unknown = [tool_id for tool_id in spec.tools if tool_id not in TOOLS.BY_ID]
        if unknown:
            problems.append("%s.tools 引用了工具注册表里不存在的 id：%r" % (label, unknown))
        if spec.tools != tools_for_stage(spec.id):
            problems.append(
                "%s.tools 与 tools/registry.stage_tools() 派生结果不一致（手写清单漂移）"
                % label
            )
        if spec.gate in seen_gates:
            problems.append("gate id 重复：%r" % spec.gate)
        seen_gates.add(spec.gate)
        if not callable(GATES.get(spec.gate)):
            problems.append("%s.gate=%r 没有可调用谓词" % (label, spec.gate))
        if spec.prompt_template != prompt_path(spec.id):
            problems.append(
                "%s.prompt_template 与 PROMPT_BY_STAGE 派生结果不一致" % label
            )
        path = REPO_ROOT / spec.prompt_template
        if not path.is_file():
            problems.append("%s.prompt_template 文件不存在：%s" % (label, spec.prompt_template))

    if set(GATES) != {spec.gate for spec in SPECS}:
        problems.append("GATES 注册表与 StageSpec.gate 集合不一致")
    # gate id 必须与真实 hook 门对得上（只查存在性，不 import hooks 执行）
    hook_source = REPO_ROOT / "Plugins" / "ops" / "hooks" / "ops_gate.py"
    if hook_source.is_file():
        text = hook_source.read_text(encoding="utf-8", errors="replace")
        for shadow_gate, hook_names in HOOK_GATE_HINTS.items():
            for hook_name in hook_names:
                if ("def %s(" % hook_name) not in text:
                    problems.append(
                        "HOOK_GATE_HINTS[%s] 指向的 hook 门不存在：%s"
                        % (shadow_gate, hook_name)
                    )

    # 工具别名必须覆盖 registry.STAGES 全量（不许漏掉一整类工具）
    covered = {alias for aliases in STAGE_TOOL_ALIASES.values() for alias in aliases}
    missing_alias = [alias for alias in TOOLS.STAGES if alias not in covered]
    if missing_alias:
        problems.append("STAGE_TOOL_ALIASES 漏了工具注册表的 stage 别名：%r"
                        % missing_alias)
    # stage → task_type 必须能被 tools/registry.TASK_STAGE 反查回同一 stage
    # （多对一：S3 select/plan 与 S4 implement 共用 task_type=implement，
    #   反查落在 S4 是预期的；除这两个外不允许跨 stage）
    many_to_one = {(C.StageId.S3_SELECT_PLAN, C.StageId.S4_IMPLEMENT)}
    for sid, task_type in STAGE_TO_TASK_TYPE.items():
        alias = TOOLS.TASK_STAGE.get(task_type)
        if alias is None:
            problems.append("%s 的规范 task_type=%r 不在 TASK_STAGE 表" % (sid.value, task_type))
            continue
        back = stage_by_registry_alias(alias)
        if back not in (None, sid) and (sid, back) not in many_to_one:
            problems.append(
                "%s 的 task_type=%r 反查到 %r（不一致）"
                % (sid.value, task_type, back)
            )

    # 跨 stage 引用（fallback.goto 存在、工具存在）
    problems.extend(C.validate_stage_specs(SPECS))

    # fallback 契约：S4 失败→S2、S1 口径矛盾→S0（P2-B 的硬契约）
    s1 = BY_ID.get(C.StageId.S1_PROFILE)
    s4 = BY_ID.get(C.StageId.S4_IMPLEMENT)
    if s1 is None or s1.fallback.goto is not C.StageId.S0_INTAKE:
        problems.append("S1 fallback.goto 必须是 S0（口径矛盾回卡面）")
    if s4 is None or s4.fallback.goto is not C.StageId.S2_ROUTE:
        problems.append("S4 fallback.goto 必须是 S2（实现失败重路由）")
    if s4 is not None and not s4.fallback.mark_refuted:
        problems.append("S4 fallback.mark_refuted 必须为 True（失败方向记 refuted）")
    if s1 is not None and s1.fallback.mark_refuted:
        problems.append("S1 fallback.mark_refuted 必须为 False（口径问题不是方向失败）")
    # S5 的 back_edge 不走 Fallback 字段（gate 决定），但方向必须是 S4
    s5 = BY_ID.get(C.StageId.S5_VERIFY)
    if s5 is not None:
        probe = s5_verify_gate(type("_Probe", (), {
            "roofline": None, "stop": type("_Stop", (), {"reason": "none"})(),
        })())
        if probe.back_edge is not C.StageId.S4_IMPLEMENT:
            problems.append("S5 未达标时的 back_edge 必须是 S4（回实现侧）")
    # 渲染上限来自 Blackboard 契约，注册表必须能指过去
    if MAX_STAGE_CONTEXT_LINES != 60:
        problems.append("MAX_STAGE_CONTEXT_LINES 漂了：%r" % (MAX_STAGE_CONTEXT_LINES,))
    return problems


def _main(argv=None) -> int:  # pragma: no cover - 手工自检入口
    import json

    problems = validate()
    if "--json" in (argv if argv is not None else sys.argv[1:]):
        print(json.dumps([spec.to_dict() for spec in SPECS], ensure_ascii=False, indent=2))
        return 0 if not problems else 1
    if problems:
        print("stage_registry: %d 项问题" % len(problems), file=sys.stderr)
        for item in problems:
            print("- %s" % item, file=sys.stderr)
        return 1
    print("[ok] %s" % stage_summary())
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())
