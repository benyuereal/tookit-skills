#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gates —— 7 个 stage 出口门的**纯谓词注册表**（P2-B 原样迁出，不接运行时）。

## 这个文件解决什么

本文件是从 ``pipeline/stage_registry.py``（stage 机已随 v2 设计删除）**只搬不改**
迁出的门判定层，是 gate id → 纯谓词的**唯一解析处**：

| 对象 | 作用 |
|---|---|
| :class:`GateResult` | 一次出口判定的结果（ok / reasons / back_edge） |
| ``GATES`` | gate id → 纯谓词（s0..s6 七条） |
| ``HOOK_GATE_HINTS`` | 影子 gate → ``hooks/ops_gate.py`` 真门函数名（接线桥，只登记不 import） |
| :func:`evaluate_gate` | 按 id 执行并自检返回值（未注册显式报错，不静默放行） |

## 三条边界（与迁移前一致）

1. **纯函数**：不拦命令、不读环境、不写文件；谓词只看 Blackboard。
2. **gate 只存 id**：``contracts.StageSpec.gate`` / ``TaskSpec.gate`` 只存字符串，
   id → 谓词由本表解析（JSON 契约不变）。
3. **不 import engine**：``pipeline`` 层的边界。真实 hook 门归
   ``Plugins/ops/hooks/ops_gate.py``；``HOOK_GATE_HINTS`` 只登记函数名，
   本文件不 import/执行 hooks（存在性由测试锁）。

## 与 stage 机的关系（v2 已废弃 stage 契约层）

``StageId`` 只作为 :class:`GateResult` 的 ``back_edge`` 值域保留（S5 未达标
→ 回 S4 继续实现），不再有 StageSpec 注册表/scheduler/stage 机；
``TaskSpec.gate``（P5-A）仍复用同一批 gate id。迁移记录见
``docs/design/DELSTAGE.md``。
"""

from __future__ import annotations

from dataclasses import dataclass

from . import contracts as C
from .blackboard import CardSpec


# ---------------------------------------------------------------------------
# 出口门：gate id → 纯谓词
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GateResult:
    """一个 stage 的出口判定（影子：不拦命令、不读环境、不写文件）。

    - ``ok``：出口是否可达（达标/证据齐）。
    - ``reasons``：单行理由（人读；进报告，不 print）。
    - ``back_edge``：出口**结构性不可达**时该回哪个 stage（如 S5 发现性能
      未达标却缺实现 → 回 S4）。``None`` = 原地继续本 stage。
    """

    ok: bool
    reasons: tuple[str, ...]
    back_edge: C.StageId | None = None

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
    读出来并记了出处；本文件**不复制阈值常量**。读不到返回 ``None``，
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
        return GateResult(False, ("卡面非法：%s" % "；".join(problems[:2]),))
    if _have(bb, C.ArtifactKind.BASELINE_RECEIPT):
        return GateResult(True, ("基线收据已就绪（baselines/base.json）",))
    if bb.history:
        return GateResult(True, ("账本已有 %d 条基线记录" % len(bb.history),))
    return GateResult(
        False,
        ("还没有可 claim 的基线：先跑 baseline-ref / loop.py run 落首条记录",),
    )


def s1_profile_gate(bb) -> GateResult:
    """S1 出口：roofline 三数可判 + 至少一类归因证据（PMC/ISA/TRACE）。"""
    roof = bb.roofline
    if roof is None:
        return GateResult(False, ("缺 roofline 快照：先冻结瓶颈画像",))
    if roof.denominator_policy == "unknown":
        return GateResult(
            False,
            ("分母口径 unknown（achievable 缺失）：画像不可判，先补 roofline_inputs",),
        )
    if roof.achieved_tf is None or roof.achievable_tf is None:
        return GateResult(
            False,
            ("roofline 缺 achieved/achievable：不许拿别的数充数，先重算",),
        )
    evidence = [
        kind.value for kind in (C.ArtifactKind.PMC, C.ArtifactKind.ISA, C.ArtifactKind.TRACE)
        if _have(bb, kind)
    ]
    if not evidence:
        return GateResult(
            False,
            ("只有 roofline 数字、没有 PMC/ISA/TRACE 归因证据：先 pmc_counters/isa_probe",),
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
        return GateResult(False, ("候选池空：先 route 出题（explore/method_options）",))
    pending = [c for c in bb.candidates if c.status in ("todo", "doing")]
    if not pending:
        return GateResult(
            False,
            ("候选池无 todo/doing（%d 条全部 refuted/dead/stalled）：需换路线或该停"
             % len(bb.candidates),),
        )
    return GateResult(True, ("有可做候选 %d 条（todo/doing）" % len(pending),))


def s3_select_plan_gate(bb) -> GateResult:
    """S3 出口：选中一条候选（doing）且 ``expect`` 可证伪。"""
    doing = [c for c in bb.candidates if c.status == "doing"]
    if not doing:
        return GateResult(
            False,
            ("还没有选中的候选（status=doing）：先 select 一条并登记",),
        )
    planned = [c for c in doing if c.expect and c.expect.strip()]
    if not planned:
        return GateResult(
            False,
            ("选中候选缺 expect（可证伪预期）：先 check_expect / check_means",),
        )
    return GateResult(
        True,
        ("已选 %s 且 expect 可证伪：%s" % (planned[0].id, planned[0].expect[:48]),),
    )


def s4_implement_gate(bb) -> GateResult:
    """S4 出口：候选都实现完 + 账本里有可追溯的实测记录。"""
    pending = [c for c in bb.candidates if c.status in ("todo", "doing")]
    if pending:
        return GateResult(
            False,
            ("还有 %d 条候选未实现（todo/doing）：继续 implement" % len(pending),),
        )
    if not bb.history:
        return GateResult(False, ("无实测记录：实现后必须 loop.py run 落账本",))
    measured = [trial for trial in bb.history if trial.candidate_id]
    if not measured:
        return GateResult(
            False,
            ("账本记录缺 candidate_id：无法确认哪个候选被实现/测量",),
        )
    return GateResult(
        True,
        ("候选均已实现且实测可追溯（最近 %d 条）" % len(measured),),
    )


def s5_verify_gate(bb) -> GateResult:
    """S5 出口：**性能目标达标**（或停判已确认达标）才允许进 S6。

    未达标时不是「原地再测」：verify 出口的结构性缺口在实现侧（当前 grid/
    算法到顶 → 要改实现），所以 ``back_edge = S4``，显式报「回 S4 继续实现」，
    而不是让 agent 反复复测同一实现。
    """
    if bb.stop.reason == "achieved":
        return GateResult(True, ("停判已确认达标（stop.reason=achieved）",))
    ratio = _ratio(bb)
    target = achieved_ratio_target()
    if ratio is None:
        return GateResult(
            False,
            ("无法判达标：roofline achieved/achievable 缺失（分母不可追溯）",),
            back_edge=C.StageId.S4_IMPLEMENT,
        )
    if target is None:
        return GateResult(
            False,
            ("达标阈值不可用（pipeline.stop_policy.THRESHOLDS 读不到）：fail-closed",),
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
    return GateResult(
        False, (reason + " ⇒ 回 S4 继续实现新候选",), back_edge=C.StageId.S4_IMPLEMENT
    )


def s6_sediment_gate(bb) -> GateResult:
    """S6 出口：有冠军且候选池收口 → 可交付/沉淀（终态；通过即收工）。"""
    if bb.best is None:
        return GateResult(False, ("还没有冠军：无可沉淀内容",))
    pending = [c for c in bb.candidates if c.status in ("todo", "doing")]
    if pending:
        return GateResult(
            False,
            ("还有 %d 条候选未收口：先完成 S4/S5 再沉淀" % len(pending),),
        )
    return GateResult(
        True,
        ("冠军 %s=%.4f ms（%s）且候选池已收口：可沉淀/交付"
         % (bb.best.tag, float(bb.best.ms), bb.best.shape),),
    )


#: gate id → 纯谓词（``GateResult``）。**gate id 只在这里解析**。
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
#: 本文件不 import hooks（pipeline 边界）；接线时按这张表把出口判定换成真门。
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
        return GateResult(False, ("未注册的 gate id：%r" % (gate_id,),))
    result = fn(bb)
    problems = result.validate()
    if problems:
        raise AssertionError("gate %s 返回非法结果：%s" % (gate_id, "；".join(problems)))
    return result
