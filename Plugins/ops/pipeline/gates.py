# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass

from . import contracts as C
from .blackboard import CardSpec

@dataclass(frozen=True)
class GateResult:

    ok: bool
    reasons: tuple[str, ...]
    back_edge: C.StageId | None = None
    rule_ids: tuple[str, ...] = ()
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

_GATE_HOW = {
    "stage.s0_cardspec": "按 reasons 补 contract/candidates 卡面字段，或先 op_bootstrap 建卡",
    "stage.s0_baseline": "先跑 `loop.py run <tag>` 落一条基线记录（引擎发收据）",
    "stage.s1_roofline": "补 roofline_inputs.json 后重跑 derive；缺实测分母先采 PMC",
    "stage.s1_evidence": "调 pmc_collect / isa_probe / kernel_trace 真采（会落 runs/ 产物；pmc_counters 只列清单不落盘）",
    "stage.s2_pool": "跑 explore/route 出题，或在 candidates.yaml 登记候选（direction+expect）",
    "stage.s3_plan": "select 一条候选并写 expect/means；缺字段按 reasons 补",
    "stage.s4_impl": "把剩余 todo/doing 实现成变体并 `loop.py run`；不要只测不实现",
    "stage.s5_target": "改实现（grid/驻留/语言）；确认目标本身不可达就修卡内数据，不要绕门",
    "stage.s6_sediment": "按 S4/S5 完成剩余候选，或把负结论写进 refuted/knowledge",
    "stage.unknown_gate": "把 gate id 改成已注册的 stage gate（s0_intake_gate…s6_sediment_gate）",
}

def _rule_help(rule_id: str) -> str:
    return str(_GATE_HOW.get(str(rule_id)) or "")

def _fail(rule_id: str, reasons, *, how: str = "", back_edge=None) -> "GateResult":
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
    if kind is C.ArtifactKind.SPEC:
        return bb.spec is not None
    if kind is C.ArtifactKind.ROOFLINE_SNAPSHOT:
        return bb.roofline is not None
    return kind in bb.evidence

def _ratio(bb) -> float | None:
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
            "只有 roofline 数字、没有 PMC/ISA/TRACE 归因证据：先 pmc_collect/isa_probe",
        )
    return GateResult(
        True,
        ("画像可判：binding=%s achieved=%.2f/achievable=%.2f TF；证据=%s"
         % (roof.binding, float(roof.achieved_tf), float(roof.achievable_tf),
            "/".join(evidence)),),
    )

def s2_route_gate(bb) -> GateResult:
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

GATES: dict[str, callable] = {
    "s0_intake_gate": s0_intake_gate,
    "s1_profile_gate": s1_profile_gate,
    "s2_route_gate": s2_route_gate,
    "s3_select_plan_gate": s3_select_plan_gate,
    "s4_implement_gate": s4_implement_gate,
    "s5_verify_gate": s5_verify_gate,
    "s6_sediment_gate": s6_sediment_gate,
}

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
    fn = GATES.get(str(gate_id or ""))
    if fn is None:
        return _fail("stage.unknown_gate",
                     "未注册的 gate id：%r" % (gate_id,))
    result = fn(bb)
    problems = result.validate()
    if problems:
        raise AssertionError("gate %s 返回非法结果：%s" % (gate_id, "；".join(problems)))
    return result
