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

SHA = "a" * 64

CARDS = ("op-moe-layer-l1", "op-flash-mla", "op-silu-mul")

def _ref(kind: C.ArtifactKind) -> BB.ArtifactRef:
    return BB.ArtifactRef(kind=kind, path="runs/%s.json" % kind.value)

def _make_bb(**flags: object) -> BB.Blackboard:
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

def test_plan_next_is_pure_and_deterministic(monkeypatch, capsys):
    bb = _make_bb(**dict(CHAIN_CASES[3][1]))  # implement
    before = copy.deepcopy(bb.to_dict())
    first = CP.plan_next(bb)
    second = CP.plan_next(bb)
    assert bb.to_dict() == before
    assert first.to_json() == second.to_json()
    monkeypatch.setattr(
        "builtins.print",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("compose 不许 print")),
    )
    CP.plan_next(bb)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""

def test_plan_next_rejects_non_blackboard():
    with pytest.raises(TypeError):
        CP.plan_next({"spec": "not-a-blackboard"})
    with pytest.raises(TypeError):
        CP.plan_next(None)

def test_missing_prompt_files_degrade_for_auto_task(tmp_path):
    bb = _make_bb(**dict(CHAIN_CASES[5][1]))  # ab_test（auto）
    result = CP.plan_next(bb, renderer=lambda view, spec: R.render_prompt(view, spec, prompts_root=tmp_path))
    assert result.prompt == ""
    assert result.render_error.startswith("prompt_file_missing")
    assert any("prompt_unavailable" in note for note in result.notes)
    assert result.execution.kind == EX.KIND_AUTO
    assert result.execution.command.strip()
    assert result.problems == ()
    assert result.executable is True, "auto 模式缺 prompt 不算派发阻塞"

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
