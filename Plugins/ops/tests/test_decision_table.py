from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
DECISION = OPS / "pipeline" / "decision.py"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))
from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import decision as D  # noqa: E402
from pipeline import shadow  # noqa: E402

CARDS = ("op-moe-layer-l1", "op-flash-mla", "op-silu-mul")

STATIC_ARTIFACTS = (
    "contract.yaml",
    "shapes.yaml",
    "candidates.yaml",
    "roofline.json",
    "roofline_inputs.json",
    "knowledge/best_known.json",
    "baselines/base.json",
)

LEGAL_IMPLIES = (
    ("has_spec", "has_roofline"),
    ("has_spec", "has_baseline"),
    ("has_roofline", "has_impl"),
    ("has_impl", "has_records"),
    ("has_records", "has_verdict"),
    ("has_spec", "has_champion"),
)

LEGAL_SIGNATURE_COUNT = 252

_BUILT: dict[str, dict] = {}
_PLAN: dict[str, dict] = {}

def _card(name: str) -> Path:
    return OPS / "skills" / name

def _engine(name: str):
    if "_loader" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "_loader", str(ENGINE / "_loader.py")
        )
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
        _BUILT[card_name] = {"card": card, "bb": bb}
    return _BUILT[card_name]

def _sig(**flags: bool) -> D.StateSignature:
    return D.StateSignature(**flags)

def test_canonical_task_table_complete():
    assert len(D.CANONICAL_TASKS) == 12
    assert len(set(D.CANONICAL_TASKS)) == 12
    assert set(D.CANONICAL_TASKS) == {
        "card", "analyze", "direction", "implement", "ab_test", "ablate",
        "isa", "paired", "claim", "promote", "deliver", "sediment",
    }
    assert set(D.TASK_PHASES) == set(D.CANONICAL_TASKS)
    assert set(D.DEFAULT_TASKS) == set(D.CANONICAL_TASKS)
    for name, task in D.DEFAULT_TASKS.items():
        assert isinstance(task, D.Task) and task.task_type == name
        assert task.phase == D.TASK_PHASES[name]
        assert task.purpose and task.command
        assert all(isinstance(kind, C.ArtifactKind) for kind in task.upstream)
        assert all(isinstance(kind, C.ArtifactKind) for kind in task.downstream)
        assert task.retry_hint, "每个 task 必须有可执行的 retry_hint"

def test_canonical_tasks_match_nextstep_and_action_kinds():
    nextstep = _engine("nextstep")
    assert tuple(nextstep.TASK_TYPES) == D.CANONICAL_TASKS
    for name in D.CANONICAL_TASKS:
        assert C.action_kind_for_task(name) is not None, name

def test_state_signature_json_roundtrip_and_strict_validation():
    sig = _sig(has_spec=True, has_roofline=True, blocked=True)
    payload = sig.to_dict()
    assert list(payload) == list(D.SIGNATURE_FIELDS)
    assert D.StateSignature.from_dict(payload) == sig
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload
    with pytest.raises(C.ContractError):
        D.StateSignature(has_spec=1)  # 非 bool 必须拒绝（不静默转 True）
    with pytest.raises(C.ContractError):
        D.StateSignature.from_dict(dict(payload, has_spec="true"))
    with pytest.raises(C.ContractError):
        D.StateSignature.from_dict({"unknown_flag": True})

def test_decision_to_action_contract():
    bb = _fixture("op-moe-layer-l1")["bb"]
    decision = D.next_task(bb)
    action = decision.to_action()
    assert isinstance(action, C.Action)
    assert action.kind.value == decision.action_kind
    assert action.task_type == decision.task.task_type
    assert action.command == decision.command
    assert action.requires_artifact == decision.task.upstream
    assert action.blocked == decision.blocked == ()
    blocked_stop = BB.StopState(
        should_stop=True, reason="blocked", action="blocked", detail="GPU 被外部负载占满"
    )
    blocked = D.next_task(dataclasses.replace(bb, stop=blocked_stop))
    blocked_action = blocked.to_action()
    assert blocked_action.kind is C.ActionKind.BLOCKED
    assert blocked_action.command == ""
    assert blocked_action.blocked == blocked.blocked
    assert all(isinstance(problem, C.GateProblem) for problem in blocked_action.blocked)
    payload = json.loads(json.dumps(blocked_action.to_dict(), ensure_ascii=False))
    assert payload["blocked"][0]["rule_id"] == "state.blocked"
    assert payload["blocked"][0]["how_to_satisfy"]

def test_decision_module_is_pure_by_ast():
    tree = ast.parse(DECISION.read_text(encoding="utf-8"))
    forbidden_modules = {"engine", "os", "subprocess", "shutil", "socket"}
    forbidden_calls = {"print", "open", "exec", "eval", "compile", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]
            assert module not in forbidden_modules, node.module
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden_calls, node.func.id
