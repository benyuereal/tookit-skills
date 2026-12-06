#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX4 测试缺口（R1 T1–T10）共用夹具/辅助。

**不是测试文件**（pytest 不收集）：只放常量与合成 Blackboard 构造器，避免 10 个新
测试文件各抄一份「合法签名穷举」/「按 11 布尔造黑板」逻辑（两份判据是 R1 P1-3
的根因，这里只留一份）。
"""
from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
TESTS = OPS / "tests"
FIXTURES = TESTS / "fixtures" / "live_cards"
# 无条件抢回最前：仓库里有**两个同名顶层包**（Plugins/ops/tools 与 scripts/tools），
# 而多个测试文件在模块导入期把 scripts/ 插到 sys.path[0]（如 test_bench_std_contract.py）。
# 这里只保证 `pipeline` 等本目录模块解析稳定；`tools.registry` 一律按路径加载
# （load_tool_registry），不参与 sys.path 竞争。
if str(OPS) in sys.path:
    sys.path.remove(str(OPS))
sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import decision as D  # noqa: E402


def load_tool_registry():
    """按路径加载 ``Plugins/ops/tools/registry.py``（**不要** ``from tools import registry``）。

    仓库里有**两个同名顶层包**：

    * ``Plugins/ops/tools/``  —— ToolRegistry 单一真源（``registry.py``）；
    * ``scripts/tools/``      —— 工具实现脚本（compare_bench / isa_probe / ...）。

    ``import tools`` 解析到哪个包，取决于 sys.path 上谁在前，而多个测试文件在
    **模块导入期**执行 ``sys.path.insert(0, REPO/"scripts")``（如
    ``test_bench_std_contract.py``）—— 于是全量收集时 ``tools`` 会解析到
    ``scripts/tools``（没有 registry.py），表现为「单独跑绿、全量 collect 报
    ImportError: cannot import name 'registry' from 'tools'」。

    按路径加载与 sys.path 顺序无关，也符合本仓库约定（``Plugins/ops/tools/
    __init__.py``：仓库统一按路径加载；``tests/test_tool_registry.py`` 同样做法）。
    """
    path = OPS / "tools" / "registry.py"
    spec = importlib.util.spec_from_file_location("_ops_tool_registry", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ops_tool_registry"] = mod
    spec.loader.exec_module(mod)
    return mod


SHA = "a" * 64
CARDS = ("op-moe-layer-l1", "op-flash-mla", "op-silu-mul")

#: 合法签名约束（= decision.INCONSISTENCY_CHECKS 的同一组硬矛盾 + stop/blocked 互斥）。
#: 直接**引用**代码常量而不是再抄一份（R1 P1-3：测试与代码不同源会漂）。
LEGAL_IMPLIES: tuple[tuple[str, str], ...] = tuple(
    # (base, implied)：implied=true ⇒ base 必须 true（= INCONSISTENCY_CHECKS 的 left⇒right）
    (right, left) for _rule, left, right in D.INCONSISTENCY_CHECKS
) + (("has_impl", "has_records"), ("has_spec", "has_champion"),
     ("has_spec", "has_baseline"), ("has_spec", "has_roofline"),
     ("has_roofline", "has_impl"), ("has_records", "has_verdict"))


def legal_signatures() -> list[D.StateSignature]:
    """2^11 里语义合法的子集（252 条；与 test_decision_table 同一口径）。"""
    out: list[D.StateSignature] = []
    for combo in itertools.product([False, True], repeat=len(D.SIGNATURE_FIELDS)):
        sig = D.StateSignature(**dict(zip(D.SIGNATURE_FIELDS, combo)))
        if sig.stopped and sig.blocked:
            continue
        if any(getattr(sig, implied) and not getattr(sig, base)
               for base, implied in LEGAL_IMPLIES):
            continue
        out.append(sig)
    return out


def ref(kind: C.ArtifactKind) -> BB.ArtifactRef:
    return BB.ArtifactRef(
        kind=kind,
        path="runs/%s.json" % kind.value,
        sha256=SHA,
        ts="20261206T120000",
        producer="test_tool",
    )


def make_bb(**flags) -> BB.Blackboard:
    """按「想让它算出哪些 signature 布尔」造合成黑板（与 test_compose._make_bb 同形）。

    额外 flags：
    - ``purpose``：待做候选的 purpose（默认 performance；用于 P4-B 守卫测试）；
    - ``pending_status``：候选状态（默认 todo）；
    - ``cand_isa_expect``：候选是否声明 ISA 期望；
    - ``evidence_extra``：额外塞进 evidence 的 ArtifactKind 元组；
    - ``dirty``：INCONCLUSIVE 记录条数（LedgerSummary.inconclusive）；
    - ``history``：TrialRef 列表（默认空）。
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
    evidence: dict = {}
    if has["has_spec"]:
        evidence[C.ArtifactKind.SPEC] = ref(C.ArtifactKind.SPEC)
    if has["has_roofline"]:
        evidence[C.ArtifactKind.ROOFLINE_SNAPSHOT] = ref(C.ArtifactKind.ROOFLINE_SNAPSHOT)
        evidence[C.ArtifactKind.PMC] = ref(C.ArtifactKind.PMC)
    if has["has_pending_candidates"]:
        evidence[C.ArtifactKind.ROUTE_DECISION] = ref(C.ArtifactKind.ROUTE_DECISION)
        evidence[C.ArtifactKind.PLAN] = ref(C.ArtifactKind.PLAN)
    if has["has_impl"]:
        evidence[C.ArtifactKind.IMPL_CODE] = ref(C.ArtifactKind.IMPL_CODE)
        evidence[C.ArtifactKind.BUILD] = ref(C.ArtifactKind.BUILD)
    if has["has_isa"]:
        evidence[C.ArtifactKind.ISA_SIDECAR] = ref(C.ArtifactKind.ISA_SIDECAR)
    if has["has_records"]:
        evidence[C.ArtifactKind.RECEIPTS] = ref(C.ArtifactKind.RECEIPTS)
        evidence[C.ArtifactKind.BENCH] = ref(C.ArtifactKind.BENCH)
    if has["has_verdict"]:
        evidence[C.ArtifactKind.VERDICT] = ref(C.ArtifactKind.VERDICT)
    if has["has_baseline"]:
        evidence[C.ArtifactKind.BASELINE_RECEIPT] = ref(C.ArtifactKind.BASELINE_RECEIPT)
    evidence.update(flags.get("evidence_extra") or {})

    candidates = []
    if has["has_pending_candidates"]:
        candidates.append(
            BB.CandidateState(
                id="c1",
                status=str(flags.get("pending_status") or "todo"),
                direction="probe",
                isa_expect=("mfma>=1",) if flags.get("cand_isa_expect") else (),
                purpose=str(flags.get("purpose") or "performance"),
            )
        )
    total = 1 if has["has_records"] else 0
    accepted = 1 if has["has_verdict"] else 0
    dirty = int(flags.get("dirty") or 0)
    total += dirty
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
            total=total,
            rounds=total,
            accepted=accepted,
            inconclusive=dirty,
            other=total - accepted - dirty,
        ),
        best=best,
        stop=flags.get("stop") or BB.StopState(),
        history=list(flags.get("history") or []),
    )


def read_fixture(env: str, card: str) -> dict:
    """读 fixtures/live_cards/<env>__<card>.json（T5 对账用）。"""
    import json

    path = FIXTURES / ("%s__%s.json" % (env, card))
    return json.loads(path.read_text(encoding="utf-8"))
