#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from .blackboard import (
    BINDINGS,
    CANDIDATE_LEVELS,
    CANDIDATE_LEVEL_VALUES,
    LEVEL_UNKNOWN,
    STOP_REASONS,
    VIEW_LINE_LIMITS,
    BestKnown,
    Blackboard,
    BudgetState,
    CandidateState,
    CardSpec,
    FreshnessState,
    LedgerSummary,
    RooflineSnapshot,
    StopState,
    TrialRef,
    render,
)
from .contracts import (
    LEGACY_ROOFLINE,
    Action,
    ActionKind,
    ArtifactKind,
    ArtifactRef,
    ContractError,
    StageId,
    StageSpec,
    action_kind_for_task,
    is_timestamp,
    normalize_binding,
    normalize_purpose,
)

__all__ = [
    "SHADOW_SCHEMA",
    "MAX_HISTORY",
    "DENOMINATOR_BY_RANK",
    "CANDIDATE_STATUS_BY_SOURCE",
    "build_blackboard",
    "render_brief",
    "render_status",
    "render_stage",
    "shadow_compare",
    "ledger_records",
    "roofline_view",
    "stop_from_decision",
    "ENGINE_FILES",
]

SHADOW_SCHEMA = 1

MAX_HISTORY = 5

DENOMINATOR_BY_RANK = {
    1: "same_shape_measured",
    2: "dense_reference",
    3: LEGACY_ROOFLINE,
    4: "pure_compute",
}

CANDIDATE_STATUS_BY_SOURCE = {
    "pending": "todo",
    "todo": "todo",
    "open": "todo",
    "planned": "todo",
    "queued": "todo",
    "doing": "doing",
    "in_progress": "doing",
    "running": "doing",
    "adopted": "accepted",
    "verified": "accepted",
    "done": "accepted",
    "accepted": "accepted",
    "passed": "accepted",
    "refuted": "refuted",
    "failed": "refuted",
    "rejected": "refuted",
    "deferred": "stalled",
    "stalled": "stalled",
    "blocked": "stalled",
    "exhausted": "dead",
    "dead": "dead",
    "abandoned": "dead",
}

ENGINE_FILES = (
    "Plugins/ops/engine/_loader.py",
    "Plugins/ops/engine/card.py",
    "Plugins/ops/engine/perf_targets.py",
    "Plugins/ops/engine/stage_prompt.py",
    "scripts/brief.py",
)

_REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
    Path(__file__).resolve().parents[3],
)
_ENGINE_DIR = _REPO_ROOT / "Plugins" / "ops" / "engine"

def _load_by_path(key: str, path: Path):
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(path))
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError("无法按路径加载：%s" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[key]
        raise
    return module

def _engine_loader():
    return _load_by_path("_loader", _ENGINE_DIR / "_loader.py")

def _engine(name: str):
    key = "_ops_engine_" + name
    if key in sys.modules:
        return sys.modules[key]
    return _engine_loader().sibling(name)

def _script(name: str):
    key = "_op_script_" + name
    if key in sys.modules:
        return sys.modules[key]
    return _engine_loader().script(name)

def _card_mod():
    return _engine("card")

def _as_path(card) -> Path:
    return card if isinstance(card, Path) else Path(str(card))

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""

def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""

def _read_json(path: Path) -> dict:
    text = _read_text(path)
    if not text.strip():
        return {}
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}

def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number

def _int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value

def _single_line(value: Any, limit: int = 0) -> str:
    text = " ".join(str(value if value is not None else "").split())
    return text[:limit] if limit > 0 else text

def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(_REPO_ROOT))
    except (OSError, ValueError):
        return str(path)

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

def _name_ok(value: Any) -> bool:
    return isinstance(value, str) and bool(_NAME_RE.match(value))

def _safe_name(raw: Any, warnings: list[str], *, what: str, fallback: str) -> str:
    text = _single_line(raw)
    if _name_ok(text):
        return text
    lowered = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in text.lower())
    fixed = lowered or fallback
    warnings.append("%s=%r 不是合法名称（小写字母/数字/._-）→ 用 %r 承载（P2 修数据）"
                    % (what, text, fixed))
    return fixed

def _opt_ts(value: Any) -> str:
    text = str(value or "").strip()
    return text if text and is_timestamp(text) else ""

def ledger_records(card) -> list[dict]:
    out: list[dict] = []
    d = _as_path(card) / "runs" / "loop"
    if not d.is_dir():
        return out
    for path in sorted(d.glob("*.jsonl")):
        for line in _read_text(path).splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and record.get("tag"):
                out.append(record)
    return out

def _shape_name(record: dict) -> str:
    shape = record.get("shape")
    if isinstance(shape, str):
        return _single_line(shape)
    if isinstance(shape, dict):
        for key in ("name", "label", "shape"):
            if isinstance(shape.get(key), str) and shape[key].strip():
                return _single_line(shape[key])
        return _single_line(json.dumps(shape, ensure_ascii=False, sort_keys=True))
    return ""

_DECISION_MAP = (
    ("ACCEPTED", "ACCEPTED"),
    ("REJECTED", "REJECTED"),
    ("INCONCLUSIVE", "INCONCLUSIVE"),
)

def _map_decision(raw: Any) -> str:
    text = str(raw or "").strip().upper()
    for prefix, mapped in _DECISION_MAP:
        if text.startswith(prefix):
            return mapped
    return ""

def _history(records: list[dict], shapes: tuple[str, ...], warnings: list[str]) -> list[TrialRef]:
    if records:
        warnings.append("账本共 %d 条：Blackboard.history 只载最近 %d 条（全量统计见 ledger 字段）"
                        % (len(records), MAX_HISTORY))
    skipped: dict[str, int] = {}
    out: list[TrialRef] = []

    def _keep(record: dict) -> TrialRef | None:
        tag = _single_line(record.get("tag"), 80)
        if not tag:
            return None
        decision = _map_decision(record.get("decision"))
        if not decision:
            skipped[str(record.get("decision"))] = skipped.get(str(record.get("decision")), 0) + 1
            return None
        shape = _shape_name(record)
        if shapes and shape not in shapes:
            shape = ""  # 形状不在卡面档位里 → 不承载（避免 best.shape 校验矛盾）
        cand_ms = _num(record.get("cand_ms"))
        base_ms = _num(record.get("base_ms"))
        delta = _num(record.get("delta_pct"))
        delta_ratio = None
        if delta is not None:
            delta_ratio = max(-1.0, min(10.0, delta / 100.0))
        return TrialRef(
            tag=tag,
            decision=decision,
            strategy=_single_line(record.get("direction"), 80),
            cand_ms=cand_ms if (cand_ms is not None and cand_ms > 0) else None,
            base_ms=base_ms if (base_ms is not None and base_ms > 0) else None,
            delta_ratio=delta_ratio,
            shape=shape,
            ts=_opt_ts(record.get("ts")),
            candidate_id=_single_line(record.get("candidate"), 80),
        )

    for record in records[-MAX_HISTORY:]:
        trial = _keep(record)
        if trial is not None:
            out.append(trial)
    for raw_decision, count in sorted(skipped.items()):
        warnings.append("账本 decision=%r 无法映射到 ACCEPTED/REJECTED/INCONCLUSIVE（%d 条未进 history）"
                        % (raw_decision, count))
    return out

def _ledger_best(records: Iterable[dict], shapes: tuple[str, ...]) -> dict | None:
    best = None
    for record in records:
        decision = str(record.get("decision") or "")
        if not decision.startswith("ACCEPTED") or decision == "ACCEPTED_VS_TASK_BASELINE":
            continue
        ms = _num(record.get("cand_ms"))
        shape = _shape_name(record)
        if ms is None or ms <= 0 or (shapes and shape not in shapes):
            continue
        if best is None or ms < best["ms"]:
            code = record.get("code") if isinstance(record.get("code"), dict) else {}
            impl_sha = str(code.get("impl_sha256") or "")
            best = {"ms": ms, "tag": _single_line(record.get("tag"), 80), "shape": shape,
                    "iters": _int(record.get("iters"), 0), "ts": _opt_ts(record.get("ts")),
                    "sha256": impl_sha if len(impl_sha) == 64 else ""}
    return best

def _round_key(record: dict):
    return (
        record.get("card"),
        json.dumps(record.get("shape") or {}, sort_keys=True, ensure_ascii=False),
        record.get("direction"),
        record.get("tag"),
    )

def _ledger_summary(card: Path, records: list[dict]) -> LedgerSummary:
    path = _rel(card / "runs" / "loop")
    if not records:
        return LedgerSummary(path=path)
    accepted = rejected = inconclusive = other = 0
    best_ms: float | None = None
    for record in records:
        decision = str(record.get("decision") or "").strip().upper()
        if decision.startswith("ACCEPTED"):
            accepted += 1
            if decision == "ACCEPTED_VS_TASK_BASELINE":
                continue
            ms = _num(record.get("cand_ms"))
            if ms is not None and ms > 0 and (best_ms is None or ms < best_ms):
                best_ms = ms
        elif decision.startswith("REJECTED"):
            rejected += 1
        elif decision.startswith("INCONCLUSIVE"):
            inconclusive += 1
        else:
            other += 1
    last_ts = ""
    for record in reversed(records):
        last_ts = _opt_ts(record.get("ts"))
        if last_ts:
            break
    return LedgerSummary(
        total=len(records),
        rounds=len({_round_key(record) for record in records}),
        accepted=accepted,
        rejected=rejected,
        inconclusive=inconclusive,
        other=other,
        round_best_ms=best_ms,
        last_ts=last_ts,
        path=path,
    )

def _deadline_iso(epoch: float) -> str:
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))
    except (OSError, OverflowError, ValueError):
        return ""

def _budget(records: list[dict], warnings: list[str]) -> BudgetState | None:
    deadline_raw = os.environ.get("OPBENCH_DEADLINE_TS") or ""
    budget_raw = os.environ.get("OPBENCH_BUDGET_S") or ""
    try:
        budget_s = int(float(budget_raw)) if budget_raw.strip() else None
    except (TypeError, ValueError):
        budget_s = None
    if budget_s is not None and budget_s <= 0:
        budget_s = None
    try:
        deadline = float(deadline_raw) if deadline_raw.strip() else None
    except (TypeError, ValueError):
        deadline = None

    if deadline is not None and deadline > 0:
        remain = max(0, int(deadline - time.time()))
        ratio = None
        if budget_s:
            ratio = max(0.0, min(1.0, remain / float(budget_s)))
        return BudgetState(
            budget_s=budget_s,
            remain_s=remain,
            remain_ratio=ratio,
            source="OPBENCH_DEADLINE_TS",
            deadline_ts=_deadline_iso(deadline),
        )
    if budget_s:
        last_ts = ""
        for record in reversed(records):
            last_ts = _opt_ts(record.get("ts"))
            if last_ts:
                break
        if last_ts:
            try:
                started = time.mktime(time.strptime(last_ts[:19], "%Y-%m-%dT%H:%M:%S"))
            except (ValueError, OverflowError):
                started = None
            if started is not None:
                remain = max(0, int(budget_s - (time.time() - started)))
                return BudgetState(
                    budget_s=budget_s,
                    remain_s=remain,
                    remain_ratio=max(0.0, min(1.0, remain / float(budget_s))),
                    source="OPBENCH_BUDGET_S+账本 ts",
                )
        warnings.append(
            "预算：有 OPBENCH_BUDGET_S 但账本无 ISO ts → 只能给总预算，remain=None（不编）"
        )
        return BudgetState(budget_s=budget_s, source="OPBENCH_BUDGET_S")
    warnings.append(
        "预算余量缺失：OPBENCH_DEADLINE_TS / OPBENCH_BUDGET_S 都没注入 → budget=None"
        "（旧 status 同样只能显示「—」）"
    )
    return None

_FRESHNESS_FUNCS = {
    ArtifactKind.PMC: "pmc_status",
    ArtifactKind.ISA: "isa_status",
    ArtifactKind.TRACE: "trace_status",
}

def _freshness(card: Path, evidence: dict, warnings: list[str]) -> dict:
    if not evidence:
        return {}
    try:
        perf_evidence = _engine("perf_evidence")
    except BaseException as exc:  # noqa: BLE001  影子不许因工具缺失崩掉
        warnings.append(
            "perf_evidence 加载失败（%s: %s）→ 新鲜度全缺"
            % (type(exc).__name__, _single_line(str(exc), 120))
        )
        return {}
    out: dict = {}
    for kind, func_name in _FRESHNESS_FUNCS.items():
        if kind not in evidence:
            continue
        func = getattr(perf_evidence, func_name, None)
        if not callable(func):
            continue
        try:
            status = func(card) or {}
        except BaseException as exc:  # noqa: BLE001
            warnings.append(
                "%s 新鲜度判定失败（%s: %s）→ 该证据不标新鲜度"
                % (kind.value, type(exc).__name__, _single_line(str(exc), 100))
            )
            continue
        if not isinstance(status, dict):
            continue
        out[kind] = FreshnessState(
            kind=kind,
            stale=not bool(status.get("ok")),
            why=_single_line(status.get("why"), 160),
            record=_single_line(status.get("record"), 160),
            n_records=_int(status.get("n_records"), 0),
        )
    return out

def _variants(card: Path) -> tuple[str, ...] | None:
    path = card / "_common.py"
    if not path.is_file():
        return None
    try:
        tree = ast.parse(_read_text(path))
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if not isinstance(target, ast.Name) or target.id != "VARIANTS":
                continue
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                return None
            if isinstance(value, (tuple, list)):
                return tuple(str(item) for item in value)
            return None
    return ()

def _variant_runnable(card: Path, data: dict, tag: str) -> bool | None:
    variants = _variants(card)
    if variants is None:
        return None
    if not tag or tag not in variants:
        return False
    for item in data.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("variant") or "") == tag or str(item.get("id") or "") == tag:
            return True
    return False

def _best_known(card: Path, shapes: tuple[str, ...], records: list[dict],
                data: dict, warnings: list[str]) -> tuple[BestKnown | None, dict]:
    candidates: list[tuple[float, int, BestKnown, str]] = []
    sources: dict[str, float] = {}

    knowledge = _read_json(card / "knowledge" / "best_known.json")
    best_map = knowledge.get("best") if isinstance(knowledge.get("best"), dict) else {}
    updated = _opt_ts(knowledge.get("updated"))
    knowledge_meta: dict[tuple[str, str], dict] = {}
    for shape, item in best_map.items():
        if not isinstance(item, dict):
            continue
        ms = _num(item.get("ms"))
        if ms is None or ms <= 0 or (shapes and shape not in shapes):
            continue
        sources["knowledge:" + shape] = ms
        impl_sha = str(item.get("impl_sha256") or "")
        provenance = item.get("provenance") if isinstance(item.get("provenance"), dict) else {}
        tag = _single_line(item.get("variant"), 80) or "knowledge"
        knowledge_meta[(shape, tag)] = {"iters": _int(item.get("iters"), 0),
                                        "sha256": impl_sha if len(impl_sha) == 64 else ""}
        candidates.append((ms, 0, BestKnown(
            tag=tag,
            shape=shape,
            ms=ms,
            iters=_int(item.get("iters"), 0),
            sha256=impl_sha if len(impl_sha) == 64 else "",
            source="card-knowledge",
            ts=_opt_ts(provenance.get("ts")) or updated,
        ), "knowledge/best_known.json"))

    base = _read_json(card / "baselines" / "base.json")
    base_ms = _num(base.get("ms"))
    base_shape = _shape_name(base) if isinstance(base, dict) else ""
    if base_ms is not None and base_ms > 0 and (not shapes or base_shape in shapes):
        sources["base.json"] = base_ms
        tag = _single_line(base.get("source_tag") or base.get("base"), 80) or "base"
        meta = knowledge_meta.get((base_shape, tag), {})
        base_sha = str(base.get("record_sha") or "")
        candidates.append((base_ms, 1, BestKnown(
            tag=tag,
            shape=base_shape or (shapes[0] if shapes else ""),
            ms=base_ms,
            iters=_int(meta.get("iters"), 0),
            sha256=(meta.get("sha256") or (base_sha if len(base_sha) == 64 else "")),
            source="loop",
            ts=_opt_ts(base.get("ts")),
        ), "baselines/base.json"))

    ledger_best = _ledger_best(records, shapes)
    if ledger_best is not None:
        sources["ledger"] = ledger_best["ms"]
        candidates.append((ledger_best["ms"], 2, BestKnown(
            tag=ledger_best["tag"] or "ledger",
            shape=ledger_best["shape"] or (shapes[0] if shapes else ""),
            ms=ledger_best["ms"],
            iters=ledger_best["iters"],
            sha256=ledger_best.get("sha256", ""),
            source="loop",
            ts=ledger_best["ts"],
        ), "runs/loop/*.jsonl"))

    if not candidates:
        warnings.append("冠军缺失：knowledge / base.json / 账本都没有可采纳的 ACCEPTED 实测（best=None，不编）")
        return None, sources

    candidates.sort(key=lambda item: (item[0], item[1], item[2].tag))
    best = candidates[0][2]
    runnable = _variant_runnable(card, data, best.tag)
    if runnable is False:
        warnings.append(
            "冠军 %r 当前不可运行（不在 _common.py::VARIANTS 或候选队列无对应项）"
            " —— 追数前先把源码恢复/注册，见 BestKnown.runnable" % best.tag
        )
    elif runnable is None:
        warnings.append("冠军可运行性无判据（卡里没有 _common.py）→ BestKnown.runnable=None")
    best = dataclasses.replace(best, runnable=runnable)
    if len({round(item[0], 12) for item in candidates}) > 1:
        texts = " / ".join("%s %.5f ms（%s）" % (item[3], item[0], item[2].tag)
                           for item in candidates[:3])
        spread = (candidates[-1][0] - candidates[0][0]) / candidates[0][0]
        if spread > 0.005:
            warnings.append("冠军多源不一致：%s → 取最小者 %.5f ms；P2 需定优先级（知识/证据分离）"
                            % (texts, best.ms))
        else:
            warnings.append("冠军多源微差：%s → 取最小者 %.5f ms（旧 stage_prompt 读 knowledge，diff 见 shadow_compare）"
                            % (texts, best.ms))
    return best, sources

def _direction_levels(data: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in data.get("directions") or []:
        if isinstance(item, dict) and item.get("id") and item.get("level") in CANDIDATE_LEVELS:
            out[str(item["id"])] = str(item["level"])
    for item in data.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        direction = str(item.get("direction") or "")
        if direction and item.get("level") in CANDIDATE_LEVELS:
            out.setdefault(direction, str(item["level"]))
    return out

_ISA_EXPECT_RE = re.compile(r"^[a-z][a-z0-9_]*(?:[<>=]+[0-9]+)?$")

def _isa_expect(raw: Any) -> tuple[str, ...]:
    values = raw if isinstance(raw, (list, tuple)) else ([raw] if raw else [])
    return tuple(str(item) for item in values if isinstance(item, str) and _ISA_EXPECT_RE.match(item))

def _candidates(data: dict, warnings: list[str]) -> list[CandidateState]:
    levels = _direction_levels(data)
    out: list[CandidateState] = []
    seen: set[str] = set()
    unmapped: dict[str, int] = {}
    bad_isa = 0
    bad_id: list[str] = []
    bad_purpose: list[str] = []
    unknown_level: list[str] = []
    carried_refuted = 0
    carried_stalled = 0

    def _add(item: dict, *, source: str, level: str, direction: str,
             expect: str, cost: str, status_override: str = "",
             refutes_default: int = 0) -> bool:
        nonlocal bad_isa, carried_refuted, carried_stalled
        cid = _single_line(item.get("id"), 80)
        if not _name_ok(cid) or cid in seen:
            if cid and not _name_ok(cid):
                bad_id.append("%s（%s）" % (cid, source))
            return False
        status_raw = status_override or str(item.get("status") or "todo")
        status = CANDIDATE_STATUS_BY_SOURCE.get(status_raw.strip().lower())
        if status is None:
            unmapped[status_raw] = unmapped.get(status_raw, 0) + 1
            return False
        level_value = level if level in CANDIDATE_LEVEL_VALUES else LEVEL_UNKNOWN
        if level_value == LEVEL_UNKNOWN and level not in CANDIDATE_LEVELS:
            unknown_level.append(cid)
        isa = _isa_expect(item.get("isa_expect"))
        if item.get("isa_expect") and len(isa) != len(
            item["isa_expect"] if isinstance(item["isa_expect"], (list, tuple))
            else [item["isa_expect"]]
        ):
            bad_isa += 1
        refutes = _int(item.get("refutes"), refutes_default)
        refutes = max(0, min(1000, refutes))
        raw_purpose = str(item.get("purpose") or "")
        purpose = normalize_purpose(raw_purpose)
        if not purpose:
            bad_purpose.append("%s（%s）" % (cid, raw_purpose or "缺省"))
            purpose = "performance"
        seen.add(cid)
        out.append(CandidateState(
            id=cid,
            level=level_value,
            direction=_single_line(direction or "unspecified", 200),
            status=status,
            expect=_single_line(expect, 300),
            cost=cost if cost in ("cheap", "mid", "expensive") else "mid",
            isa_expect=isa,
            refutes=refutes,
            purpose=purpose,
        ))
        if status_override == "refuted" or status == "refuted":
            carried_refuted += 1
        if status_override == "stalled" or status == "stalled":
            carried_stalled += 1
        return True

    for item in data.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        direction = str(item.get("direction") or item.get("class") or "unspecified")
        _add(item, source="candidates",
             level=str(item.get("level") or levels.get(direction) or ""),
             direction=direction, expect=str(item.get("expect") or ""),
             cost=str(item.get("cost") or "mid"))

    for item in data.get("directions") or []:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id") or "")
        _add(item, source="directions",
             level=str(item.get("level") or levels.get(cid) or ""),
             direction=cid, expect=str(item.get("statement") or ""), cost="mid")

    for section, status_override in (("refuted", "refuted"), ("stalled", "stalled")):
        for item in data.get(section) or []:
            if not isinstance(item, dict):
                continue
            direction = str(item.get("direction") or item.get("id") or "")
            _add(item, source=section,
                 level=str(item.get("level") or levels.get(direction) or ""),
                 direction=direction, expect=str(item.get("reason") or ""),
                 cost="mid", status_override=status_override,
                 refutes_default=1 if status_override == "refuted" else 0)

    refuted_missing: list[str] = []
    for direction in data.get("_knowledge_refuted") or []:
        if direction in seen:
            continue
        level = levels.get(str(direction))
        if not _add({"id": direction, "status": "refuted"}, source="knowledge.refuted",
                    level=str(level or ""), direction=str(direction),
                    expect="knowledge 已封方向", cost="mid",
                    status_override="refuted", refutes_default=1):
            refuted_missing.append(str(direction))

    if unmapped:
        warnings.append("候选状态词表未映射：%s（未进 Blackboard.candidates；P2 补翻译表）"
                        % "、".join("%s×%d" % (k, v) for k, v in sorted(unmapped.items())))
    if unknown_level:
        warnings.append(
            "%d 条候选/方向缺 level → 承载为 level=unknown（不编级别；卡侧补齐后消失）"
            % len(unknown_level)
        )
    if bad_id:
        warnings.append("%d 条候选 id 不合法被跳过：%s"
                        % (len(bad_id), "、".join(bad_id[:6])))
    if refuted_missing:
        warnings.append("knowledge 已封方向 %s 未进候选池（id 不合法或状态未映射）"
                        % "、".join(refuted_missing[:6]))
    if bad_isa:
        warnings.append("isa_expect 有 %d 条非法写法被丢弃（合法例：mfma>=1）" % bad_isa)
    if carried_refuted:
        warnings.append("已承载 %d 条 refuted 记录（含 refuted 段 + knowledge 已封方向）"
                        % carried_refuted)
    if carried_stalled:
        warnings.append("已承载 %d 条 stalled 记录（状态词表 stalled）" % carried_stalled)
    if bad_purpose:
        warnings.append(
            "%d 条候选 purpose 非法（白名单 performance/ablation/calibration）→ 按 "
            "performance 承载并告警：%s" % (len(bad_purpose), "、".join(bad_purpose[:6]))
        )
    methods = [m for m in data.get("methods") or [] if isinstance(m, dict)]
    if methods:
        warnings.append("methods 段 %d 条不进 Blackboard.candidates（无 level/方向；旧 brief 也不计数）"
                        % len(methods))
    return out

def _artifact(card: Path, kind: ArtifactKind, path: Path, producer: str,
              ts: Any = "") -> ArtifactRef | None:
    if not path.is_file():
        return None
    sha = _sha256_file(path)
    if not sha:
        return None
    return ArtifactRef(kind=kind, path=_rel(path), sha256=sha, ts=_opt_ts(ts), producer=producer)

def _newest(directory: Path, pattern: str) -> Path | None:
    if not directory.is_dir():
        return None
    files = [p for p in directory.glob(pattern) if p.is_file()]
    if not files:
        return None
    try:
        return max(files, key=lambda p: p.stat().st_mtime)
    except OSError:
        return None

def _resolve_card_relative(card: Path, raw: str) -> Path | None:
    text = str(raw or "").strip()
    if not text:
        return None
    candidates = [Path(text), card / text]
    if not Path(text).is_absolute():
        candidates.insert(0, _REPO_ROOT / text)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:  # pragma: no cover - 权限/坏链接
            continue
    return None

def _has_ledger_artifacts(card: Path) -> bool:
    for sub, pattern in (("loop", "*.jsonl"), ("receipts", "*.json")):
        directory = card / "runs" / sub
        if directory.is_dir() and any(directory.glob(pattern)):
            return True
    return False

def _evidence(card: Path, roofline_path: Path, warnings: list[str]) -> dict[ArtifactKind, ArtifactRef]:
    out: dict[ArtifactKind, ArtifactRef] = {}

    roof = _read_json(roofline_path)
    ref = _artifact(card, ArtifactKind.ROOFLINE_SNAPSHOT, roofline_path,
                    "derive_roofline", roof.get("generated_at"))
    if ref is not None:
        out[ArtifactKind.ROOFLINE_SNAPSHOT] = ref
    else:
        warnings.append("roofline.json 缺失/不可读 → 无 roofline_snapshot 证据")

    pmc = _newest(card / "runs" / "pmc", "*.json")
    if pmc is not None:
        pmc_rec = _read_json(pmc)
        ts = pmc_rec.get("ts") or (pmc.stem if is_timestamp(pmc.stem) else "")
        ref = _artifact(card, ArtifactKind.PMC, pmc, "pmc_counters", ts)
        if ref is not None:
            out[ArtifactKind.PMC] = ref
    if ArtifactKind.PMC not in out:
        warnings.append("runs/pmc 无可读产物 → 无 PMC 证据")

    isa = _newest(card / "runs" / "isa", "*.ISA")
    if isa is not None:
        ref = _artifact(card, ArtifactKind.ISA, isa, "isa_probe", "")
        if ref is not None:
            out[ArtifactKind.ISA] = ref
    if ArtifactKind.ISA not in out:
        warnings.append("runs/isa 无可读 .ISA → 无 ISA 证据")

    trace = _newest(card / "runs" / "kernel-trace", "*.json")
    if trace is not None:
        ref = _artifact(card, ArtifactKind.TRACE, trace, "kernel_trace",
                        _read_json(trace).get("ts"))
        if ref is not None:
            out[ArtifactKind.TRACE] = ref

    receipt = _newest(card / "runs" / "receipts", "*.json")
    if receipt is not None:
        ref = _artifact(card, ArtifactKind.RECEIPTS, receipt, "loop_run",
                        _read_json(receipt).get("ts"))
        if ref is not None:
            out[ArtifactKind.RECEIPTS] = ref

    base = card / "baselines" / "base.json"
    ref = _artifact(card, ArtifactKind.BASELINE_RECEIPT, base, "persist", _read_json(base).get("ts"))
    if ref is not None:
        out[ArtifactKind.BASELINE_RECEIPT] = ref

    bench_path = card / "results" / "bench_std.json"
    bench = _read_json(bench_path)
    if bench:
        ref = _artifact(card, ArtifactKind.BENCH, bench_path, "loop_run",
                        bench.get("generated_at") or "")
        if ref is not None:
            out[ArtifactKind.BENCH] = ref

    has_ledger = _has_ledger_artifacts(card)
    if has_ledger:
        impl = bench.get("impl_verified") if isinstance(bench.get("impl_verified"), dict) else {}
        impl_rel = str(impl.get("path") or "")
        impl_path = _resolve_card_relative(card, impl_rel)
        if impl_path is not None:
            ref = _artifact(card, ArtifactKind.IMPL_CODE, impl_path, "loop_run",
                            bench.get("generated_at") or "")
            if ref is not None:
                out[ArtifactKind.IMPL_CODE] = ref

    if has_ledger and ArtifactKind.IMPL_CODE not in out:
        variants = _newest(card / "variants", "*.json")
        variant = _read_json(variants) if variants is not None else {}
        impl_rel = str(variant.get("impl_path") or "")
        impl_path = _resolve_card_relative(card, impl_rel)
        if impl_path is not None:
            ref = _artifact(card, ArtifactKind.IMPL_CODE, impl_path, "persist",
                            variant.get("ts") or "")
            if ref is not None:
                out[ArtifactKind.IMPL_CODE] = ref

    if ArtifactKind.ISA_SIDECAR not in out and ArtifactKind.ISA in out:
        out[ArtifactKind.ISA_SIDECAR] = dataclasses.replace(
            out[ArtifactKind.ISA], kind=ArtifactKind.ISA_SIDECAR,
            producer=out[ArtifactKind.ISA].producer or "isa_probe",
        )
    return out

_RUN_ACTIONS = frozenset({"run", "ab_test", "isa", "paired", "claim", "promote",
                          "sediment", "baseline"})
_MEASURE_ACTIONS = frozenset({"measure"})

def _stop_reason(plan: dict) -> str:
    detail = plan.get("detail") if isinstance(plan.get("detail"), dict) else {}
    perf = detail.get("perf_targets") if isinstance(detail.get("perf_targets"), dict) else {}
    verdict = str(perf.get("verdict") or "").lower()
    reason = str(plan.get("reason") or "")
    if verdict == "met":
        return "achieved"
    if "预算" in reason or "budget" in reason.lower():
        return "budget"
    if "停滞" in reason or "stagn" in reason.lower():
        return "stagnation"
    if "方向" in reason and ("死" in reason or "用尽" in reason or "exhaust" in reason.lower()):
        return "all_directions_dead"
    return "stagnation"

def _plan_requires(plan: dict, warnings: list[str]) -> tuple[ArtifactKind, ...]:
    raw = plan.get("requires_artifact")
    if raw is None:
        raw = plan.get("requires")
    if raw is None:
        return ()
    values = raw if isinstance(raw, (list, tuple)) else [raw]
    out: list[ArtifactKind] = []
    for item in values:
        try:
            out.append(ArtifactKind.parse(item))
        except ContractError:
            warnings.append("plan.requires=%r 不是合法 artifact kind → 丢弃该项（P2 修 plan 字段）"
                            % (item,))
    return tuple(dict.fromkeys(out))

def _valid_tool_id(value: Any) -> str:
    text = _single_line(value, 80)
    return text if _ID_OK_RE.match(text) else ""

_ID_OK_RE = re.compile(r"^[a-z][a-z0-9_]*$")

def _from_plan(plan: dict, warnings: list[str]) -> tuple[Action | None, StopState]:
    action_name = _single_line(plan.get("action"), 40).lower()
    task_type = _single_line(plan.get("task_type"), 40).lower()
    reason = _single_line(plan.get("reason"), 300) or "plan_next 未给 reason"
    command = _single_line(plan.get("cmd"), 500)
    tool = _valid_tool_id(plan.get("tool"))
    stage_id = None
    if isinstance(plan.get("stage"), str) and plan["stage"]:
        try:
            stage_id = StageId.parse(plan["stage"], where="plan.stage")
        except ContractError:
            stage_id = None

    if action_name == "stop":
        stop_reason = _stop_reason(plan)
        warnings.append("stop 原因按 plan 文本映射为 %r（有损：StopState.reason 枚举比 nextstep 粗）"
                        % stop_reason)
        stop = StopState(should_stop=True, reason=stop_reason, action="finish",
                         detail=reason[:100])
        return Action(kind=ActionKind.FINISH, reason=reason, stage=stage_id), stop
    if action_name == "blocked":
        stop = StopState(should_stop=True, reason="blocked", action="blocked",
                         detail=reason[:100])
        return Action(kind=ActionKind.BLOCKED, reason=reason, stage=stage_id), stop

    if task_type:
        kind = action_kind_for_task(task_type)
        if kind is None:
            warnings.append(
                "plan.task_type=%r 不在 ACTION_KIND_BY_TASK（唯一映射表）→ next_action=None"
                % task_type
            )
            return None, StopState()
        if kind in (ActionKind.FINISH, ActionKind.BLOCKED):
            return _from_plan(dict(plan, action=kind.value), warnings)
        if kind in _ACTION_NEEDS_COMMAND and not command:
            warnings.append(
                "plan.task_type=%r 映射为 %s 但缺可执行 cmd → next_action=None（不硬塞）"
                % (task_type, kind.value)
            )
            return None, StopState()
        return Action(
            kind=kind,
            reason=reason,
            stage=stage_id,
            tool=tool,
            command=command,
            task_type=task_type,
            requires_artifact=_plan_requires(plan, warnings),
        ), StopState()

    if action_name in _RUN_ACTIONS and command:
        return Action(kind=ActionKind.RUN, reason=reason, stage=stage_id,
                      command=command, task_type=task_type), StopState()
    if action_name in _MEASURE_ACTIONS and command:
        return Action(kind=ActionKind.MEASURE, reason=reason, stage=stage_id,
                      command=command, task_type=task_type), StopState()
    warnings.append(
        "plan.action=%r 无合法 ActionKind 或缺少可执行 cmd → next_action=None"
        "（新 plan 必须带 task_type 才走唯一映射表）" % action_name
    )
    return None, StopState()

_ACTION_NEEDS_COMMAND = (ActionKind.RUN, ActionKind.MEASURE, ActionKind.RECORD)

_DIRECTIVE_RE = re.compile(r"^[a-z][a-z0-9_]*$")

def _map_stop_reason(decision: dict, warnings: list[str]) -> str:
    reason = _single_line(decision.get("reason"), 40)
    raw_reasons = [str(item) for item in (decision.get("reasons") or [])]
    candidates = [reason] + raw_reasons
    for candidate in candidates:
        if candidate in STOP_REASONS and candidate != "none":
            return candidate
    if bool(decision.get("stop")):
        warnings.append(
            "stop 决策 reason=%r 不在 STOP_REASONS（%s）→ 承载为 stagnation（P1-A 换细枚举）"
            % (reason, "/".join(STOP_REASONS))
        )
        return "stagnation"
    return "none"

def stop_from_decision(decision: dict, warnings: list[str]) -> StopState:
    if not isinstance(decision, dict):
        raise ContractError("stop_decision 必须是 dict（P1-A decide() 的返回值）")
    should_stop = bool(decision.get("stop"))
    reason = _map_stop_reason(decision, warnings)
    directive = _single_line(decision.get("directive"), 40)
    directives = tuple(
        dict.fromkeys(
            text for text in (
                _single_line(decision.get("directive"), 40),
                *(_single_line(item, 40) for item in (decision.get("directives") or [])),
            )
            if text
        )
    )
    if directive and not _DIRECTIVE_RE.match(directive):
        warnings.append("stop.directive=%r 不是 snake_case → 丢弃" % (directive,))
        directive = ""
    clean = tuple(text for text in directives if _DIRECTIVE_RE.match(text))
    if should_stop:
        action = "blocked" if reason == "blocked" else "finish"
    else:
        action = "continue"
    target = decision.get("target") if isinstance(decision.get("target"), dict) else {}
    level = _single_line(target.get("level"), 20).upper()
    language = _single_line(target.get("language"), 20)
    return StopState(
        should_stop=should_stop,
        reason=reason,
        action=action,
        detail=_single_line(decision.get("detail"), 300),
        directive=directive if directive in clean else (clean[0] if clean else ""),
        directives=clean,
        target_level=level if level in CANDIDATE_LEVEL_VALUES else "",
        target_language=language,
    )

def _reconcile(action: Action | None, stop: StopState,
               warnings: list[str]) -> tuple[Action | None, StopState]:
    if stop.should_stop:
        if action is not None and action.kind not in (ActionKind.FINISH, ActionKind.BLOCKED):
            warnings.append(
                "stop=%s 但 plan 动作是 %s → 以停判为准，next_action 改写为 finish"
                % (stop.reason, action.kind.value)
            )
            return Action(
                kind=ActionKind.FINISH,
                reason=stop.detail or action.reason or ("停判：%s" % stop.reason),
                stage=action.stage,
                task_type=action.task_type,
            ), stop
        if action is None:
            detail = stop.detail or ("停判：%s" % stop.reason)
            return Action(kind=ActionKind.FINISH, reason=detail), stop
        return action, stop
    if action is not None and action.kind in (ActionKind.FINISH, ActionKind.BLOCKED):
        warnings.append(
            "plan 给结束动作 %s 但停判=continue → next_action=None（不许无理由停）"
            % action.kind.value
        )
        return None, stop
    return action, stop

def _infer_stage(records: int, roofline_ok: bool, has_best: bool) -> StageId:
    if records <= 0:
        return StageId.S0_INTAKE
    if not roofline_ok:
        return StageId.S1_PROFILE
    if not has_best:
        return StageId.S3_SELECT_PLAN
    return StageId.S5_VERIFY

def _iteration(card: Path, warnings: list[str]) -> int:
    ctx = _read_json(card / "runs" / "ctx.json")
    value = ctx.get("iteration")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    warnings.append("runs/ctx.json 无 iteration → iteration=0（不按账本猜轮次）")
    return 0

def _shapes(card: Path, card_mod, warnings: list[str]) -> tuple[str, ...]:
    shapes = card_mod.load_shapes(card)
    names = [str(key) for key in shapes if not str(key).startswith("_")]
    if names:
        return tuple(names)
    knowledge = _read_json(card / "knowledge" / "best_known.json")
    best_map = knowledge.get("best") if isinstance(knowledge.get("best"), dict) else {}
    names = [str(key) for key in best_map]
    if names:
        warnings.append("shapes.yaml 缺失 → 档位名回退 knowledge/best_known.json（%d 档）" % len(names))
        return tuple(names)
    roof = _read_json(card / "roofline.json")
    if isinstance(roof.get("shape"), str) and roof["shape"].strip():
        warnings.append("shapes.yaml 缺失 → 档位名回退 roofline.json:shape=%r" % roof["shape"])
        return (_single_line(roof["shape"]),)
    warnings.append("卡里没有任何档位名（shapes.yaml / knowledge / roofline 都缺）→ 用占位名 unknown")
    return ("unknown",)

def _card_spec(card: Path, shapes: tuple[str, ...], warnings: list[str]) -> CardSpec:
    card_name = _safe_name(card.name, warnings, what="card", fallback="card")
    parts = []
    for name in ("contract.yaml", "shapes.yaml", "candidates.yaml"):
        text = _read_text(card / name)
        if text:
            parts.append("%s\n%s" % (name, text))
    sha = _sha256_text("\n".join(parts)) if parts else ""
    if not sha:
        warnings.append("卡面契约文件（contract/shapes/candidates）都读不到 → CardSpec.sha256 为空")
    return CardSpec(card=card_name, shapes=shapes, sha256=sha, path=_rel(card))

def _roofline(card: Path, view: dict, warnings: list[str]) -> RooflineSnapshot | None:
    if not isinstance(view, dict) or not view:
        warnings.append("perf_targets.roofline_view 不可用 → roofline=None（不编瓶颈画像）")
        return None
    den = view.get("denominator") if isinstance(view.get("denominator"), dict) else {}
    achieved = _num(view.get("achieved_tf"))
    achievable = _num(view.get("achievable_tf"))
    ceiling = _num(view.get("ceiling_tf"))

    rank = den.get("policy_rank")
    policy = DENOMINATOR_BY_RANK.get(rank) if isinstance(rank, int) and not isinstance(rank, bool) else None
    if policy is None:
        if achievable is not None:
            policy = "dense_reference"
            warnings.append("分母 rank=%r 不在 Blackboard.DENOMINATOR_POLICIES → 承载为 dense_reference（P2 补枚举）"
                            % (rank,))
        else:
            policy = "unknown"
    if policy != "unknown" and achievable is None:
        warnings.append("denominator_policy=%s 但 achievable_tf=null → 降级 unknown（契约要求配套）" % policy)
        policy = "unknown"
    if rank == 3:
        warnings.append("分母用 rank-3（roofline.achievable_tf 旧 schema，quality=%r）"
                        "→ 承载为 legacy_roofline，质量不提升" % (den.get("quality"),))

    raw_binding = str(view.get("binding_raw") or "").strip().lower()
    binding = raw_binding if raw_binding in BINDINGS else "unknown"
    if raw_binding and binding != raw_binding:
        warnings.append("binding=%r 不在 Blackboard.BINDINGS（8 值）→ 渲染 unknown；"
                        "perf_targets.BINDING_VALUES 与 Blackboard.BINDINGS 两套枚举待统一（P2）" % raw_binding)
    elif not raw_binding:
        warnings.append("roofline 未给 binding → Blackboard.binding=unknown（不猜）")

    achieved_block = view.get("achieved") if isinstance(view.get("achieved"), dict) else {}
    measured_us = _num(achieved_block.get("measured_us"))
    measured_ms = measured_us / 1000.0 if (measured_us is not None and measured_us > 0) else None
    if measured_ms is None and achieved is not None:
        warnings.append("achieved_tf 有值但 measured_us 缺失（stored 口径）→ measured_ms=None，不拿账本 ms 冒充")

    roof = _read_json(card / "roofline.json")
    artifact = _artifact(card, ArtifactKind.ROOFLINE_SNAPSHOT, card / "roofline.json",
                         "derive_roofline", roof.get("generated_at"))
    if artifact is None and all(value is None for value in (achieved, achievable, ceiling, measured_ms)):
        warnings.append("roofline.json 缺失且 perf 视图无任何数值 → roofline=None（不发布全空的瓶颈画像）")
        return None
    return RooflineSnapshot(
        binding=binding,
        denominator_policy=policy,
        achieved_tf=achieved,
        achievable_tf=achievable,
        ceiling_tf=ceiling,
        measured_ms=measured_ms,
        artifact=artifact,
    )

def _stage_spec(stage_id: StageId, warnings: list[str]) -> tuple[StageSpec | None, str]:
    try:
        from . import stage_registry  # noqa: PLC0415  P2-B 的产物，可能尚未存在
    except ImportError:
        warnings.append(
            "StageSpec 注册表未就绪（pipeline/stage_registry.py 不存在）→ stage 的"
            " 入口/出口/门/模板渲染 —（P2-B 交付 get_spec() 后自动生效）"
        )
        return None, ""
    source = "Plugins/ops/pipeline/stage_registry.py"
    try:
        spec: Any = None
        for getter_name in ("get_spec", "by_id", "spec_for", "get"):
            getter = getattr(stage_registry, getter_name, None)
            if callable(getter):
                spec = getter(stage_id)
                break
        if spec is None:
            by_id = getattr(stage_registry, "BY_ID", None)
            if isinstance(by_id, dict):
                spec = by_id.get(stage_id)
        if spec is None:
            specs = getattr(stage_registry, "SPECS", None)
            if isinstance(specs, (list, tuple)):
                for item in specs:
                    if isinstance(item, StageSpec) and item.id is stage_id:
                        spec = item
                        break
    except BaseException as exc:  # noqa: BLE001  注册表坏了不许让影子崩掉
        warnings.append(
            "StageSpec 注册表读取失败（%s: %s）→ stage_spec=None"
            % (type(exc).__name__, _single_line(str(exc), 120))
        )
        return None, ""
    if spec is None:
        warnings.append("stage=%s 不在 StageSpec 注册表里 → stage_spec=None（不编）"
                        % stage_id.value)
        return None, ""
    if isinstance(spec, dict):
        try:
            spec = StageSpec.from_dict(spec)
        except ContractError as exc:
            warnings.append("StageSpec 注册表返回非法 dict（%s）→ stage_spec=None"
                            % _single_line(str(exc), 120))
            return None, source
    if not isinstance(spec, StageSpec):
        warnings.append("StageSpec 注册表返回 %s（期望 StageSpec）→ stage_spec=None"
                        % type(spec).__name__)
        return None, source
    if spec.id is not stage_id:
        warnings.append("StageSpec 注册表给的 id=%s 与当前 stage=%s 不一致 → 不采用"
                        % (spec.id.value, stage_id.value))
        return None, source
    return spec, source

def _assemble(card: Path, *, view: dict, records: list[dict], stage: Any = None,
              plan: dict | None = None, stop_decision: dict | None = None,
              stage_spec: Any = None) -> Blackboard:
    warnings: list[str] = []
    card_mod = _card_mod()
    shapes = _shapes(card, card_mod, warnings)
    spec = _card_spec(card, shapes, warnings)
    roofline_snap = _roofline(card, view, warnings)
    evidence = _evidence(card, card / "roofline.json", warnings)
    freshness = _freshness(card, evidence, warnings)
    history = _history(records, shapes, warnings)
    ledger = _ledger_summary(card, records)
    budget = _budget(records, warnings)
    try:
        data = card_mod.load_candidates(card)
    except BaseException as exc:  # noqa: BLE001  读卡失败不许让影子崩掉
        warnings.append("candidates.yaml 读取失败（%s: %s）→ 候选池按空处理"
                        % (type(exc).__name__, _single_line(str(exc), 120)))
        data = {}
    if not isinstance(data, dict):
        data = {}
    knowledge = _read_json(card / "knowledge" / "best_known.json")
    refuted = [str(item.get("direction")) for item in (knowledge.get("refuted_directions") or [])
               if isinstance(item, dict) and item.get("direction")]
    data = dict(data, _knowledge_refuted=refuted)
    candidates = _candidates(data, warnings)
    best, _sources = _best_known(card, shapes, records, data, warnings)
    iteration = _iteration(card, warnings)

    if isinstance(stage, str):
        stage_id = StageId.parse(stage, where="build_blackboard(stage)")
    elif stage is None:
        stage_id = _infer_stage(len(records), roofline_snap is not None, best is not None)
        warnings.append("stage 为影子推断 %s（真实流转归 P2 scheduler；三视图渲染已满足契约）"
                        % stage_id.value)
    else:
        stage_id = StageId.parse(stage, where="build_blackboard(stage)")

    stage_spec_source = ""
    if stage_spec is not None:
        if isinstance(stage_spec, dict):
            stage_spec = StageSpec.from_dict(stage_spec)
        if not isinstance(stage_spec, StageSpec):
            warnings.append("build_blackboard(stage_spec=) 不是 StageSpec → 忽略")
            stage_spec = None
        elif stage_spec.id is not stage_id:
            warnings.append("build_blackboard(stage_spec=) 的 id=%s 与 stage=%s 不一致 → 忽略"
                            % (stage_spec.id.value, stage_id.value))
            stage_spec = None
        else:
            stage_spec_source = "build_blackboard(stage_spec=)"
    if stage_spec is None:
        stage_spec, stage_spec_source = _stage_spec(stage_id, warnings)

    next_action: Action | None = None
    stop = StopState()
    if isinstance(plan, dict) and plan:
        next_action, stop = _from_plan(plan, warnings)
    if isinstance(stop_decision, dict) and stop_decision:
        decision_stop = stop_from_decision(stop_decision, warnings)
        if isinstance(plan, dict) and plan:
            warnings.append("plan 与 stop_decision 同时注入 → 停判以 P1-A decide() 为准"
                            "（plan 只提供 next_action）")
        stop = decision_stop
    elif not (isinstance(plan, dict) and plan):
        warnings.append(
            "next_action=None / stop=continue：planner 结果未注入"
            "（P2 由 loop.py 把 plan_next / stop_policy.decide() 传给 build_blackboard）"
        )
    next_action, stop = _reconcile(next_action, stop, warnings)

    bb = Blackboard(
        spec=spec,
        stage=stage_id,
        iteration=iteration,
        roofline=roofline_snap,
        evidence=evidence,
        candidates=candidates,
        history=history,
        best=best,
        stop=stop,
        next_action=next_action,
        warnings=warnings,
        ledger=ledger,
        budget=budget,
        freshness=freshness,
        stage_spec=stage_spec,
        stage_spec_source=stage_spec_source,
    )
    problems = bb.validate()
    if problems:
        bb.raise_if_invalid()
    return bb

def build_blackboard(card, *, stage: Any = None, plan: dict | None = None,
                     roofline: dict | None = None, stop_decision: dict | None = None,
                     stage_spec: StageSpec | None = None) -> Blackboard:
    card_p = _as_path(card)
    view = roofline if isinstance(roofline, dict) else roofline_view(card_p)
    return _assemble(
        card_p,
        view=view,
        records=ledger_records(card_p),
        stage=stage,
        plan=plan,
        stop_decision=stop_decision,
        stage_spec=stage_spec,
    )

def _as_blackboard(target) -> Blackboard:
    return target if isinstance(target, Blackboard) else build_blackboard(target)

def render_brief(target) -> str:
    return render(_as_blackboard(target), "brief")

def render_status(target) -> str:
    return render(_as_blackboard(target), "status")

def render_stage(target, stage_spec: StageSpec | None = None) -> str:
    return render(_as_blackboard(target), "stage", stage_spec=stage_spec)

def _gaps() -> list[dict]:
    return [
        {"id": "next_action", "state": "interface",
         "what": "旧 status 的「下一步/命令」来自 engine/nextstep.plan_next",
         "why": "Blackboard.next_action 需值，但 plan_next 要 2–6s 且会 print，shadow 不自己跑",
         "p2": "loop.py 调 plan_next 后把 plan= 传给 build_blackboard（已支持；12 类 "
               "task_type 走 contracts.ACTION_KIND_BY_TASK 唯一映射表）"},
        {"id": "budget", "state": "closed",
         "what": "预算余量（OPBENCH_DEADLINE_TS / OPBENCH_BUDGET_S + 账本 ts 推算）",
         "why": "P0-D 无 budget 字段；StopState.detail 承载的是停判原因，不是余量",
         "p2": "已加 BudgetState（budget_s/remain_s/remain_ratio/source）；P2 由 loop.py "
               "注入或直接用 shadow 构建结果"},
        {"id": "ledger_total", "state": "closed",
         "what": "账本全量条数 / 轮次统计（旧 brief 的「N 条 / M 轮」）",
         "why": "Blackboard.history 只承载最近 MAX_HISTORY 条",
         "p2": "已加 LedgerSummary（total/rounds/accepted/rejected/inconclusive/other/"
               "last_ts/path），与 loop.py::round_stats 同规则"},
        {"id": "refutes", "state": "closed",
         "what": "候选/方向的 refutes 计数（direction.refutes / refuted[] 判死次数）",
         "why": "CandidateState 无 refutes 字段，brief 的「已封方向」只能拿到名字",
         "p2": "已加 CandidateState.refutes（默认 0）+ refuted/stalled 段承载；"
               "shadow 用 candidates.refutes_total 做 must-match 对账"},
        {"id": "binding_enum", "state": "closed",
         "what": "binding 两套枚举：Blackboard.BINDINGS(8) vs perf_targets.BINDING_VALUES(9)",
         "why": "occupancy/mixed 在 perf_targets 合法、在 Blackboard 非法 → 渲染 unknown",
         "p2": "contracts.BINDINGS 取并集单源（10 值，含 occupancy/mixed/dispatch）；"
               "normalize_binding() 归一别名；tests AST 锁与 perf_targets 一致"},
        {"id": "denominator_legacy", "state": "closed",
         "what": "denominator rank-3「roofline.achievable_tf 旧 schema」没有对应 policy",
         "why": "以前被承载成 dense_reference（抬高质量），与 quality=unknown 矛盾",
         "p2": "DENOMINATOR_POLICIES 增 legacy_roofline 档；shadow 映射 rank3 → "
               "legacy_roofline（质量不提升）"},
        {"id": "action_kinds", "state": "closed",
         "what": "ActionKind 无 implement / explore / fix / sediment 等 nextstep 动作",
         "why": "plan_next 的 12 类 task_type 无法全部映射成合法 Action",
         "p2": "ActionKind 扩到 19 值 + contracts.ACTION_KIND_BY_TASK 唯一映射表 + "
               "Action.task_type/requires_artifact；带 task_type 的新 plan 全可映射"},
        {"id": "stage_spec_source", "state": "interface",
         "what": "没有真实 StageSpec 注册表（tools/registry.py 只有 ToolSpec）",
         "why": "stage 视图的入口/出口 artifact、门、模板只能由调用方传入；shadow 不造",
         "p2": "Blackboard 已加 stage_spec/stage_spec_source；shadow 自动读取 "
               "pipeline/stage_registry.py（按 by_id()/BY_ID/SPECS 任一接口），"
               "P2-B 交付后 stage 视图入口/出口/门/模板自动生效"},
        {"id": "stop_policy", "state": "interface",
         "what": "StopState 未接入 P1-A stop_policy",
         "why": "shadow 不判停；plan 注入时只能按文本有损模糊映射",
         "p2": "build_blackboard(stop_decision=) 接 stop_policy.decide() 输出"
               "（shadow.stop_from_decision 无损保留 directive/directives/target）；"
               "P2 由 loop.py 注入，停判单源"},
        {"id": "evidence_freshness", "state": "closed",
         "what": "证据新鲜度（ISA 是否早于被测源码）",
         "why": "Blackboard.evidence 只有 sha256/ts，没有 Freshness 判定；旧 brief 有「⚠️ 已过期」",
         "p2": "已加 FreshnessState（pmc/isa/trace），判据复用 engine/perf_evidence.py "
               "的 pmc_status/isa_status/trace_status（单一真源）"},
        {"id": "variant_runnability", "state": "closed",
         "what": "变体可运行性（_common.py::VARIANTS / 账本最快但跑不了的冠军）",
         "why": "旧 brief 会告警「账本最快 X 但当前不可运行」；Blackboard.best 没有 runnable 字段",
         "p2": "已加 BestKnown.runnable（True/False/None=无判据）；shadow AST 读 "
               "_common.py::VARIANTS + 候选 variant/id 映射判定"},
        {"id": "round_best", "state": "closed",
         "what": "「本轮最好」只在 history 窗口内算（旧 brief 有全账本摘要）",
         "why": "Blackboard.history 只载最近 N 条，冠军记录可能在窗口外 → 「本轮最好 —」",
         "p2": "已加 LedgerSummary.round_best_ms（全账本 ACCEPTED* 最小值，排除 "
               "ACCEPTED_VS_TASK_BASELINE）；渲染优先用它，对账 ledger.round_best"},
        {"id": "candidate_level", "state": "closed",
         "what": "候选缺 level 被整条跳过（moe 9/22、flash 9/13）",
         "why": "level 是升级预算的键，P1-B 选择「不编」→ 候选数比旧 brief 少、ids diff 解释不完",
         "p2": "CandidateState.level 默认 LEVEL_UNKNOWN；渲染/对账显式暴露 "
               "level=unknown 计数，卡侧补 level 后自动收敛"},
    ]

def roofline_view(card) -> dict:
    try:
        return _engine("perf_targets").roofline_view(_as_path(card)) or {}
    except BaseException:  # noqa: BLE001
        return {}
