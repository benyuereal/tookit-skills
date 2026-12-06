#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""shadow —— Blackboard 的**只读影子**：构建 / 渲染 / 与旧渲染对账（P1-B）。

为什么有它
----------
P0-D 定义了 ``Blackboard`` 与纯渲染函数，但运行时仍然各拼各的数字：

* ``scripts/brief.py``       —— 自己读账本 + knowledge + roofline，自己排 summary；
* ``loop.py status``         —— 自己算下一步，再把 ``stage_prompt`` 的字段填进模板；
* ``engine/stage_prompt.py`` —— 又一个 ``best_ms`` / ``binding`` / ``ledger_n`` 的来源。

同一张卡因此可能出现「brief 说 0.1570 ms / stage 说 0.1571 ms / status 说 0.15696 ms」。
本模块把**磁盘上的既有产物**（roofline / 账本 / base.json / knowledge / candidates）
投影成一份 ``Blackboard``，再渲染三视图；**不接入任何调用路径、不改运行时输出**。
``OPS_BB`` 开关属于 P2 —— 本模块自己是纯只读的，谁 import 都不会有副作用。

三条边界（与 P0-D 的纪律一致）
------------------------------
1. **不重算指标**：``achieved/achievable/ceiling/binding/denominator`` 一律取
   ``engine/perf_targets.py::roofline_view()``（ADR-001 的唯一入口）。本模块只做
   「枚举翻译」（两套 binding/denominator/status 枚举互转），翻译处全部显式告警。
2. **不写盘、不 print**：build/render/compare 全部只读；文件指纹前后不变
   （测试锁这条）。唯一的"输出"是返回的 str / dict。
3. **不判停、不出下一步**：``StopState`` 默认 continue，``next_action`` 默认 None；
   调用方把 ``engine/nextstep.py::plan_next()`` 的结果经 ``plan=`` 注入（P2 由
   ``loop.py`` 做这件事）—— 本模块自己不去跑 ``plan_next``（它 2–6 秒且会 print）。

两套枚举的已知缺口（P2 必修，见 ``updates/handoff/P1-B-NOTES.md``）
------------------------------------------------------------------
* ``blackboard.BINDINGS`` 只有 8 个值，``perf_targets.BINDING_VALUES`` 有 10 个
  （多 ``occupancy`` / ``mixed``，少 ``dispatch``）。非法值一律渲染 ``unknown``，
  并在 ``warnings`` 里点名原值 —— **不静默翻译**。
* ``blackboard.DENOMINATOR_POLICIES`` 没有 rank-3「旧 schema achievable_tf」这一档，
  本模块承载为 ``dense_reference`` 并告警（``quality=unknown`` 不提升）。
* ``CandidateState`` 没有 ``refutes`` 计数；``Blackboard.history`` 只有最近 N 条，
  没有账本轮次统计 —— 都记进 ``warnings``（渲染时可见）与 ``shadow_compare()`` 的
  ``gaps``。
"""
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

#: 对账报告 schema（与 Blackboard 的 schema 独立演化）。
SHADOW_SCHEMA = 1

#: 进黑板的最近 trial 数（与 P0-D 的渲染约定一致；全量账本由 loop status 提供）。
MAX_HISTORY = 5

#: perf_targets 的分母 rank → Blackboard 的 denominator_policy 枚举。
#: rank-3 是旧 schema 的 ``roofline.achievable_tf``（quality 可能 unknown）：
#: P2-A 起承载为独立的 ``legacy_roofline`` 档（不再冒充 dense_reference，不抬质量）。
DENOMINATOR_BY_RANK = {
    1: "same_shape_measured",
    2: "dense_reference",
    3: LEGACY_ROOFLINE,
    4: "pure_compute",
}

#: candidates.yaml / knowledge 的状态词表 → Blackboard 的 6 个状态。
#: **这是两套正式词表之间的翻译**，不是兜底：没命中的状态一律跳过并告警。
CANDIDATE_STATUS_BY_SOURCE = {
    # 待做
    "pending": "todo",
    "todo": "todo",
    "open": "todo",
    "planned": "todo",
    "queued": "todo",
    # 在做
    "doing": "doing",
    "in_progress": "doing",
    "running": "doing",
    # 已接受 / 已采用
    "adopted": "accepted",
    "verified": "accepted",
    "done": "accepted",
    "accepted": "accepted",
    "passed": "accepted",
    # 已否
    "refuted": "refuted",
    "failed": "refuted",
    "rejected": "refuted",
    # 卡住 / 搁置
    "deferred": "stalled",
    "stalled": "stalled",
    "blocked": "stalled",
    # 判死 / 方向用尽
    "exhausted": "dead",
    "dead": "dead",
    "abandoned": "dead",
}

#: 本模块会（只读）加载的旧渲染文件。列出来是为了让对账报告能写清"和谁对账"。
ENGINE_FILES = (
    "Plugins/ops/engine/_loader.py",
    "Plugins/ops/engine/card.py",
    "Plugins/ops/engine/perf_targets.py",
    "Plugins/ops/engine/stage_prompt.py",
    "scripts/brief.py",
)

# ---------------------------------------------------------------------------
# 路径 / 只读加载（P0-D 的 pipeline 包不 import engine；本模块是 P1 的唯一桥）
# ---------------------------------------------------------------------------

_REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
    Path(__file__).resolve().parents[3],
)
_ENGINE_DIR = _REPO_ROOT / "Plugins" / "ops" / "engine"


def _load_by_path(key: str, path: Path):
    """按路径加载模块（与 ``engine/_loader.py::load_module`` 同一口径：

    先挂 ``sys.modules`` 再 exec，失败就删缓存 —— 否则第二次调用会拿到半成品）。
    """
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
    """加载 ``engine/_loader.py``（key 就用 ``_loader``，与 engine 内部 import 同名）。

    为什么绕这一下：engine 模块自己 ``from _loader import load_module``。若我们
    另起一个 key 复制整份实现，就会有两份 ``sys.modules`` 缓存 —— 正是
    ``_loader`` docstring 里点名的 "半成品模块" 类 bug 的温床。
    """
    return _load_by_path("_loader", _ENGINE_DIR / "_loader.py")


def _engine(name: str):
    """加载 engine 兄弟模块（key ``_ops_engine_<name>``，与 loop.py 的 ``_engine`` 一致）。"""
    key = "_ops_engine_" + name
    if key in sys.modules:
        return sys.modules[key]
    return _engine_loader().sibling(name)


def _script(name: str):
    """加载 ``scripts/<name>.py``（key ``_op_script_<name>``，与 _loader 一致）。"""
    key = "_op_script_" + name
    if key in sys.modules:
        return sys.modules[key]
    return _engine_loader().script(name)


def _card_mod():
    return _engine("card")


# ---------------------------------------------------------------------------
# 小工具（全部 fail-open：读不到 = None / 空，不抛、不编）
# ---------------------------------------------------------------------------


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
    """真数字（排除 bool）。NaN/inf 一律当缺失。"""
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
    """压成一行（换行/连续空白 → 单空格）；``limit``>0 时截断。"""
    text = " ".join(str(value if value is not None else "").split())
    return text[:limit] if limit > 0 else text


def _rel(path: Path) -> str:
    """仓库相对路径（跨机器可追溯）；不在仓库内就用绝对路径。"""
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
    """只接受契约允许的两种时间戳写法；其它一律空（空=未记录，不编）。"""
    text = str(value or "").strip()
    return text if text and is_timestamp(text) else ""


# ---------------------------------------------------------------------------
# 账本（roofline/ledger 同源断言的对象就是这个 reader）
# ---------------------------------------------------------------------------


def ledger_records(card) -> list[dict]:
    """``runs/loop/*.jsonl`` 的**只读**全量视图（坏行/坏文件跳过，不抛）。

    只收有 ``tag`` 的行（与 ``loop.py::_status_records`` 同一契约：无 tag 的
    iteration 行不是测量记录）。顺序 = 文件名序 + 行号序（即时间序）。
    """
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
    """账本记录的 shape 归一成单行字符串（老记录是 dict）。"""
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
    """账本 decision（12 类细粒度）→ Blackboard 的 3 类（``TRIAL_DECISIONS``）。"""
    text = str(raw or "").strip().upper()
    for prefix, mapped in _DECISION_MAP:
        if text.startswith(prefix):
            return mapped
    return ""


def _history(records: list[dict], shapes: tuple[str, ...], warnings: list[str]) -> list[TrialRef]:
    """最近 ``MAX_HISTORY`` 条可映射的账本记录 → ``TrialRef``。"""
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


# ---------------------------------------------------------------------------
# 冠军（best）：knowledge / base.json / 账本 三源，取最小者可追溯值
# ---------------------------------------------------------------------------


def _ledger_best(records: Iterable[dict], shapes: tuple[str, ...]) -> dict | None:
    """账本里最快的**真接受**记录（排除 ACCEPTED_VS_TASK_BASELINE，与 brief 同规则）。"""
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


# ---------------------------------------------------------------------------
# 账本摘要 / 预算 / 新鲜度 / 变体可运行性（P1-B 缺口 ledger_total / round_best /
# budget / evidence_freshness / variant_runnability —— P2-A 补字段并在此填充）
# ---------------------------------------------------------------------------


def _round_key(record: dict):
    """与 ``loop.py::round_stats`` / ``scripts/brief.py::_rounds`` 同一去重键。"""
    return (
        record.get("card"),
        json.dumps(record.get("shape") or {}, sort_keys=True, ensure_ascii=False),
        record.get("direction"),
        record.get("tag"),
    )


def _ledger_summary(card: Path, records: list[dict]) -> LedgerSummary:
    """全量账本摘要（只读；口径与 loop status / brief 同源）。

    - ``rounds``：同 key 首次出现算一轮（与 ``loop.py::round_stats`` 一致）；
    - ``round_best_ms``：账本内 ``ACCEPTED*`` 的最小 ``cand_ms``（排除
      ``ACCEPTED_VS_TASK_BASELINE``，与 brief「本轮最好」同规则）——
      **不受 history 窗口截断影响**（P1-B 缺口 round_best 的修法）。
    """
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
    """预算余量（只读环境变量 + 账本 ts；与 ``loop.py::_budget_left_s`` 同口径）。

    来源优先级与 loop.py 一致：
    ① ``OPBENCH_DEADLINE_TS``（绝对 unix 秒）→ 直接算剩余；
    ② ``OPBENCH_BUDGET_S`` + 账本最近 ts 推「本轮已过多久」；
    ③ 都没有 → ``None``（不编；旧渲染也是「—」）。
    """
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


#: 有新鲜度判据的证据种类 → perf_evidence 里的状态函数名。
_FRESHNESS_FUNCS = {
    ArtifactKind.PMC: "pmc_status",
    ArtifactKind.ISA: "isa_status",
    ArtifactKind.TRACE: "trace_status",
}


def _freshness(card: Path, evidence: dict, warnings: list[str]) -> dict:
    """证据新鲜度（判据单一真源：``engine/perf_evidence.py`` 的 status 三函数）。

    Blackboard 只承载结果；没采过的证据（不在 evidence 里）不产生状态行。
    """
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
    """``_common.py::VARIANTS`` 字面量（AST 读，不 import torch）。

    ``None`` = 卡里没有 ``_common.py``（没有判据，runnable 只能是 None）；
    空元组 = 有文件但没声明 VARIANTS（等价于「没有任何可运行变体」）。
    """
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
    """冠军实现是否可运行：在 VARIANTS 里，且候选队列有对应 variant/id。

    与 ``scripts/brief.py::read_persisted_variants`` 同一口径（brief 已实现，
    但 shadow 不 import brief 内部函数——它读盘且格式会漂）。``None`` = 没有判据。
    """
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
    """三源取最小：knowledge（card-knowledge）/ base.json（loop）/ 账本最快接受（loop）。

    返回 ``(best, sources)``；``sources`` 是各源候选（对账/告警用，不参与渲染）。
    """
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
    # P1-B 缺口 variant_runnability：冠军实现跑不跑得起来（旧 brief 会显式告警）。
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


# ---------------------------------------------------------------------------
# 候选池
# ---------------------------------------------------------------------------


def _direction_levels(data: dict) -> dict[str, str]:
    """direction id → level（directions 段 + candidates 段互相补全）。"""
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
    """isa_expect 只收契约合法的写法（``mfma>=1``）；非法项丢弃（调用方告警）。"""
    values = raw if isinstance(raw, (list, tuple)) else ([raw] if raw else [])
    return tuple(str(item) for item in values if isinstance(item, str) and _ISA_EXPECT_RE.match(item))


def _candidates(data: dict, warnings: list[str]) -> list[CandidateState]:
    """candidates.yaml 四段（candidates / directions / refuted / stalled）+ knowledge
    已封方向 → ``CandidateState`` 列表。

    P2-A 相对 P1-B 的三处修正：

    1. **level 缺失兼容**（P1-B 缺口「候选 level 兼容」）：旧实现把缺 ``level`` 的
       候选整条跳过（moe 9/22、flash 9/13 → 候选数比旧 brief 少、ids diff 永远解释
       不完）。现在承载为 ``LEVEL_UNKNOWN``（不编级别），只在 warnings 里报数量。
    2. **refutes 计数**（P1-B 缺口 ``refutes``）：``candidates[]/directions[]`` 里的
       ``refutes`` 原样进 ``CandidateState.refutes``。
    3. **refuted / stalled 段也承载**：这两段是「已判死/卡住」的方向记录，旧 brief
       的「已封方向」会数到它们；带上 ``refutes`` 才能和旧渲染对上。
    """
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
        # P4-B 承接（FIX4 P1-2）：purpose 白名单归一；非法值承载为 performance 并告警
        # （不静默当豁免 —— 那会把候选错误地排除出主张链，反向也有害）。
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

    # refuted / stalled 段：历史判死记录（旧 brief 的「已封方向」来源之一）。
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


# ---------------------------------------------------------------------------
# 证据（ArtifactRef）：有指纹、有产出工具、有时间的产物
# ---------------------------------------------------------------------------


def _artifact(card: Path, kind: ArtifactKind, path: Path, producer: str,
              ts: Any = "") -> ArtifactRef | None:
    """把一个真实文件变成证据引用；读不到 / 空文件 → None（不编）。"""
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
    """把产物里登记的实现路径解析成真实文件：仓库相对 / 卡相对 / 绝对都试。"""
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
    """卡里有没有**本轮账本产物**（runs/loop/*.jsonl 或 runs/receipts/*.json）。"""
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

    # ── FIX4 P0-1：从**已有产物**派生 IMPL_CODE / BENCH（R1 P0-3 缺生产者） ──
    #
    # R1 实测：真实三卡的 IMPL_CODE 从来没有持久化生产者 → has_impl 恒 False →
    # 恒触发 state.records_without_impl（三卡恒 blocked）。而实现与基准的落点
    # 其实一直在：
    #   · results/bench_std.json::impl_verified.path —— 引擎实测时登记的实现文件
    #     （带 sha256；flash/silu 两张卡的历史交付物，git 跟踪）；
    #   · variants/*.json::impl_path —— persist 落盘的变体实现（moe 卡）。
    # 这里只做「已有产物 → ArtifactRef」映射（不新增落盘格式、不改卡数据）。
    bench_path = card / "results" / "bench_std.json"
    bench = _read_json(bench_path)
    if bench:
        ref = _artifact(card, ArtifactKind.BENCH, bench_path, "loop_run",
                        bench.get("generated_at") or "")
        if ref is not None:
            out[ArtifactKind.BENCH] = ref

    # IMPL_CODE 的派生**只在「本轮已有账本记录」时**做：
    #   · 有记录 ⇒ 签名里 has_records=true，若 has_impl=false 会触发硬矛盾
    #     state.records_without_impl（三张真卡恒 blocked 的根因）。此时从持久化
    #     产物（bench_std.impl_verified / variants.impl_path）恢复实现证据，消解矛盾。
    #   · 无记录（干净 clone / 新卡起跑前）⇒ **不派生**：此时「按候选实现」是正确
    #     下一步，硬造 IMPL_CODE 会让决策表跳过 implement（与 nextstep 对账 drift）。
    # 判据是磁盘上的账本产物，不是阈值猜测。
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

    # ISA_SIDECAR：runs/isa/*.ISA 是 isa_probe 落的「源码指纹 + 反汇编」证据，
    # 与 ISA 同一份文件；契约里 ISA_SIDECAR 是 S4 出口，签名 has_isa 只看它。
    if ArtifactKind.ISA_SIDECAR not in out and ArtifactKind.ISA in out:
        out[ArtifactKind.ISA_SIDECAR] = dataclasses.replace(
            out[ArtifactKind.ISA], kind=ArtifactKind.ISA_SIDECAR,
            producer=out[ArtifactKind.ISA].producer or "isa_probe",
        )
    return out


# ---------------------------------------------------------------------------
# 阶段推断 / plan 注入（P2 由 loop.py 提供；此处只做显式、单线映射）
# ---------------------------------------------------------------------------

#: 历史 ``plan.action`` 里仍按「跑一次」处理的兼容值（P1-B 老测试/老调用方）。
#: **新 plan 一律带 ``task_type``，走 contracts.ACTION_KIND_BY_TASK 的唯一映射表**；
#: 这张集合只服务「没有 task_type 的旧 plan」，不许在别处再抄第二份 task 映射。
_RUN_ACTIONS = frozenset({"run", "ab_test", "isa", "paired", "claim", "promote",
                          "sediment", "baseline"})
_MEASURE_ACTIONS = frozenset({"measure"})


def _stop_reason(plan: dict) -> str:
    """plan 的停判原因 → ``StopState.reason`` 枚举（**有损**，见 docstring）。"""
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
    """plan 里显式声明的入口证据（``requires`` / ``requires_artifact``）→ ArtifactKind。

    只认**显式 list**：``upstream`` 是路径字符串（``<卡>/roofline.json``），不能
    可靠映射成 ArtifactKind，**不猜**（猜错会让 scheduler 误判入口齐没齐）。
    """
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
    """nextstep 的 plan dict → (next_action, stop)。

    P2-A 起两条路径：

    * **带 task_type 的新 plan**（loop.py 实际注入的形态）：task_type 走
      ``contracts.ACTION_KIND_BY_TASK`` 唯一映射表，12 类 + fix 全部可映射
      （P1-B 缺口 ``action_kinds``）；
    * **只有 action 的旧 plan**：保持 P1-B 的兼容映射（run/measure/stop/blocked），
      其余仍然 ``next_action=None`` + 告警 —— **不硬塞**没有语义的动作。
    """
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
            # task_type=stop/blocked 是异常分支，按停判处理（不走动作映射）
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

    # ---- 旧 plan（无 task_type）：P1-B 兼容路径 ----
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


#: ``ActionKind`` 里必须带 command 的种类（与 contracts._ACTION_NEEDS_COMMAND 同义；
#: 这里 import 私有名不值得，用行为断言锁住即可）。
_ACTION_NEEDS_COMMAND = (ActionKind.RUN, ActionKind.MEASURE, ActionKind.RECORD)


#: P1-A ``stop_policy`` 的细粒度 directive 词表（**不在此重写**：只做格式过滤，
#: 词表真源仍在 ``pipeline/stop_policy.py::DIRECTIVES``；见 P2-A-NOTES 的接口约定）。
_DIRECTIVE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _map_stop_reason(decision: dict, warnings: list[str]) -> str:
    """P1-A decide() 的 reason/reasons → ``STOP_REASONS``（fail-closed，不猜）。"""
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
    """P1-A ``stop_policy.decide()`` 的输出 → Blackboard ``StopState``（无损）。

    与 P1-A 的 ``to_blackboard_stop()`` 的区别：那个只映射 4 个粗字段（directive 丢掉），
    影子需要 directive/directives/target 才能渲染「不是只 stop」的建议动作。
    """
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
    """让 ``stop`` 与 ``next_action`` 不打架（Blackboard.validate 的硬约束）。

    P0-D 规则：stop=true ⇒ next_action 只许 finish/blocked；stop=false ⇒ 不许
    finish/blocked。plan 与 stop_policy 可能分叉（P1-A 影子），这里以**停判为准**，
    并显式告警（P2 由 scheduler 统一成一个出口）。
    """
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
    """影子阶段的保守推断（真实阶段流转归 P2 scheduler；这里只求三视图可读）。"""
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


# ---------------------------------------------------------------------------
# 主构建入口
# ---------------------------------------------------------------------------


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
    """perf_targets.roofline_view() → RooflineSnapshot（只翻译枚举，不重算）。"""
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
    """从 P2-B 的 StageSpec 注册表取当前 stage 契约（**可选依赖**，没有就 None）。

    接口约定（与 P2-B 已交付的实现对齐，见 ``updates/handoff/P2-A-NOTES.md``）::

        pipeline/stage_registry.py:
            BY_ID: dict[StageId, StageSpec]          # 主查询表
            SPECS: tuple[StageSpec, ...]             # 顺序 = S0–S6
            by_id(stage_id) / get_spec(stage_id) -> StageSpec | None   # 两种都认

    探测顺序：``get_spec`` → ``by_id`` → ``spec_for`` → ``get`` → ``BY_ID`` → 遍历
    ``SPECS``；任一失败/返回 None 都 fail-open（spec=None + 告警），不抛。

    P2-B 未交付时 ``stage_spec=None`` + 一句告警：stage 视图的入口/出口/门/模板
    继续渲染 ``—``（P0-D 行为，不编）。
    """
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
    """``build_blackboard`` 的内部装配（records/view 由调用方读一次传入，便于对账复用）。"""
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

    # stage 契约（P1-B 缺口 stage_spec_source）：显式传入优先，否则从 P2-B 注册表取。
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

    # 下一步 / 停判（P1-B 缺口 next_action / stop_policy）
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
        # 影子构建器**不许**往外抛一个非法黑板：这是构建 bug，必须显式炸。
        bb.raise_if_invalid()
    return bb


def build_blackboard(card, *, stage: Any = None, plan: dict | None = None,
                     roofline: dict | None = None, stop_decision: dict | None = None,
                     stage_spec: StageSpec | None = None) -> Blackboard:
    """从**磁盘既有产物**构建一份 Blackboard（纯只读）。

    :param card: 卡目录（str/Path）。
    :param stage: 显式阶段（StageId 或字符串）；缺省按账本/画像保守推断。
    :param plan: ``nextstep.plan_next()`` 的结果（P2 由 loop.py 注入）；缺省
                 ``next_action=None``。
    :param roofline: 已算好的 ``roofline_view()``（对账时复用，避免同一函数读两遍）。
    :param stop_decision: ``stop_policy.decide()`` 的结果（P1-A；P2 由 loop.py 注入）。
                 与 ``plan`` 同时给时**停判以本参数为准**（单源策略），plan 只提供动作。
    :param stage_spec: 当前 stage 的契约（P2-B 注册表/调度器可显式传）；缺省尝试从
                 ``pipeline/stage_registry.py`` 读，读不到渲染 ``—``（不编）。
    :return: 合法 Blackboard（``bb.validate() == []``）；缺数据进 ``warnings``。
    """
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


# ---------------------------------------------------------------------------
# 三视图渲染（只包一层；渲染逻辑在 P0-D，不复制）
# ---------------------------------------------------------------------------


def _as_blackboard(target) -> Blackboard:
    return target if isinstance(target, Blackboard) else build_blackboard(target)


def render_brief(target) -> str:
    """渲染 brief 视图（≤ ``VIEW_LINE_LIMITS['brief']`` 行）。"""
    return render(_as_blackboard(target), "brief")


def render_status(target) -> str:
    """渲染 status 视图（≤ ``VIEW_LINE_LIMITS['status']`` 行）。"""
    return render(_as_blackboard(target), "status")


def render_stage(target, stage_spec: StageSpec | None = None) -> str:
    """渲染 stage 视图（≤ ``VIEW_LINE_LIMITS['stage']`` 行，即 ≤60）。"""
    return render(_as_blackboard(target), "stage", stage_spec=stage_spec)


# ---------------------------------------------------------------------------
# 对账（影子渲染 vs 旧渲染 / 旧产物）
# ---------------------------------------------------------------------------

#: 必须逐值一致的对账键：不一致 = 影子没复用唯一入口，是 bug（``ok=False``）。
#: 其余键允许漂移，但必须给出解释（``status=explained``）。
_MUST_MATCH = frozenset({
    "roofline.achieved_tf", "roofline.achievable_tf", "roofline.ceiling_tf",
    "roofline.measured_ms", "brief.achieved_tf",
    # P2-A 新字段里「必须同源」的：refutes 计数（candidates.yaml → Blackboard）
    "candidates.refutes_total",
})

#: 允许漂移的键 → 静态原因（动态数值在 ``_add`` 里补）。
_DRIFT_REASON = {
    "roofline.stored.achieved_tf":
        "roofline.json 的存量 achieved_tf 是旧口径（ADR-001 已冻结为 roofline_view）；"
        "Blackboard 只承载冻结口径，旧值不再进结论",
    "roofline.stored.binding":
        "存量 binding 与 Blackboard 渲染值不同：P2-A 起 binding 单源（occupancy/mixed 合法），"
        "仍不一致只可能是老卡写了别名（launch→dispatch）或非法值（渲染 unknown）",
    "roofline.binding_view":
        "perf_targets 的 binding 若不在 Blackboard.BINDINGS 里，渲染为 unknown（不静默翻译）",
    "best.ms":
        "旧 brief 取「本账本最快真接受记录」，Blackboard.best 取 knowledge/base/账本三源最小值；"
        "两源本就可以不同（知识/证据分离）",
    "best.knowledge":
        "knowledge/best_known.json 是蒸馏知识（可能旧口径）；Blackboard.best 取三源最小者",
    "best.base_json":
        "base.json 的冠军是持久化的当前基线；Blackboard.best 取三源最小者（含 knowledge 与账本）",
    "stage.best_ms":
        "旧 stage_prompt 在无 plan 时回退 knowledge 的冠军，Blackboard.best 取三源最小者（可能来自更新的 base.json）",
    "stage.shape":
        "stage_prompt 用 knowledge 回退的档位；Blackboard.best 取三源冠军的档位",
    "candidates.ids":
        "Blackboard 只承载可映射的候选（状态词表未映射/id 非法的条目会跳过，见 warnings）；"
        "P2-A 起 level 缺失不再跳过（承载 unknown），真实卡上本项应为 match",
    "candidates.count":
        "旧 brief 只数 candidates 段；Blackboard.candidates 另含 directions/refuted/stalled 段"
        "与 knowledge 已封方向，用「交集」对账（旧 ids 是否全部承载）",
    "brief.best_ms":
        "旧 brief 从账本渲染冠军（4 位小数），Blackboard.best 是三源最小者（5 位小数）；格式化后仍可能差一档",
    "brief.best_tag":
        "旧 brief 的冠军标签来自账本最快可运行记录，Blackboard.best 可能来自 base.json/knowledge",
    "stage.ledger_n":
        "stage_prompt._ledger_n 数所有非空行（含无 tag 的 iteration 行）；Blackboard 的账本 reader "
        "只收有 tag 的测量记录（与 loop.py::_status_records 同一契约）",
    "ledger.round_best":
        "旧渲染的「本轮最好」只在最近 MAX_HISTORY 条窗口内取；ledger.round_best_ms 取全账本 "
        "ACCEPTED 最小值（P1-B 缺口 round_best 的修法：窗口外冠军不再显示 —）",
    "next_action.kind":
        "plan.action 是旧兼容别名（ab_test→run / direction→explore / deliver→report），"
        "Blackboard 用 task_type 走 contracts.ACTION_KIND_BY_TASK 唯一映射表",
}


def _drift_reason(key: str) -> str:
    """按 key 前缀找静态漂移原因（``best.knowledge.pub-2048`` 命中 ``best.knowledge``）。"""
    if key in _DRIFT_REASON:
        return _DRIFT_REASON[key]
    for known in sorted(_DRIFT_REASON, key=len, reverse=True):
        if key.startswith(known + "."):
            return _DRIFT_REASON[known]
    return ""


def _equal(old: Any, new: Any) -> bool:
    if old is None or new is None:
        return old is None and new is None
    if isinstance(old, bool) or isinstance(new, bool):
        return bool(old) == bool(new)
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        scale = max(1.0, abs(float(old)), abs(float(new)))
        return abs(float(old) - float(new)) <= 1e-9 * scale
    return str(old) == str(new)


def _fmt_value(value: Any) -> Any:
    """diff 里的值：数字保留全精度（可回溯）；list/tuple 转 JSON 数组；其余转字符串。"""
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_fmt_value(item) for item in value]
    return str(value)


def _extract(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text)
    return match.group(1) if match else None


def _brief_old(card: Path) -> tuple[list[str], dict, str]:
    """旧 brief 的 summary 渲染（``scripts/brief.py::build_ctx + render_summary``）。"""
    try:
        brief = _script("brief")
        ctx = brief.build_ctx(card)
        return list(brief.render_summary(ctx)), ctx, ""
    except BaseException as exc:  # noqa: BLE001  旧渲染挂了不该让对账崩掉
        return [], {}, "%s: %s" % (type(exc).__name__, _single_line(str(exc), 160))


def shadow_compare(card, *, plan: dict | None = None,
                   stop_decision: dict | None = None,
                   stage_spec: StageSpec | None = None) -> dict:
    """影子 vs 旧渲染/旧产物的 diff 报告（**只读**；不改变任何运行时输出）。

    返回::

        {"schema","card","ok","views":{...},"diffs":[...],"counts":{...},
         "gaps":[...],"fields":{...},"sources":[...],"engine_files":[...]}

    判定：
    * ``ok`` = 没有任何 ``unexplained`` diff，且三个视图都在行数上限内；
    * ``diffs[i].status``：``match`` / ``explained``（允许漂移且有原因）/
      ``unexplained``（bug）；
    * ``diff_zero``：``explained + unexplained == 0``（真实活卡上仍会有已解释漂移：
      渠道口径不同 / 账本窗口不同；P2-A 已把枚举/字段缺口清成 match）；
    * ``gaps``：P1-B 的 12 项缺口，带 ``state``（closed/interface/open）和 P2 接线建议；
    * ``fields``：P2-A 新字段的当前值（ledger/budget/freshness/runnable/…），
      供 P2-B 接线时直接读，不必再自己 build 一遍。

    :param plan: 可选注入 nextstep plan（P2 由 loop.py 传）；有它才会对账 next_action。
    :param stop_decision: 可选注入 P1-A decide() 结果（停判单源）。
    :param stage_spec: 可选注入 StageSpec（否则自动尝试 P2-B 注册表）。
    """
    card_p = _as_path(card)
    view = roofline_view(card_p)
    records = ledger_records(card_p)
    bb = _assemble(card_p, view=view, records=records, plan=plan,
                   stop_decision=stop_decision, stage_spec=stage_spec)
    diffs: list[dict] = []

    def _add(key: str, old: Any, new: Any, sources: list[str], *, drift: str = "") -> None:
        match = _equal(old, new)
        must = key in _MUST_MATCH
        if match:
            status, explain = "match", ""
        elif must:
            status = "unexplained"
            explain = "命中 must-match 组但值不一致：shadow 没有复用唯一入口（构建 bug）"
        else:
            status = "explained"
            explain = drift or _drift_reason(key) or "旧渲染与新渲染口径不同（P2 定优先级）"
        diffs.append({"key": key, "old": _fmt_value(old), "new": _fmt_value(new),
                      "match": match, "status": status, "explain": explain,
                      "sources": list(sources)})

    # ---- A. roofline：Blackboard 必须与 perf_targets.roofline_view 同源（must-match）
    roof = bb.roofline
    view_roof = view if isinstance(view, dict) else {}
    _add("roofline.achieved_tf", view_roof.get("achieved_tf"),
         None if roof is None else roof.achieved_tf,
         ["roofline.json", "perf_targets.roofline_view"])
    _add("roofline.achievable_tf", view_roof.get("achievable_tf"),
         None if roof is None else roof.achievable_tf,
         ["roofline_inputs.json", "perf_targets.roofline_view"])
    _add("roofline.ceiling_tf", view_roof.get("ceiling_tf"),
         None if roof is None else roof.ceiling_tf,
         ["roofline.json", "perf_targets.roofline_view"])
    achieved_block = view_roof.get("achieved") if isinstance(view_roof.get("achieved"), dict) else {}
    achieved_us = _num(achieved_block.get("measured_us"))
    _add("roofline.measured_ms", None if achieved_us is None else achieved_us / 1000.0,
         None if roof is None else roof.measured_ms,
         ["roofline_inputs.json", "perf_targets.roofline_view"])
    _add("roofline.binding_view", view_roof.get("binding"),
         None if roof is None else roof.binding,
         ["roofline.json", "perf_targets.roofline_view"])

    # ---- B. 存量 roofline.json（旧 brief 曾直接渲染的字段）→ 允许漂移但要有原因
    stored = _read_json(card_p / "roofline.json")
    _add("roofline.stored.achieved_tf", _num(stored.get("achieved_tf")),
         None if roof is None else roof.achieved_tf, ["roofline.json"])
    _add("roofline.stored.binding", stored.get("binding"),
         None if roof is None else roof.binding, ["roofline.json"])

    # ---- C. 冠军：旧 brief 的账本口径 vs Blackboard 三源口径（drift）
    old_lines, old_ctx, err = _brief_old(card_p)
    old_text = "\n".join(old_lines)
    knowledge = _read_json(card_p / "knowledge" / "best_known.json")
    known_best: dict[str, float] = {}
    for shape, item in (knowledge.get("best") or {}).items():
        ms = _num(item.get("ms")) if isinstance(item, dict) else None
        if ms is not None and ms > 0:
            known_best[shape] = ms
    base = _read_json(card_p / "baselines" / "base.json")
    base_ms = _num(base.get("ms"))
    new_best = None if bb.best is None else bb.best.ms

    old_brief_best = None
    if isinstance(old_ctx, dict):
        try:
            brief = _script("brief")
            records_old = old_ctx.get("records") or []
            fastest = brief._fastest_accepted(records_old, only=set(old_ctx.get("variants") or []))
            if fastest is None:
                fastest = brief._fastest_accepted(records_old)
            if fastest is not None:
                old_brief_best = _num(fastest[0].get("cand_ms"))
        except BaseException:  # noqa: BLE001
            old_brief_best = None
    if old_brief_best is None and known_best:
        old_brief_best = min(known_best.values())
    _add("best.ms", old_brief_best, new_best,
         ["scripts/brief.py", "knowledge/best_known.json", "baselines/base.json",
          "runs/loop/*.jsonl"])
    if bb.best is not None and bb.best.shape in known_best:
        _add("best.knowledge.%s" % bb.best.shape, known_best[bb.best.shape], new_best,
             ["knowledge/best_known.json"])
    if base_ms is not None:
        _add("best.base_json.ms", base_ms, new_best, ["baselines/base.json"])

    # ---- D. 候选池：旧 brief 数 candidates 段，Blackboard 合并 directions（drift）
    try:
        old_candidates = _card_mod().load_candidates(card_p)
    except BaseException:  # noqa: BLE001
        old_candidates = {}
    old_ids = {str(item.get("id")) for item in (old_candidates.get("candidates") or [])
               if isinstance(item, dict) and item.get("id")}
    new_ids = {item.id for item in bb.candidates}
    _add("candidates.ids", sorted(old_ids), sorted(old_ids & new_ids), ["candidates.yaml"])
    _add("candidates.count", len(old_ids), len(old_ids & new_ids), ["candidates.yaml"],
         drift=_DRIFT_REASON["candidates.count"])

    # ---- G. P2-A 新字段（ledger / refutes / freshness / next_action） ----
    raw_sections = ("candidates", "directions")
    raw_ids = {
        str(item.get("id"))
        for section in raw_sections
        for item in (old_candidates.get(section) or [])
        if isinstance(item, dict) and item.get("id")
    }
    old_refutes = sum(
        _int(item.get("refutes"), 0)
        for section in raw_sections
        for item in (old_candidates.get(section) or [])
        if isinstance(item, dict)
    )
    new_refutes = sum(item.refutes for item in bb.candidates if item.id in raw_ids)
    if old_refutes:
        _add("candidates.refutes_total", old_refutes, new_refutes, ["candidates.yaml"])
    # 旧渲染的「本轮最好」= history 窗口内 ACCEPTED 最小值（P1-B 口径）；用于对账 round_best。
    window_best = min(
        (item.cand_ms for item in bb.history
         if item.decision == "ACCEPTED" and item.cand_ms is not None),
        default=None,
    )
    _add("ledger.round_best", window_best, bb.ledger.round_best_ms,
         ["runs/loop/*.jsonl", "pipeline/blackboard.py"])
    # 新鲜度：判据来自 perf_evidence（同一真源），此处只做「有没有被承载」的对账；
    # 活卡在构建与对账之间可能被并发写盘，所以不放进 must-match（避免抖动误报）。
    if bb.freshness:
        try:
            perf_evidence = _engine("perf_evidence")
        except BaseException:  # noqa: BLE001
            perf_evidence = None
        for kind, func_name in _FRESHNESS_FUNCS.items():
            state = bb.freshness.get(kind)
            if state is None or perf_evidence is None:
                continue
            func = getattr(perf_evidence, func_name, None)
            if not callable(func):
                continue
            try:
                status = func(card_p) or {}
            except BaseException:  # noqa: BLE001
                continue
            old_state = "stale" if not status.get("ok") else "fresh"
            new_state = "stale" if state.stale else "fresh"
            _add(
                "freshness.%s" % kind.value, old_state, new_state,
                ["runs/%s/*" % kind.value, "engine/perf_evidence.py"],
                drift="新鲜度判据是活文件指纹/mtime；构建与对账之间证据被并发改写时会差一档"
                      "（以构建时快照为准，见 fields.freshness）",
            )
    if isinstance(plan, dict) and plan:
        old_action = _single_line(plan.get("task_type") or plan.get("action"), 40)
        new_kind = None if bb.next_action is None else bb.next_action.kind.value
        _add("next_action.kind", old_action, new_kind,
             ["engine/nextstep.py", "pipeline/contracts.py"])

    # ---- E. stage_prompt 旧字段（无 plan 时回退 knowledge 冠军）
    try:
        stage_fields = _engine("stage_prompt").build_fields(card_p)
    except BaseException:  # noqa: BLE001
        stage_fields = {}
    if stage_fields:
        _add("stage.best_ms", stage_fields.get("best_ms"),
             "—" if new_best is None else "%.4f" % new_best, ["engine/stage_prompt.py"])
        _add("stage.shape", stage_fields.get("shape"),
             None if bb.best is None else bb.best.shape, ["engine/stage_prompt.py"])
        _add("stage.ledger_n", stage_fields.get("ledger_n"), str(len(records)),
             ["engine/stage_prompt.py", "runs/loop/*.jsonl"])

    # ---- F. 旧 brief summary 文本（双渲染：文本抽数 vs Blackboard 数）
    text_views: dict[str, str] = {}
    for name in ("brief", "status", "stage"):
        text_views[name] = render(bb, name)
    if err:
        _add("brief.render", "ok", "error", ["scripts/brief.py"], drift=err)
    else:
        old_summary_best = _extract(r"\*\*([0-9]+\.[0-9]+) ms\*\*", old_text)
        old_tag = _extract(r"\*\*（`([^`]+)`", old_text) or _extract(r"（`([^`]+)`", old_text)
        view_achieved = _num(view_roof.get("achieved_tf"))
        _add("brief.achieved_tf", _extract(r"achieved ([0-9.]+) TF", old_text),
             None if view_achieved is None else "%.1f" % view_achieved,
             ["scripts/brief.py", "pipeline/blackboard.py"])
        _add("brief.best_ms", old_summary_best,
             "—" if new_best is None else "%.4f" % new_best,
             ["scripts/brief.py", "pipeline/blackboard.py"])
        _add("brief.best_tag", old_tag,
             None if bb.best is None else bb.best.tag,
             ["scripts/brief.py", "pipeline/blackboard.py"])

    # ---- 视图行数（渲染契约）
    views: dict[str, dict] = {}
    for name in ("brief", "status", "stage"):
        text = text_views[name]
        limit = VIEW_LINE_LIMITS[name]
        views[name] = {
            "lines": len(text.splitlines()),
            "limit": limit,
            "within_limit": len(text.splitlines()) <= limit,
            "sha256": _sha256_text(text),
        }

    counts = {"match": 0, "explained": 0, "unexplained": 0}
    for item in diffs:
        counts[item["status"]] += 1
    ok = counts["unexplained"] == 0 and all(item["within_limit"] for item in views.values())
    level_unknown = [item.id for item in bb.candidates if not item.level_known]
    fields = {
        "ledger": bb.ledger.to_dict(),
        "budget": None if bb.budget is None else bb.budget.to_dict(),
        "freshness": {
            kind.value: state.to_dict() for kind, state in bb.freshness.items()
        },
        "best_runnable": None if bb.best is None else bb.best.runnable,
        "next_action": None if bb.next_action is None else bb.next_action.to_dict(),
        "stop": bb.stop.to_dict(),
        "candidate_count": len(bb.candidates),
        "candidate_level_unknown": len(level_unknown),
        "candidate_refutes": sum(item.refutes for item in bb.candidates),
        "action_kinds": len(ActionKind),
        "stage_spec_source": bb.stage_spec_source,
        "schema": bb.to_dict()["schema"],
    }
    return {
        "schema": SHADOW_SCHEMA,
        "card": bb.spec.card,
        "ok": ok,
        "diff_zero": counts["explained"] == 0 and counts["unexplained"] == 0,
        "views": views,
        "diffs": diffs,
        "counts": counts,
        "gaps": _gaps(),
        "fields": fields,
        "sources": ["roofline.json", "roofline_inputs.json", "runs/loop/*.jsonl",
                    "baselines/base.json", "knowledge/best_known.json", "candidates.yaml",
                    "runs/pmc/*", "runs/isa/*.ISA", "runs/kernel-trace/*", "runs/receipts/*"],
        "engine_files": list(ENGINE_FILES),
    }


def _gaps() -> list[dict]:
    """P1-B 的 12 项缺口（**P2-A 逐项给出状态**，不再是「Blackboard 没有」清单）。

    ``state`` 三态：
    - ``closed``：P2-A 已补齐字段/枚举，真实卡上 ``shadow_compare`` 已转 match；
    - ``interface``：契约/字段已就绪，等 P2-B/P2 接线（不接运行时的硬边界）；
    - ``open``：仍未解决（诚实列，不许藏）。

    每条都带 ``p2``（接线怎么做），P2-B 的 scheduler/registry 按 id 对号入座。
    """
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


# ---------------------------------------------------------------------------
# 便捷入口（供 tests / 手工对账）
# ---------------------------------------------------------------------------


def roofline_view(card) -> dict:
    """``perf_targets.roofline_view(card)`` 的只读包装（缺模块/异常 → {}，不编）。"""
    try:
        return _engine("perf_targets").roofline_view(_as_path(card)) or {}
    except BaseException:  # noqa: BLE001
        return {}
