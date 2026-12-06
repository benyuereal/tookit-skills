#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2_shadow —— W1 接线：`next --json` 的 v2 只读影子块（默认 shadow，可关）。

背景
----
`docs/design/V2-WIRING-PLAN.md`（main `ea3d60f`）W1：main 上 `pipeline.shadow` /
`pipeline.compose` 已完整存在但**运行时零消费**（`loop_views` 内对 `OPS_V2/compose`
的引用实测 = 0）。本模块是唯一接线点：

    卡目录 → pipeline.shadow.build_blackboard(card)
           → pipeline.compose.plan_next(bb)
           → 摘要 dict（signature/decision/execution/prompt）
           → `loop_views.cmd_next` 的 `next --json` 输出新增 `v2` 键

旧字段一律不动（只加一个键、加在末尾，旧 JSON 除 `v2` 外逐字节相同）；
`OPS_V2=off` 时**不输出**。

三条边界（与 pipeline 包的只读纪律一致）
----------------------------------------
1. **纯只读**：只读卡产物与 prompt 模板；不写文件、不执行、不跑 GPU、不改 rc。
2. **不抛不 print**：构建/组合失败一律降级成 ``{"ok": False, "error": ...}``；
   本模块自己不 print（非法开关的告警由调用方 `loop_views` 打 stderr）。
3. **不判停**：只复述 `compose.plan_next` 产出的执行契约；`next` 的 rc 仍由
   `loop_views.cmd_next` 的旧逻辑算（v2 块不参与）。

开关（`V2-WIRING-PLAN` §2；W1 只消费 shadow/next）
--------------------------------------------------
================  ==========================================================
`OPS_V2` 值       行为
================  ==========================================================
（未设）/ 空      `shadow`（默认）
`shadow`          输出 `v2` 块（默认档）
`next`            输出 `v2` 块（W2 才让 decision 成为权威；W1 与 shadow 同行为）
`off`             不输出（最低回滚档）
`prompt`          W2 档：W1 **不输出** + 调用方 stderr 告警（避免提前改 prompt 路径）
其它非法值        回退 `shadow` + 调用方 stderr 告警（fail-safe）
================  ==========================================================

`mode_name()` / `mode_warning()` 只做解析与告警文案，不读文件、不写盘。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

__all__ = [
    "SCHEMA",
    "V2_ENV",
    "OUTPUT_MODES",
    "DEFAULT_MODE",
    "OFF_MODE",
    "FUTURE_MODES",
    "mode_name",
    "mode_warning",
    "build_blackboard",
    "shadow_next",
    "next_block",
]

#: v2 块 schema 版本（字段增减时 +1；消费方靠它识别形状）。
SCHEMA = 1

#: 开关名（与 V2-WIRING-PLAN §2 同一名字）。
V2_ENV = "OPS_V2"

#: W1 会输出 v2 块的值（`prompt` 属 W2，见模块 docstring）。
OUTPUT_MODES = ("shadow", "next")

#: 缺省档：影子块默认开启（默认值由本模块拥有，别处不重复定义）。
DEFAULT_MODE = "shadow"

#: 明确的关闭值（不输出、不告警）。
OFF_MODE = "off"

#: 未来档：W2 接线后才消费；W1 不输出（只告警），避免提前改变 prompt/next 行为。
FUTURE_MODES = ("prompt",)

#: 摘要的硬上限（V2-WIRING-PLAN W1：v2 块 ≤2KB；测试锁这条）。
MAX_BLOCK_BYTES = 2048

#: 仓库根 / Plugins/ops（engine/ 在 Plugins/ops 下，与 `_loader.py` 同口径）。
_REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
    Path(__file__).resolve().parents[3],
)
_OPS_DIR = _REPO_ROOT / "Plugins" / "ops"

#: pipeline 模块的惰性缓存（测试可 monkeypatch `_pipeline` 注入坏模块演练降级）。
_shadow_mod = None
_compose_mod = None


def _pipeline():
    """惰性 import `pipeline.shadow` / `pipeline.compose`；失败抛出（调用方降级）。

    为什么惰性：单文件部署/裁剪副本可能没有 `pipeline/` 包 —— 那时 `next` 仍要
    能跑，本模块 import 也必须成功。两模块都是纯只读的（P1-B/P5-F 边界）。
    """
    global _shadow_mod, _compose_mod
    if _shadow_mod is None or _compose_mod is None:
        if str(_OPS_DIR) not in sys.path:
            sys.path.insert(0, str(_OPS_DIR))
        from pipeline import compose as compose_mod  # noqa: PLC0415 - 惰性：裁剪部署无 pipeline 也要能 import 本模块
        from pipeline import shadow as shadow_mod  # noqa: PLC0415

        _shadow_mod, _compose_mod = shadow_mod, compose_mod
    return _shadow_mod, _compose_mod


# ---------------------------------------------------------------------------
# 开关解析（纯函数，无副作用）
# ---------------------------------------------------------------------------
def _raw_mode() -> str:
    return (os.environ.get(V2_ENV) or "").strip().lower()


def mode_name() -> str:
    """归一后的开关值：``shadow`` / ``next`` / ``prompt`` / ``off``。

    **非法值回退 ``shadow``（fail-safe）**：开关解析失败只许改变 v2 分支，
    不许改变 `next` 的旧路径/rc —— 与 V2-WIRING-PLAN §2 的 fail-safe 一致。
    """
    raw = _raw_mode()
    if not raw:
        return DEFAULT_MODE
    if raw in OUTPUT_MODES or raw in FUTURE_MODES or raw == OFF_MODE:
        return raw
    return DEFAULT_MODE


def mode_warning() -> str:
    """开关的 stderr 告警文案；合法值返回空串（**打不打由调用方决定**）。"""
    raw = _raw_mode()
    if not raw or raw in OUTPUT_MODES or raw == OFF_MODE:
        return ""
    if raw in FUTURE_MODES:
        return (
            "[v2] OPS_V2=%s 属 W2 档，W1 暂不接线（当前只有 %s 会输出 v2 块）"
            % (raw, "/".join(OUTPUT_MODES))
        )
    return (
        "[v2] invalid OPS_V2=%r → 回退 %s（合法值：%s 或 %s）"
        % (raw, DEFAULT_MODE, "/".join(OUTPUT_MODES), OFF_MODE)
    )


# ---------------------------------------------------------------------------
# Blackboard 构建（唯一入口：pipeline.shadow.build_blackboard）
# ---------------------------------------------------------------------------
def build_blackboard(card):
    """按路径加载 `pipeline.shadow.build_blackboard(card)` 构建只读 Blackboard。

    :param card: 卡目录（str / Path；与 `loop.py -C` 同一个路径）。
    :return: 合法 ``Blackboard``；任何失败 → ``{"ok": False, "error": "<类型>: <信息>"}``
             （**不抛**：v2 影子块失败不许影响 `next`）。
    """
    try:
        shadow_mod, _ = _pipeline()
        return shadow_mod.build_blackboard(card)
    except Exception as exc:  # noqa: BLE001 - 影子构建失败只降级，不许影响 next
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}


# ---------------------------------------------------------------------------
# 摘要（compose.plan_next → JSON）
# ---------------------------------------------------------------------------
def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _rule_ids(rows) -> list[str]:
    """阻塞项 → ``rule_id`` 列表（dict / 对象两种形态都收；保持原顺序）。"""
    out: list[str] = []
    for row in rows or ():
        if isinstance(row, dict):
            rid = row.get("rule_id")
        else:
            rid = getattr(row, "rule_id", None)
        if rid:
            out.append(str(rid))
    return out


def _blocked_brief(rows, *, limit: int = 6, text_limit: int = 200) -> list[dict]:
    """阻塞项 → 短摘要（robot 消费只需要 rule_id / 满足方式 / 可重试）。

    截断是**有意的**：v2 块 ≤2KB 是硬预算，长文案留在 compose 的完整 JSON 里
    （需要全量时直接调 `pipeline.compose.plan_next`，不在 `next` 里塞正文）。
    """
    out: list[dict] = []
    for row in list(rows or ())[:limit]:
        if isinstance(row, dict):
            data = row
        else:
            data = {
                "rule_id": getattr(row, "rule_id", ""),
                "how_to_satisfy": getattr(row, "how_to_satisfy", ""),
                "retryable": getattr(row, "retryable", True),
            }
        out.append(
            {
                "rule_id": str(data.get("rule_id") or ""),
                "how_to_satisfy": str(data.get("how_to_satisfy") or "")[:text_limit],
                "retryable": bool(data.get("retryable", True)),
            }
        )
    return out


def _summarize(result, t0: float) -> dict:
    """``ComposeResult`` → v2 块（JSON 安全；不嵌 prompt 正文）。"""
    data = result.to_json() if hasattr(result, "to_json") else {}
    sig = data.get("signature") or {}
    decision = data.get("decision") or {}
    execution = data.get("execution") or {}
    prompt = data.get("prompt") or {}
    return {
        "ok": True,
        "schema": SCHEMA,
        # 11 个布尔，原样透传 decision.signature（不二次解释）
        "signature": {str(k): bool(v) for k, v in sorted(sig.items())},
        "decision": {
            "task_type": str(decision.get("task_type") or ""),
            "actionable": bool(decision.get("actionable")),
            "blocked": _blocked_brief(decision.get("blocked")),
        },
        "execution": {
            "kind": str(execution.get("kind") or ""),
            "executable": bool(execution.get("executable")),
            "gate": str(execution.get("gate") or ""),
            "blocked": _rule_ids(execution.get("blocked")),
        },
        "prompt": {
            "key": str(prompt.get("key") or ""),
            "available": bool(prompt.get("available")),
            "lines": int(prompt.get("lines") or 0),
            "chars": int(prompt.get("chars") or 0),
            "sha256": str(prompt.get("sha256") or ""),
        },
        # 汇总阻塞 rule_id（decision → execution → compose，ComposeResult 的顺序）
        "blocked": _rule_ids(data.get("blocked")),
        "notes": [str(x) for x in (data.get("notes") or ())][:8],
        "render_ms": _ms(t0),
    }


def shadow_next(card) -> dict:
    """`compose.plan_next(bb)` 的 JSON 摘要（**纯只读、不抛、不 print**）。

    :return: 成功 ``{"ok": True, "schema": 1, "signature": {...}, "decision": {...},
             "execution": {...}, "prompt": {...}, "blocked": [...], "notes": [...],
             "render_ms": <float>}``；失败 ``{"ok": False, "error": "<类型>: <信息>"}``。
    """
    t0 = time.perf_counter()
    try:
        bb = build_blackboard(card)
        if isinstance(bb, dict) and bb.get("ok") is False:
            return {"ok": False, "error": str(bb.get("error") or "build_blackboard failed")}
        _, compose_mod = _pipeline()
        return _summarize(compose_mod.plan_next(bb), t0)
    except Exception as exc:  # noqa: BLE001 - 任何异常都降级成 error dict，不抛
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}


# ---------------------------------------------------------------------------
# 调用方入口：开关 + 降级 + 告警文案（loop_views 只负责塞进 JSON）
# ---------------------------------------------------------------------------
def next_block(card):
    """`next --json` 的 ``v2`` 键 → ``(block | None, warning)``。

    :return: ``(None, "")`` = 不输出（off）；``(None, 告警)`` = 未接线档（prompt）；
             ``(dict, 告警)`` = 输出块（非法值告警，块已回退 shadow）。
    """
    raw = _raw_mode()
    warn = mode_warning()
    if raw == OFF_MODE:
        return None, ""
    if raw in FUTURE_MODES:
        return None, warn
    block = shadow_next(card)
    if not isinstance(block, dict):
        return (
            {"ok": False, "error": "shadow_next 返回非 dict：%s" % type(block).__name__},
            warn,
        )
    block["mode"] = raw if raw in OUTPUT_MODES else DEFAULT_MODE
    return block, warn
