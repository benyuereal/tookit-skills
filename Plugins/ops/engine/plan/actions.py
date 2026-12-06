# -*- coding: utf-8 -*-
"""
动作/命令生成：工具注册表提示、instrument playbook、HIP 快速公路、必做动作。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from plan.common import (_ENGINE_DIR,
    _OPS_DIR,
    _REPO,
    _load,
    _load_candidates,
    _q)



def _instrument_command(name, /, **ctx):
    import importlib.util as _ilu
    p = _OPS_DIR / "instrument" / "__init__.py"
    spec = _ilu.spec_from_file_location("_instrument_pb", str(p))
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.command(name, **ctx)


def _has_instrument_command(name) -> bool:
    try:
        import importlib.util as _ilu
        p = _OPS_DIR / "instrument" / "__init__.py"
        spec = _ilu.spec_from_file_location("_instrument_pb2", str(p))
        m = _ilu.module_from_spec(spec)
        spec.loader.exec_module(m)
        return name in (m._commands() or {})
    except Exception:                              # noqa: BLE001
        return False


def _known_best_variant(card) -> str | None:
    try:
        d = json.loads((card / "knowledge" / "best_known.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    best = (d or {}).get("best") or {}
    for v in best.values():
        if isinstance(v, dict) and v.get("variant"):
            return str(v["variant"])
    return None


def _route_perf_view(card):
    pt = _load("perf_targets")
    if pt is None:
        return None
    try:
        return pt.roofline_view(card)
    except Exception:                                    # noqa: BLE001
        return None


def _route_eval_hint(card, champ=None, cand=None) -> dict:
    # ★ 死锁2 修复（2026-12-03）：**已评估过就放行**。
    # 原来 cmd 让 agent「评估完把结论写进 candidates.yaml 的 route_eval 再 next」，
    # 但这个函数**从不读 route_eval** → agent 写了也没用 → 死循环。
    try:
        _c = (_load("card").load_candidates(Path(str(card)))
              if _load("card") is not None else {})
        _rev = (_c or {}).get("route_eval")
        if _rev:                       # dict 或 str 都认（非空即视为"评估过"）
            return {"needed": False, "route_eval": _rev,
                    "reason": "route_eval 已存在（已做过路线评估）"}
    except (OSError, ValueError, AttributeError):
        pass

    # ★ 口径单源（P1-D，2026-12-06）：ratio/gap 只认 `roofline_view`。
    #   旧实现直读 roofline.json 的 achieved_tf/achievable_tf/gap 三字段 ——
    #   那正是「同一张卡三个分母」的旧口径；ADR-001 后一律走唯一入口。
    view = _route_perf_view(card)
    if not isinstance(view, dict):
        return {"needed": False,
                "reason": "perf_targets.roofline_view 不可用（不拿旧字段兜底）"}
    ratio, gapf = view.get("util"), view.get("gap")
    if ratio is None or gapf is None:
        return {"needed": False, "ratio": ratio, "gap": gapf,
                "reason": "achieved/achievable 不可得（roofline_view=unknown，不猜）"}
    # 触发条件沿用**卡片契约**：A4 规则要求卡片在 roofline.json 里声明 `gap`
    # （SKILL.md §5.1）。没声明 = 该卡没有这条规则，不触发 —— 与迁移前一致
    # （迁移前还直读 achieved/achievable 相除；现在数值全部来自 view）。
    try:
        _d = json.loads((card / "roofline.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _d = {}
    _declared_gap = _d.get("gap") if isinstance(_d, dict) else None
    if _declared_gap is None:
        return {"needed": False, "ratio": ratio, "gap": gapf,
                "source": "perf_targets.roofline_view（卡未声明 gap，A4 不触发）"}
    if ratio >= 0.90 or gapf <= 1.2:
        return {"needed": False, "ratio": ratio, "gap": gapf,
                "source": "perf_targets.roofline_view"}
    _lim = "-"
    if isinstance(_d, dict) and isinstance(_d.get("pmc_crosscheck"), dict):
        _lim = str(_d["pmc_crosscheck"].get("likely_limiter") or "-")
    return {
        "needed": True, "ratio": round(float(ratio), 4), "gap": gapf,
        "binding": view.get("binding"), "limiter": _lim,
        "source": "perf_targets.roofline_view",
        "reason": ("achieved/achievable=%.2f（<0.90）且 gap=%.2f（>1.2）—— "
                "按路线分流规则，**先评估换库/换后端/手写 HIP**，再考虑 Triton 内调参"
                % (ratio, gapf)),
        # **cmd 必须可执行**（2026-12-03 状态扭转审计：原来这里是纯注释，
        # 复制粘贴执行 = 什么都没干）。
        # 正解：跑 innovate.py 列出「P0–P3 全失效后」的候选（含换库/换后端方向），
        # 它自带 gate 且会读 roofline 的 binding/gaps。
        "cmd": _instrument_command(
            "innovate",
            innovate=_REPO / "scripts" / "innovate.py",
            card=card) if _has_instrument_command("innovate")
        else ("python3 -I %s --card %s"
              % (_q(_REPO / "scripts" / "innovate.py"), _q(card))),
    }


# : task_type → 该用哪些工具（**从 `tools/registry.py` 按 stage 生成**，2026-12-06 P0-B）。
#
# 时自己写了 /tmp/probe.py —— 而我们有 kernel_trace。所以提示必须回答
#
# 其余 task_type 按 stage 从 registry 取（`registry.TASK_STAGE` →
def _tool_registry():
    try:
        import importlib.util as _ilu
        p = _OPS_DIR / "tools" / "registry.py"
        if not p.is_file():
            return None
        key = "_ops_tool_registry_ns"
        m = sys.modules.get(key)
        if m is None:
            spec = _ilu.spec_from_file_location(key, str(p))
            m = _ilu.module_from_spec(spec)
            sys.modules[key] = m
            spec.loader.exec_module(m)
        return m
    except Exception:                                    # noqa: BLE001
        return None


_REGISTRY = _tool_registry()

#: task_type → [(工具 id, 为什么)]。**只从 registry 取，不许再手写第二份**。
_TOOLS_OF_TASK = {}
if _REGISTRY is not None:
    for _tt in dict.fromkeys(tuple(_REGISTRY.TASK_STAGE)
                             + tuple(_REGISTRY.TASK_TOOL_OVERRIDES)):
        _items = _REGISTRY.task_tools(_tt)
        if _items:
            _TOOLS_OF_TASK[_tt] = list(_items)


def _tools_hint(task_type: str, card=None) -> str:
    items = _TOOLS_OF_TASK.get(str(task_type or ""))
    if not items:
        return ""
    lines = ["", "可用工具（**这一步该用，别自己写脚本**）："]
    for tid, why in items:
        lines.append("  · %-18s %s" % (tid, why))
    # ★ 2026-12-05 修：原来只印「用法：`loop.py toolbox --show <id>`」，而
    #   **那条命令当时跑不通**（loop.py toolbox 没有 --show，rc=2）。CLAUDE.md
    #   第 3 条规矩是「命令逐字抄 status 给的」—— 抄了就必挂。现在 --show 已补，
    #   但只给「去哪看」不如直接给**能跑的完整命令**：agent 的下一步是执行，
    #   不是再查一次文档。
    hint = ""
    cmd = _tool_cmd(items[0][0], card) if card is not None else ""
    if cmd:
        hint = "；本条的完整命令：`%s`" % cmd
    _n_all = len(_REGISTRY.SPECS) if _REGISTRY is not None else len(_TOOLS_OF_TASK)
    lines.append("  （全部 %d 个：`loop.py toolbox --all`；"
                 "这条工具的说明：`loop.py toolbox --show %s`%s）"
                 % (_n_all, items[0][0], hint))
    return "\n".join(lines)


def _tool_cmd(tool_id: str, card) -> str:
    try:
        import importlib.util as _ilu
        p = _ENGINE_DIR / "toolbox.py"
        if not p.is_file():
            return ""
        key = "_ops_toolbox_for_hint"
        m = sys.modules.get(key)
        if m is None:
            spec = _ilu.spec_from_file_location(key, str(p))
            m = _ilu.module_from_spec(spec)
            sys.modules[key] = m
            spec.loader.exec_module(m)
        t = m.by_id(tool_id)
        if t is None:
            return ""
        return str(m.render_command(t, card, m.repo_root()) or "")
    except Exception:                                    # noqa: BLE001
        return ""


def _pending_segment_tag(card):
    """已登记的 pending 分段 HIP 候选（impl-hip-gemm1/2）→ id；没有则空串。

    FIX18：**refuted 判死的候选不算**。本函数原来直接读原始 `candidates`，
    于是 `next` 会点名一条 `run` 一定会拒的 tag（attempt-69：next 点名的
    候选已被 refuted 判死）。判据复用 FIX12 的 `plan/refuted.py`
    （其内部只调 loop.py 的 `refuted_verdicts`/`direction_refuted_index`）。
    """
    _doc = None
    try:
        _doc = _load("card").load_candidates(Path(str(card))) or {}
    except Exception:                                    # noqa: BLE001
        _doc = None
    if not isinstance(_doc, dict):
        _doc = {"candidates": _load_candidates(card) or []}
    _all = [c for c in (_doc.get("candidates") or []) if isinstance(c, dict)]
    _dead = set()
    try:
        from plan.refuted import refuted_ids as _refuted_ids
        _dead = _refuted_ids(_doc, _all)
    except Exception:                                    # noqa: BLE001
        _dead = set()
    for _c in _all:
        _cid = str(_c.get("id") or _c.get("variant") or "")
        _cl = str(_c.get("language") or "").strip().lower()
        if (_cid in ("impl-hip-gemm1", "impl-hip-gemm2")
                and str(_c.get("status") or "pending") == "pending"
                and _cl == "hip"
                and _cid not in _dead):
            return _cid
    return ""

def _remeasure_actions(card, recs) -> list:
    last = {}
    for r in recs or []:
        if not isinstance(r, dict):
            continue
        tag = str(r.get("tag") or "").strip()
        if not tag:
            continue
        last[tag] = r
    out = []
    for tag, r in last.items():
        if str(r.get("decision") or "") != "INCONCLUSIVE":
            continue
        try:
            delta = float(r.get("delta_pct"))
        except (TypeError, ValueError):
            continue
        if abs(delta) < 1.0:
            continue
        iters = r.get("iters")
        try:
            rounds = int(iters) * 2 if iters else 100
        except (TypeError, ValueError):
            rounds = 100
        out.append({"kind": "remeasure", "tag": tag, "rounds": rounds,
                    "why": ("实测 Δ%+.2f%%（|Δ|≥1%%）但判 INCONCLUSIVE："
                            "噪声内可疑收益，必须加采样重测后再下结论"
                            % delta)})
    out.sort(key=lambda a: 0)
    return out[:3]
