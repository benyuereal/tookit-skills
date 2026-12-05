# -*- coding: utf-8 -*-
"""动作/命令生成：工具注册表提示、instrument playbook、HIP 快速公路、必做动作。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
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
    """走 `instrument/prompts/commands.yaml` playbook 渲染命令。

    **为什么必须走 playbook**（2026-12-03 业主指出）：
    `cmd` 是给 agent 复制粘贴的，模板集中 `commands.yaml` 改一处全对；
    硬编码在 if/else 里既难读也会漂移（`judge.py:180` 已在用这套）。
    """
    import importlib.util as _ilu
    p = _OPS_DIR / "instrument" / "__init__.py"
    spec = _ilu.spec_from_file_location("_instrument_pb", str(p))
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.command(name, **ctx)


def _has_instrument_command(name) -> bool:
    """playbook 里有没有这条模板（没有就退回字面量，不抛异常）。"""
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
    """`knowledge/best_known.json` 里记录的当前最强变体名（没有就 None）。"""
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
    """A4 路线门用的**冻结口径**（`perf_targets.roofline_view`）。

    返回 view dict；模块不可用/抛错 → None（调用方按「不可判定」处理，
    **不回落**到 roofline.json 的旧字段 —— ADR-001）。
    """
    pt = _load("perf_targets")
    if pt is None:
        return None
    try:
        return pt.roofline_view(card)
    except Exception:                                    # noqa: BLE001
        return None


def _route_eval_hint(card, champ=None, cand=None) -> dict:
    """A4（2026-12-03）· **路线分流门** —— achieved/achievable 太低时必须先做路线评估。

    ## 为什么（真臂实测）

    `SKILL.md §5.1` 写着：「achieved/achievable < 0.90 且 gap > 1.2 → 先评估手写 HIP
    再 Triton」。但这只是**散文**，没有任何机器 gate。本卡实测 achieved 42%、
    gap 2.39（规则明确命中），agent 却全程在 Triton 里调 tile —— 而那正是
    `method_catalog §八` 记录的已知死路。

    ## 判据

    `ratio = perf_targets.roofline_view(card)["util"]`（= achieved/achievable，
    ADR-001 冻结口径）；`gap = view["gap"]`。**卡片在 roofline.json 声明了
    `gap`**（SKILL.md §5.1 的契约字段）且 `ratio < 0.90` 且 `gap > 1.2`
    → 需要路线评估。比值不再直读 roofline.json 的存量字段：那些值一漂移
    （54.73/102.49 那类）这道门就跟着误判（P1-D，2026-12-06）。

    ## 产出

    `{"needed": bool, "ratio":..., "gap":..., "reason":..., "cmd":...}`
    **不依赖** `implementations/registry.yaml`（该文件当前不存在），
    cmd 只给出「评估什么」的指引，结论由 agent 写进 candidates.yaml 的 `route_eval`。
    """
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


#: task_type → 该用哪些工具（**从 `tools/registry.py` 按 stage 生成**，2026-12-06 P0-B）。
#
# 历史（2026-12-03 真臂）：agent 36 次调用里 0 次用引擎工具，它想「逐 kernel 分解」
# 时自己写了 /tmp/probe.py —— 而我们有 kernel_trace。所以提示必须回答
# 「本步该用什么」，不是「有什么工具」。
#
# 以前这里是**手写**的 7 类 task_type × 12 条提示，与 toolbox TOOLS(17)、
# MCP 注册表(20) 三套名字对不上（attempt-59 的 MCP 调用数就是这么变 0 的）。
# 现在：历史 7 类的提示顺序保持原样（`registry.TASK_TOOL_OVERRIDES` 钉住），
# 其余 task_type 按 stage 从 registry 取（`registry.TASK_STAGE` →
# `registry.tools_for_stage`）—— stage 别名 analyze/profile/route/implement/
# verify/sediment 都可直接当 task_type 查，渲染同一份数据。
def _tool_registry():
    """按路径加载 `Plugins/ops/tools/registry.py`（单一真源；缺了返回 None）。"""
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
    """渲染「本步该用的工具」。空字符串 = 本步没有对应工具。

    `card` 给了就连「这条工具现在该怎么跑」一起印出来 —— 见 `_tool_cmd`。
    """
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
    """按 `toolbox.TOOLS` 渲染一条工具的**可复制命令**（绝对路径、{card} 已换）。

    取不到（toolbox 模块不在 / id 不存在 / 渲染失败）就返回 ""——
    宁可不给命令，也不给一条一跑就 FileNotFound 的假命令。
    """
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

    2026-12-05 attempt-46：整层 impl-hip-native 走 dense-8×/rocBLAS，7.1x 慢；
    而卡里早有 impl-hip-gemm1（P3/hip，PMC 靶 LDS 延迟）。语言晋升分支若仍派
    整层脚手架，agent 就会去写整层——这里统一优先分段。
    """
    for _c in (_load_candidates(card) or []):
        _cid = str(_c.get("id") or _c.get("variant") or "")
        _cl = str(_c.get("language") or "").strip().lower()
        if (_cid in ("impl-hip-gemm1", "impl-hip-gemm2")
                and str(_c.get("status") or "pending") == "pending"
                and _cl == "hip"):
            return _cid
    return ""

def _remeasure_actions(card, recs) -> list:
    """账本里**可疑 INCONCLUSIVE** → `{"kind":"remeasure"...}` 动作（最多 3 条）。

    只看每个 tag 的**最后一条**记录：最后一条仍是 `INCONCLUSIVE` 且 |Δ|≥1% →
    说明它还没被重测干净；若之后已有 ACCEPTED/REJECTED 结论，就不再要求。
    """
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
