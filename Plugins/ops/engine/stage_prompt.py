"""stage 模板渲染（WB, 2026-12-03）

设计：每个 stage 一份模板（prompts/stages/<stage>.md），由引擎数据填充。
只有 <rules> 是静态文案，其余全部是当前局势的实测数字。

约束（业主定的验收）：
1. 同一张卡在 3 个 stage 渲染出的结果必须不同
2. context 里每个数字都能在 status / 账本 / roofline 找到出处
3. 整块 ≤ 60 行

用法（接入点：cmd_status 顶部）：
    from stage_prompt import render_stage_block
    print(render_stage_block(card, plan))

W2（2026-12-06，分支 wip/w2-prompt）：**逐字节兼容的 v2 附加段**。
默认（未设 ``OPS_V2=prompt``）输出与 v1 完全一致；只有显式 ``OPS_V2=prompt``
才在旧模板之后追加一段 ``pipeline.render.render_prompt`` 的渲染结果（≤100 行，
v2 的整轮 prompt）。构造链：``shadow.build_blackboard`` → ``compose.plan_next``
→ ``prompt``。缺文件 / 渲染异常一律**降级为旧输出**（不抛、不 print、不改 rc）。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

_PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts" / "stages"

# plan.action / task_type → 模板名
_STAGE_OF_ACTION = {
    "explore": "no_candidate",
    "card": "no_candidate",
    "design_space": "no_candidate",
    "implement": "has_candidate",
    "ab_test": "has_candidate",
    "isa": "has_candidate",
    "ablate": "has_champion",
    "claim": "has_champion",
    "promote": "has_champion",
    "stop": "stop",
}


def _dash(v: Any, fmt: str = "{}") -> str:
    if v is None or v == "":
        return "—"
    try:
        return fmt.format(v)
    except Exception:  # noqa: BLE001
        return str(v)


def _ms(v: Any) -> str:
    try:
        return "%.4f" % float(v)
    except (TypeError, ValueError):
        return "—"


def _num(x) -> bool:
    """真数字（排除 bool：`isinstance(True, int)` 是 True，会骗过数值判断）。"""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _load_yaml(p: Path) -> Dict[str, Any]:
    try:
        import yaml  # noqa: PLC0415
    except ImportError:
        return {}
    try:
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return d if isinstance(d, dict) else {}


_PERF_VIEW_KEY = "_stage_prompt_perf_targets"


def _gpu_window():
    """加载 engine/gpu_window.py（FIX10）；失败返回 None（不许让任务卡崩）。"""
    try:
        import importlib.util as _ilu
        key = "_ops_engine_gpu_window"
        m = sys.modules.get(key)
        if m is None:
            p = Path(__file__).resolve().parent / "gpu_window.py"
            if not p.is_file():
                return None
            spec = _ilu.spec_from_file_location(key, str(p))
            m = _ilu.module_from_spec(spec)
            sys.modules[key] = m
            spec.loader.exec_module(m)
        return m
    except Exception:                                    # noqa: BLE001
        return None


def _roofline_view(card: Path):
    """`perf_targets.roofline_view(card)` —— gap/可及率的**唯一口径**（ADR-001）。

    P1-D（2026-12-06）：status 的 stage 块原来从 `plan.detail.route_eval`
    拿 ratio/gap（那是 nextstep 自己挑 roofline.json 字段算的旧口径）。
    现在直接读冻结视图：同一屏的「可及率」必须和 brief/status 的
    「性能目标」行是**同一个数**。取不到 → None，由调用方写「—」，不猜。
    """
    try:
        import importlib.util as _ilu
        pt = sys.modules.get(_PERF_VIEW_KEY)
        if pt is None:
            p = Path(__file__).resolve().parent / "perf_targets.py"
            spec = _ilu.spec_from_file_location(_PERF_VIEW_KEY, str(p))
            pt = _ilu.module_from_spec(spec)
            sys.modules[_PERF_VIEW_KEY] = pt
            spec.loader.exec_module(pt)
        return pt.roofline_view(Path(card))
    except Exception:                                    # noqa: BLE001
        return None


def _ledger_n(card: Path) -> Optional[int]:
    n = 0
    hit = False
    for f in sorted((card / "runs" / "loop").glob("*.jsonl")):
        try:
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    n += 1
                    hit = True
        except OSError:
            continue
    return n if hit else None


def _dead_ends(cand: Dict[str, Any], plan: Dict[str, Any]) -> str:
    items = cand.get("dead_ends") or []
    if not items:
        items = cand.get("refuted") or []
    names = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            names.append(str(it.get("id") or it.get("tag") or it.get("reason") or "?"))
        elif isinstance(it, str):
            names.append(it)
    if not names:
        return "无"
    head = names[:3]
    more = "" if len(names) <= 3 else " 等 %d 条" % len(names)
    return "、".join(head) + more


def _stage_name(plan: Dict[str, Any], rec_n_pending: Optional[int]) -> str:
    act = str(plan.get("action") or plan.get("task_type") or "").strip()
    if act in _STAGE_OF_ACTION:
        return _STAGE_OF_ACTION[act]
    # 兜底：按候选数推
    if rec_n_pending is None:
        return "blocked"
    return "has_candidate" if rec_n_pending > 0 else "no_candidate"


def build_fields(
    card: Path,
    plan: Optional[Dict[str, Any]] = None,
    *,
    budget_left: Optional[int] = None,
    tool_id: str = "",
    tool_args: Optional[Dict[str, Any]] = None,
    verify: str = "",
) -> Dict[str, str]:
    """把所有占位符算成字符串。任何一项取不到都写「—」，绝不抛。"""
    plan = plan or {}
    detail = plan.get("detail") or {}
    route = detail.get("route_eval") or {}
    cand = _load_yaml(card / "candidates.yaml")
    bn = cand.get("bottleneck") or {}

    n_pending = plan.get("n_pending")
    stage = _stage_name(plan, n_pending if isinstance(n_pending, int) else None)

    best_tag = detail.get("tag") or "—"
    best_ms = _ms(detail.get("champion_ms"))
    binding = route.get("binding") or bn.get("bound") or "未判定"
    limiter = route.get("limiter") or "—"
    criterion = bn.get("derive_evidence") or "缺 derive"
    # ★ 2026-12-05 修：`shape` 曾写死成 `"pub-2048"`（那是 op-moe-layer-l1 的档名）。
    #   换到 flash-mla 就渲染出 `已知最好：hip-glm-maxn32 — ms（pub-2048 档）`——
    #   档名是**别的卡的**、ms 还是空的。档名必须从卡自己的数据里取。
    #
    # 取值顺序（第一个有的用）：
    #   ① `detail["champion_shape"]`（plan_next 的冠军分支会带）
    #   ② `champion_ms` 所在档（`detail["shape"]`）
    #   ③ 卡内 knowledge 的最强档（`best_known.json` 里带数值的最小档）
    #   ④ 卡的**第一个档位名**（shapes.yaml），都没有就写「—」
    # 绝不猜一个别的卡的档名。
    best_shape = (str(detail.get("champion_shape") or "")
                  or str(detail.get("shape") or ""))
    if not best_shape or best_ms == "—":
        # 同一个缺陷的另一半：档名和 ms **必须来自同一条记录**。
        # 原来档名写死、ms 只读 `detail["champion_ms"]`（只有 champion 分支才带），
        # 于是 ABLATING / has_champion 这些阶段渲染出「— ms」，而 `status` 的
        # 「已知最好」那行明明有数（它读的是 knowledge）。这里补上 knowledge 回退。
        try:
            import importlib.util as _ilu
            _ns_p = Path(__file__).resolve().parent / "nextstep.py"
            _cb = None
            if _ns_p.is_file():
                _key = "_ops_ns_for_shape"
                _m = sys.modules.get(_key)
                if _m is None:
                    _spec = _ilu.spec_from_file_location(_key, str(_ns_p))
                    _m = _ilu.module_from_spec(_spec)
                    sys.modules[_key] = _m
                    _spec.loader.exec_module(_m)
                _cb = _m.current_best_card(card)
            if isinstance(_cb, dict):
                best_shape = best_shape or str(_cb.get("shape") or "")
                if best_ms == "—" and _num(_cb.get("ms")):
                    best_ms = _ms(float(_cb["ms"]))
                    if best_tag == "—":
                        best_tag = str(_cb.get("variant") or "—")
        except Exception:                            # noqa: BLE001
            pass
    if not best_shape:
        try:
            _shapes = _load_yaml(card / "shapes.yaml") or {}
            _names = [k for k in _shapes if not str(k).startswith("_")]
            best_shape = str(_names[0]) if _names else ""
        except Exception:                            # noqa: BLE001
            best_shape = ""
    best_shape = best_shape or "—"

    # gap / 可及率：唯一口径 = roofline_view（P1-D）。route_eval 只作旧字段兜底
    # （迁移期间外部 plan 可能还是老结构；view 有数时永远以 view 为准）。
    _view = _roofline_view(card)
    _vgap = _view.get("gap") if isinstance(_view, dict) else None
    _vutil = _view.get("util") if isinstance(_view, dict) else None

    args_json = json.dumps(tool_args or {}, ensure_ascii=False)

    fields = {
        "task_id": card.name,
        "card": str(card),
        "stage": stage,
        "n_pending": _dash(n_pending, "{}"),
        "n_refuted": _dash(plan.get("n_refuted"), "{}"),
        "best_tag": best_tag,
        "best_ms": best_ms,
        "shape": best_shape,
        "gap": _dash(_vgap if _vgap is not None else route.get("gap"), "{}"),
        "achieve_ratio": _dash(
            _vutil if _vutil is not None else route.get("ratio"), "{}"),
        "bottleneck": "%s（limiter=%s）" % (binding, limiter),
        "criterion": str(criterion)[:60],
        "dead_ends": _dead_ends(cand, plan),
        "budget_left": _dash(budget_left, "{}"),
        "ledger_n": _dash(_ledger_n(card), "{}"),
        "tool_id": tool_id or "—",
        "tool_args_json": args_json,
        "cmd": str(plan.get("cmd") or "—"),
        "verify": verify or "见 status 的「下一步」",
        # 只有 blocked / stop 用得到
        "block_reason": str(plan.get("reason") or "—")[:100],
        "missing": "、".join(plan.get("blocked_by") or []) or "—",
        "delta_summary": "—",
        "receipt_n": "—",
        "open_items": "—",
    }
    # FIX10：GPU 窗口忙 → 任务卡里出现「等 GPU 窗口」。
    # 用**既有占位符**注入（verify / missing / block_reason），不新增模板占位符：
    # 没有窗口标记时输出与 v1 逐字节一致（char 快照/兼容性都不破）。
    _gw = _gpu_window()
    _note = ""
    if _gw is not None:
        try:
            _note = _gw.prompt_note(Path(card), plan) or ""
        except Exception:                                # noqa: BLE001
            _note = ""
    if _note:
        fields["verify"] = _note + " ｜ " + str(fields.get("verify") or "")
        fields["missing"] = _note + " ｜ " + str(fields.get("missing") or "—")
        fields["block_reason"] = _note + " ｜ " + str(fields.get("block_reason") or "—")
    return fields


# ---------------------------------------------------------------------------
# W2：v2 prompt 附加段（OPS_V2=prompt；默认 off ⇒ v1 输出逐字节不变）
# ---------------------------------------------------------------------------
#: 开关环境变量 / 灰度取值（只有显式 ``OPS_V2=prompt`` 才追加，其余一律旧输出）。
_V2_ENV = "OPS_V2"
_V2_MODE = "prompt"
#: v2 附加段行数上限（与 ``pipeline.compose.MAX_PROMPT_LINES`` 同源，见测试）。
_V2_MAX_LINES = 100
#: 附加段抬头（一行；让读的人知道这是 shadow 段、旧模板仍是主内容）。
_V2_HEADER = "## v2 prompt（shadow：OPS_V2=prompt；旧模板为主内容，异常自动降级）"


def _v2_enabled() -> bool:
    """只有 ``OPS_V2=prompt`` 才开启；env 读不到/取值非法一律视为未开启。"""
    try:
        return str(os.environ.get(_V2_ENV, "")).strip().lower() == _V2_MODE
    except Exception:                                    # noqa: BLE001
        return False


def _render_v2_segment(
    card: Path,
    plan: Optional[Dict[str, Any]] = None,
    *,
    max_lines: int = _V2_MAX_LINES,
) -> str:
    """v2 附加段：Blackboard → ``compose.plan_next`` → 整轮 prompt（≤max_lines 行）。

    **纯附加、失败即降级**：缺 ``pipeline/`` 包 / 缺 prompt 模板 / Blackboard 非法 /
    渲染异常，一律返回空串（调用方原样返回旧模板）。不抛、不 print、不写盘、不改 rc。
    行数上限取 ``compose.MAX_PROMPT_LINES``（render 预算同源，100 行），再与
    ``max_lines`` 取小；超限只截断附加段，绝不动旧模板。
    """
    try:
        # pipeline 包在 Plugins/ops/ 下（engine/ 的兄弟目录）；惰性 import：
        # 默认路径（OPS_V2 off）不碰 v2 栈，连 import 副作用都没有。
        ops_root = Path(__file__).resolve().parents[1]
        if str(ops_root) not in sys.path:
            sys.path.append(str(ops_root))
        from pipeline import compose as _compose          # noqa: PLC0415
        from pipeline import shadow as _shadow            # noqa: PLC0415

        bb = _shadow.build_blackboard(
            Path(card), plan=plan if isinstance(plan, dict) else None)
        result = _compose.plan_next(bb)
        prompt = getattr(result, "prompt", "")
        if not isinstance(prompt, str) or not prompt.strip():
            return ""
        try:
            limit = int(getattr(_compose, "MAX_PROMPT_LINES", max_lines))
        except (TypeError, ValueError):                   # pragma: no cover - 常量被改坏
            limit = int(max_lines)
        limit = min(limit, int(max_lines))
        segment = [_V2_HEADER] + prompt.splitlines()
        if limit > 0 and len(segment) > limit:
            segment = segment[: limit - 1] + ["…（v2 段超过 %d 行上限，已截断）" % limit]
        return "\n".join(segment)
    except Exception:                                    # noqa: BLE001
        # 降级纪律：异常/缺文件 → 旧输出（不抛、不 print、不改 rc）。
        return ""


def render_stage_block(
    card: Path,
    plan: Optional[Dict[str, Any]] = None,
    *,
    budget_left: Optional[int] = None,
    tool_id: str = "",
    tool_args: Optional[Dict[str, Any]] = None,
    verify: str = "",
    max_lines: int = 60,
) -> str:
    """渲染当前 stage 的模板块。模板缺失时返回空串（调用方自行决定是否打印）。

    默认（``OPS_V2`` 未设为 ``prompt``）返回值与 v1 **逐字节一致**；
    仅 ``OPS_V2=prompt`` 时在旧模板之后追加 v2 段（``\\n\\n`` 分隔，≤100 行），
    且 v2 段异常时静默降级为旧输出（不抛、不 print、不改 rc）。
    """
    fields = build_fields(
        Path(card), plan,
        budget_left=budget_left, tool_id=tool_id, tool_args=tool_args, verify=verify,
    )
    tpl_path = _PROMPT_DIR / ("%s.md" % fields["stage"])
    if not tpl_path.exists():
        return ""
    raw = tpl_path.read_text(encoding="utf-8")

    out = raw
    for k, v in fields.items():
        out = out.replace("{{%s}}" % k, v)
        # 模板里 role 段是被 f-string 生成的（单花括号），一并替换；
        # 只替换已知键名，避免误伤 JSON 里的字面花括号。
        out = out.replace("{%s}" % k, v)

    lines = out.splitlines()
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + ["…（已截断）"]
    block = "\n".join(lines)

    # 默认路径到此为止：与 v1 逐字节一致（不 import v2 栈、不读 env 之外任何东西）。
    if not _v2_enabled():
        return block
    # 显式 OPS_V2=prompt：旧模板之后追加 v2 段；段渲染失败 → 原样返回旧输出。
    segment = _render_v2_segment(Path(card), plan)
    return block + "\n\n" + segment if segment else block
