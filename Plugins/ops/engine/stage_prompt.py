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
"""

from __future__ import annotations

import json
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

    args_json = json.dumps(tool_args or {}, ensure_ascii=False)

    return {
        "task_id": card.name,
        "card": str(card),
        "stage": stage,
        "n_pending": _dash(n_pending, "{}"),
        "n_refuted": _dash(plan.get("n_refuted"), "{}"),
        "best_tag": best_tag,
        "best_ms": best_ms,
        "shape": "pub-2048",
        "gap": _dash(route.get("gap"), "{}"),
        "achieve_ratio": _dash(route.get("ratio"), "{}"),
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
    """渲染当前 stage 的模板块。模板缺失时返回空串（调用方自行决定是否打印）。"""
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
    return "\n".join(lines)
