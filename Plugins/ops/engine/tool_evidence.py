"""
工具证据读取（WB, 2026-12-03）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

#: 分析类工具（只有这些算"依据"；engine_status 之类不算瓶颈证据）
ANALYSIS_TOOLS = {
    "kernel_trace", "rocprof_trace", "pmc_counters", "att_trace",
    "isa_probe", "kernel_stack", "method_options",
}

#: 进报告的最大字符数
MAX_CHARS = 1400

#: 总长超限时的后缀。接在「按字符切片」后面，不是整段，故不放模板。
_TRUNC_NOTE = "\n…（证据已截断）"


def load(attempt_root: Path | str) -> List[dict]:
    """读 tool_evidence.jsonl，返回分析类记录（新的在后）。"""
    p = Path(attempt_root) / "results" / "tool_evidence.jsonl"
    if not p.exists():
        return []
    rows: List[dict] = []
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict):
                continue
            if str(r.get("tool") or "") not in ANALYSIS_TOOLS:
                continue
            if not str(r.get("text") or "").strip():
                continue
            rows.append(r)
    except OSError:
        return []
    return rows


def _render_module():
    """
    按路径加载 `instrument/render.py`（严格模板渲染器）。
    """
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "instrument" / "render.py"
    spec = importlib.util.spec_from_file_location("_ops_prompt_render", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                  # 缺文件/语法错 → 直接抛
    return mod


def format_evidence(attempt_root: Path | str, *, max_chars: int = MAX_CHARS) -> str:
    """
    格式化成 report 的 evidence 段。

        · 每个工具取**最新一条**
        · 失败结果（以 ✗ 开头）也带上，并标注——失败本身也是证据
        · 总长超限就截断，并注明
    """
    rows = load(attempt_root)
    if not rows:
        return ""

    latest: dict = {}
    for r in rows:
        latest[str(r["tool"])] = r          # 后写覆盖前写 = 取最新

    items = []
    for tool, r in latest.items():
        text = " ".join(str(r.get("text") or "").split())
        if len(text) > 320:
            text = text[:320] + "…"
        items.append({"tool": tool,
                      "mark": "（失败）" if text.startswith("✗") else "",
                      "ts": str(r.get("ts") or "")[-8:],
                      "text": text})

    body = _render_module().render("evidence/list", rows=items)
    if len(body) > max_chars:
        body = body[: max_chars - 20] + _TRUNC_NOTE
    return body
