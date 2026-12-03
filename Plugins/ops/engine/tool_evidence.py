"""工具证据读取（WB, 2026-12-03）

背景：`report.md` 由 `loop.py run` 生成，agent 没有 Write 事件，所以
「调了工具但证据进不了报告」。解决路径：
  1. `scripts/mcp_toolbox_server.py::_run` 每次执行都把输出追加到
     `<进程 cwd>/results/tool_evidence.jsonl`（已实现）
  2. 本模块把它格式化成 report 的「## 依据（工具输出）」段
  3. `write_report` 里优先用这里的内容填 `{{evidence}}`

只用标准库，任何异常都返回空串（fail-open，绝不阻断交付）。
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


def format_evidence(attempt_root: Path | str, *, max_chars: int = MAX_CHARS) -> str:
    """格式化成 report 的 evidence 段。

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

    lines = []
    for tool, r in latest.items():
        text = " ".join(str(r.get("text") or "").split())
        if len(text) > 320:
            text = text[:320] + "…"
        ts = str(r.get("ts") or "")[-8:]
        mark = "（失败）" if text.startswith("✗") else ""
        lines.append("- `%s`%s %s：%s" % (tool, mark, ts, text))

    body = "\n".join(lines)
    if len(body) > max_chars:
        body = body[: max_chars - 20] + "\n…（证据已截断）"
    return body


def has_evidence(attempt_root: Path | str) -> bool:
    return bool(load(attempt_root))
