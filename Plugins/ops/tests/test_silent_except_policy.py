"""静默宽异常回归护栏（P1-E）。

只做「不涨」护栏，不追求清零。三件事：

1. `Plugins/ops/engine/` 与 `scripts/` 里 **`except Exception: pass/continue`（无日志）**
   的处数不得超过审计文档冻结的基线（`p1e-silent-except-baseline` marker）；
2. 每一处静默 handler 必须带 `# noqa` 意图标记（"明知故犯"必须显式；
   新加宽异常要么写 stderr/`warnings.warn` 日志——不计入静默数，要么带 noqa 并更新审计文档）；
3. 审计文档必须存在、marker 完整且自洽（防被静默改大基线）。

新增异常处理时的正确姿势（详见 docs/design/SILENT-EXCEPT-AUDIT.md）：

- 能收窄就收窄（`OSError` / `ValueError` / `json.JSONDecodeError`…），别用 `Exception`；
- 真要宽异常吞掉：优先在 handler 里 `print(..., file=sys.stderr)` 或 `warnings.warn`；
- 确属 best-effort：在 except 行写 `# noqa: BLE001 — <为什么可忽略>`。
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs" / "design" / "SILENT-EXCEPT-AUDIT.md"
SCAN_DIRS = ("Plugins/ops/engine", "scripts")

#: 明确冻结的静默处数（2026-12-06，P1-E 审计基线）。改大必须评审并同步审计文档。
FROZEN_SILENT = 56

MARKER_RE = re.compile(r"<!--\s*p1e-silent-except-baseline:\s*(?P<body>[^>]*?)-->")
LOG_MARKERS = ("print(", "warnings.warn", "logging.", "logger.", "_log(")


@dataclass(frozen=True)
class Site:
    """一处 `except Exception: pass/continue`（无日志）。"""

    file: str
    line: int
    func: str
    handler_src: str
    except_text: str

    @property
    def has_noqa(self) -> bool:
        return "noqa" in self.except_text

    @property
    def where(self) -> str:
        return "%s:%d %s()" % (self.file, self.line, self.func)


def _parse_audit_marker() -> dict[str, int]:
    assert DOC.is_file(), (
        "审计文档缺失：%s。静默 except 的基线只认这份文档的 marker。" % DOC)
    text = DOC.read_text(encoding="utf-8")
    m = MARKER_RE.search(text)
    assert m is not None, (
        "审计文档里没有 `<!-- p1e-silent-except-baseline: ... -->` marker：%s" % DOC)
    kv: dict[str, int] = {}
    for part in m.group("body").split():
        if "=" not in part:
            continue
        key, _, val = part.partition("=")
        if key in ("silent", "audited", "fixed"):
            kv[key] = int(val)
    for key in ("silent", "audited", "fixed"):
        assert key in kv, "marker 缺 %s=：%s" % (key, m.group(0))
    return kv


def _enclosing_func(parents: dict, node: ast.AST) -> str:
    cur = node
    while cur in parents:
        cur = parents[cur]
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return cur.name
    return "<module>"


def _scan() -> tuple[list[Site], int]:
    """返回 (静默 handler 列表, 实际扫描文件数)。"""
    sites: list[Site] = []
    n_files = 0
    for rel_dir in SCAN_DIRS:
        root = REPO / rel_dir
        assert root.is_dir(), "扫描目录不存在：%s" % root
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                src = path.read_text(encoding="utf-8")
                tree = ast.parse(src)
            except (SyntaxError, UnicodeDecodeError):
                # scripts/templates/adapter.py 这类 `{{占位符}}` 模板不是合法 Python
                continue
            n_files += 1
            lines = src.splitlines()
            parents: dict[ast.AST, ast.AST] = {}
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    parents[child] = node
            rel = str(path.relative_to(REPO))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ExceptHandler):
                    continue
                if node.type is None:
                    continue
                if ast.unparse(node.type) != "Exception":
                    continue
                if len(node.body) != 1 or not isinstance(
                        node.body[0], (ast.Pass, ast.Continue)):
                    continue
                end = getattr(node, "end_lineno", node.lineno)
                sites.append(Site(
                    file=rel,
                    line=node.lineno,
                    func=_enclosing_func(parents, node),
                    handler_src="\n".join(lines[node.lineno - 1:end]),
                    except_text=lines[node.lineno - 1],
                ))
    return sites, n_files


def _file_counts(sites: list[Site]) -> str:
    counts: dict[str, int] = {}
    for s in sites:
        counts[s.file] = counts.get(s.file, 0) + 1
    return "\n".join("  %3d  %s" % (n, f) for f, n in sorted(counts.items()))


def test_scan_scope_is_sane() -> None:
    """扫描范围不能静默失效（目录改名/搬走时这里先红）。"""
    _, n_files = _scan()
    assert n_files >= 100, "只扫到 %d 个 .py，扫描范围疑似失效：%s" % (n_files, SCAN_DIRS)


def test_silent_except_count_does_not_increase() -> None:
    marker = _parse_audit_marker()
    sites, _ = _scan()
    assert len(sites) <= marker["silent"], (
        "静默 `except Exception: pass/continue` 从 %d 涨到 %d。\n"
        "新加的宽异常请：① 收窄异常类型；或 ② handler 里写 stderr/warnings 日志（不计入静默）；\n"
        "或 ③ 确属 best-effort 时在 except 行加 `# noqa: BLE001 — 理由` 并更新 %s。\n"
        "当前分布：\n%s" % (marker["silent"], len(sites), DOC, _file_counts(sites)))


def test_every_silent_except_has_intent_marker() -> None:
    sites, _ = _scan()
    offenders = [s for s in sites if not s.has_noqa]
    assert not offenders, (
        "以下宽异常吞没既无日志、也无 `# noqa` 意图标记（无声的明知故犯）：\n%s"
        % "\n".join("  %s  ->  %s" % (s.where, s.except_text.strip())
                    for s in offenders))


def test_no_silent_except_is_secretly_logged() -> None:
    """反例守护：静默集里不该出现日志（出现说明分类器口径漂了）。"""
    sites, _ = _scan()
    logged = [s for s in sites if any(m in s.handler_src for m in LOG_MARKERS)]
    assert not logged, (
        "这些 handler 已经写了日志，不该再算「静默」：\n%s"
        % "\n".join("  %s" % s.where for s in logged))


def test_audit_doc_marker_is_self_consistent() -> None:
    marker = _parse_audit_marker()
    assert marker["audited"] == marker["silent"] + marker["fixed"], (
        "审计文档 marker 不自洽：audited(%d) != silent(%d) + fixed(%d)"
        % (marker["audited"], marker["silent"], marker["fixed"]))
    assert marker["silent"] == FROZEN_SILENT, (
        "静默基线被改动（文档 marker silent=%d，测试冻结 %d）。\n"
        "调大基线必须走评审：先解释为什么新增的静默吞错是可接受的。"
        % (marker["silent"], FROZEN_SILENT))
