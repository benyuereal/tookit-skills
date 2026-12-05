# -*- coding: utf-8 -*-
"""P11/P12（2026-12-05）：沉淀门前移 + 工具台账。

## 两个实测缺陷

**① 沉淀门挂在 Stop 上，预算耗尽的轮次根本到不了 Stop**
attempt-56：wall_time=2400.0 / exit_code=-9 / status=no_progress。
`ops_stop_blocks=1`（那次拦的是性能门），沉淀检查一次都没跑，
收工时 `persist.detail.sediment = {"status":"no-op","wrote":[]}`。
但它确实写了 report.md（8089 字节）—— 那个时刻能拦。
修法：在 `ops_gate._sediment_gate` 里，写 report.md 时检查。

**② 判据太松，引擎自己的产物被当成 agent 沉淀**
初版认 `.json`，于是 attempt-56 的 `knowledge/strategy_memory.json`
（工具生成，19:29:40）让它直接放行 —— 门形同虚设。
修法：只认 `knowledge/sediment-*.md` 与 `kernels/COMPILE-FAQ.md`。

**③ 时间锚点不能用「N 小时前」**
初版用 6h 窗口，把 15:50 写的 COMPILE-FAQ.md 当成「本轮刚写的」。
修法：锚点取 attempt 的 CLAUDE.md / .mcp.json / tasks 的 mtime。

## 工具台账（ctx.tool_ledger）
旧 `_tool_gate` 只查「本轮调没调过 MCP」，识别不了「卡里已有数据」，
也拦不住「不想调」只能靠重试 marker。台账让两者都可判、可审计。
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

_ENG = Path(__file__).resolve().parents[1] / "engine"
_HOOK = Path(__file__).resolve().parents[1] / "hooks"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


CTX = _load("_ctx_p11", _ENG / "ctx.py")
GATE = _load("_gate_p11", _HOOK / "ops_gate.py")


def _card(tmp_path, *, dirs=("runs/loop", "knowledge", "kernels")):
    c = tmp_path / "card"
    for d in dirs:
        (c / d).mkdir(parents=True, exist_ok=True)
    (c / "candidates.yaml").write_text(
        "candidates:\n- id: a\n  direction: native-kernel-segment\n", encoding="utf-8")
    return c


def _attempt(tmp_path, card_rel="card"):
    a = tmp_path / "attempt"
    a.mkdir(parents=True, exist_ok=True)
    (a / "CLAUDE.md").write_text("# x\n", encoding="utf-8")
    return a


# ── 台账 ──────────────────────────────────────────────────────
def test_ledger_absent_is_not_fresh(tmp_path):
    c = _card(tmp_path)
    ok, why, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is False and "没有" in why


def test_ledger_same_iter_is_fresh(tmp_path):
    c = _card(tmp_path)
    (c / "runs/pmc").mkdir(parents=True)
    (c / "runs/pmc/x.csv").write_text("a", encoding="utf-8")
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/x.csv",
                        summary="8 kernels", why="只改 swizzle")
    ok, _, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is True


def test_ledger_next_iter_without_validity_is_stale(tmp_path):
    c = _card(tmp_path)
    (c / "runs/pmc").mkdir(parents=True)
    (c / "runs/pmc/x.csv").write_text("a", encoding="utf-8")
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/x.csv")
    ctx = CTX.load_ctx(c); ctx["iteration"] = 1; CTX.save_ctx(c, ctx)
    ok, why, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is False and "仅本轮有效" in why


def test_ledger_valid_until_extends(tmp_path):
    c = _card(tmp_path)
    (c / "runs/pmc").mkdir(parents=True)
    (c / "runs/pmc/x.csv").write_text("a", encoding="utf-8")
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/x.csv",
                        valid_until_iter=3)
    ctx = CTX.load_ctx(c); ctx["iteration"] = 2; CTX.save_ctx(c, ctx)
    ok, _, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is True


def test_ledger_direction_change_invalidates(tmp_path):
    """方向变了 ⇒ 时间分布不再成立，台账必须失效。"""
    c = _card(tmp_path)
    (c / "runs/pmc").mkdir(parents=True)
    (c / "runs/pmc/x.csv").write_text("a", encoding="utf-8")
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/x.csv",
                        valid_until_iter=9)
    (c / "candidates.yaml").write_text(
        "candidates:\n- id: a\n  direction: lds-read-form\n", encoding="utf-8")
    ok, why, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is False and "方向变了" in why


def test_ledger_missing_evidence_file_invalidates(tmp_path):
    c = _card(tmp_path)
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/gone.csv")
    ok, why, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is False and "没有这个文件" in why


def test_ledger_need_why_rejects_empty(tmp_path):
    c = _card(tmp_path)
    (c / "runs/pmc").mkdir(parents=True)
    (c / "runs/pmc/x.csv").write_text("a", encoding="utf-8")
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/x.csv", why="")
    ok, why, _ = CTX.tool_evidence_fresh(c, "kernel_trace", need_why=True)
    assert ok is False and "why" in why


# ── 沉淀门 ────────────────────────────────────────────────────
def _payload(attempt, card, body="# 报告\n0.78ms\n"):
    return {"tool_name": "Write",
            "tool_input": {"file_path": str(attempt / "report.md"), "content": body},
            "cwd": str(attempt)}


def test_sediment_gate_blocks_when_experiment_ran_but_no_sediment(tmp_path, monkeypatch):
    c = _card(tmp_path)
    a = _attempt(tmp_path)
    # attempt 结构：a/skill/Plugins/ops/skills/<card>
    cdir = a / "skill/Plugins/ops/skills" / c.name
    cdir.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copytree(c, cdir)
    # 实验记录（本轮）
    (cdir / "runs/loop/20261205.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(a)
    rc, why = GATE._sediment_gate(_payload(a, cdir))
    assert rc == GATE.BLOCK, why
    assert "sediment-" in why, "必须告诉它写哪个文件"


def test_sediment_gate_allows_with_sediment_file(tmp_path, monkeypatch):
    c = _card(tmp_path)
    a = _attempt(tmp_path)
    cdir = a / "skill/Plugins/ops/skills" / c.name
    cdir.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copytree(c, cdir)
    (cdir / "runs/loop/20261205.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(a)
    (cdir / "knowledge/sediment-20261205.md").write_text("## 机制\n", encoding="utf-8")
    rc, why = GATE._sediment_gate(_payload(a, cdir))
    assert rc == GATE.ALLOW, why


def test_sediment_gate_allows_when_report_says_none(tmp_path, monkeypatch):
    c = _card(tmp_path)
    a = _attempt(tmp_path)
    cdir = a / "skill/Plugins/ops/skills" / c.name
    cdir.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copytree(c, cdir)
    (cdir / "runs/loop/20261205.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(a)
    rc, why = GATE._sediment_gate(_payload(a, cdir, "# 报告\n本轮无新机制发现\n"))
    assert rc == GATE.ALLOW, why


def test_sediment_gate_ignores_engine_owned_json(tmp_path, monkeypatch):
    """`knowledge/strategy_memory.json` 是引擎写的，不算 agent 沉淀。"""
    c = _card(tmp_path)
    a = _attempt(tmp_path)
    cdir = a / "skill/Plugins/ops/skills" / c.name
    cdir.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copytree(c, cdir)
    (cdir / "runs/loop/20261205.jsonl").write_text("{}\n", encoding="utf-8")
    (cdir / "knowledge/strategy_memory.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(a)
    rc, _ = GATE._sediment_gate(_payload(a, cdir))
    assert rc == GATE.BLOCK, "引擎产物不该算沉淀"


def test_sediment_gate_ignores_non_report_writes(tmp_path, monkeypatch):
    a = _attempt(tmp_path)
    monkeypatch.chdir(a)
    rc, _ = GATE._sediment_gate({
        "tool_name": "Write",
        "tool_input": {"file_path": "/tmp/x.py", "content": "x"},
        "cwd": str(a)})
    assert rc == GATE.ALLOW
