#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提示词模板化的**逐字节**守卫（重构 prompt 拼装时必须先过这里）。

## 为什么要快照

`Plugins/ops/instrument/prompts/` 里的模板产出的是**喂给被测 agent 的提示词**。
把「手写 append 墙」换成「模板 + 占位符」时，最大的风险不是崩溃，而是**悄悄
少一个空格、少一个空行、少一个全角标点** —— 那等于偷偷改了 benchmark，而所有
单元测试照旧绿。

所以这里做的是笨办法，也是唯一的办法：

  1. 用一批**固定的输入**（覆盖每个条件分支）把生产函数各跑一遍；
  2. 把结果存成 `tests/fixtures/prompt_snapshots/<case>.txt`；
  3. 以后每次跑测试都逐字节比。

重构前生成快照 → 重构后必须 100% 相同。**一个字节都不许动**。

## 怎么更新快照

只有两种情形可以重新生成：**故意改文案**（那要单独一个 commit，并在
`PROMPT-INVENTORY.md` 里登记「文案变更」），或者新增用例。

    OPS_PROMPT_SNAPSHOT=regen python3 -m pytest Plugins/ops/tests/test_prompt_templates.py -q

## 归一化

`toolbox.render` 会输出**绝对路径**（这是它的设计要求：臂里 cwd 不是仓库根）。
快照要能在别的机器/别的 clone 目录上比，所以把仓库根替换成 `<REPO>`、把
临时目录替换成 `<TMP>`。归一化只替换这两个**已知前缀**，不做任何模糊处理。
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
SNAPSHOTS = Path(__file__).resolve().parent / "fixtures" / "prompt_snapshots"
RENDER_PY = OPS / "instrument" / "render.py"

REGEN = os.environ.get("OPS_PROMPT_SNAPSHOT", "").lower() in ("regen", "1", "yes")


def _load(path, name):
    """按路径加载模块（同 `test_toolbox_paths.py::_load`，避免同名互相覆盖）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _render_mod():
    """严格渲染器（**按路径加载**：见 `render.py` 顶部那段「为什么不能 import」）。"""
    return _load(RENDER_PY, "_ops_prompt_render")


def _norm(text):
    out = text.replace(str(REPO), "<REPO>")
    out = out.replace(str(Path(os.environ.get("TMPDIR", "/tmp"))), "<TMP>")
    return out


# ─────────────────────────────────────────────────────────────── 用例构造
def _case_toolbox_detail():
    return _load(ENGINE / "toolbox.py", "_t_snap_toolbox").detail()


def _case_toolbox_render(stage):
    tb = _load(ENGINE / "toolbox.py", "_t_snap_toolbox_r")
    return tb.render("/tmp/snapshot-card", stage)


def _write_evidence(root: Path, rows):
    d = root / "results"
    d.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (d / "tool_evidence.jsonl").write_text(body, encoding="utf-8")


def _case_evidence(rows, max_chars=None):
    te = _load(ENGINE / "tool_evidence.py", "_t_snap_evidence")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        if rows is not None:
            _write_evidence(root, rows)
        kw = {} if max_chars is None else {"max_chars": max_chars}
        return te.format_evidence(root, **kw).replace(str(root), "<TMP>")


def _row(tool, text, ts="12:00:00", **kw):
    d = {"tool": tool, "text": text, "ts": "2026-12-04T" + ts}
    d.update(kw)
    return d


def _analysis_tools():
    return _load(ENGINE / "tool_evidence.py", "_t_snap_evidence_tools").ANALYSIS_TOOLS


def _case_task(kind, cand=None, variant="impl-b", champion="impl-a"):
    ts = _load(ENGINE / "task_split.py", "_t_snap_task")
    return ts._body(kind, cand, variant, champion)


#: 用例 id → 构造函数。**改动这里的输入 = 改快照的语义**，加用例才算安全。
CASES = {
    "toolbox_detail": lambda: _case_toolbox_detail(),
    "toolbox_render_no_candidate": lambda: _case_toolbox_render("no_candidate"),
    "toolbox_render_has_candidate": lambda: _case_toolbox_render("has_candidate"),
    "toolbox_render_has_champion": lambda: _case_toolbox_render("has_champion"),
    "evidence_empty": lambda: _case_evidence(None),
    "evidence_single": lambda: _case_evidence(
        [_row("isa_probe", "vgpr=96 sgpr=40  lds=0  (bandwidth-bound)")]),
    "evidence_mixed": lambda: _case_evidence([
        _row("isa_probe", "vgpr=96", ts="10:00:01", card="op-x"),
        _row("kernel_trace", "✗ rocprofv2 不在 PATH", ts="10:00:02"),
        _row("pmc_counters", "TCC_HIT 89%  TCC_MISS 11%", ts="10:00:03"),
        _row("engine_status", "（非分析类工具，应被过滤）", ts="10:00:04"),
        _row("att_trace", "  多行\n\t空白   被压成单空格  ", ts="10:00:05"),
    ]),
    "evidence_long_text_truncated": lambda: _case_evidence(
        [_row("kernel_trace", "L" * 400)], max_chars=10_000),
    # 每个工具只取最新一条（7 个分析类工具），靠长正文把总长顶过 max_chars
    "evidence_total_truncated": lambda: _case_evidence(
        [_row(t, "%s 的正文第 %d 行" % (t, i))
         for i, t in enumerate(sorted(_analysis_tools()))], max_chars=120),
    "task_register": lambda: _case_task("register"),
    "task_implement": lambda: _case_task(
        "implement", {"id": "impl-b", "means": "把 rmsnorm 融合进 add"}),
    "task_implement_fallback_means": lambda: _case_task(
        "implement", {"id": "impl-b"}),
    "task_tune": lambda: _case_task("tune"),
    "task_ablate": lambda: _case_task("ablate", None),
}


# ───────────────────────────────────────────────────────────────── 用例
@pytest.mark.parametrize("case", sorted(CASES))
def test_snapshot(case):
    """渲染结果必须与快照**逐字节**一致。"""
    got = _norm(CASES[case]()) + "\n"      # 文件尾保留一个换行，git diff 才好看
    path = SNAPSHOTS / ("%s.txt" % case)
    if REGEN:
        SNAPSHOTS.mkdir(parents=True, exist_ok=True)
        path.write_text(got, encoding="utf-8", newline="\n")
        pytest.skip("已重新生成快照 %s" % path.name)
    assert path.is_file(), (
        "缺快照 %s；生成：OPS_PROMPT_SNAPSHOT=regen python3 -m pytest %s -q"
        % (path, Path(__file__).name))
    want = path.read_text(encoding="utf-8")
    if got != want:
        import difflib
        diff = "\n".join(
            difflib.unified_diff(want.splitlines(), got.splitlines(),
                                 "快照", "现在", lineterm="", n=3))
        pytest.fail("%s 的输出变了（这是**对外提示词**，改动等于改 benchmark）：\n%s"
                    % (case, diff))


def test_no_orphan_snapshots():
    """快照文件与用例必须一一对应（删用例不删快照 = 假绿）。"""
    have = {p.stem for p in SNAPSHOTS.glob("*.txt")} if SNAPSHOTS.is_dir() else set()
    assert have == set(CASES), (
        "多出来的快照：%s；缺的快照：%s"
        % (sorted(have - set(CASES)), sorted(set(CASES) - have)))


def test_all_templates_dry_run():
    """每个已登记模板都能用「全真」上下文干跑，且不输出 None。"""
    tm = _render_mod()
    got = tm.render_all()
    assert set(got) == set(tm.CONTRACT)
    for name, text in got.items():
        assert text and "None" not in text, name


def test_check_passes():
    """`render.py --check` 必须零问题（语法 / 占位符 / 调用方双向对账）。"""
    tm = _render_mod()
    problems = tm.check(REPO)
    assert problems == [], "\n".join(problems)


def test_check_catches_missing_key():
    """缺键必须抛，**绝不静默变空串**（宽松渲染器的老毛病）。"""
    tm = _render_mod()
    for name in sorted(tm.CONTRACT):
        contract = tm.CONTRACT[name]
        ctx = tm._dummy(contract)
        key = contract.keys()[0]
        bad = dict(ctx)
        del bad[key]
        with pytest.raises(tm.TemplateError):
            tm.render(name, **bad)


def test_missing_template_raises():
    tm = _render_mod()
    with pytest.raises(tm.TemplateError):
        tm.render("no/such/template")


def test_syntax_errors_raise():
    """语法错、标签不闭合、行内条件、未登记标签、行尾空白 —— 全都要炸。"""
    tm = _render_mod()
    for bad in (
        "{{loop:xs}}\nno end\n",                # 循环没闭合
        "{{endif}}\n",                           # 多出来的闭合
        "前 {{if:a}}中{{endif}} 后\n",            # 行内条件：不支持
        "{{未知:tag}}\n",                        # 未登记的标签
        "行尾有空格   \n",                        # 行尾空白会进输出
    ):
        with pytest.raises(tm.TemplateError):
            tm._parse(bad, "t.txt")


def test_instrument_render_attribute_intact():
    """守卫：`instrument.render` 必须仍是**函数**（不能被同名子模块顶掉）。

    `engine/prompt.py` / `iterate.py` / `task_split.py` 等都写着
    `from instrument import render`。一旦有人 `import instrument.render`，
    包属性会被子模块覆盖，那些调用会拿到模块对象、调用即 TypeError，
    而且**只在特定 import 顺序下才炸**。这条用例把它钉死。
    """
    if str(OPS) not in sys.path:
        sys.path.insert(0, str(OPS))
    import instrument
    assert callable(instrument.render)
    assert not hasattr(instrument.render, "__path__")   # 不是模块


def test_snapshot_files_are_utf8_lf():
    """快照必须是 UTF-8 + LF：CRLF 会让「逐字节相同」在别人机器上假红。"""
    for p in sorted(SNAPSHOTS.glob("*.txt")):
        raw = p.read_bytes()
        assert b"\r" not in raw, "%s 里有 CR" % p.name
        raw.decode("utf-8")
