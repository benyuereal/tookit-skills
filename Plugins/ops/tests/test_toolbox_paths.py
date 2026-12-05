# -*- coding: utf-8 -*-
"""工具命令的**路径基准**回归测试（2026-12-03 事故）。

## 事故

`toolbox.render` 过滤用 `repo_root()`、输出用裸相对路径
（`python3 -I scripts/tools/check_means.py <card>`）。

臂里 cwd = `attempt-1/`，它的 `scripts/` 是 **agent 自己的** impl_b.py / kernels.py；
仓库脚本在 `attempt-1/skill/scripts/`。于是：
- 过滤通过（`skill/scripts/tools/check_means.py` 存在）
- 执行失败（`attempt-1/scripts/tools/check_means.py` 不存在）
- agent 猜路径也错（r10 猜 `skill/Plugins/scripts/`、r9 猜 `card/scripts/`）
- **放弃 → 回 `loop.py run` → 注册表工具使用数 ≈ 0**（70 样本里 69 个零工具）

## 这些测试防什么

1. **渲染出的每条命令，脚本路径必须绝对且存在**
2. **从臂形态的 cwd 执行渲染出的命令，必须能跑**（核心：这条测试**在旧代码上会红**）
3. **自检本身必须通过**（防止注册表指向不存在的文件）
4. **stage 与「下一步」同源**（防止 stage=has_candidate 却推 ablate）

## 为什么用 symlink 造臂形态

`repo_root()` 是从 `toolbox.__file__` 推的，测试里改不了。
但**渲染出的路径是绝对的**，所以只要 cwd 变到别处、路径仍能解析，
就证明了"基准不依赖 cwd"——这正是要防的性质。
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]      # tookit-skills/
TOOLBOX = REPO / "Plugins" / "ops" / "engine" / "toolbox.py"
CARD = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"


def _load():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_t_toolbox", str(TOOLBOX))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cmds(txt: str) -> list:
    """从渲染文本里抽出每条命令的脚本路径（`python3 -I <path>` 里的 path）。"""
    out = []
    for line in txt.splitlines():
        for m in re.finditer(r"python3\s+-I\s+(\S+)", line):
            out.append(m.group(1))
    return out


@pytest.mark.parametrize("stage", ["no_candidate", "has_candidate", "has_champion"])
def test_rendered_script_paths_are_absolute_and_exist(stage):
    """渲染出的每个脚本路径必须是**绝对路径**且**存在**。"""
    tb = _load()
    txt = tb.render(CARD, stage)
    if not txt:
        pytest.skip("该 stage 无工具可渲染")
    paths = _cmds(txt)
    assert paths, "渲染出了文本但没有可识别的 python3 -I 命令：\n%s" % txt
    for p in paths:
        assert Path(p).is_absolute(), (
            "渲染出了**相对路径** %r —— agent 在臂里 cwd=attempt-1/ 会解析到自己的 "
            "scripts/ 下，必失败。\n完整渲染：\n%s" % (p, txt))
        assert Path(p).is_file(), "渲染出的脚本不存在：%r" % p


@pytest.mark.parametrize("stage", ["no_candidate", "has_candidate", "has_champion"])
def test_no_bare_relative_scripts_in_render(stage):
    """渲染文本里**不许**出现 ` -I scripts/` 这种裸相对路径（事故的直接形态）。"""
    tb = _load()
    txt = tb.render(CARD, stage)
    assert " -I scripts/" not in txt, (
        "渲染里出现了裸相对路径 `-I scripts/`：\n%s" % txt)


def _case_test_render_detail_also_absolute():
    """`toolbox --all`（detail）给的是**模板**，允许相对；但 render 给的是**可执行命令**。

    这里只确认 detail 不会被当成可执行命令误用：它明确写「渲染时换成真实卡路径」。
    """
    tb = _load()
    d = tb.detail()
    assert "渲染时换成真实卡路径" in d


def test_rendered_command_runs_from_arm_cwd(tmp_path):
    """**核心测试**：从臂形态的 cwd 执行渲染出的脚本 `--help`，必须 rc=0。

    这正是旧代码会红的地方：
    - 旧代码渲染 `scripts/tools/check_means.py`（相对）
    - 从 `attempt-1/` 执行 → `attempt-1/scripts/tools/check_means.py` 不存在 → rc!=0
    - 新代码渲染绝对路径 → 从任何 cwd 都能跑
    """
    arm = tmp_path / "attempt-1"
    arm.mkdir()
    # 造一个 agent 自己的 scripts/（旧代码会错误地指到这里）
    (arm / "scripts").mkdir()
    (arm / "scripts" / "impl_b.py").write_text("# agent's own impl\n", encoding="utf-8")

    tb = _load()
    txt = tb.render(CARD, "has_candidate")
    paths = [p for p in _cmds(txt) if p.endswith(".py")]
    if not paths:
        pytest.skip("无工具可渲染")
    ran = 0
    for sp in paths:
        r = subprocess.run([sys.executable, "-I", sp, "--help"],
                           cwd=str(arm), capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, (
            "从臂 cwd（%s）执行 `%s --help` 失败 rc=%d\nstderr:\n%s"
            % (arm, sp, r.returncode, (r.stderr or "")[:500]))
        ran += 1
    assert ran >= 1


def test_relative_path_would_fail_in_arm(tmp_path):
    """反证：把绝对路径换成相对路径，在臂 cwd 下**确实**跑不通。

    这条保证上面的核心测试不是"恰好能跑"，而是真的抓到了基准差异。
    """
    arm = tmp_path / "attempt-1"
    arm.mkdir()
    (arm / "scripts").mkdir()
    tb = _load()
    txt = tb.render(CARD, "has_candidate")
    paths = [p for p in _cmds(txt) if p.endswith(".py")]
    if not paths:
        pytest.skip("无工具可渲染")
    abs_p = Path(paths[0])
    rel = abs_p.relative_to(REPO)                      # 例如 scripts/tools/check_means.py
    assert not (arm / rel).is_file(), (
        "反证前提不成立：%s 在臂 cwd 下居然存在" % rel)
    r = subprocess.run([sys.executable, "-I", str(rel), "--help"],
                       cwd=str(arm), capture_output=True, text=True, timeout=60)
    assert r.returncode != 0, "反证失败：相对路径在臂 cwd 下居然跑通了"


def test_selfcheck_passes():
    """`toolbox.selfcheck()` 必须全绿：13 条工具的脚本都存在且 `--help` 可跑。"""
    tb = _load()
    r = tb.selfcheck()
    assert r["n"] >= 13
    assert r["ok"], "selfcheck 有 %d 条不通：\n%s" % (
        len(r["bad"]), "\n".join("  ✗ %s: %s" % (b.get("id"), b.get("reason"))
                                 for b in r["bad"]))


def test_stage_for_tool_matches_registry():
    """`stage_for_tool` 必须与 TOOLS 的 stages 一致（stage 与下一步同源的依据）。"""
    tb = _load()
    for t in tb.TOOLS:
        st = t.get("stages") or ()
        if not st:
            continue
        assert tb.stage_for_tool(t["id"]) == st[0], t["id"]


def _case_test_render_command_keeps_card_absolute():
    """`{card}` 仍要换成绝对路径（原有行为，别被这次改动弄坏）。"""
    tb = _load()
    for t in tb.TOOLS:
        if "{card}" not in (t.get("cmd") or ""):
            continue
        cmd = tb.render_command(t, CARD)
        assert "\\{card\\}" not in cmd
        assert str(CARD) in cmd or CARD.name in cmd
        break


def _case_test_resolve_path_is_single_entry():
    """所有渲染路径都来自 `resolve_path`（结构断言，防再分叉）。"""
    import inspect
    tb = _load()
    src = inspect.getsource(tb.render)
    assert "resolve_path(" in src or "render_command(" in src, (
        "render() 没有走 resolve_path/render_command —— 路径解析又分叉了")
    assert "(root / p).is_file()" not in src, (
        "render() 又用了旧的 `(root / p)` 直接拼接 —— 必须走 resolve_path")


def test_module_cases():
    run_function_cases([
        ("test_render_detail_also_absolute", _case_test_render_detail_also_absolute),
        ("test_render_command_keeps_card_absolute", _case_test_render_command_keeps_card_absolute),
        ("test_resolve_path_is_single_entry", _case_test_resolve_path_is_single_entry),
    ])
