# -*- coding: utf-8 -*-
"""`engine/nextstep.py::task_definition_dir` 的题面定位用例。

## 为什么值得单测（2026-12-03 审计实锤）

`task_definition_dir` 原来只认两个位置：**卡根**、**cwd 根**。而 opbench
真臂的布局是：

    attempt-1/
    ├── tasks/moe-layer-l1-opt-nofeed/
    │   ├── definition.json      ← 题面在这
    │   └── workload.jsonl
    └── skill/Plugins/ops/skills/op-moe-layer-l1-opt-nofeed/   ← 卡在这

于是 `plan_next` 判「无题面」→ 给空 `cmd` + `need=["需要你提供题面"]`，
而题面其实就在旁边 `tasks/<题名>/` 下。**agent 被告知"需要你提供"，
但它自己能读到的东西被引擎说成不存在** —— 这是最坏的一种错：它会去问人
或者去 `find /`，浪费掉本来够用的预算。

## 这组用例防什么回归

1. 卡根 / cwd 根的老行为不能被新扫描顺序挤掉（①② 优先）；
2. **新增的 `tasks/*/` 扫描必须真的生效**（核心，第 3 条）；
3. 多个 `tasks/*/` 命中时不能瞎选：名字对得上卡的优先，否则 mtime 最新；
4. 只找到一个题面文件（有 definition 没 workload）要保留现有语义，不许
   因为"不完整"就返回 None；
5. 祖先扫描**有硬上限**，且不许扫进 `.artifacts` / `runs` 这类噪声目录；
6. **`tasks/<x>/` 只有 `workload.jsonl` 没有 `definition.json` 时不算题面**
   （真臂的 `TASK_INPUT_FILES` 白名单就是这样，见最后一条用例）。
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
NS_PATH = REPO / "Plugins/ops/engine/nextstep.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ns_tdir_test", str(NS_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ns_tdir_test"] = mod
    spec.loader.exec_module(mod)
    return mod


ns = _load()


# ---------------------------------------------------------------- 夹具

def _w(p: Path, text: str = "{}"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _task(root: Path, name: str, *, definition=True, workload=True) -> Path:
    d = root / "tasks" / name
    d.mkdir(parents=True, exist_ok=True)
    if definition:
        _w(d / "definition.json", '{"id": "%s"}' % name)
    if workload:
        _w(d / "workload.jsonl", '{"uuid": "pub-2048"}\n')
    return d


def _card(root: Path, name="op-demo", depth=("skill", "Plugins", "ops", "skills")):
    """造一张卡（默认按臂里的真实深度：skill/Plugins/ops/skills/<卡>/）。"""
    d = root.joinpath(*depth) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _set_mtime(p: Path, ts: float):
    for f in p.iterdir() if p.is_dir() else [p]:
        os.utime(str(f), (ts, ts))
    os.utime(str(p), (ts, ts))


# ---------------------------------------------------------------- ①② 老行为

def test_card_root_wins(tmp_path, monkeypatch):
    """① 卡根有题面 → 返回卡根（`--from-task` 就地建卡的老路径）。"""
    card = _card(tmp_path / "attempt-1")
    _w(card / "definition.json", '{"id": "op-demo"}')
    _w(card / "workload.jsonl", '{"uuid": "pub-2048"}\n')
    # 同时在 cwd/tasks 放一个**更近**的题面：卡根优先级更高，不许被抢
    _task(tmp_path / "attempt-1", "demo")

    monkeypatch.chdir(tmp_path / "attempt-1")
    d, files = ns.task_definition_dir(card)

    assert d.resolve() == card.resolve(), (d, card)
    assert files == ["definition.json", "workload.jsonl"], files


def test_cwd_root_wins_over_tasks(tmp_path, monkeypatch):
    """② cwd 根有题面 → 返回 cwd（opbench 题目工作目录的老路径）。"""
    cwd = tmp_path / "attempt-1"
    cwd.mkdir()
    _w(cwd / "definition.json", '{"id": "demo"}')
    _w(cwd / "workload.jsonl", '{"uuid": "pub-2048"}\n')
    _task(cwd, "demo")
    card = _card(cwd)

    monkeypatch.chdir(cwd)
    d, files = ns.task_definition_dir(card)

    assert d.resolve() == cwd.resolve(), (d, cwd)
    assert files == ["definition.json", "workload.jsonl"], files


# ---------------------------------------------------------------- ③ 核心新增

def test_cwd_tasks_subdir_found(tmp_path, monkeypatch):
    """③ **核心回归**：题面在 `cwd/tasks/<题名>/`，卡在 `skill/.../skills/<卡>/`。

    修之前这里返回 `(None, [])` → `plan_next` 判「无题面」→ 空 cmd + need，
    agent 被要求"提供题面"，而题面就在 cwd 下。
    """
    arm = tmp_path / "attempt-1"
    task = _task(arm, "moe-layer-l1-opt-nofeed")
    card = _card(arm, "op-moe-layer-l1-opt-nofeed")

    monkeypatch.chdir(arm)                      # agent 的 cwd = 臂根
    d, files = ns.task_definition_dir(card)

    assert d.resolve() == task.resolve(), (d, task)
    assert files == ["definition.json", "workload.jsonl"], files


def test_tasks_subdir_with_only_definition(tmp_path, monkeypatch):
    """边界：`tasks/<x>/` 只有 definition.json → 仍返回（保持现有语义）。"""
    arm = tmp_path / "attempt-1"
    task = _task(arm, "demo", workload=False)
    card = _card(arm)

    monkeypatch.chdir(arm)
    d, files = ns.task_definition_dir(card)

    assert d.resolve() == task.resolve(), (d, task)
    # 缺 workload.jsonl **不构成 None**：缺哪个由调用方判（原来就是这个语义）
    assert files == ["definition.json"], files


# ---------------------------------------------------------------- ④ 多命中取舍

def test_two_tasks_picks_newer_mtime(tmp_path, monkeypatch):
    """④ 两个 `tasks/*/` 都有题面、名字都不匹配 → 取 mtime 最新的。"""
    arm = tmp_path / "attempt-1"
    old = _task(arm, "alpha")
    new = _task(arm, "beta")
    _set_mtime(old, 1_700_000_000.0)
    _set_mtime(new, 1_800_000_000.0)          # beta 更新
    card = _card(arm, "op-unrelated-card")     # 卡名与两个题名都不匹配

    monkeypatch.chdir(arm)
    d, files = ns.task_definition_dir(card)

    assert d.resolve() == new.resolve(), (d, new)
    assert "definition.json" in files, files


def test_name_match_beats_newer_mtime(tmp_path, monkeypatch):
    """④' 名字对得上卡的优先，哪怕它 mtime 更旧。

    理由：臂根 `tasks/` 下同时躺着别的题（历史/人工调试留下的）。mtime 谁新
    纯属运气，名字才是判据。
    """
    arm = tmp_path / "attempt-1"
    mine = _task(arm, "moe-layer-l1-opt-nofeed")
    other = _task(arm, "some-other-task")
    _set_mtime(mine, 1_700_000_000.0)          # 我的题更旧
    _set_mtime(other, 1_900_000_000.0)         # 别人的题更新
    card = _card(arm, "op-moe-layer-l1-opt-nofeed")

    monkeypatch.chdir(arm)
    d, files = ns.task_definition_dir(card)

    assert d.resolve() == mine.resolve(), (d, mine)


# ---------------------------------------------------------------- ⑤ 都没有

def test_nothing_found(tmp_path, monkeypatch):
    """⑤ 都没有 → `(None, [])`（调用方据此给 need，不许编一个目录出来）。"""
    arm = tmp_path / "attempt-1"
    card = _card(arm)
    (arm / "tasks" / "empty").mkdir(parents=True)      # 有目录没题面文件

    monkeypatch.chdir(arm)
    d, files = ns.task_definition_dir(card)

    assert d is None, d
    assert files == [], files


# ---------------------------------------------------------------- 祖先兜底

def test_ancestor_tasks_found_when_cwd_is_deeper(tmp_path, monkeypatch):
    """④' 兜底：cwd 不是臂根，题面在卡的**祖先**目录的 `tasks/` 下。

    真实场景：agent 在 `attempt-1/scratch/` 里跑，cwd 不是臂根。
    """
    arm = tmp_path / "attempt-1"
    task = _task(arm, "demo")
    card = _card(arm)
    work = arm / "scratch"
    work.mkdir()

    monkeypatch.chdir(work)
    d, files = ns.task_definition_dir(card)

    assert d.resolve() == task.resolve(), (d, task)
    assert files == ["definition.json", "workload.jsonl"], files


def test_ancestor_scan_is_bounded(tmp_path, monkeypatch):
    """祖先扫描有硬上限：题面在**很上面**、超出深度 → 不返回（防爬到 / 去）。"""
    task = _task(tmp_path, "demo")             # <tmp>/tasks/demo
    # 卡再往下挖 12 层，远超 _TASKS_SCAN_MAX_UP
    deep = tmp_path.joinpath(*(["lvl%d" % i for i in range(12)]))
    card = deep / "op-demo"
    card.mkdir(parents=True)
    work = deep / "scratch"
    work.mkdir()

    monkeypatch.chdir(work)
    d, files = ns.task_definition_dir(card)

    assert d is None, (d, task)                # 不许无限向上
    assert files == [], files


def test_noise_dirs_are_skipped(tmp_path, monkeypatch):
    """`tasks/` 下的噪声目录（`.artifacts` / `runs` / `scratch`）不算题面。

    臂根 `tasks/` 旁边就是 `_populate_cwd` 建的产物目录；把里面的
    `definition.json` 当题面会让 `--from-task` 读到错的东西。
    """
    arm = tmp_path / "attempt-1"
    card = _card(arm)
    # 噪声：都在 tasks/ 下、都带完整题面文件，但都该被跳过
    for junk in (".artifacts", "runs", "scratch"):
        d = arm / "tasks" / junk
        _w(d / "definition.json")
        _w(d / "workload.jsonl", "{}\n")
    real = _task(arm, "demo")

    monkeypatch.chdir(arm)
    d, files = ns.task_definition_dir(card)

    assert d.resolve() == real.resolve(), (d, real)
    assert ".artifacts" not in str(d), d


# ---------------------------------------------------------------- 真臂约束

def test_tasks_dir_without_definition_not_used(tmp_path, monkeypatch):
    """**真臂约束**：`tasks/<x>/` 只有 `workload.jsonl` + `task.md` 时不算题面。

    opbench 真臂的 `harness/launch.py::TASK_INPUT_FILES` 是
    `("workload.jsonl", "task.md")` —— **`definition.json` 是答案侧，不 stage**
    （注释：「`definition.json`（含 expected_verdict）…答案侧一律不拷」）。

    所以真臂 `tasks/<题名>/` 里**从来没有** definition.json。如果这里判成
    「有题面」，`plan_next` 会给出 `op_bootstrap --from-task tasks/<x>`，
    而 `read_task()` 无条件读 definition.json → 必然
    `FileNotFoundError`。那比"需要题面"更糟：白烧预算跑一条注定失败的命令。

    防的回归：不能为了"能扫到 tasks/"就放宽到只认 workload.jsonl。
    """
    arm = tmp_path / "attempt-1"
    task = _task(arm, "moe-layer-l1-opt-nofeed", definition=False, workload=True)
    _w(task / "task.md", "# 题面\n")            # 真臂的另一个 staged 文件
    card = _card(arm, "op-moe-layer-l1-opt-nofeed")

    monkeypatch.chdir(arm)
    d, files = ns.task_definition_dir(card)

    assert d is None, (d, task)                # 不许当成可用的 --from-task 目标
    assert files == [], files
