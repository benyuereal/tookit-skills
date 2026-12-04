#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""引擎侧「跑错卡」提醒的守卫。

真臂 attempt-14 实测：题面在 `cwd/tasks/<task>/task.md` 里指名目标卡，
但 agent 挑中了同前缀对照卡。引擎只能从 cwd 下的题面输入读目标卡并提醒
（不知道 → 不提醒，绝不猜）。
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins" / "ops" / "engine" / "loop.py"


def _load():
    spec = importlib.util.spec_from_file_location("_loop_tcard_test", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load()


def _cwd_with_task(tmp_path, card="op-moe-layer-l1"):
    t = tmp_path / "tasks" / "moe-layer-l1-opt"
    t.mkdir(parents=True)
    (t / "task.md").write_text(
        "# 任务\n\n本机已有实现：`Plugins/ops/skills/%s/baselines/impl.py`\n" % card,
        encoding="utf-8")
    return tmp_path


def test_warns_on_wrong_card(tmp_path, monkeypatch):
    cwd = _cwd_with_task(tmp_path)
    monkeypatch.chdir(cwd)
    w = L._task_target_card_warning("Plugins/ops/skills/op-moe-layer-l1-opt-nofeed")
    assert w and "跑错卡" in w
    assert "op-moe-layer-l1" in w
    assert "op-moe-layer-l1-opt-nofeed" in w


def test_silent_on_right_card(tmp_path, monkeypatch):
    cwd = _cwd_with_task(tmp_path)
    monkeypatch.chdir(cwd)
    assert L._task_target_card_warning("Plugins/ops/skills/op-moe-layer-l1") == ""


def test_silent_without_task_md(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert L._task_target_card_warning("Plugins/ops/skills/op-moe-layer-l1") == ""
