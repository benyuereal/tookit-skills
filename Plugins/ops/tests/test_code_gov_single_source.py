#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""锁第二类精简：同一映射/同一命令/同一路径拼装**只许有一份**。

## 为什么需要

CODE-GOV 的「设计优美度」部分有个反直觉的结论：**重复的 if/else 不是主要问题，
重复的「同一个决定」才是**。仓库里出现过多次由此产生的自相矛盾：

  · `action → stage` 的三元表达式在 `loop.py` 写了 3 份。三份必须永远一致，
    但它们是三份独立字面量 —— A1 修复记录里就有「工具行推 ablate、模板段推
    has_candidate」这类自相矛盾。
  · `distill` 命令在 sediment 的 4 条分支里各拼一遍 —— 改一处忘三处就分叉。
  · `python3 -I %s --card %s` 这类拼装在 `plan/` 里出现十几次。

本文件用**语义等价 + 单一真源**两条锁住：
  1. `_stage_of_action()` 的取值表与旧三份三元的历史行为逐项相等
     （含空 action / 未知 action / None）；
  2. `loop.py` 源码里**不许**再出现那三行三元（防止有人「顺手」加回第四份）；
  3. `plans.py` 里 distill 命令字面量必须为 0（单一真源在 YAML）。
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"

for _p in (str(ENGINE), str(OPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LOOP = _load("_cg_loop", ENGINE / "loop.py")

#: 旧三份三元的**等价表**（逐项从治理前源码推导，不是从新实现推导）。
_LEGACY = {}
for _a in ("explore", "card"):
    _LEGACY[_a] = "no_candidate"
for _a in ("ablate", "claim", "promote", "stop"):
    _LEGACY[_a] = "has_champion"


def _legacy_stage(action):
    """旧实现的字面语义（三处三元完全一致）。"""
    return _LEGACY.get(str(action or ""), "has_candidate")


@pytest.mark.parametrize("action", [
    "explore", "card", "ablate", "claim", "promote", "stop",
    "implement", "ab_test", "isa", "direction", "deliver", "sediment",
    "run", "report", "fix", "", None, "never-seen-action",
])
def test_stage_of_action_equals_legacy(action):
    got = LOOP._stage_of_action(action)
    assert got == _legacy_stage(action), (
        "action=%r：新映射 %r != 旧语义 %r" % (action, got, _legacy_stage(action)))


def test_stage_of_action_is_total():
    """**全函数**：任何输入都必须落到三个合法 stage 之一（不许 KeyError）。"""
    for bad in (None, "", "  ", 0, [], {}, "unknown"):
        assert LOOP._stage_of_action(bad) in (
            "no_candidate", "has_candidate", "has_champion")


def test_stage_mapping_has_single_source_in_loop():
    """`loop.py` 里那三处三元不许复活（重复 = 将来会分叉）。"""
    src = (ENGINE / "loop.py").read_text(encoding="utf-8")
    tri = re.compile(
        r'_act0?\s+in\s+\("explore",\s*"card"\)\s+else\s*\n\s*'
        r'"has_champion"\s+if\s+_act0?\s+in')
    survivors = tri.findall(src)
    assert not survivors, (
        "`loop.py` 里又出现了 action→stage 的三元表达式（%d 处）—— "
        "必须走 `_stage_of_action()`" % len(survivors))


def test_stage_map_table_and_helper_agree():
    """表与函数同源：表里每条都等于函数输出，函数对表外输入有幂等兜底。"""
    table = getattr(LOOP, "_STAGE_BY_ACTION", None)
    assert isinstance(table, dict) and table, "缺 _STAGE_BY_ACTION 表"
    for action, stage in table.items():
        assert LOOP._stage_of_action(action) == stage, action
    assert LOOP._stage_of_action("__not_in_table__") == "has_candidate"


def test_plans_has_single_distill_source():
    """`plans.py` 里 distill 命令字面量必须为 0（模板在 playbooks/commands.yaml）。"""
    src = (ENGINE / "plan" / "plans.py").read_text(encoding="utf-8")
    assert src.count('"python3 -I %s --card %s"') == 0
    # 4 个调用点 + 1 个定义
    assert src.count("_distill_cmd(") >= 5


def test_render_lines_does_not_hand_roll_optional_rows():
    """`render_lines` 的可选行由模板 `{{?key}}` 决定，代码里不许再有 `if item.get(k)`。"""
    src = (ENGINE / "plan" / "blocked.py").read_text(encoding="utf-8")
    body = src.split("def render_lines", 1)[1]
    assert 'if item.get("threshold")' not in body
    assert 'if item.get("current")' not in body
    assert 'if item.get("retry_hint")' not in body
    assert '"blocked_item"' in body, "render_lines 没在读模板"
