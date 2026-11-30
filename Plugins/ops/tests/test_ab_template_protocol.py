#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""新卡模板 `engine/templates/ab_generic.py` 的计时协议守卫。

为什么要有这个文件
------------------
2026-11-30 的三臂对比里，C 用的 `ab.py` 与 opbench 的 `bench_std.py` 协议不一致
（iters 取 `rounds*7`、模板里甚至没有 `event_batched`），跨臂比值因此不可比。
DISPATCH-19/20 把协议对齐了，但那只是**一次性修改** —— 模板没守住的话，
下一张 `op_bootstrap` 建出来的卡又会继承旧协议。

本文件只做静态检查（不占 GPU），守四条：
  1. 模块常量 `BATCHED_ITERS == 50`
  2. `_measure` 有 `event_batched` 分支
  3. 该分支里 flush 在 event 对之外、循环内不 sync、末尾一次 synchronize
  4. `main` 里 `rounds` 下限 3，且校验必跑模式包含 event_batched
"""
import ast
import re
from pathlib import Path

import pytest

TEMPLATE = (Path(__file__).resolve().parents[1]
            / "engine" / "templates" / "ab_generic.py")


@pytest.fixture(scope="module")
def src():
    return TEMPLATE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def tree(src):
    return ast.parse(src)


def _const(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
    return None


def _func(tree, name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError("模板里找不到函数 %s" % name)


def test_batched_iters_is_50(tree):
    assert _const(tree, "BATCHED_ITERS") == 50, \
        "BATCHED_ITERS 必须等于 50（与 opbench bench_std.py 一致）"


def test_measure_has_event_batched_branch(src, tree):
    meas = _func(tree, "_measure")
    body = ast.get_source_segment(src, meas) or ""
    assert "event_batched" in body, "模板的 _measure 没有 event_batched 分支"


def test_event_batched_branch_protocol(src, tree):
    meas = _func(tree, "_measure")
    body = ast.get_source_segment(src, meas) or ""
    # 只看 event_batched 那一段（到 event_isolated 之前）
    seg = body.split("event_isolated")[0]
    assert "BATCHED_ITERS" in seg, "event_batched 必须用固定 BATCHED_ITERS"
    assert "rounds * 7" not in seg, "event_batched 不许再用 rounds*7"

    # flush 在 event 对之外：flush.zero_() 必须出现在 starts[i].record() 之前
    i_flush = seg.find("flush.zero_()")
    i_start = seg.find("starts[i].record()")
    assert i_flush != -1 and i_start != -1, "找不到 flush/record 调用"
    assert i_flush < i_start, "flush 必须在 event 对之外（先 flush 再 record）"

    # 循环内不 sync：按缩进取 `for i in range(iters):` 的整个循环体
    lines = seg.splitlines()
    idx = next((i for i, ln in enumerate(lines) if "for i in range(iters)" in ln), None)
    assert idx is not None, "找不到 event_batched 的测量循环"
    indent = len(lines[idx]) - len(lines[idx].lstrip())
    body_lines = []
    for ln in lines[idx + 1:]:
        if ln.strip() and (len(ln) - len(ln.lstrip())) <= indent:
            break
        body_lines.append(ln)
    assert body_lines, "event_batched 循环体为空"
    assert not any("synchronize" in ln for ln in body_lines), \
        "event_batched 循环内不许 synchronize（只在末尾一次）"


def test_rounds_floor_and_mode_choices(src, tree):
    main = _func(tree, "main")
    body = ast.get_source_segment(src, main) or ""
    assert "a.rounds < 3" in body, "main 里必须把 rounds 下限抬到 3"
    assert "event_batched" in body, "CLI 的 --measure-mode 可选值必须含 event_batched"
