#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D2：`engine/task_split.py` 把「下一个候选」拆成一件 20 分钟的事。

纯逻辑：tmp 卡 + 假 _common.py，不碰 GPU、不跑 agent。
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "_task_split_test", str(ROOT / "Plugins/ops/engine/task_split.py"))
T = importlib.util.module_from_spec(_spec)
sys.modules["_task_split_test"] = T
_spec.loader.exec_module(T)


def _card(tmp_path, candidates_yaml: str = "", common: str | None = None) -> Path:
    card = tmp_path / "op-fake"
    card.mkdir()
    if candidates_yaml:
        (card / "candidates.yaml").write_text(candidates_yaml, encoding="utf-8")
    if common is not None:
        (card / "_common.py").write_text(common, encoding="utf-8")
    return card


def _block_ok(block: str) -> None:
    assert block and block.strip(), "prompt_block 不能为空"
    lines = block.splitlines()
    assert len(lines) <= T.MAX_BLOCK_LINES, "prompt_block %d 行 > %d" % (
        len(lines), T.MAX_BLOCK_LINES)


def test_empty_queue_suggests_ablation(tmp_path):
    """没有候选 → ablate，并给出消融用法（不是让 agent 自己瞎找）。"""
    card = _card(tmp_path, candidates_yaml="candidates: []\n")
    t = T.next_task(card, 1, [])
    assert t["kind"] == "ablate"
    _block_ok(t["prompt_block"])
    assert "tools/ablate.py" in t["prompt_block"]
    assert "消融" in t["prompt_block"]
    assert t["success_check"]


def test_unregistered_variant_is_register_only(tmp_path):
    """变体没登记 → register；明令不测性能、不写 report。"""
    card = _card(
        tmp_path,
        candidates_yaml=(
            "candidates:\n"
            "- id: c1\n"
            "  status: pending\n"
            "  variant: fa-rms-mr16\n"
            "  means: 复制 mr 实现并把 BLOCK_ROWS 改成 16\n"),
        common='VARIANTS = ("ref-heavy",)\n',
    )
    t = T.next_task(card, 1, [])
    assert t["kind"] == "register"
    _block_ok(t["prompt_block"])
    assert "fa-rms-mr16" in t["prompt_block"]
    assert "测性能" in t["prompt_block"] and "report" in t["prompt_block"]
    assert "VARIANTS" in t["prompt_block"]


def test_registered_variant_with_hypothesis_is_implement(tmp_path):
    """已登记 + 假设 → implement，只实现这一条。"""
    card = _card(
        tmp_path,
        candidates_yaml=(
            "candidates:\n"
            "- id: c2\n"
            "  status: pending\n"
            "  variant: fused-single-pass\n"
            "  hypothesis: 5 趟读写压到 3 趟\n"),
        common='VARIANTS = ("ref-heavy", "fused-single-pass")\n',
    )
    t = T.next_task(card, 2, [])
    assert t["kind"] == "implement"
    _block_ok(t["prompt_block"])
    assert "fused-single-pass" in t["prompt_block"]
    assert "5 趟读写压到 3 趟" in t["prompt_block"]


def test_registered_variant_without_hypothesis_is_tune(tmp_path):
    """已登记但没新假设 → tune：只动一个旋钮。"""
    card = _card(
        tmp_path,
        candidates_yaml=(
            "candidates:\n"
            "- id: c3\n"
            "  status: pending\n"
            "  variant: ref-heavy\n"),
        common="HIP_VARIANTS = {\n    'ref-heavy': ('x.so', 'entry'),\n}\n",
    )
    t = T.next_task(card, 1, [])
    assert t["kind"] == "tune"
    _block_ok(t["prompt_block"])
    assert "一个旋钮" in t["prompt_block"]


def test_bare_list_candidates_still_work(tmp_path):
    """裸 list 布局（4 张老卡）也要能拆 —— 归一化只在 card.load_candidates。"""
    card = _card(
        tmp_path,
        candidates_yaml=(
            "- id: c4\n"
            "  status: pending\n"
            "  variant: new-v\n"),
        common='VARIANTS = ("ref-heavy",)\n',
    )
    t = T.next_task(card, 1, [])
    assert t["kind"] == "register"
    _block_ok(t["prompt_block"])
    assert "new-v" in t["prompt_block"]


def test_explicit_candidate_wins_over_queue_scan(tmp_path):
    """orchestrator 已选定候选时，只拆它，不要再按队列重挑。"""
    card = _card(
        tmp_path,
        candidates_yaml=(
            "candidates:\n"
            "- id: a\n  status: pending\n  variant: not-registered\n"
            "- id: b\n  status: pending\n  variant: ref-heavy\n"),
        common='VARIANTS = ("ref-heavy",)\n',
    )
    t = T.next_task(card, 1, [], candidate={"id": "b", "variant": "ref-heavy"})
    assert t["kind"] == "tune"
    assert "候选 `b`" in t["prompt_block"]
