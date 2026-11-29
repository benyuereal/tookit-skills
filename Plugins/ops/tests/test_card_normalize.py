#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`card.load_candidates` 的归一化：裸 list / 缺段 / **段写成 null**。

null 段是实测出来的：某卡把所有候选都 refuted 后文件里留了
`candidates:`（YAML null），`setdefault` 不补，`loop.py verify` 直接
`TypeError: 'NoneType' is not iterable`。
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "_card_norm_test", str(REPO / "Plugins/ops/engine/card.py"))
C = importlib.util.module_from_spec(_spec)
sys.modules["_card_norm_test"] = C
_spec.loader.exec_module(C)


def _load(tmp_path, text):
    (tmp_path / "candidates.yaml").write_text(text, encoding="utf-8")
    return C.load_candidates(tmp_path)


def test_bare_list(tmp_path):
    d = _load(tmp_path, "- id: a\n  status: pending\n")
    assert d["candidates"][0]["id"] == "a"
    assert d["refuted"] == []


def test_null_sections_become_empty(tmp_path):
    d = _load(tmp_path, "candidates:\nrefuted:\ndirections:\n")
    assert d["candidates"] == []
    assert d["refuted"] == []
    assert d["directions"] == []


def test_null_candidates_is_iterable_for_verify(tmp_path):
    """`verify` 对 `cands["candidates"]` 直接迭代，null 不许流下去。"""
    d = _load(tmp_path, "candidates:\n")
    assert list(d["candidates"]) == []
