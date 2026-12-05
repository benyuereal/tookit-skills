#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""引擎侧兜底：-C 指向任务名自建卡（skills/<name>-opt 且存在非 opt 兄弟）→ 拒绝。"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins/ops/engine/loop.py"


def _load():
    spec = importlib.util.spec_from_file_location("_loop_fc_test", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load()


def test_fake_card_blocked(tmp_path):
    skills = tmp_path / "skills"
    (skills / "op-moe-layer-l1").mkdir(parents=True)
    (skills / "op-moe-layer-l1-opt").mkdir()
    why = L._fake_card_dir_problem(skills / "op-moe-layer-l1-opt")
    assert why and "正确卡目录" in why, why


def test_canonical_card_ok(tmp_path):
    skills = tmp_path / "skills"
    (skills / "op-moe-layer-l1").mkdir(parents=True)
    assert L._fake_card_dir_problem(skills / "op-moe-layer-l1") == ""


def test_other_opt_suffix_ok(tmp_path):
    skills = tmp_path / "skills"
    (skills / "op-x-opt").mkdir(parents=True)          # 没有非 opt 兄弟 → 不判
    assert L._fake_card_dir_problem(skills / "op-x-opt") == ""
