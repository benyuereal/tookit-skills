#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`loop.py run --promote-to-card`：发现更快的实现 → **自动成为新基线**。

这条链原来只活在 `.artifacts/<臂>/<卡>_<attempt>/runs/loop/base.json` 里，
换会话/换机器就丢（2026-12-01 C 臂实测：引擎自己把 deepgemm 晋升了，
但卡片文件一个字没变）。本文件守三件事：

  1. 回写只动两处（defaults.base 与 variants 的 role/条目），**注释与顺序不丢**；
  2. claim 不过 ⇒ **一个字节都不写**；
  3. 默认（不带 --promote-to-card）仍然只写 base.json，不碰用户文件。
"""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "Plugins/ops/engine"))


def _load_loop():
    spec = importlib.util.spec_from_file_location("_loop_promo", REPO / "Plugins/ops/engine/loop.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def card(tmp_path):
    c = tmp_path / "op-demo"
    c.mkdir()
    (c / "candidates.yaml").write_text(
        "# 候选队列（注释必须保留）\n"
        "defaults:\n"
        "  base: old-impl\n"
        "  rounds: 3\n"
        "  bench_args:\n"
        "  - '--base'\n"
        "  - 'old-impl'\n"
        "  - '--rounds'\n"
        "  - '3'\n",
        encoding="utf-8")
    (c / "variants.yaml").write_text(
        "variants:\n"
        "- name: old-impl\n"
        "  source: 旧基线\n"
        "  role: competitor\n"
        "- name: ref-heavy\n"
        "  source: 参考\n"
        "  role: correctness_only\n",
        encoding="utf-8")
    return c


GOOD_REC = {
    "measure_mode": "event_batched", "command": "python3 bench/ab.py",
    "impl": "bench/ab.py:_measure", "env": {"torch": "2.11.0", "device": "gfx938"},
    "evidence_kind": "vendor_library",
    # claim_gate 的三条硬门：口径齐全 / 显著 / 有精度
    "caliber": {"what": "op_call", "alloc": False, "state": "hot",
                "shape": "s0", "device": "gfx938"},
    "significant": True,
    "acc_ok": True,
}


def test_write_back_updates_base_and_bench_args(card):
    L = _load_loop()
    L._write_back_base(card, "new-impl")
    c = (card / "candidates.yaml").read_text(encoding="utf-8")
    assert "  base: new-impl" in c
    assert "- 'new-impl'" in c
    assert "# 候选队列（注释必须保留）" in c, "注释不许被 yaml.dump 吃掉"


def test_write_back_adds_variant_entry(card):
    L = _load_loop()
    L._write_back_base(card, "new-impl")
    v = (card / "variants.yaml").read_text(encoding="utf-8")
    assert "- name: new-impl" in v
    assert "role: competitor" in v.split("- name: new-impl")[1].split("- name:")[0]


def test_write_back_fills_missing_role(card):
    L = _load_loop()
    (card / "variants.yaml").write_text(
        "variants:\n- name: old-impl\n  source: 旧\n", encoding="utf-8")
    L._write_back_base(card, "old-impl")
    v = (card / "variants.yaml").read_text(encoding="utf-8")
    assert "role: competitor" in v


def test_no_write_when_claim_fails(card):
    L = _load_loop()
    before = (card / "candidates.yaml").read_text(encoding="utf-8")
    bad = dict(GOOD_REC, significant=False)               # claim_gate 的硬门之一
    L.promote_base(card, "new-impl", 1.0, bad, to_card=True)
    assert (card / "candidates.yaml").read_text(encoding="utf-8") == before


def test_promote_without_flag_does_not_touch_card(card):
    L = _load_loop()
    before_c = (card / "candidates.yaml").read_text(encoding="utf-8")
    before_v = (card / "variants.yaml").read_text(encoding="utf-8")
    L.promote_base(card, "new-impl", 1.0, GOOD_REC)       # to_card 默认 False
    assert (card / "candidates.yaml").read_text(encoding="utf-8") == before_c
    assert (card / "variants.yaml").read_text(encoding="utf-8") == before_v
    # 但运行态 base.json 必须写
    import json
    bj = json.loads((L.db_dir(card) / "base.json").read_text(encoding="utf-8"))
    assert bj["base"] == "new-impl"


def test_promote_with_flag_writes_card(card):
    L = _load_loop()
    L.promote_base(card, "new-impl", 1.0, GOOD_REC, to_card=True)
    assert "  base: new-impl" in (card / "candidates.yaml").read_text(encoding="utf-8")
    assert "- name: new-impl" in (card / "variants.yaml").read_text(encoding="utf-8")
