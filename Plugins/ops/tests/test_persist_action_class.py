#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist 自动候选条目要推断 `action_class`（否则冠军自己不能被复测）。

## 为什么（真臂 attempt-29 之后，2026-12-05 10:02）

persist 自动登记的冠军候选 `impl-kpack` 没有 `action_class` → `run` 被天花板
动作类门拒绝：「未声明 action_class，天花板约束无法生效」——
**冠军自己没法被复测**，证据链断在认证环节。自动条目不能靠人补，
按实现源码特征推断；判不出返回 None（不猜，门仍然拦）。

| # | 判据 |
|---|---|
| ① | kpack/dot layout → improve-locality；v_rcp/fastmath → precision-drop |
| ② | num_warps/maxnreg → raise-concurrency；num_stages/prefetch → pipeline-depth |
| ③ | 判不出 → None；写回的条目带 action_class 行 |
"""
import importlib.util
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PERSIST = REPO / "Plugins/ops/engine/persist.py"
CARD = "zz-ac-test"


def _load():
    spec = importlib.util.spec_from_file_location("_persist_ac_cls", str(PERSIST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()


def _ctx(tmp_path, impl_text):
    card = tmp_path / "repo" / "Plugins" / "ops" / "skills" / CARD
    (card / "baselines").mkdir(parents=True)
    (card / "variants").mkdir(parents=True)
    (card / "_common.py").write_text("VARIANTS = ()\n", encoding="utf-8")
    (card / "candidates.yaml").write_text(
        "directions:\n  - id: baseline\n    class: tier\n    level: P0\n"
        "    status: open\n\ncandidates: []\n", encoding="utf-8")
    (card / "baselines" / "impl-x.py").write_text(impl_text, encoding="utf-8")
    return {"card_dir": card, "attempt_card": card, "dry_run": False,
            "warnings": [], "skipped": [], "errors": [],
            "persist_ts": "2026-12-05T10:05:00"}


def test_infer_kpack_improve_locality(tmp_path):
    ctx = _ctx(tmp_path, '"""x"""\nKPACK = 2\n\ndef moe_layer(*a, **k):\n    return None\n')
    assert P._infer_action_class(ctx, "impl-x") == "improve-locality"


def test_infer_fastmath_precision_drop(tmp_path):
    ctx = _ctx(tmp_path, '"""x"""\n# v_rcp_f32 近似\n\ndef moe_layer(*a, **k):\n    return None\n')
    assert P._infer_action_class(ctx, "impl-x") == "precision-drop"


def test_infer_concurrency(tmp_path):
    ctx = _ctx(tmp_path, '"""x"""\n# num_warps 8 -> 16\n\ndef moe_layer(*a, **k):\n    return None\n')
    assert P._infer_action_class(ctx, "impl-x") == "raise-concurrency"


def test_infer_unknown_is_none(tmp_path):
    ctx = _ctx(tmp_path, '"""x"""\n\ndef moe_layer(*a, **k):\n    return None\n')
    assert P._infer_action_class(ctx, "impl-x") is None


def test_entry_contains_action_class(tmp_path):
    ctx = _ctx(tmp_path, '"""x"""\nKPACK = 2\n\ndef moe_layer(*a, **k):\n    return None\n')
    r = P._ensure_candidate_entry(ctx, "impl-x", 0.15)
    assert r.get("status") in ("written", "would-write"), r
    text = (ctx["card_dir"] / "candidates.yaml").read_text(encoding="utf-8")
    assert "action_class:" in text, text
    assert "improve-locality" in text, text


if __name__ == "__main__":
    unittest.main()
