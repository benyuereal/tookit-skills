#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 换库路线：让 lightop（及其它 cuda→hip / 换库）路真的能排到。

## 为什么（业主 2026-12-05：「我们也接受其它路线，比如 cuda→hip；看下 lightop」）

真卡 route=P3 时，P0 换库候选被三道门挡死：
  · P 轴「候选低于路由层」 · 跳级门 · 语言轴（P0 库是 vendor HIP 栈却被按 triton 判）；
再叠加 `level_untouched` 按 direction 去重 → 同方向试过一个库就判其余库「碰过」→
P0 层永久关闭。于是 lightop/aiter 换库候选全排不到，最便宜的路线被浪费。

| # | 判据 |
|---|---|
| ① | P0 换库候选不受 P 轴/跳级门/语言轴约束（与 action_class 门同判据） |
| ② | P0 的 untouched 按**候选条**算（同方向不同库是不同机会） |
| ③ | nextstep 不把 P0 换库当「低于路由层/层已走完」过滤；同层有已实现库变体时先跑它 |
| ④ | lightop 变体/脚手架已预置；kernels/README 列了 cuda-to-hip 与 lightop 路线 |
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import yaml

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins/ops/engine"
CARD = REPO / "Plugins/ops/skills/op-moe-layer-l1"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, str(ENGINE / fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


esc = _load("_esc_p0_test", "escalation.py")
ns = _load("_ns_p0_test", "nextstep.py")


class TestP0SwapRoutes(unittest.TestCase):
    def _case_test_is_p0_swap(self):
        assert esc._is_p0_swap({"level": "P0", "library": "lightop-moe-chain"})
        assert esc._is_p0_swap({"level": "P0", "direction": "swap-library"})
        assert not esc._is_p0_swap({"level": "P1", "library": "x"})
        assert ns._is_p0_swap_cand({"level": "P0",
                                    "library": "lightop-moe-chain"})

    def _case_test_lightop_candidate_gate_clean(self):
        probs = esc.gate_problems(CARD, "p0-swap-lightop-moe-chain")
        bad = [p for p in probs if ("P 轴" in p or "语言轴" in p)]
        assert bad == [], bad

    def _case_test_below_route_exempt(self):
        """`_below_route` 是纯层语义（P0 < P3 → True）；P0 换库的豁免由
        plan 层的策略包装负责（vendor/port 策略才豁免，见 nextstep._below2）。"""
        cand = {"level": "P0", "library": "lightop-moe-chain",
                "direction": "swap-library"}
        assert ns._below_route(cand, "P3") is True

    def test_untouched_p0_not_deduped_by_direction(self, tmp_path=None):
        doc = {"directions": [{"id": "swap-library", "status": "open"}],
               "candidates": [
                   {"id": "p0-swap-aiter-ck-grouped-gemm-moe", "level": "P0",
                    "direction": "swap-library", "status": "refuted"},
                   {"id": "p0-swap-lightop-moe-chain", "level": "P0",
                    "direction": "swap-library", "status": "pending"},
               ], "refuted": []}
        recs = [{"tag": "aiter-ck-grouped-gemm-moe", "level": "P0",
                 "card": CARD.name, "decision": "REJECTED_NO_GAIN",
                 "cand_ms": 2.5, "base_ms": 0.16}]
        got = esc.level_untouched(recs, doc, "P0")
        ids = [str(c.get("id")) for c in got]
        assert "p0-swap-lightop-moe-chain" in ids, ids

    def _case_test_lightop_variant_and_scaffold_present(self):
        common = (CARD / "_common.py").read_text(encoding="utf-8")
        assert '"lightop-moe-chain"' in common
        assert (CARD / "baselines/impl_p0_lightop_moe_chain.py").is_file()
        readme = (CARD / "kernels/README.md").read_text(encoding="utf-8")
        assert "cuda-to-hip" in readme
        assert "lightop" in readme
        doc = yaml.safe_load((CARD / "candidates.yaml").read_text(encoding="utf-8"))
        c = [x for x in doc["candidates"]
             if x.get("id") == "p0-swap-lightop-moe-chain"][0]
        assert c.get("language") == "hip", c
        assert c.get("library_api_hint") or "lightop" in str(c.get("evidence") or "")

    def test_cases_matrix(self):
        run_unittest_cases(self)


if __name__ == "__main__":
    unittest.main()
