#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PreToolUse 预检 run 目标：在花时间跑之前拦掉注定被拒/无意义的动作。

真臂 attempt-41/42：引擎语言门/champion 守卫能拒，但 agent 反复构造
`run impl-kpack`/`run impl-wide` → 被拒 9 次、0 记录、20 分钟空转。
把判定前移到 PreToolUse，直接给出唯一正确目标。
"""
import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
CHECKS = REPO / "scripts" / "opgate_checks.py"


def _load():
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location("_opgate_checks_test", str(CHECKS))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load()
CARD = "op-x"


def _card(tmp_path, force="hip", extra_cands=""):
    card = tmp_path / CARD
    (card / "baselines").mkdir(parents=True)
    (card / "baselines/base.json").write_text(
        json.dumps({"base": "impl-kpack"}), encoding="utf-8")
    cands = """defaults:
  base: lightop-1000-128
  force_language: %s
candidates:
- id: impl-kpack
  variant: impl-kpack
  purpose: performance
- id: impl-hip-native
  variant: impl-hip-native
  level: P3
  language: hip
  purpose: performance
%s""" % (force or "", extra_cands)
    (card / "candidates.yaml").write_text(cands, encoding="utf-8")
    return card


def _cmd(tag):
    return "python3 -I skill/Plugins/ops/engine/loop.py -C %s run %s" % (CARD, tag)


def test_forced_hip_blocks_triton_targets(tmp_path):
    card = _card(tmp_path)
    probs = C.run_target_problems(_cmd("impl-kpack"), str(tmp_path))
    joined = "\n".join(probs)
    assert "强制 HIP" in joined, probs
    assert "champion" in joined, probs


def test_forced_hip_allows_hip_native(tmp_path):
    _card(tmp_path)
    # impl-hip-native 是 champion? 不是（champion=impl-kpack），应放行
    assert C.run_target_problems(_cmd("impl-hip-native"), str(tmp_path)) == []


def test_champion_remeasure_blocked(tmp_path):
    card = _card(tmp_path, force="")
    probs = C.run_target_problems(_cmd("impl-kpack"), str(tmp_path))
    assert probs and "champion" in probs[0], probs


def test_calibration_exempt_for_champion(tmp_path):
    extra = """- id: impl-kpack-cal
  variant: impl-kpack
  purpose: calibration
"""
    _card(tmp_path, force="", extra_cands=extra)
    # tag 与 champion 不同名时只看 tag；用同名 calibration 需要 id==champion
    (tmp_path / CARD / "candidates.yaml").write_text(
        (tmp_path / CARD / "candidates.yaml").read_text(encoding="utf-8").replace(
            "purpose: performance", "purpose: performance", 1), encoding="utf-8")
    # 直接验证 champion 段 purpose=calibration 的情况
    txt = (tmp_path / CARD / "candidates.yaml").read_text(encoding="utf-8")
    txt = txt.replace("- id: impl-kpack\n  variant: impl-kpack\n  purpose: performance",
                      "- id: impl-kpack\n  variant: impl-kpack\n  purpose: calibration")
    (tmp_path / CARD / "candidates.yaml").write_text(txt, encoding="utf-8")
    assert C.run_target_problems(_cmd("impl-kpack"), str(tmp_path)) == []


def test_segment_candidate_blocks_full_layer_rewrite(tmp_path):
    """登记了 impl-hip-gemm1 pending 时，run impl-hip-native 应被预检拦（优先分段）。"""
    extra = """- id: impl-hip-gemm1
  variant: impl-hip-gemm1
  level: P3
  language: hip
  status: pending
  direction: native-kernel
  purpose: performance
"""
    _card(tmp_path, extra_cands=extra)
    probs = C.run_target_problems(_cmd("impl-hip-native"), str(tmp_path))
    joined = "\n".join(probs)
    assert "impl-hip-gemm1" in joined and "整层" in joined, probs
