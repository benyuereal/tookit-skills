#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stop 闸「强制 HIP 交付」：要求 hip 的轮次必须真有 HIP 产物（骨架不算）。

## 为什么（真臂 attempt-26/30/32/33/34/35，2026-12-05）

agent 每轮都读 HIP 文档、跑基线，但 `kernels/moe_ops.cpp` 一直是 TODO 骨架、
lightop 适配器一直 NotImplementedError —— **没有一次真写 HIP**。
语言门只能拦「不该跑的」，Stop 闸必须拦「什么都不做然后收工」。

| # | 判据 |
|---|---|
| ① | required_language=hip 且产物仍是骨架 → 拦，reason 列出三条可执行交付路径 |
| ② | 任一真产物（HIP 源去掉 TODO / 适配器去掉 NotImplemented / 有效账本记录）→ 放行 |
| ③ | 不需要 hip 的轮次 → 一律放行（不误伤） |
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HOOK = REPO / "Plugins/ops/hooks/ops_stop.py"
CARD = "op-moe-layer-l1"


def _load():
    spec = importlib.util.spec_from_file_location("_stop_hip_test", str(HOOK))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


H = _load()


def _mk(tmp_path, required="hip", moe_ops="// TODO(agent): write kernel\n",
        lightop="raise NotImplementedError('todo')\n", ledger=None):
    root = tmp_path
    eng = root / "Plugins/ops/engine"
    eng.mkdir(parents=True)
    (eng / "perf_targets.py").write_text("", encoding="utf-8")   # _engine_dir 标记
    (eng / "escalation.py").write_text(
        "def escalation_report(card):\n"
        "    return {'required_language': %r}\n" % required, encoding="utf-8")
    card = root / "Plugins/ops/skills" / CARD
    (card / "kernels").mkdir(parents=True)
    (card / "baselines").mkdir(parents=True)
    (card / "runs/loop").mkdir(parents=True)
    (card / "kernels/moe_ops.cpp").write_text(moe_ops, encoding="utf-8")
    (card / "baselines/impl_p0_lightop_moe_chain.py").write_text(lightop, encoding="utf-8")
    if ledger:
        (card / "runs/loop/x.jsonl").write_text(
            "\n".join(json.dumps(r) for r in ledger) + "\n", encoding="utf-8")
    return card


def test_blocks_when_only_stubs(tmp_path):
    card = _mk(tmp_path)
    st = H._hip_artifact_state(card)
    assert st["required"] is True
    assert len(st["stubs"]) >= 1
    why = H._hip_gate_reason(card)
    assert "强制 HIP" in why, why
    # reason 必须给出可执行路径
    assert "moe_ops.cpp" in why and "cuda-to-hip" in why, why


def test_passes_when_hip_source_implemented(tmp_path):
    card = _mk(tmp_path, moe_ops=(
        '#include <hip/hip_runtime.h>\n'
        '__global__ void k(float* p) { p[0] = 1.0f; }\n'
        'int moe_forward() { return 0; }\n'))
    assert H._hip_gate_reason(card) == ""


def test_lightop_adapter_does_not_count_as_hip(tmp_path):
    """attempt-36 教训：lightop 换库适配器写好了 ≠ HIP 交付，仍要拦。"""
    card = _mk(tmp_path, lightop="def moe_layer(*a, **k):\n    return None\n")
    why = H._hip_gate_reason(card)
    assert "强制 HIP" in why, why


def test_impl_broken_record_does_not_count(tmp_path):
    """IMPL_BROKEN 是「没写成」，不是交付（attempt-33 的 impl-hip-native 记录）。"""
    card = _mk(tmp_path, ledger=[{"tag": "impl-hip-native",
                                  "decision": "IMPL_BROKEN"}])
    why = H._hip_gate_reason(card)
    assert "强制 HIP" in why, why


def test_passes_with_fast_ledger_record(tmp_path):
    """HIP 有记录且性能达标（<=1.5x base）才算交付。"""
    card = _mk(tmp_path, ledger=[{"tag": "impl-hip-native",
                                  "decision": "REJECTED_NO_GAIN",
                                  "cand_ms": 0.20, "base_ms": 0.16}])
    assert H._hip_gate_reason(card) == ""


def test_slow_hip_record_still_blocked(tmp_path):
    """attempt-38 教训：19.55ms = 124x base 的朴素版不是交付。"""
    card = _mk(tmp_path, ledger=[{"tag": "impl-hip-native",
                                  "decision": "REJECTED_NO_GAIN",
                                  "cand_ms": 19.55, "base_ms": 0.1576}])
    why = H._hip_gate_reason(card)
    assert "性能不达标" in why, why
    assert "mfma" in why.lower() or "MMA" in why, why
    assert "124.0x" in why, "慢的倍数必须写清（可审计）"


def test_not_required_passes(tmp_path):
    card = _mk(tmp_path, required="triton")
    assert H._hip_gate_reason(card) == ""
