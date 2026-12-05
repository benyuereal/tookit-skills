import pytest
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""强制 HIP（业主 2026-12-05 指示）：语言门不允许被「注册一下」绕过。

| # | 判据 |
|---|---|
| ① | 只豁免当前冠军（base.json::base）与 purpose=calibration |
| ② | 新 Triton 变体（哪怕已注册进 VARIANTS）→ 语言轴拒 |
| ③ | 候选声明 language: hip 但实现体仍是 Triton → 「声明与实现不符」拒 |
| ④ | 声明 hip 且实现含 hipcc/hip_runtime 标记 → 放行 |
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import yaml

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
ESC = REPO / "Plugins/ops/engine/escalation.py"


def _load():
    spec = importlib.util.spec_from_file_location("_esc_force_hip", str(ESC))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


esc = _load()

CANDS = [
    {"id": "impl-a", "level": "P0", "direction": "baseline", "status": "pending",
     "language": "triton"},
]


def _card(tmp_path, cand_extra=None, base_tag=None, files=None):
    card = tmp_path / "op-x"
    (card / "baselines").mkdir(parents=True)
    (card / "variants").mkdir(parents=True)
    cands = list(CANDS) + ([cand_extra] if cand_extra else [])
    (card / "candidates.yaml").write_text(yaml.safe_dump({
        "directions": [{"id": "baseline", "status": "open", "refutes": 0}],
        "bottleneck": {"bound": "mixed"},
        "candidates": cands, "refuted": []}, allow_unicode=True), encoding="utf-8")
    (card / "_common.py").write_text(
        'VARIANTS = ("impl-a", "impl-kpack-v2", "impl-new")\n', encoding="utf-8")
    if base_tag:
        (card / "baselines" / "base.json").write_text(
            json.dumps({"base": base_tag, "ms": 0.157}), encoding="utf-8")
    for name, text in (files or {}).items():
        (card / "baselines" / name).write_text(text, encoding="utf-8")
    return card


def _lang_probs(card, tag):
    # 直接打语言门：把 required_language 钉成 hip（避免依赖 E 条件构造）
    orig = esc.required_language
    esc.required_language = lambda card_, lv: ("hip", "测试：强制 hip")
    try:
        probs = esc.gate_problems(card, tag)
    finally:
        esc.required_language = orig
    return [p for p in probs if "语言轴" in str(p)]


@pytest.mark.slow
def test_champion_exempt(tmp_path):
    card = _card(tmp_path, {"id": "impl-kpack-v2", "level": "P1",
                            "direction": "baseline", "status": "pending",
                            "variant": "impl-kpack-v2", "language": "triton"},
                 base_tag="impl-kpack-v2")
    assert _lang_probs(card, "impl-kpack-v2") == []


@pytest.mark.slow
def test_calibration_exempt(tmp_path):
    card = _card(tmp_path, {"id": "impl-new", "level": "P1",
                            "direction": "baseline", "status": "pending",
                            "variant": "impl-new", "language": "triton",
                            "purpose": "calibration"})
    assert _lang_probs(card, "impl-new") == []


@pytest.mark.slow
def test_new_triton_variant_blocked_even_if_registered(tmp_path):
    card = _card(tmp_path, {"id": "impl-new", "level": "P1",
                            "direction": "baseline", "status": "pending",
                            "variant": "impl-new", "language": "triton"})
    probs = _lang_probs(card, "impl-new")
    assert probs, "注册过也不能豁免"
    assert "强制换语言" in probs[0], probs


@pytest.mark.slow
def test_declared_hip_but_triton_impl_blocked(tmp_path):
    card = _card(tmp_path, {"id": "impl-new", "level": "P1",
                            "direction": "baseline", "status": "pending",
                            "variant": "impl-new", "language": "hip"},
                 files={"impl-new.py": '"""triton impl"""\nimport triton\n'
                                       'import triton.language as tl\n'})
    probs = _lang_probs(card, "impl-new")
    assert probs, probs
    assert "声明与实现不符" in probs[0], probs


@pytest.mark.slow
def test_declared_hip_with_real_hip_markers_passes(tmp_path):
    card = _card(tmp_path, {"id": "impl-new", "level": "P1",
                            "direction": "baseline", "status": "pending",
                            "variant": "impl-new", "language": "hip"},
                 files={"impl-new.py": '"""hip impl via hipcc"""\n'
                                       '// #include <hip/hip_runtime.h>\n'
                                       'HIP_SRC = "hipcc -O3"\n'})
    assert _lang_probs(card, "impl-new") == []


if __name__ == "__main__":
    unittest.main()


# ── ⑤ nextstep：假 hip 声明不能骗过「已有 hip 候选」判断 ──────────
@pytest.mark.slow
def test_nextstep_real_hip_filter(tmp_path):
    """把 Triton 候选写成 language: hip 不该让 next 认为已有 hip 候选。"""
    import importlib.util
    import sys
    from pathlib import Path
    ENGINE = REPO / "Plugins/ops/engine"
    spec = importlib.util.spec_from_file_location(
        "_ns_force_hip", str(ENGINE / "nextstep.py"))
    ns = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ns
    spec.loader.exec_module(ns)
    card = _card(tmp_path, {"id": "fake", "level": "P1",
                            "direction": "baseline", "status": "pending",
                            "variant": "fake", "language": "hip"},
                 files={"fake.py": "import triton\\n",
                        "real.py": '"""hipcc"""\\nHIP_SRC = "#include <hip/hip_runtime.h>"\\n'})
    got = ns._real_hip_candidates(card, [
        {"id": "fake", "variant": "fake", "language": "hip"},
        {"id": "real", "variant": "real", "language": "hip"},
    ])
    assert [c["id"] for c in got] == ["real"], got


# ── ⑥ HIP 脚手架：构建配方参考 hbird-gemm（业主指定）────────────
def _case_test_hip_scaffold_uses_hbird_recipe():
    card = REPO / "Plugins/ops/skills/op-moe-layer-l1"
    k = card / "kernels"
    assert (k / "build.sh").is_file()
    assert (k / "moe_ops.cpp").is_file()
    assert (k / "README.md").is_file()
    sh = (k / "build.sh").read_text(encoding="utf-8")
    assert "/opt/dtk/bin/aicc" in sh, "编译器要按 hbird-gemm 用 aicc"
    assert "--offload-arch=gfx938" in sh or "ARCH" in sh
    assert "-support-768-vgprs=true" in sh, "768-VGPR 模式与驻留直接相关"
    readme = (k / "README.md").read_text(encoding="utf-8")
    assert "/workspace/hbird-gemm" in readme
    assert "grouped_fp8.hip" in readme


# ── ⑦ 语言晋升「快速公路」：HIP 变体/候选/脚手架已预置 ───────────
def _case_test_hip_fastlane_preregistered():
    """强制 hip 时 agent 不应再做接线路（ctypes/注册/登记）——只填 kernel。"""
    card = REPO / "Plugins/ops/skills/op-moe-layer-l1"
    common = (card / "_common.py").read_text(encoding="utf-8")
    assert '"impl-hip-native"' in common
    assert "_load_impl_hip_native" in common
    assert (card / "baselines/impl-hip-native.py").is_file()
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    cand = [c for c in doc["candidates"] if str(c.get("id")) == "impl-hip-native"]
    assert len(cand) == 1, cand
    c = cand[0]
    assert c.get("language") == "hip", c
    assert c.get("action_class") == "raise-concurrency", c
    assert "；" not in str(c.get("change_scope") or ""), "change_scope 必须单一改动（无分号）"
    assert (c.get("cost_account") or {}).get("verdict") == "net_positive", c
    ns = (REPO / "Plugins/ops/engine/nextstep.py").read_text(encoding="utf-8")
    assert "fast_lane=" in ns and "ctx_engine_path" in ns


def _case_test_forced_hip_prefers_segment_candidate():
    """卡里有 pending 的 impl-hip-gemm1（language hip）时，优先分段替换而不是整层。"""
    import importlib.util as _ilu
    import sys as _sys
    card = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"
    spec = _ilu.spec_from_file_location(
        "_ns_seg_test", str(REPO / "Plugins/ops/engine/nextstep.py"))
    ns = _ilu.module_from_spec(spec)
    _sys.modules[spec.name] = ns
    spec.loader.exec_module(ns)
    plan = ns.plan_next(card)
    det = plan.get("detail") or {}
    if det.get("tag") in (None, ""):
        return                                    # 真实卡状态可能已变（方向封/无 pending），软跳过
    # 2026-12-05：断言要接受 **impl-hip-gemm1 系列**，不能锁死一个精确名。
    # 实测 attempt-56 自己新建了 `impl-hip-gemm1-lds`（LDS 读形态变体）并回写了
    # candidates.yaml —— 这条测试就红了，但语义上它仍然满足「优先分段候选」。
    # 锁死精确名会把「agent 迭代出同族新变体」误判成回归。
    tag = str(det.get("tag") or "")
    assert tag.startswith("impl-hip-gemm1"), (
        "强制 HIP 应优先分段候选（impl-hip-gemm1 系列）：%r" % (det,))


@pytest.mark.slow
def test_module_cases():
    run_function_cases([
        ("test_hip_scaffold_uses_hbird_recipe", _case_test_hip_scaffold_uses_hbird_recipe),
        ("test_hip_fastlane_preregistered", _case_test_hip_fastlane_preregistered),
        ("test_forced_hip_prefers_segment_candidate", _case_test_forced_hip_prefers_segment_candidate),
    ])
