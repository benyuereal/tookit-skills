#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""优化策略分情况：按 baseline 后端 + **性能等级**决定要不要换语言。

业主 2026-12-05：
  「如果源码是 CUDA 已经性能很高，或者 hipBLAS，那就没必要换 HIP；
   比如 flash-mla 当然以 flash-mla 为基础优化，不可能再用 HIP 重写」
  「如果源码本身和 hip 是一个性能等级的，那就不需要换语言」

| # | 判据 |
|---|---|
| ① | triton 且 util < 阈值 → hip-rewrite（本卡：0.419 < 0.7） |
| ② | triton 但 util ≥ 阈值（已高性能档）→ native-tune（不换语言） |
| ③ | cuda → port-then-optimize（hipify 后按原结构优化，不重写） |
| ④ | hip / vendor_library → native-tune / vendor-tune |
| ⑤ | defaults.strategy / strategy_threshold 可覆盖 |
"""
import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
ST = REPO / "Plugins/ops/engine/strategy.py"


def _load():
    spec = importlib.util.spec_from_file_location("_strategy_test", str(ST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


S = _load()


def _card(tmp_path, backend="triton", achieved=90.0, achievable=214.0,
          base_tag="impl-x", evidence_kind="", defaults=None, name="op-x"):
    card = tmp_path / name
    (card / "baselines").mkdir(parents=True)
    (card / "baselines" / "base.json").write_text(json.dumps(
        {"base": base_tag, "ms": 0.15, "evidence_kind": evidence_kind}),
        encoding="utf-8")
    texts = {"triton": "import triton\n@triton.jit\n@triton.jit\n@triton.jit\n",
             "cuda": "#include <cuda_runtime.h>\ncudaMalloc\n__global__\n",
             "hip": "#include <hip/hip_runtime.h>\nhipLaunchKernelGGL\n",
             "vendor": "import lightop\nimport lightop.moe\n",
             "unknown": ""}[backend]
    (card / "baselines" / "kernels.py").write_text(texts, encoding="utf-8")
    (card / "roofline.json").write_text(json.dumps(
        {"achieved_tf": achieved, "achievable_tf": achievable}), encoding="utf-8")
    doc = {"defaults": defaults or {}, "candidates": [], "directions": []}
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    return card


def test_triton_low_util_hip_rewrite(tmp_path):
    d = S.detect(_card(tmp_path, achieved=90, achievable=214))
    assert d["backend"] == "triton", d
    assert d["strategy"] == "hip-rewrite", d
    assert d["performance"]["util"] < 0.7, d["performance"]


def test_triton_high_util_keeps_language(tmp_path):
    """源码已在高性能档（≥0.7）→ 不换语言（业主：不需要换）。"""
    d = S.detect(_card(tmp_path, achieved=180, achievable=214))
    assert d["strategy"] == "native-tune", d


def test_cuda_is_port_then_optimize(tmp_path):
    d = S.detect(_card(tmp_path, backend="cuda", base_tag="cuda-kernel"))
    assert d["strategy"] == "port-then-optimize", d


def test_hip_is_native_tune(tmp_path):
    d = S.detect(_card(tmp_path, backend="hip", base_tag="hip-glm"))
    assert d["strategy"] == "native-tune", d


def test_vendor_library_is_vendor_tune(tmp_path):
    d = S.detect(_card(tmp_path, backend="unknown", base_tag="impl-x",
                       evidence_kind="vendor_library"))
    assert d["strategy"] == "vendor-tune", d


def test_declared_strategy_and_threshold_override(tmp_path):
    d = S.detect(_card(tmp_path, achieved=90, achievable=214,
                       defaults={"strategy": "vendor-tune"}, name="a"))
    assert d["strategy"] == "vendor-tune", d
    d2 = S.detect(_card(tmp_path, achieved=100, achievable=214,
                        defaults={"strategy_threshold": 0.4}, name="b"))
    assert d2["strategy"] == "native-tune", d2
