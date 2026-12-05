#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""公式推导 → 生成 HIP kernel 框架（业主批准：可加自动生成，但只生成框架）。

| # | 判据 |
|---|---|
| ① | 生成的框架带**推导依据**（measured/TF/VGPR 预算/占用率上限） |
| ② | tile/loop/launch 几何来自 derive_hip_plan（不是手写答案） |
| ③ | compute 段明确 TODO（mma/swizzle/pipeline），不伪装成优化实现 |
| ④ | 生成物能过 aicc 编译（可加载、可迭代） |
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CARD = REPO / "Plugins/ops/skills/op-moe-layer-l1"
GEN = CARD / "kernels/gen_hip_kernel.py"
BUILD = CARD / "kernels/build.sh"


def _load():
    sys.path.insert(0, str(CARD / "kernels"))
    spec = importlib.util.spec_from_file_location("_gen_hip_test", str(GEN))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load()


def test_renders_derivation_and_todo():
    text = G.render(CARD)
    assert "AUTO-GENERATED" in text
    assert "每线程 VGPR ≤" in text, text[:400]
    assert "TODO" in text and "mma" in text.lower()
    assert "derive_hip_plan" in text
    # 几何参数是打印出来的（来自推导），而不是空的
    assert "BM=" in text and "warps=" in text


def test_generated_framework_compiles(tmp_path):
    out_cpp = tmp_path / "moe_ops_gen.cpp"
    out_so = tmp_path / "libmoe_gen.so"
    r = subprocess.run([sys.executable, "-I", str(GEN), "--card", str(CARD),
                        "--out", str(out_cpp)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-600:]
    aicc = Path("/opt/dtk/bin/aicc")
    if not aicc.is_file():
        return                       # 无编译器环境跳过（CI/其它机器）
    import os
    env = dict(os.environ)
    env.update({"SRC": str(out_cpp), "OUT": str(out_so)})
    r2 = subprocess.run(["bash", str(BUILD)], env=env, capture_output=True,
                        text=True, timeout=300, cwd=str(CARD))
    assert r2.returncode == 0, (r2.stdout[-600:], r2.stderr[-600:])
    assert out_so.is_file() and out_so.stat().st_size > 1000


def test_generated_file_gitignored():
    gi = (REPO / ".gitignore").read_text(encoding="utf-8")
    assert "kernels/gen/" in gi, "生成物不应进 git"
