#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-roofline 全部模型的 `MODEL_SPEC` 契约（表驱动一份，替代 4 份复制类）。

## 为什么合并（C2 测试清理，2026-12-06）

`derive.py` 靠 `MODEL_SPEC` 动态分发模型；此前 attention-decode / matmul /
reduce-lastdim / sparse-mla 四个测试文件各自复制了一份 `TestModelSpec`
（同一组断言：字段齐全 / `fn == "analyze"` / `args` 落到 analyze 形参），
而 **elementwise / mqa-logits / grouped-gemm 三个模型完全没有这层守卫** ——
复制不但没有扩覆盖，还让新模型漏检。

本文件把契约收敛成一张表：**覆盖从 4 个模型扩到 7 个**，断言与旧副本逐条等价
（字段齐全 / fn 可调用 / args 可映射到签名 / peak+bound 枚举），并额外锁
「args 全部按位置传参时签名能 bind」（derive.py 动态调用的前提）。

按仓库 P0-F 的既有约定（见 `_case_matrix.py` 顶注：`pytest.mark.parametrize`
每个参数仍生成独立 item、不减少 collected 数），这里用表驱动 aggregate：
7 个模型 × 3 条断言全部收在 `test_module_cases` 一个 item 里，失败时逐 case
报模型名，**不新增 collected item**。

## 不锁什么

各模型的物理语义、预测锚点、合法性判定仍在各自的模型测试文件里（不并入本文件）。
"""
from __future__ import annotations

import functools
import importlib.util
import inspect
from pathlib import Path

from _case_matrix import run_function_cases

REPO = Path(__file__).resolve().parents[3]
SKILL = REPO / "Plugins/ops/skills/op-roofline"
MODELS_DIR = SKILL / "models"
DERIVE = SKILL / "derive.py"

#: model 文件名 → (MODEL_SPEC.fn, MODEL_SPEC.peak, MODEL_SPEC.bound)
MODELS = {
    "matmul.py": ("analyze", "bf16", "compute"),
    "reduce_lastdim.py": ("analyze", "bf16", "memory"),
    "attention_decode.py": ("analyze", "bf16", "memory"),
    "sparse_mla.py": ("analyze", "bf16", "mixed"),
    "elementwise.py": ("analyze", "bf16", "memory"),
    "mqa_logits.py": ("analyze", "fp8", "mixed"),
    "grouped_gemm.py": ("derive_grouped_gemm", None, "mixed"),
}

PEAKS = {"bf16", "fp16", "fp8", None}
BOUNDS = {"compute", "memory", "mixed"}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _model(fname: str):
    return _load(MODELS_DIR / fname, "_model_contract_" + fname[:-3])


def _derive():
    return _load(DERIVE, "_derive_models_contract")


# ── 每个模型的契约断言（等价于被删的 4 份 TestModelSpec）──────────────
def _case_model_spec_fields(fname: str):
    """MODEL_SPEC 必备字段齐全，且 fn/peak/bound 与表一致。"""
    m = _model(fname)
    spec = getattr(m, "MODEL_SPEC", None)
    assert isinstance(spec, dict), "%s 缺 MODEL_SPEC" % fname
    for key in ("fn", "args", "peak", "bound"):
        assert key in spec, "%s 的 MODEL_SPEC 缺 %s" % (fname, key)
    assert spec["fn"] == MODELS[fname][0], "%s: fn=%r" % (fname, spec["fn"])
    assert spec["peak"] == MODELS[fname][1], "%s: peak=%r" % (fname, spec["peak"])
    assert spec["bound"] == MODELS[fname][2], "%s: bound=%r" % (fname, spec["bound"])


def _case_fn_callable_args_map_to_signature(fname: str):
    """fn 必须可调用；args 必须能按 derive.py 的归一化规则落到函数形参上。

    归一化规则取自 derive.py 本身（`_norm_param_name`：小写 + 去尾部 `_`），
    所以本断言与真实分发路径同源，不是测试自己发明的规则。
    """
    m = _model(fname)
    spec = m.MODEL_SPEC
    fn = getattr(m, spec["fn"], None)
    assert callable(fn), "%s 的 MODEL_SPEC.fn=%r 不是可调用对象" % (fname, spec["fn"])
    assert spec["args"], "%s 的 MODEL_SPEC.args 为空（derive.py 不知道怎么喂参数）" % fname
    derive = _derive()
    params = set(inspect.signature(fn).parameters)
    by_norm = {derive._norm_param_name(k): k for k in params}
    for name in spec["args"]:
        assert derive._norm_param_name(name) in by_norm, (
            "%s 的 MODEL_SPEC.args 里的 %r 不在 %s 签名里（归一化后仍找不到）：%s"
            % (fname, name, spec["fn"], sorted(params)))


def _case_args_accept_positional_arguments(fname: str):
    """args 全部按位置传参时签名必须能 bind（不执行模型，只做签名匹配）。

    derive.py 的动态调用依赖「按 MODEL_SPEC 顺序喂参数」这一前提；参数漏了默认值
    或变成 keyword-only 时，这里先红，而不是等到 derive 里报 TypeError。
    """
    m = _model(fname)
    spec = m.MODEL_SPEC
    fn = getattr(m, spec["fn"])
    try:
        inspect.signature(fn).bind(*([None] * len(spec["args"])))
    except TypeError as exc:  # pragma: no cover - 只在契约破坏时触发
        raise AssertionError(
            "%s：MODEL_SPEC.args（%d 个）不能按位置 bind 到 %s 签名：%s"
            % (fname, len(spec["args"]), spec["fn"], exc))


def _case_peak_and_bound_are_legal_enums():
    """peak/bound 必须是消费方认识的枚举值（非法值会让下游分支静默走错）。"""
    for fname in MODELS:
        spec = _model(fname).MODEL_SPEC
        assert spec["peak"] in PEAKS, "%s: 非法 peak=%r" % (fname, spec["peak"])
        assert spec["bound"] in BOUNDS, "%s: 非法 bound=%r" % (fname, spec["bound"])


def _case_every_model_file_is_covered():
    """models/ 下每个公开模型都必须在 MODELS 表里（新模型不许绕过契约守卫）。"""
    on_disk = {p.name for p in MODELS_DIR.glob("*.py") if not p.name.startswith("_")}
    missing = on_disk - set(MODELS)
    extra = set(MODELS) - on_disk
    assert not missing, "models/ 下这些模型没有契约用例（请加进 MODELS 表）：%s" % sorted(missing)
    assert not extra, "MODELS 表里有不存在的模型文件：%s" % sorted(extra)


def _cases():
    out = []
    for fname in sorted(MODELS):
        out.append(("%s::model_spec_fields" % fname,
                    functools.partial(_case_model_spec_fields, fname)))
        out.append(("%s::fn_and_args_map_to_signature" % fname,
                    functools.partial(_case_fn_callable_args_map_to_signature, fname)))
        out.append(("%s::args_accept_positional" % fname,
                    functools.partial(_case_args_accept_positional_arguments, fname)))
    out.append(("peak_and_bound_are_legal_enums", _case_peak_and_bound_are_legal_enums))
    out.append(("every_model_file_is_covered", _case_every_model_file_is_covered))
    return out


def test_module_cases():
    run_function_cases(_cases())
