#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-moe-layer-l1-opt-nofeed 的 adapter（bootstrap 生成，**需要人工补齐 reference 的数学**）。

生成时间：2026-11-25
生成器：scripts/op_bootstrap.py

## 必须补的地方（否则正确性门跑不了）

1. `reference()` 里的数学 —— 现在只有形状占位，没有真实计算
2. `VARIANTS` —— 至少要有一个真实实现（库调用或手写）
3. `build_inputs()` 的数值分布 —— 要覆盖真实场景的取值范围

## 为什么 reference 不自动生成

参考实现是**正确性的唯一锚**。猜一个参考等于让整个门禁失去意义 ——
它会「通过」一个算错的实现，因为两边都错。
所以这里留占位符 + 让门禁拦住，而不是写一个能跑但不可信的版本。
"""
import torch
import os

# TODO(必填)：填真实实现名
VARIANTS = ("impl-f", "ref-heavy",)

INPUT_NAMES = ("x", "gate_w", "w1", "w3", "w2",)


def build_inputs(params, seed=0, device=None):
    """构造输入。TODO(必填)：按真实数值分布调整。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # TODO：按 --inputs 的语义构造
    raise NotImplementedError(
        "bootstrap 生成的 build_inputs 是空的 —— 必须先按真实分布实现，"
        "否则测出来的数字没有意义")


def reference(x, gate_w, w1, w3, w2, params=None):
    """fp32 参考。TODO(必填)：补真实数学。

    TODO: 写出数学（moe-layer-l1-opt-nofeed）
    """
    raise NotImplementedError(
        "bootstrap 生成的 reference 是空的。**不要跳过这一步** —— "
        "参考实现是正确性的唯一锚，猜一个会让整个门禁失去意义。")


def load_shape(arg=None):
    """读本卡 shapes.yaml。ab.py / loop.py 都靠它拿形状。

    bootstrap 以前不生成这个函数，新卡第一次 `loop.py run` 就报
    `module '_common' has no attribute 'load_shape'`（实测 2026-11-27）。
    """
    import sys as _sys
    from pathlib import Path as _P
    _root = next((q for q in _P(__file__).resolve().parents
                  if os.path.isfile(os.path.join(str(q), "scripts", "opverify.py"))), None)
    if _root is None:
        raise RuntimeError(
            "卡必须在仓库树内（找不到 <repo>/scripts/opverify.py）：%s" % __file__)
    _sys.path.insert(0, str(_root / "scripts"))
    from opverify import parse_yaml

    p = _P(__file__).resolve().parent
    target = (p / str(arg)) if (arg and (p / str(arg)).is_file()) else (p / "shapes.yaml")
    data = parse_yaml(target.read_text(encoding="utf-8"))
    key = arg if arg in data else next(iter(data))
    node = dict(data[key])
    node.setdefault("_name", key)
    return node


def runner_kwargs(params):
    return dict(params)


def get_runner(name, **kwargs):
    if name not in VARIANTS:
        raise ValueError("未知变体 %r（可选 %s）" % (name, " / ".join(VARIANTS)))
    if name == "impl-f":
        return _load_impl_f()
    if name == "ref-heavy":
        return lambda *a, **kw: reference(*a, params=kw)
    raise RuntimeError("变体 %r 的 adapter 尚未实现" % name)


def _load_impl_f():
    """冠军变体 impl-f：由 persist 从 attempt 源码持久化（baselines/impl-f.py）。"""
    import importlib.util as _ilu
    import sys as _s
    from pathlib import Path as _P

    base = _P(__file__).resolve().parent / "baselines"
    if str(base) not in _s.path:
        _s.path.insert(0, str(base))      # 实现可能依赖同目录的 kernels.py
    spec = _ilu.spec_from_file_location("_impl_f", base / "impl-f.py")
    m = _ilu.module_from_spec(spec)
    _s.modules["_impl_f"] = m
    spec.loader.exec_module(m)
    return lambda *a, **kw: m.moe_layer(*a)
