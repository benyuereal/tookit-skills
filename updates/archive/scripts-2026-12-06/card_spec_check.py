#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""卡 vs 题面：检查「我们建模的算子」与「题面问的算子」是不是同一个。

## 为什么需要它（2026-11-30 的教训）

`op-moe-topk-gating` 把题面（`gating_output[M,64] → softmax → topk`，不归一化）
建模成了 `(x[M,H], W[E,H]) → x@Wᵀ → softmax → topk → 归一化`，E 还是 128。
于是引擎在"错题"上跑出了 -41.7% 的"胜利" —— 赢的是 GEMM 前的转换，
而题面里没有 GEMM。**引擎只会比较数字，不会问「这是不是同一道题」。**

本脚本补这一问：把卡的 `contract.yaml`/`shapes.yaml` 与题面规格逐条对，
不一致就 rc=1 并打印**具体哪个字段**不一致。

    python3 -I scripts/card_spec_check.py --card Plugins/ops/skills/op-moe-topk-gating \
        --spec scripts/specs/moe-gating-l1.yaml

判据是**结构比对**，不解自然语言：规格文件是人工从题面抄下来的机器可读版本
（抄错就是另一件事，需要人再核）。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def _load_yaml(p: Path) -> dict:
    try:
        import yaml
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:                                        # noqa: BLE001
        from opverify import parse_yaml
        return parse_yaml(p.read_text(encoding="utf-8")) or {}


#: dtype 别名：`fp32` / `float` / `float32` 是同一个东西。不归一化就会把
#: 正确的卡误判成「dtype 不一致」（2026-11-30 的假阳性 #1）。
_DTYPE_ALIAS = {
    "fp32": "float32", "float": "float32", "f32": "float32",
    "fp16": "float16", "half": "float16", "f16": "float16",
    "bf16": "bfloat16", "bfloat16": "bfloat16",
    "fp64": "float64", "double": "float64", "f64": "float64",
    "int8": "int8", "int16": "int16", "int32": "int32", "int64": "int64",
}


def _norm_dtype(s) -> str:
    t = str(s or "").strip().lower()
    return _DTYPE_ALIAS.get(t, t)


#: 否定短语：`w 不归一化` 不等于「要归一化」（假阳性 #2）。
_NEG = ("不归一化", "未归一化", "不进行归一化", "不做归一化", "不除以",
        "no-norm", "nonorm", "without normalization", "no normalization")


def _has_normalization(math_text: str) -> bool:
    """math 里**声称要归一化**吗？先剔掉否定短语再找关键词。"""
    t = str(math_text or "").lower()
    for neg in _NEG:
        t = t.replace(neg, "")
    return ("归一化" in t) or ("normalize" in t)


def check(spec: dict, contract: dict, shapes: dict) -> list[str]:
    """返回问题列表（空 = 一致）。只做可机检的几项。"""
    probs = []
    # 1) 输入集合与 dtype/形状
    spec_in = spec.get("inputs") or {}
    card_in = contract.get("shapes") or {}
    # 卡的 contract 把输入输出混在 shapes 里；按名字比对
    for name, meta in spec_in.items():
        if name not in card_in:
            probs.append("输入缺 `%s`（题面有、卡里没有）" % name)
            continue
        want = list(meta.get("shape") or [])
        got = list(card_in.get(name) or [])
        if len(want) != len(got):
            probs.append("`%s` 维数不同：题面 %s vs 卡 %s" % (name, want, got))
        else:
            # 常量列（E）必须一致；符号列（M/H）只比语义位置
            for i, (a, b) in enumerate(zip(want, got)):
                if isinstance(a, int) and isinstance(b, int) and a != b:
                    probs.append("`%s` 第 %d 维：题面 %d vs 卡 %d"
                                 % (name, i, a, b))
    # 卡里多出来的输入 = 把别的运算也算进来了（最常见：GEMM）。
    # 先扣掉题面的输出名（卡的 contract 把输入输出混在 `shapes` 里）。
    spec_out = set((spec.get("outputs") or {}).keys())
    # 卡侧的输出命名可能不同（topk_w vs topk_weights），按名字特征再兜一层
    _out_like = re.compile(r"(idx|index|weight|^w$|_w$|^out|^y$)", re.I)
    extra = [k for k in card_in
             if k not in spec_in and k not in spec_out
             and not _out_like.search(str(k))]
    if extra:
        probs.append("卡里多出输入 %s —— 题面这算子没有这些输入"
                     "（常见原因：把 GEMM 也算了进来）" % extra)

    # 2) dtype
    spec_dt = {k: str(v.get("dtype")) for k, v in spec_in.items()}
    card_dt = contract.get("dtypes") or {}
    for k, dt in spec_dt.items():
        if k in card_dt and _norm_dtype(card_dt[k]) != _norm_dtype(dt):
            probs.append("`%s` dtype：题面 %s vs 卡 %s" % (k, dt, card_dt[k]))

    # 3) 归一化（用 `_has_normalization`：先剥掉「不归一化」这类否定说法）
    norm = str(spec.get("normalization") or "none").lower()
    math_text = str(contract.get("math") or "")
    if norm == "none" and _has_normalization(math_text):
        probs.append("题面**不归一化**，但卡 math 写了归一化：%r" % math_text)

    # 4) 常量（E/K）：逐档检查，跳过 tiny（只做正确性自检）
    consts = spec.get("consts") or {}
    for sname, node in (shapes or {}).items():
        if sname == "tiny":
            continue
        params = dict((node or {}).get("params") or {})
        for k, v in consts.items():
            # 题面 `K` ↔ 卡里 `TOPK` 是同一个常量，别名要认
            for alias in ((k, k.upper(), "TOPK") if k.upper() == "K" else (k,)):
                if alias in params:
                    if int(params[alias]) != int(v):
                        probs.append("常量 `%s`（形状 %s）：题面 %s vs 卡 %s"
                                     % (k, sname, v, params[alias]))
                    break
    return probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True)
    ap.add_argument("--spec", required=True)
    a = ap.parse_args(argv)
    card = Path(a.card)
    spec = _load_yaml(Path(a.spec))
    contract = _load_yaml(card / "contract.yaml")
    shapes = _load_yaml(card / "shapes.yaml")
    probs = check(spec, contract, shapes)
    print("卡：%s\n题面：%s（%s）" % (card, spec.get("id"), spec.get("op")))
    if not probs:
        print("✓ 卡的建模与题面一致")
        return 0
    print("✗ 有 %d 处不一致 —— 这张卡测的不是题面问的算子：" % len(probs))
    for p in probs:
        print("  - " + p)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
