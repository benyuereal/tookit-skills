#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""judge（生成物）。用法唯一：

    python3 judge.py --shape <name> --json <out.json> [--variant <name>]
"""
import argparse
import json
import sys
from pathlib import Path

CARD = Path(r"/workspace/tookit-skills/Plugins/ops/skills/op-silu-mul")
ENGINE = Path(r"/workspace/tookit-skills/Plugins/ops/engine")
sys.path.insert(0, str(CARD))
# engine/ 放在末尾：卡片自带的同名模块仍然优先，只在卡片没有 `_loader.py` 时
# 才命中引擎那一份（正常情况下一定命中）。
if str(ENGINE) not in sys.path:
    sys.path.append(str(ENGINE))

import torch  # noqa: E402


def _load_common():
    """加载卡的 `_common.py`（key `_judge_common`，带 `sys.modules` 缓存）。"""
    import _loader
    return _loader.load_module("_judge_common", CARD / "_common.py")


def _params(shape_key):
    try:
        import yaml
        data = yaml.safe_load((CARD / "shapes.yaml").read_text(encoding="utf-8")) or {}
    except Exception:
        import sys as _s
        _s.path.insert(0, str(Path(r"/workspace/tookit-skills") / "scripts"))
        from opverify import parse_yaml
        data = parse_yaml((CARD / "shapes.yaml").read_text(encoding="utf-8")) or {}
    key = shape_key if shape_key in data else next(iter(data))
    return key, dict((data.get(key) or {}).get("params") or {})


def _ulp(a, b):
    """bf16 量级的 ULP 误差（粗略但可复现：|a-b| / spacing(ref)）。"""
    ref = a.float()
    eps = torch.finfo(torch.bfloat16).eps
    spacing = ref.abs().clamp_min(1e-30) * eps
    return float((a.float() - b.float()).abs().div(spacing).max().item()) if a.numel() else 0.0


def _cos(a, b):
    a = a.float().flatten()
    b = b.float().flatten()
    na = a.norm()
    nb = b.norm()
    if float(na) == 0.0 or float(nb) == 0.0:
        return 0.0
    return float(torch.dot(a, b) / (na * nb))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="s0")
    ap.add_argument("--json", default=None)
    ap.add_argument("--variant", default=None, help="被测变体；缺省用 ref-heavy 自检")
    a = ap.parse_args(argv)
    C = _load_common()
    key, params = _params(a.shape)
    try:
        inp = C.build_inputs(params, seed=0, device="cpu")
    except TypeError:
        inp = C.build_inputs(params, seed=0)
    args = inp[:-1] if (inp and isinstance(inp[-1], dict)) else inp
    ref = C.reference(*args, params=params) if hasattr(C, "reference") else None
    if ref is None:
        raise SystemExit("卡片没有 reference()，judge 无法校准")
    ref = ref[0] if isinstance(ref, tuple) else ref
    if a.variant:
        runner = C.get_runner(a.variant, **(C.runner_kwargs(params)
                                            if hasattr(C, "runner_kwargs") else {}))
        got = runner(*args)
    else:
        got = ref
    got = got[0] if isinstance(got, tuple) else got
    nonfinite = int((~torch.isfinite(got)).sum().item())
    d = {"shape": key,
         "max_ulp": 0.0 if got is ref else _ulp(got, ref),
         "cosine": 1.0 if got is ref else _cos(got, ref),
         "nonfinite": nonfinite,
         "ref_absmax": float(ref.abs().max().item()) if ref.numel() else 0.0,
         "evidence_kind": r"vendor_library"}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(d, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
