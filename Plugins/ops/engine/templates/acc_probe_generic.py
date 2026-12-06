#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用精度适配器（loop.py 的 ADAPTER_ACC 契约）—— 由 op_bootstrap 生成。

## 为什么必须有它

    if not a.no_acc and (card / acc_adapter).exists():

## 契约

    {"qscale": {"1": {"ref_absmax": <float>, "rows": [
        {"tag": "...", "max_abs": <float>, "mean_abs": <float>,
         "cosine": <float>, "max_ulp": <float>, "nonfinite": 0}, ...]}}}

## 判据用 ULP 而不是固定 max_abs

## 这个文件是**模板**
"""
import argparse
import os
import json
import sys
from pathlib import Path

CARD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CARD))
# 卡必须落在仓库树里：往外找 `<repo>/scripts/opverify.py`。
# 找不到时**说清楚**，不要用 parents[4] 兜底 —— 树浅一层就抛 IndexError，
# 复现的人只看到 "IndexError: 4"，不知道该把卡放回仓库（2026-12-02 实测）。
_root = next((q for q in CARD.parents if os.path.isfile(os.path.join(str(q), "scripts", "opverify.py"))), None)
if _root is None:
    raise RuntimeError(
        "卡必须在仓库树内（找不到 <repo>/scripts/opverify.py）：%s —— "
        "把卡放到 <repo>/Plugins/ops/skills/ 下再跑" % CARD)
sys.path.insert(0, str(_root / "scripts"))

import torch  # noqa: E402
import _common as C  # noqa: E402


def _ulp_worst(got, ref):
    """最差 ULP。多输出取最差那份 —— 一份合格掩盖不了另一份不合格。"""
    if isinstance(got, (tuple, list)):
        worst = 0.0
        for a, b in zip(got, ref):
            worst = max(worst, _ulp_worst(a, b))
        return worst
    af, bf = got.float(), ref.float()
    d = (af - bf).abs()
    mag = torch.maximum(af.abs(), bf.abs())
    nz = mag > 0
    if not bool(nz.any()):
        return 0.0
    # 逐元素算 ULP：先在全张量上算 exp，再只在非零处取用。
    _, exp = torch.frexp(mag.clamp_min(torch.finfo(torch.float32).tiny))
    ulp = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp - 8)
    return float((d / ulp.clamp_min(1e-30))[nz].max())


def _stats(got, ref):
    """max_abs / mean_abs / cosine，多输出取最差。"""
    if isinstance(got, (tuple, list)):
        w = {"max_abs": 0.0, "mean_abs": 0.0, "cosine": 1.0}
        for a, b in zip(got, ref):
            m = _stats(a, b)
            w["max_abs"] = max(w["max_abs"], m["max_abs"])
            w["mean_abs"] = max(w["mean_abs"], m["mean_abs"])
            w["cosine"] = min(w["cosine"], m["cosine"])
        return w
    af, bf = got.float(), ref.float()
    d = (af - bf).abs()
    denom = af.norm() * bf.norm()
    cos = float((af.flatten() @ bf.flatten()) / denom) if denom > 0 else 1.0
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "cosine": cos}


def _nonfinite(got):
    if isinstance(got, (tuple, list)):
        return sum(_nonfinite(x) for x in got)
    return int((~torch.isfinite(got.float())).sum())


def _call_ref(inp, params):
    """
    调本卡的参考实现。
    """
    try:
        return C.reference(*inp, params=params)
    except TypeError:
        return C.reference(*inp)


def main(argv=None):
    ap = argparse.ArgumentParser(description="__OP__ 的精度探针")
    ap.add_argument("tags", nargs="*", help="变体名（逗号分隔也接受）")
    ap.add_argument("--json", required=True, help="输出路径")
    ap.add_argument("--shape", default="s0", help="shapes.yaml 的档位名")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    # loop.py 在卡没声明 defaults.acc_args 时会退回 sparse-mla 的参数
    # （--qscale / --skv）。那些对逐元素/归约类算子没有意义，但不能因此报错 ——
    # 报错会让 acc 静默为空，回到「能跑但拿不出结论」的老问题。
    ap.add_argument("--qscale", nargs="*", default=None)
    ap.add_argument("--skv", default=None)
    a, _unknown = ap.parse_known_args(argv)

    tags = []
    for t in a.tags:
        tags.extend(x.strip() for x in str(t).split(",") if x.strip())
    if not tags:
        print("没有指定变体：本探针只测点名的变体，不猜", file=sys.stderr)
        return 2

    shape = C.load_shape(a.shape)
    params = dict(shape.get("params") or {})
    kw = C.runner_kwargs(params) if hasattr(C, "runner_kwargs") else {}
    inp = C.build_inputs(params, seed=a.seed, device=a.device)
    ref = _call_ref(inp, params)

    ref_absmax = 0.0
    for x in (ref if isinstance(ref, (tuple, list)) else (ref,)):
        ref_absmax = max(ref_absmax, float(x.float().abs().max()))

    rows = []
    for tag in tags:
        try:
            # build_inputs 约定返回 (…输入, meta)；meta 不能当位置参数传给
            # reference（否则 `reference() got multiple values for 'params'`，
            # 实测 2026-11-28 新卡精度探针就是这么挂的）。
            _args = inp[:-1] if (inp and isinstance(inp[-1], dict)) else inp
            got = C.get_runner(tag, **kw)(*_args)
        except Exception as e:                  # noqa: BLE001
            # 单个变体跑不起来不是整份探针的失败：记录 nonfinite=-1 让
            # loop.py 那边能看到"这个 tag 没测成"，而不是假装它过了。
            print("variant=%s 跳过: %s: %s" % (tag, type(e).__name__, e),
                  file=sys.stderr)
            rows.append({"tag": tag, "max_abs": float("inf"), "mean_abs": float("inf"),
                         "cosine": 0.0, "max_ulp": float("inf"), "nonfinite": -1})
            continue
        st = _stats(got, ref)
        rows.append({"tag": tag, "max_abs": st["max_abs"],
                     "mean_abs": st["mean_abs"], "cosine": st["cosine"],
                     "max_ulp": _ulp_worst(got, ref),
                     "nonfinite": _nonfinite(got)})

    out = {"qscale": {"1": {"ref_absmax": ref_absmax, "rows": rows}}}
    Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print("# acc: %d 个变体，ref_absmax=%.4g" % (len(rows), ref_absmax))
    for r in rows:
        print("  %-14s max_abs=%.3e max_ulp=%.1f cosine=%.7f nonfinite=%d"
              % (r["tag"], r["max_abs"], r["max_ulp"], r["cosine"], r["nonfinite"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
