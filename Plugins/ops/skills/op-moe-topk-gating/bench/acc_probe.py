#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-moe-topk-gating 的精度适配器（loop.py 的 ADAPTER_ACC 契约）。

    python3 -I bench/acc_probe.py <tag> [<tag>...] --shape <shape> --json <out>

输出（与 rmsnorm 同结构）：
    {"qscale": {"1": {"ref_absmax": <float>, "rows": [
        {"tag","max_abs","mean_abs","cosine","max_ulp","nonfinite",
         "index_mismatch"} ...]}}}

本卡的特殊处：`topk_idx` 是**离散量**，数值容差对它无意义。
任何索引不一致都是真错误 —— 这里把 `max_ulp` 置为 1e9 让它必然判失败，
并在 `why` 里写明原因；不这么做就等于用权重容差掩盖索引错。
"""
import argparse
import json
import sys
from pathlib import Path

CARD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CARD))

import torch  # noqa: E402
import _common as C  # noqa: E402


def _ulp_worst(a, b):
    af, bf = a.float(), b.float()
    mag = torch.maximum(af.abs(), bf.abs())
    nz = mag > 0
    if not bool(nz.any()):
        return 0.0
    _, exp = torch.frexp(mag.clamp_min(torch.finfo(torch.float32).tiny))
    ulp = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp - 8)
    return float(((af - bf).abs() / ulp)[nz].max())


def _cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    na, nb = a.norm(), b.norm()
    if float(na) == 0 or float(nb) == 0:
        return 0.0
    return float(torch.dot(a, b) / (na * nb))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--shape", default="tiny")
    ap.add_argument("--json", default=None)
    # 引擎会按 sparse-mla 的习惯多传 --qscale/--skv；本卡用不到，忽略。
    a, _unknown = ap.parse_known_args(argv)

    shape = C.load_shape(a.shape)
    params = dict(shape.get("params") or {})
    kw = C.runner_kwargs(params) if hasattr(C, "runner_kwargs") else {}
    inp = C.build_inputs(params, seed=0, device="cuda")
    args = inp[:-1] if (inp and isinstance(inp[-1], dict)) else inp
    ref = C.reference(*args, params=params)
    rows = []
    ref_absmax = float(ref[0].abs().max()) if isinstance(ref, tuple) else \
        float(ref.abs().max())
    for tag in a.tags:
        got = C.get_runner(tag, **kw)(*args)
        if isinstance(got, tuple) and isinstance(ref, tuple):
            wdiff = (got[0].float() - ref[0].float()).abs()
            mism = int((got[1] != ref[1]).sum())
            row = {"tag": tag, "max_abs": float(wdiff.max()),
                   "mean_abs": float(wdiff.mean()),
                   "cosine": _cos(got[0], ref[0]),
                   "max_ulp": _ulp_worst(got[0], ref[0]),
                   "nonfinite": int((~torch.isfinite(got[0])).sum()),
                   "index_mismatch": mism}
            if mism:
                row["max_ulp"] = 1e9
                row["why"] = ("topk_idx 有 %d 处不一致 —— 离散量不容差，"
                              "直接判不可 claim" % mism)
        else:
            g = got[0] if isinstance(got, tuple) else got
            d = (g.float() - ref.float()).abs() if not isinstance(ref, tuple) else None
            row = {"tag": tag, "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                   "cosine": _cos(g, ref), "max_ulp": _ulp_worst(g, ref),
                   "nonfinite": int((~torch.isfinite(g)).sum()), "index_mismatch": 0}
        rows.append(row)
    doc = {"qscale": {"1": {"ref_absmax": ref_absmax, "rows": rows}}}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    print(json.dumps(doc, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
