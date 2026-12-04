#!/usr/bin/env python3
"""op-flash-mla 的精度适配器（供 `loop.py run` 的精度门消费）。

契约（`engine/loop.py::ADAPTER_ACC`）：
    {"qscale": {"1": {"ref_absmax": ..., "rows": [{"tag","max_abs","nonfinite"}, ...]}}}

本卡的精度判据来自 `contract.yaml`：
    vs_fp32_ref:    max_abs 2.0e-3 / cosine 0.9999
    variant_vs_variant: max_abs 3.0e-3（不要求逐位一致 —— MLA 的输出是 fp16/bf16，
                   两个实现的舍入路径天然不同）

⚠️ 这里**不是 ULP 门**。原版对 bf16 输出算 ULP 会得出 423 ULP 这种无意义的数：
bf16 只有 8 位尾数，1 ULP 的相对差就有 0.4%，拿 ULP 判 bf16 会把所有正确实现
判死。所以本文件只报 max_abs / cosine，由 contract 的绝对容差裁决。

用法：
    python3 bench/acc_probe.py hip-glm-maxn32 --json out.json --shape decode-glm53
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from _common import (  # noqa: E402
    build_inputs, compare, load_shape, ref_fp32_chunked, sm_scale_for,
    get_runner, dims_from_params,
)

DEFAULT_SHAPE = "decode-glm53"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="*", help="要测的变体名（缺省 = 卡片默认）")
    ap.add_argument("--json", required=True)
    ap.add_argument("--shape", default=DEFAULT_SHAPE)
    ap.add_argument("--s", type=int, default=None)
    ap.add_argument("--skv", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    shape = load_shape(a.shape)
    params = dict(shape.get("params") or {})
    if a.s:
        params["S"] = a.s
    if a.skv:
        params["SKV"] = a.skv
    d_qk, d_v, _ = dims_from_params(params)
    scale = sm_scale_for(params)

    q, kv, idx, meta = build_inputs(params, seed=a.seed)
    ref = ref_fp32_chunked(q, kv, idx, sm_scale=scale, d_v=d_v)
    ref_absmax = float(ref.abs().max())

    rows = []
    for tag in a.tags:
        try:
            run = get_runner(tag, d_v=d_v, sm_scale=scale)
            out = run(q, kv, idx)
            torch.cuda.synchronize()
            m = compare(out.float(), ref)
            rows.append({"tag": tag, "max_abs": float(m["max_abs"]),
                         "cosine": float(m["cosine"]),
                         "nonfinite": int((~torch.isfinite(out.float())).sum().item()),
                         "ms": None})
        except Exception as e:                       # noqa: BLE001
            rows.append({"tag": tag, "max_abs": None, "cosine": None,
                         "nonfinite": None, "error": "%s: %s" % (type(e).__name__, e)})

    payload = {
        "card": "op-flash-mla",
        "shape_name": a.shape,
        "params": {k: v for k, v in params.items()},
        "pool_mb": meta.get("pool_mb"),
        "qscale": {"1": {"ref_absmax": ref_absmax, "rows": rows}},
    }
    Path(a.json).write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    for r in rows:
        if r.get("max_abs") is None:
            print("%-20s 失败: %s" % (r["tag"], r.get("error", "")))
        else:
            print("%-20s max_abs=%.5f cosine=%.7f nonfinite=%d"
                  % (r["tag"], r["max_abs"], r["cosine"], r["nonfinite"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
