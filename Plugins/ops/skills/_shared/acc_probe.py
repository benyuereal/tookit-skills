import argparse
import json
from pathlib import Path
def _ulp_worst(got, ref):
    """最差 ULP；多输出取最差那份。"""
    import torch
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
    import torch
    if isinstance(got, (tuple, list)):
        return sum(_nonfinite(x) for x in got)
    return int((~torch.isfinite(got.float())).sum())
def _call_ref(C, inp, params):
    """两种参考签名都要能吃：reference(*inputs, params=...) / reference(*inputs)。"""
    try:
        return C.reference(*inp, params=params)
    except TypeError:
        return C.reference(*inp)
def parse_args(argv=None, description="精度探针"):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("tags", nargs="*", help="变体名（逗号分隔也接受）")
    ap.add_argument("--json", required=True, help="输出路径")
    ap.add_argument("--shape", default="s0", help="shapes.yaml 的档位名")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--qscale", nargs="*", default=None)
    ap.add_argument("--skv", default=None)
    a, _unknown = ap.parse_known_args(argv)
    return a
def run(argv, card):
    a = parse_args(argv)
    import sys
    sys.path.insert(0, str(card))
    import _common as C  # noqa: E402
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
    ref = _call_ref(C, inp, params)
    ref_absmax = 0.0
    for x in (ref if isinstance(ref, (tuple, list)) else (ref,)):
        ref_absmax = max(ref_absmax, float(x.float().abs().max()))
    rows = []
    for tag in tags:
        try:
            args = inp[:-1] if (inp and isinstance(inp[-1], dict)) else inp
            got = C.get_runner(tag, **kw)(*args)
        except Exception as e:                  # noqa: BLE001
            print("variant=%s 跳过: %s: %s" % (tag, type(e).__name__, e), file=sys.stderr)
            rows.append({"tag": tag, "max_abs": float("inf"), "mean_abs": float("inf"),
                         "cosine": 0.0, "max_ulp": float("inf"), "nonfinite": -1})
            continue
        st = _stats(got, ref)
        rows.append({"tag": tag, "max_abs": st["max_abs"],
                     "mean_abs": st["mean_abs"], "cosine": st["cosine"],
                     "max_ulp": _ulp_worst(got, ref), "nonfinite": _nonfinite(got)})
    out = {"qscale": {"1": {"ref_absmax": ref_absmax, "rows": rows}}}
    Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("# acc: %d 个变体，ref_absmax=%.4g" % (len(rows), ref_absmax))
    for r in rows:
        print("  %-14s max_abs=%.3e max_ulp=%.1f cosine=%.7f nonfinite=%d"
              % (r["tag"], r["max_abs"], r["max_ulp"], r["cosine"], r["nonfinite"]))
    return 0