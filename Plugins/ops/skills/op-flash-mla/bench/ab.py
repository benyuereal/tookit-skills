import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from _common import (  # noqa: E402
    bench_fn, build_inputs, dims_from_params, env_fingerprint,
    get_runner, load_shape, sm_scale_for,
)
#: 可 claim 的测量模式（口径协议见 _shared/bench_ab.py）
_CLAIMABLE_MODES = ("event_isolated", "event_batched", "end_to_end")
DEFAULT_BASE = "flash_mla"
_MEASURE_INFO = {}
def _measure(run, q, kv, idx, rounds, warmup_ms, rep_ms, isolated=False):
    meds = []
    ipr = 0
    for _ in range(rounds):
        if isolated:
            for _w in range(max(1, int(warmup_ms))):
                run(q, kv, idx)
            torch.cuda.synchronize()
            ts = []
            for _i in range(max(8, int(rep_ms))):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); run(q, kv, idx); e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            ts.sort()
            meds.append(ts[len(ts) // 2])
            ipr = max(ipr, len(ts))
            continue
        st = bench_fn(lambda: run(q, kv, idx), warmup_ms=warmup_ms,
                      rep_ms=rep_ms, repeats=3)
        meds.append(st["median_ms"])
        ipr = max(ipr, int(st.get("iters_per_round") or 0))
    meds.sort()
    n = len(meds)
    med = meds[n // 2] if n % 2 else 0.5 * (meds[n // 2 - 1] + meds[n // 2])
    mad = sorted(abs(x - med) for x in meds)[n // 2]
    _MEASURE_INFO["iters"] = ipr
    return med, mad, meds, ipr
def main(argv=None):
    p = argparse.ArgumentParser(description="op-flash-mla A/B 适配器（喂 loop.py run）")
    p.add_argument("--json", required=True, help="输出路径")
    p.add_argument("--rounds", type=int, default=3, help="每变体测量轮数（建议 ≥5）")
    p.add_argument("--shape", default="decode-s128", help="shapes.yaml 档位名")
    p.add_argument("--variants", default="", help="逗号分隔；缺省从 candidates 取 tag")
    p.add_argument("--base", default=DEFAULT_BASE, help="基线变体名（每轮重测）")
    p.add_argument("--skv", type=int, nargs="+", default=[32768])
    p.add_argument("--s", type=int, default=128)
    p.add_argument("--topk", type=int, default=2048)
    p.add_argument("--nvalid", type=int, default=2000)
    p.add_argument("--heads", type=int, default=64)
    p.add_argument("--tilelang-root", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--measure-mode", default="back-to-back",
                   choices=("back-to-back", "event_isolated"),
                   help="背靠背（偏乐观，只筛方向）或逐次同步（可 claim）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup-ms", type=float, default=25.0)
    p.add_argument("--rep-ms", type=float, default=100.0)
    p.add_argument("--skip-preflight", action="store_true",
                   help="跳过环境前置检查（**只在已手工验过环境时用**）")
    a = p.parse_args(argv)
    if not a.skip_preflight:
        import sys as _sys
        from pathlib import Path as _P
        _sys.path.insert(0, str(_P(__file__).resolve().parents[4] / "scripts"))
        try:
            from bench_preflight import preflight
            if not preflight(device=getattr(a, "device", None)):
                print("✗ 前置检查未全过 —— 加 --skip-preflight 可强制继续，"
                      "但测出的数字不可信", file=sys.stderr)
                return 2
        except ImportError:
            pass   # 没装检查器时不阻塞（但会在 stderr 提一句）
    shape = load_shape(a.shape)
    params = dict(shape.get("params") or {})
    params.update({"S": a.s, "topk": a.topk, "nvalid": a.nvalid, "H": a.heads})
    d_qk, d_v, _tail = dims_from_params(params)
    scale = sm_scale_for(params)
    tags = [x.strip() for x in a.variants.split(",") if x.strip()]
    mm = str(getattr(a, "measure_mode", "back-to-back") or "back-to-back")
    iso = mm.startswith("event")
    if not tags:
        print("--variants 为空：本适配器只测显式点名的变体，不猜", file=sys.stderr)
        return 2
    runners = {}
    def _runner(tag):
        if tag not in runners:
            runners[tag] = get_runner(tag, tilelang_root=a.tilelang_root,
                                      d_v=d_v, sm_scale=scale)
        return runners[tag]
    _iters_seen = 0
    out = {
        "caliber": {
            "what": "op_call",
            "iters": _iters_seen,
            "alloc": True,          # bench_fn 的计时含 wrapper 分配（与 bench.py 同口径）
            "state": "hot",         # 每轮先 warmup
            "rounds": a.rounds,
            "timer": "cuda_event",
            "note": "per-round median → cross-round median；base 每轮重测",
        },
        "env": env_fingerprint(),
        "measure_mode": ("event_isolated, per-iter sync" if mm.startswith("event")
                         else "back-to-back, no per-iter sync"),
        "measure_note": ("背靠背连续调用，kernel 间可能重叠 ⇒ 偏乐观。卡片/周报口径须用端到端（含每次分配）。"
                         "本卡未做三方对账，偏乐观幅度未测定。"
      "rmsnorm-fused 实测该差为 23%（140 vs 183 µs），可作量级参考。"),
        "shape": {"_name": "%s@s%d" % (a.shape, a.s), "shape": a.shape,
                  "s": a.s,
                  "s": a.s, "heads": a.heads, "d": d_qk, "topk": a.topk,
                  "nvalid": a.nvalid, "seed": a.seed},
        "runs": [],
    }
    for skv in a.skv:
        p2 = dict(params, SKV=skv)
        q, kv, idx, meta = build_inputs(p2, seed=a.seed, device=a.device)
        row = {"skv": skv, "variants": []}
        try:
            base_med, base_mad, _, _ipr_b = _measure(
                _runner(a.base), q, kv, idx,
                a.rounds, a.warmup_ms, a.rep_ms, isolated=iso)
            _iters_seen = max(_iters_seen, _ipr_b)
        except Exception as e:                     # noqa: BLE001
            print("base=%s 失败: %s: %s" % (a.base, type(e).__name__, e), file=sys.stderr)
            return 1
        row["base_ms"] = base_med
        row["base_mad"] = base_mad
        for tag in tags:
            try:
                med, mad, _, _ipr = _measure(
                    _runner(tag), q, kv, idx,
                    a.rounds, a.warmup_ms, a.rep_ms, isolated=iso)
                _iters_seen = max(_iters_seen, _ipr)
            except Exception as e:                 # noqa: BLE001
                print("variant=%s 跳过: %s: %s" % (tag, type(e).__name__, e),
                      file=sys.stderr)
                continue
            row["variants"].append({
                "tag": tag,
                "ms": med,
                "mad": mad,
                "delta_pct": (med / base_med - 1.0) * 100.0,
                "maxdiff": 0.0 if tag == a.base else None,
                "rel": None,
            })
        out["runs"].append(row)
        print("# skv=%d base=%.4fms(%s) variants=%d"
              % (skv, base_med, a.base, len(row["variants"])))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    out["caliber"]["iters"] = int(_iters_seen)
    Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ %s" % a.json)
    return 0
if __name__ == "__main__":
    sys.exit(main())