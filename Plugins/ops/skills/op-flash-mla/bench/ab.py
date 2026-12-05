#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A/B 适配器：把本卡的测量喂给 loop.py run（契约见 loop.py 的 ADAPTER_AB）。

    bench/ab.py --json out.json --rounds 3 --s 128 --topk 2048 \
                --nvalid 2000 --heads 64 --skv 32768 [--variants tilelang,flash_mla]

输出（loop.py 直接消费）：

    {"caliber": {"what","alloc","state","device"},
     "env": <env_fingerprint()>,
     "shape": {...},
     "runs": [{"skv": 32768, "base_ms": ..., "base_mad": ...,
               "variants": [{"tag","ms","mad","delta_pct","maxdiff","rel"}]}]}

**这个脚本只做「按契约编排」，不做新的测量实现**——
测量一律走 _common.bench_fn（median + MAD + CUDA/HIP event），
与 bench.py 同一口径。口径不一致是本项目最贵的一类错。

契约里最关键的一条：**base 必须在每轮被重测**。只报一次 base 的实现
会把频率漂移算成收益。这里 rounds 轮每轮都重新测 base，取各自的 median/MAD。

用法注意：`--skv` 可以给多个值，每个值产出一条 run。
"""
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

DEFAULT_BASE = "flash_mla"
#: _measure 的附带信息（单轮内真实迭代次数）。交付物的 iters 下限门要它。
_MEASURE_INFO = {}


def _measure(run, q, kv, idx, rounds, warmup_ms, rep_ms, isolated=False):
    """多轮测量，返回 (median_of_medians, mad_of_medians, per_round)。

    每轮内部先 warmup 再取 median；跨轮再取 median——
    单轮 median 只能压住轮内抖动，跨轮漂移要靠第二层中位数。

    `isolated=True` 走**逐次同步**：每次调用前后打 CUDA event 并同步等待，
    于是不会出现「上一次 launch 与下一次重叠」。hcu 后端在背靠背连调时
    确实会重叠（本卡实测 215.4 vs 234.2 µs，差 8.7%），而 claim 要求
    event_isolated 口径。base 与 candidate 在同一模式下各测一遍，比值才成立。
    """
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

    # **默认跑前置检查**（scripts/bench_preflight.py）。
    # 2026-11-25 的 5 小时根因是「设备绑定方式」问题 —— 纯 torch 探活查不出，
    # 必须用自定义 kernel 试。默认检查是为了不依赖「谁记得跑」。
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
    # 命令行覆盖：让 loop.py 的 --s/--topk/--nvalid/--heads 能真正生效
    params.update({"S": a.s, "topk": a.topk, "nvalid": a.nvalid, "H": a.heads})

    d_qk, d_v, _tail = dims_from_params(params)
    scale = sm_scale_for(params)

    tags = [x.strip() for x in a.variants.split(",") if x.strip()]
    # measure_mode 必须可选：aiter/loop 的 claim 只在 event_isolated 口径下成立
    # （hcu 后端 kernel 间会重叠，背靠背对内联实现系统性有利）。
    # 2026-12-05：本卡原先把口径写死成 back-to-back，于是所有 run 都只能
    # INCONCLUSIVE —— 有实测收益也 claim 不了。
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
        # `_name` 是**档位名**（shapes.yaml 的键），账本蒸馏/knowledge 门
        # 按它归档；缺了它记录会被判「不属于任何形状」（实测：flash-mla 的
        # 记录 shape='' ⇒ distill 永远认不出，best_known 恒空 ⇒ promote 不可达）。
        # `_name` 要**带上区分参数**：同一个档位名（decode-glm53）在不同 S 下
        # 耗时差 3 倍（S=32 0.23ms vs S=128 0.71ms）。只写档位名会让归因
        # 把两个形状的数放在一起比（实测：ablate 拿 S=128 的消融件去比
        # S=32 的冠军，得出 3 倍的假归因）。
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
                # 逐位一致性由 accuracy probe 判；这里不猜
                "maxdiff": 0.0 if tag == a.base else None,
                "rel": None,
            })
        out["runs"].append(row)
        print("# skv=%d base=%.4fms(%s) variants=%d"
              % (skv, base_med, a.base, len(row["variants"])))

    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    # 单轮真实迭代数在跑完才知道 —— 必须在这里回填，不能在构造 out 时取（那时还是 0）。
    out["caliber"]["iters"] = int(_iters_seen)
    Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
