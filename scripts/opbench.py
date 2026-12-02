#!/usr/bin/env python3
"""opbench — 算子微基准的通用计时与统计工具（标准库优先，torch 可选）。

设计原则（见 Plugins/ops/skills/op-bench/SKILL.md）：
  1. GPU 侧计时用 CUDA/HIP event，不用 time.time()（异步 queue 只量到 launch）
  2. 一律多轮取中位数 + MAD，禁止「跑两次看着差不多」
  3. 显著性用 |Δ| > k × MAD，k 默认 3
  4. 地板判定按「达成率 ≥ 阈值」判 at_floor，阈值默认 85%

用法（库）：
    from opbench import bench_fn, timeit, significant, floor_status, emit_metric
    s = bench_fn(lambda: kernel(...), warmup_ms=25, rep_ms=100, repeats=3)
    t = timeit(lambda: kernel(...))          # 官方计时入口：计时 + 自动发收据
    ok, ratio, why = significant(base, s)
    print(floor_status(1020, 1200))

用法（自检，不需要 DCU）：
    python3 -I scripts/opbench.py --selftest
"""

import argparse
import json
import statistics
import sys
import time

DEFAULT_K = 3.0
DEFAULT_FLOOR_THRESHOLD = 0.85


# ---------------------------------------------------------------- 统计

def summarize(samples, unit="ms"):
    """中位数 + MAD（中位数绝对偏差）。samples 为同口径的逐轮耗时。"""
    xs = [float(x) for x in samples if x is not None]
    if not xs:
        return {"n": 0, "median_" + unit: None, "mad_" + unit: None}
    med = statistics.median(xs)
    mad = statistics.median([abs(x - med) for x in xs]) if len(xs) > 1 else 0.0
    return {
        "n": len(xs),
        "median_" + unit: med,
        "mad_" + unit: mad,
        "min_" + unit: min(xs),
        "max_" + unit: max(xs),
        "mean_" + unit: statistics.fmean(xs),
    }


def _as_median_mad(v, key="median_ms"):
    """接受 float 或 bench_fn 的返回 dict，统一取出 (median, mad)。"""
    if isinstance(v, dict):
        med = v.get(key)
        mad = v.get(key.replace("median_", "mad_"), 0.0) or 0.0
        return med, mad
    return float(v), 0.0


def significant(base, cand, k=DEFAULT_K, lower_is_better=True):
    """判定 cand 相对 base 的变化是否超出噪声。

    返回 (过门?, ratio, 说明)。ratio = cand/base 的耗时比：
      ratio < 1 表示 cand 更快（lower_is_better=True）。
    噪声门：|cand - base| <= k * max(mad_base, mad_cand) 视为无差异。
    """
    b, bmad = _as_median_mad(base)
    c, cmad = _as_median_mad(cand)
    if b is None or c is None:
        return False, None, "缺少数值，无法判定"
    ratio = c / b if b else float("inf")
    noise = k * max(bmad, cmad)
    delta = abs(c - b)
    if delta <= noise:
        return False, ratio, "在噪声内（|Δ|=%.6g <= %.1f*MAD=%.6g），判 INCONCLUSIVE" % (delta, k, noise)
    better = (ratio < 1.0) if lower_is_better else (ratio > 1.0)
    return better, ratio, "显著：ratio=%.4f，|Δ|=%.6g > %.1f*MAD=%.6g" % (ratio, delta, k, noise)


def floor_status(achieved, peak, threshold=DEFAULT_FLOOR_THRESHOLD, over_tol=0.02):
    """达成率判定。achieved/peak 同单位（GB/s、TFLOPS 等）。

    **超过峰值一定是记账错，不是机器变异。** 这条以前只是「返回一个大比值」，
    于是 1.8× 峰值这种不可能的读数也能一路走进报告。三次踩中：
      - case 004：varlen 张量没有 batch 维，多乘了 B=4 → 1.8× bf16 峰值
      - case 006：轮2 循环变量 B 残留成 32，字节数按 B=32 算 → 1666 > 1584 GB/s
      - constants.yaml：185 是分母反推错（那次的错在分母侧）
    所以把 over_tol 做成显式判据：超过 peak*(1+over_tol) 返回 "impossible"，
    调用方必须当错误处理，不许当「达成率很高」继续走。
    """
    if not peak:
        return "unknown", 0.0
    r = float(achieved) / float(peak)
    if r > 1.0 + over_tol:
        return "impossible", r
    return ("at_floor" if r >= threshold else "headroom"), r


# ---------------------------------------------------------------- 计时

def _cuda_available():
    try:
        import torch  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def _time_batch(fn, iters):
    """执行 iters 次 fn 并返回每次的平均毫秒数（event_batched：一轮一个 event 对）。"""
    if _cuda_available():
        import torch
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_fn(fn, warmup_ms=25.0, rep_ms=100.0, repeats=3, min_iters=3, max_iters=100000):
    """对可调用对象做多轮计时，返回 summarize() 结构（median_ms / mad_ms / ...）。

    口径：hot 态；含 fn 内部一切开销（若 fn 内含分配，则含分配）。
    """
    # 校准：先跑 min_iters 次估单次耗时
    t = _time_batch(fn, min_iters) or 1e-6
    warm_iters = max(min_iters, min(max_iters, int(warmup_ms / max(t, 1e-6))))
    _time_batch(fn, warm_iters)
    rep_iters = max(min_iters, min(max_iters, int(rep_ms / max(t, 1e-6))))
    samples = [_time_batch(fn, rep_iters) for _ in range(repeats)]
    out = summarize(samples)
    out["iters_per_round"] = rep_iters
    out["caliber"] = {"what": "callable", "alloc": "depends_on_fn", "state": "hot",
                      "timer": "cuda_event" if _cuda_available() else "wall_clock"}
    # 时钟与时间戳是**口径的一部分**，不是装饰：
    # 同形状在 1200 与 1350 MHz 下能差 12.5%（310 vs 279 TF 就是这么来的）。
    # 不记时钟的两个数放一起比，等于拿时钟差冒充性能差。
    out["clock_mhz"] = _read_clock_mhz()
    out["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return out


def _read_clock_mhz(device=None):
    """读 sclk。读不到返回 None——**不猜**，由调用方决定是否判不可比。"""
    try:
        import subprocess
        r = subprocess.run(["hy-smi", "--showclocks"], capture_output=True,
                           text=True, timeout=15).stdout
    except Exception:
        return None
    import re
    vals = [int(x) for x in re.findall(r"sclk clock level:\s*\d+\s*\((\d+)Mhz\)", r)]
    if not vals:
        return None
    if device is not None and 0 <= device < len(vals):
        return vals[device]
    return max(vals)


# ---------------------------------------------------------------- 收据（L2a）

#: receipts.py 相对仓库根的位置（scripts/ 不是包，engine/ 也不在 sys.path 上）
_RECEIPTS_REL = ("Plugins", "ops", "engine", "receipts.py")
#: 卡的标记文件：从 cwd 往上找最近一张卡
_CARD_MARKER = "candidates.yaml"
#: 本函数能真实施加的计时口径（**不许**标一个自己没实现的口径）
TIMEIT_MODES = ("event_batched", "event_isolated", "wall_clock")

_receipts_mod = None


def _receipts():
    """懒加载 `Plugins/ops/engine/receipts.py`（唯一真源，本文件不重复实现）。"""
    global _receipts_mod
    if _receipts_mod is not None:
        return _receipts_mod
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / Path(*_RECEIPTS_REL)
    spec = importlib.util.spec_from_file_location("opbench_receipts", str(path))
    if spec is None or spec.loader is None:
        raise ImportError("opbench.timeit 找不到收据实现：%s" % path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _receipts_mod = mod
    return mod


def find_card(start=None):
    """从 start（默认 cwd）往上找最近一张卡：含 `candidates.yaml` 的目录。找不到 → None。"""
    import os
    from pathlib import Path
    p = Path(str(start or os.getcwd())).expanduser()
    if not p.is_absolute():
        p = Path(os.getcwd()) / p
    p = Path(os.path.abspath(os.path.normpath(str(p))))
    if p.is_file():
        p = p.parent
    for d in (p, *p.parents):
        if (d / _CARD_MARKER).is_file():
            return d
    return None


def _resolve_card(card, cwd=None):
    """收据写到哪张卡。显式 card 优先；否则 cwd 往上找；找不到 → None（**不编假 card**）。"""
    import os
    from pathlib import Path
    if card is not None:
        p = Path(str(card)).expanduser()
        if not p.is_absolute():
            p = Path(str(cwd or os.getcwd())) / p
        p = Path(os.path.abspath(os.path.normpath(str(p))))
        if p.is_dir() and (p / _CARD_MARKER).is_file():
            return p
        return None                       # 给了卡但找不到 → 不写，绝不凭空建卡
    return find_card(cwd)


def _time_batch_mode(fn, iters, mode):
    """按声明口径跑一轮；口径必须是本函数真的实现了的。"""
    if mode == "wall_clock":
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / max(iters, 1)
    if not _cuda_available():
        raise RuntimeError("measure_mode=%s 需要 GPU（torch.cuda 不可用）" % mode)
    if mode == "event_batched":
        return _time_batch(fn, iters)
    if mode == "event_isolated":
        import torch
        torch.cuda.synchronize()
        total = 0.0
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            total += start.elapsed_time(end)
        return total / max(iters, 1)
    raise ValueError("未实现的测量口径：%r" % mode)


def timeit(fn, *, name=None, warmup=5, iters=30, repeats=3, card=None,
           cwd=None, measure_mode=None, shape=None, base_ms=None,
           base_variant=None, cand_variant=None, run_stdout=None,
           env=None, extra=None):
    """**官方计时入口**：多轮中位 + 自动发收据（调用者写不了收据，只有这里能发）。

    参数：
      fn            无参可调用对象
      warmup        预热次数（不计入样本）
      iters         每轮迭代次数
      repeats       轮数；取各轮中位数（median across rounds）
      card          卡名或路径。None → 从 cwd 往上找 `candidates.yaml`；
                    找不到就**不写收据**，返回 `receipt_skipped: "no card"`（不编假卡）
      measure_mode  计时口径。None → GPU 上 event_batched，CPU 上 wall_clock；
                    只接受本文件真的实现了的口径（不实现的不许标）
      run_stdout    绑定到收据的 stdout 文本；None → 自动捕获本次计时期间的 stdout
      env/shape/base_variant/cand_variant/base_ms/extra  原样写进收据

    返回 dict：median_ms / mad_ms / min_ms / max_ms / n / iters / warmup /
    measure_mode / stdout / caliber / ts，以及
      - `receipt_path`（写成功）或 `receipt_skipped`（没卡，数字只能 diagnostic）
    收据落在 `<卡>/runs/receipts/<receipt_id>.json`，含 `run_stdout_sha256`
    —— 把这张收据钉到**这一次**测量的 stdout 上（借旧收据证新数会对不上）。
    写收据失败会抛异常（fail-closed：没有收据就没有 claimable 数）。
    """
    import contextlib
    import io

    if not callable(fn):
        raise TypeError("opbench.timeit 需要无参可调用对象")
    iters, warmup, repeats = int(iters), int(warmup), int(repeats)
    if iters < 1 or repeats < 1 or warmup < 0:
        raise ValueError("iters/repeats 必须 >=1，warmup 必须 >=0（得到 %r/%r/%r）"
                         % (iters, repeats, warmup))
    mode = measure_mode or ("event_batched" if _cuda_available() else "wall_clock")
    if mode not in TIMEIT_MODES:
        raise ValueError("未知 measure_mode=%r（支持：%s）"
                         % (mode, " / ".join(TIMEIT_MODES)))
    card_dir = _resolve_card(card, cwd)

    def _run():
        if warmup:
            _time_batch_mode(fn, warmup, mode)
        return [_time_batch_mode(fn, iters, mode) for _ in range(repeats)]

    buf = io.StringIO() if run_stdout is None else None
    if buf is not None:
        with contextlib.redirect_stdout(buf):
            samples = _run()
        stdout_text = buf.getvalue()
    else:
        samples = _run()
        stdout_text = run_stdout

    out = summarize(samples)
    result = {
        "name": name,
        "median_ms": out["median_ms"],
        "mad_ms": out["mad_ms"],
        "min_ms": out.get("min_ms"),
        "max_ms": out.get("max_ms"),
        "n": out["n"],
        "repeats": repeats,
        "iters": iters,
        "warmup": warmup,
        "measure_mode": mode,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stdout": stdout_text,
        "caliber": {"what": "callable", "alloc": "depends_on_fn", "state": "hot",
                    "timer": mode},
    }
    if card_dir is None:
        # **不编假 card**：没卡就没有收据，这批数只能是 diagnostic
        result["receipt_skipped"] = "no card"
        return result

    receipts = _receipts()
    env_full = dict(env or {})
    if mode.startswith("event_") and "sclk_mhz" not in env_full:
        env_full["sclk_mhz"] = _read_clock_mhz()
    receipt = receipts.build(
        issued_by="opbench.timeit",
        card=card_dir.name,
        measure_mode=mode,
        base_ms=base_ms,
        cand_ms=result["median_ms"],
        iters=iters,
        warmup=warmup,
        shape=shape,
        base_variant=base_variant,
        cand_variant=cand_variant,
        env=env_full,
        run_stdout=stdout_text,
        extra=dict(extra or {}, repeats=repeats, name=name) if (extra or name) else None,
    )
    path = receipts.write(card_dir, receipt)      # fail-closed：写不出就抛
    result["receipt_path"] = str(path)
    result["receipt_id"] = receipt["receipt_id"]
    result["card"] = str(card_dir)
    return result


# ---------------------------------------------------------------- 输出

def emit_metric(**kv):
    """输出一行可被 grep/解析的 METRIC。"""
    order = ["op", "variant", "shape", "ms", "mad", "tflops", "bw_gbs", "effective_ratio", "status"]
    parts = ["METRIC"]
    keys = [k for k in order if k in kv] + [k for k in kv if k not in order]
    for k in keys:
        v = kv[k]
        if isinstance(v, float):
            v = "%.6g" % v
        parts.append("%s=%s" % (k, v))
    line = " ".join(parts)
    print(line)
    return line


def dump_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=False)
    return path


# ---------------------------------------------------------------- 自检

def selftest():
    ok = True

    s = summarize([1.0, 1.1, 0.9, 1.0, 1.2])
    assert s["n"] == 5 and abs(s["median_ms"] - 1.0) < 1e-9, s
    assert abs(s["mad_ms"] - 0.1) < 1e-9, s
    print("[ok] summarize  median=%.3f mad=%.3f" % (s["median_ms"], s["mad_ms"]))

    base = {"median_ms": 10.0, "mad_ms": 0.2}
    cand = {"median_ms": 8.0, "mad_ms": 0.2}
    passed, ratio, why = significant(base, cand)
    assert passed and abs(ratio - 0.8) < 1e-9, (passed, ratio, why)
    print("[ok] significant 外部显著  ratio=%.3f %s" % (ratio, why))

    near = {"median_ms": 10.1, "mad_ms": 0.2}
    passed2, ratio2, why2 = significant(base, near)
    assert not passed2, (passed2, ratio2, why2)
    print("[ok] significant 噪声内    %s" % why2)

    st, r = floor_status(1020, 1200)
    assert st == "at_floor" and abs(r - 0.85) < 1e-9, (st, r)
    st2, r2 = floor_status(600, 1200)
    assert st2 == "headroom", (st2, r2)
    print("[ok] floor_status  %.2f -> %s" % (r, st))

    # 超过峰值必须是 impossible（记账错），不是「达成率很高」
    st3, r3 = floor_status(1666, 1584)
    assert st3 == "impossible" and r3 > 1.0, (st3, r3)
    print("[ok] floor_status  超峰值 %.2f -> %s（记账错，拒出结论）" % (r3, st3))

    t = bench_fn(lambda: sum(range(1000)), warmup_ms=5, rep_ms=20, repeats=2, min_iters=2)
    assert t["median_ms"] is not None and t["n"] == 2, t
    print("[ok] bench_fn      median=%.4f ms (timer=%s)" % (t["median_ms"], t["caliber"]["timer"]))

    # timeit：计时 + 「没卡不编假卡」；用临时 cwd 保证不会往真卡写收据
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tt = timeit(lambda: sum(range(100)), warmup=1, iters=3, repeats=2,
                    cwd=td, measure_mode="wall_clock")
        assert tt["median_ms"] is not None and tt["n"] == 2, tt
        assert tt.get("receipt_skipped") == "no card", tt
    print("[ok] timeit        median=%.6f ms，无卡 -> receipt_skipped=no card"
          % tt["median_ms"])

    line = emit_metric(op="demo", variant="v1", shape="s1", ms=1.2345, status="ok")
    assert line.startswith("METRIC ") and "ms=1.2345" in line, line
    print("[ok] emit_metric   %s" % line)

    print("\nselftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description="opbench — 算子微基准计时与统计")
    p.add_argument("--selftest", action="store_true", help="不需要 DCU 的自检")
    a = p.parse_args(argv)
    if a.selftest:
        return selftest()
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
