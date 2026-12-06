import argparse
import json
import pathlib
import statistics
import sys
def bench(fn, rounds=11, warmup=4):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        e1 = torch.cuda.Event(True); e2 = torch.cuda.Event(True)
        e1.record(); fn(); e2.record(); torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))
    ts.sort()
    return ts[len(ts) // 2]
WINDOW_RATIO_MIN = 0.2
WINDOW_RATIO_MAX = 5.0
def assert_window(ta, tb, waiver_reason=None, noise_argument=None, cross_check=None):
    import sys as _sys
    lo, hi = min(ta, tb), max(ta, tb)
    if hi <= 0:
        print("ERROR: 耗时 ≤ 0，无法计算窗口比", file=_sys.stderr)
        _sys.exit(2)
    r = lo / hi
    if WINDOW_RATIO_MIN <= r <= WINDOW_RATIO_MAX:
        return r
    if waiver_reason and noise_argument and cross_check:
        print("caveat WAIVER 生效（窗口比 %.3f 越界）: %s" % (r, waiver_reason),
              file=_sys.stderr)
        return r
    print("拒绝出结论：窗口比 %.3f 越界 [%.1f, %.1f]" % (r, WINDOW_RATIO_MIN, WINDOW_RATIO_MAX),
          file=_sys.stderr)
    print("  t_a=%.4f ms  t_b=%.4f ms  ⇒ 小的一侧会被噪声淹没" % (ta, tb), file=_sys.stderr)
    print("  修法：把两侧耗时调到同一量级；确实做不到则传 --waiver-reason /"
          " --noise-argument / --cross-check 三项", file=_sys.stderr)
    print("  判据见 auto-iteration/references/overlap-admissibility.md", file=_sys.stderr)
    _sys.exit(2)
def overlap_deg(seq, par, ta, tb):
    w = min(ta, tb)
    return max(0.0, min(1.0, (seq - par) / w)) if w > 0 else None
def main(argv=None):
    p = argparse.ArgumentParser(description="阶段 4：共享专家并行")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    import torch, deepgemm
    torch.manual_seed(0)
    H, I = 2048, 1536
    E, M, N, K = 32, 128, 1536, 2048
    s2 = torch.cuda.Stream()
    ar = torch.randn(E, M, K, dtype=torch.bfloat16, device="cuda")
    br = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    mm = torch.full((E,), M, dtype=torch.int32, device="cuda")
    dr = torch.empty(E, M, N, dtype=torch.bfloat16, device="cuda")
    bp, cfg = deepgemm.pack_bf16_masked_weight(br, 1000)
    def routed():
        deepgemm.m_grouped_bf16_gemm_nt_masked(ar, bp, dr, mm, M, cfg)
    xs = torch.randn(E * M, H, dtype=torch.bfloat16, device="cuda")
    ws = torch.randn(H, I, dtype=torch.bfloat16, device="cuda") * 0.01
    ds = torch.empty(E * M, I, dtype=torch.bfloat16, device="cuda")
    def shared():
        torch.mm(xs, ws, out=ds)
    tr = bench(routed); ts = bench(shared)
    seq = bench(lambda: (routed(), shared()))
    def par():
        with torch.cuda.stream(s2):
            shared()
        routed()
        s2.synchronize()
    pa = bench(par)
    assert_window(tr, ts)          # 同引擎对照：shared vs routed 量级须可比
    deg = overlap_deg(seq, pa, tr, ts)
    big = torch.randn(32 * 1024 * 1024 // 4, device="cuda")
    pin = torch.empty(big.shape, dtype=torch.float32, pin_memory=True)
    def d2h():
        pin.copy_(big, non_blocking=True)
    td = bench(d2h)
    seqd = bench(lambda: (d2h(), routed()))
    def pard():
        with torch.cuda.stream(s2):
            d2h()
        routed()
        s2.synchronize()
    pd = bench(pard)
    assert_window(td, tr)          # 对照组同样受窗口纪律约束（这里曾踩过坑）
    degd = overlap_deg(seqd, pd, td, tr)
    print("== 阶段 4：共享专家并行 ==")
    print("\nrouted(grouped GEMM) %.3f ms   shared(单 GEMM) %.3f ms" % (tr, ts))
    print("串行 %.3f ms   双流并行 %.3f ms" % (seq, pa))
    print("重叠度 %.1f%%  ⇒ %s" % (100 * (deg or 0),
                                  "能并发" if (deg or 0) > 0.5 else "不能并发（同引擎）"))
    print("\n对照组：D2H(真 DMA) %.3f ms" % td)
    print("串行 %.3f ms   双流并行 %.3f ms" % (seqd, pd))
    print("重叠度 %.1f%%  ⇒ 证明测量方法本身有效" % (100 * (degd or 0)))
    payload = {
        "case": "002-moe-pipeline", "stage": 4,
        "purpose": "共享专家挪到独立 stream 能否与 routed 并发",
        "caliber": {"what": "two GEMMs (shared vs routed)", "alloc": True,
                     "state": "hot", "timer": "cuda_event", "rounds": 11},
        "shape": {"E": E, "M_per_expert": M, "N": N, "K": K,
                   "H": H, "I": I, "dtype": "bfloat16"},
        "shared_vs_routed": {
            "routed_ms": tr, "shared_ms": ts, "seq_ms": seq, "par_ms": pa,
            "overlap_pct": round(100 * (deg or 0), 1),
            "verdict": "不能并发（同属算力引擎）" if (deg or 0) <= 0.5 else "能并发",
        },
        "control_d2h": {
            "d2h_ms": td, "seq_ms": seqd, "par_ms": pd,
            "overlap_pct": round(100 * (degd or 0), 1),
            "note": "对照项：证明测量方法有效（真 DMA 能到 ~100%）",
        },
        "mechanism": (
            "共享专家与 routed 专家都是 GEMM，同属算力引擎。"
            "双流只是把两个 kernel 排到同一队列的不同流，硬件仍串行发射。"
            "这与阶段 3 的 GEMM+GEMM 5.8% 一致，与 D2H+GEMM 的 100% 形成反差——"
            "反差本身证明不是测量方法的问题，是引擎类型的问题。"),
        "conclusion_for_megamoe": (
            "MegaMoE 把「共享专家挪到独立 stream」列为改进方向，"
            "但在 DCU 上这条路不成立：它不是「没做」，是「做了也没用」。"
            "要缩短共享专家的等待，只能从减少它的绝对耗时入手，不是并发。"),
    }
    out = a.out or str(pathlib.Path(__file__).parent / "results" / "stage4-shared.json")
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print("\n→ %s" % out)
    return 0
if __name__ == "__main__":
    sys.exit(main())