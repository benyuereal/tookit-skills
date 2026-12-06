# opbench - module notes (verbatim from scripts/opbench.py module docstring)

opbench — 算子微基准的通用计时与统计工具（标准库优先，torch 可选）。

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
