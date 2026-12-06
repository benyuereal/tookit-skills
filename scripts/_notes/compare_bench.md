# compare_bench - module notes (verbatim from scripts/tools/compare_bench.py module docstring)

比较两份 `bench_std.json` —— **只认五元组，缺一即拒收**。

为什么不是"打印差异"
--------------------
2026-12-01 的三臂表就是「两份数放一起、没人问它们是不是同一件事」：
A 的 8.64 是写死常数（代码 md5 不同）、C 的 33 是另一口径（mode 不同）、
D 的 27 是另一个窗口（sclk 不同）。三列都"有数"，但**没有一列可比**。

规则（PLAN-CALIBER-STAMP §3）：任一不满足 → NOT_COMPARABLE，非零退出。
    1. 两边都有 caliber / code / env / window / denominator
    2. caliber.sha256 相同（口径指纹：mode/iters/warmup/flush/sync/wrapper/time_source）
    3. code.impl_sha256 相同（**同一份代码**）
    4. env.sclk_mhz 相差 ≤5%
    5. window.contention 两边都是 clean
    6. denominator.variant 相同
    --strict 额外要求 window.duration_s ≤ 1800（同窗口 = 30 分钟内）

用法
----
    python3 -I scripts/compare_bench.py a.json b.json [--strict] [--json]
