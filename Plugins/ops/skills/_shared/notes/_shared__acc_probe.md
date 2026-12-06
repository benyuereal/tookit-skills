# _shared/acc_probe.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/_shared/acc_probe.py:1

通用精度适配器实现（loop.py 的 ADAPTER_ACC 契约）—— 卡内 bench/acc_probe.py 只留 shim。

输出（与旧卡一字不差，消费者按它取值）：
    {"qscale": {"1": {"ref_absmax": <float>, "rows": [
        {"tag", "max_abs", "mean_abs", "cosine", "max_ulp", "nonfinite"}]}}}

判据用 ULP 而不是固定 max_abs：bf16 只有 7 位尾数，ULP 随量级变（[0.5,1) 2^-8 /
[1,2) 2^-7 / [2,4) 2^-6）。统一绝对容差要么放过真误差、要么冤杀正确实现。

