# op-flash-mla/bench/ab.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-flash-mla/bench/ab.py:3

A/B 适配器：把本卡的测量喂给 loop.py run（契约见 loop.py 的 ADAPTER_AB）。

    bench/ab.py --json out.json --rounds 3 --s 128 --topk 2048                 --nvalid 2000 --heads 64 --skv 32768 [--variants tilelang,flash_mla]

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


### Plugins/ops/skills/op-flash-mla/bench/ab.py:46

多轮测量，返回 (median_of_medians, mad_of_medians, per_round)。

    每轮内部先 warmup 再取 median；跨轮再取 median——
    单轮 median 只能压住轮内抖动，跨轮漂移要靠第二层中位数。

    `isolated=True` 走**逐次同步**：每次调用前后打 CUDA event 并同步等待，
    于是不会出现「上一次 launch 与下一次重叠」。hcu 后端在背靠背连调时
    确实会重叠（本卡实测 215.4 vs 234.2 µs，差 8.7%），而 claim 要求
    event_isolated 口径。base 与 candidate 在同一模式下各测一遍，比值才成立。
    
