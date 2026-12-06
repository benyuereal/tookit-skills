# evalrate - module notes (verbatim from scripts/evalrate.py module docstring)

evalrate —— 「可靠评估/小时」作为一等指标（不只是跑得快，是能信地跑得快）。

为什么需要它
------------
CompoundingKernel（arXiv:2611.19230）的结论一句话：
**"extra computation tends to win, but it pays off only when each new try
builds on a reliable measurement of the last one."**
它一次 warm restart 修复就把评估速率提了 3.6×，并明确说
「限制规模的是可靠测量的速率，不是 agent 数量」。

对照我们自己：46 张卡里 23 张还在 draft，不是因为没方向，是因为**测一次太贵太不稳**：
  - L2 命中虚高（25 MB buffer 测出 4571 GB/s，实际峰值 1724）
  - 重叠度窗口被噪声淹没两次
  - 时钟没锁：同形状两次测量能差 13%（310 vs 279 TF 就是这么来的）

所以这个模块做两件事：
  1. **每次测量记 clock_mhz + timestamp**（不记时钟的测量不可比，等于没测）
  2. **统计 eval_rate = 可靠评估数 / 小时**，并区分「有效」与「不可信」

「可靠」的判据（三条都要过）
----------------------------
  - 显著性：|Δ| > k × MAD（沿用 opbench.significant 的口径）
  - 时钟一致：两侧测量的 sclk 差 <= CLOCK_TOL_PCT
  - 未超峰值：达成率 <= 1 + 2%（超了是记账错，见 opbench.floor_status 的 impossible）

只统计「三条都过」的评估。跑得再多但不可信，eval_rate 不涨——
这正是要把「可靠」和「快」绑在一个数上的原因。

用法
----
    from evalrate import EvalLedger, read_clock_mhz
    led = EvalLedger("Plugins/ops/skills/op-x/runs/evals.jsonl")
    led.record(op="swiglu", variant="fused", ms=0.412, mad_ms=0.003,
               base_ms=0.931, base_mad_ms=0.004, peak=0.35)
    led.record_miss(op="swiglu", variant="split", reason="noise")   # 不可信也记，但不计速率
    print(led.report())

命令行：
    python3 -I scripts/evalrate.py <ledger.jsonl>            # 汇总
    python3 -I scripts/evalrate.py --selftest                # 无需 DCU 自检
