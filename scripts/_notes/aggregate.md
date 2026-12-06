# aggregate - module notes (verbatim from scripts/aggregate.py module docstring)

aggregate —— 按家族聚合，让「哪张卡优化得最好」变成一个可排序的问题。

为什么需要它
------------
卡片里 `ratio.value` 曾经混着四种量纲：加速比 7 / 达成率 5 / 绝对吞吐 10 / 非收益比值 2。
`2.39`（倍）与 `887`（GB/s）放在同一列，任何跨卡聚合都会错——
算不出全仓几何平均加速比，也就排不出「哪张卡优化得最好」。

E24 给每条 ratio 加了 `kind` 与 `unit` 之后，聚合才有意义：
  * **几何平均只在 `kind=speedup` 上算**。混入 utilization/throughput 会得出
    「平均 300 倍」这种荒谬数字（因为 887 也在里面）。
  * utilization 单独看中位数与分布（它是诊断量）。
  * throughput 按 unit（GB/s / TFLOPS）分组，不同单位不可合并。
  * ratio_other 不进任何聚合——它回答的不是「快了多少」。

为什么用几何平均而不是算术平均
------------------------------
几何平均防「一个好看的值拉高整体」。一个 10x 加两个 1x：
算术平均 4.00x，几何平均 2.15x。后者才是「典型情况有多好」。

用法
----
    python3 -I scripts/aggregate.py                     # 全家族
    python3 -I scripts/aggregate.py --family gemm       # 单个家族
    python3 -I scripts/aggregate.py --json
    python3 -I scripts/aggregate.py --selftest
