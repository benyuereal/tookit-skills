# geomean - module notes (verbatim from scripts/geomean.py module docstring)

geomean —— 跨 shape 的几何平均加速比，作为主指标。

为什么主指标换成它
------------------
两条独立的理由，指向同一个结论：

1. **达成率会饱和，几何平均不会。**
   CompoundingKernel（arXiv:2611.19230）明确不用 SOL 分做奖励，
   理由是「SOL 在高加速比处会趋平」——优化到 80% 以后，
   每一点进步在分数上几乎看不出来，奖励信号就消失了。

2. **我们刚被达成率的分母坑过一次（差 10.9 倍）。**
   把 aiter 的 fp8 实现值 49.8 TF 当成 fp8 峰值，
   于是「还有 11 倍空间」被读成「8.9%，已到顶」——
   分母一错，结论方向就反。而「相对基线的比值」不需要峰值这个分母，
   少一个能出错的地方。

3. **几何平均防「挑一个好看的形状报数」。**
   算术平均会被一个 10× 的形状拉高；几何平均不会。
   这与论文用 209 题几何平均（4.40×）而不是最好那题是同一个道理。

口径
----
一切以**基线**为 1.0：`speedup = base_ms / cand_ms`（>1 表示更快）。
几何平均 = exp(mean(ln(speedup)))，等价于各形状加速比的连乘开 n 次方。

缺形状怎么办
------------
**不插值、不跳过、不假装通过。** 缺一个形状就报出来，并给出
「已覆盖 n/m」的覆盖率。只有完整覆盖才允许把 geomean 当结论写进卡。

用法
----
    from geomean import geomean_speedup, summarize_shapes
    r = geomean_speedup({"s1": (0.4, 1.0), "s2": (0.9, 1.0)}, expected=["s1","s2","s3"])
    print(r)

命令行：
    python3 -I scripts/geomean.py --demo
    python3 -I scripts/geomean.py --selftest
