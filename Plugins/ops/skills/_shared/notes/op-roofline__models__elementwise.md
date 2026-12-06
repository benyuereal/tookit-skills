# op-roofline/models/elementwise.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/models/elementwise.py:1

elementwise 的 tile 级模型：纯访存算子，问题不在带宽而在固定开销。

为什么要这个模型
----------------
`templates.py` 的 elementwise 是**流量级**——只算 bytes（k 读 1 写）。
但 2026-12-04 在 op-silu-mul 上真跑发现：**按流量倒推的带宽是假的**。

反例（本模型就是被这个反例逼出来的）：

    M=4096   163.4 us   616 GB/s    payload 100.7 MB
    M=8192   223.5 us   901 GB/s    payload 201.3 MB
    M=16384  368.5 us  1093 GB/s    payload 402.7 MB

看着像「带宽随规模爬升」，实际是**固定开销被摊薄**。三点拟合：

    T = 90.9 + 0.016835 * M        (us, H=4096, bf16, 2 读 1 写)

  · 固定项 90.9 us —— 其中空 kernel 同 grid(4096) 实测 54.08 us，
    余下 36.8 us 是斜坡与尾块；
  · 边际 0.0246 MB/行 对应 **1460 GB/s**，才是这个算子真实的数据流速率。

所以 elementwise 的正确判据是**两条线**：
  ① 固定开销占比 = 固定项 / 总时间 —— 它决定小规模时还值不值得动访存；
  ② 边际带宽 / 峰值 —— 它决定大规模时还有没有余量。

预测公式从哪来（不许拍脑袋）
---------------------------
三个实测点，同一张卡、同一窗口、triton 实现、bf16、H=4096。
固定项与空 kernel 做了交叉验证（90.9 vs 54.08+36.8）。
边际带宽用斜率反算，不拿单点的「总字节/总时间」当分母。

**这不是物理定律。** 它只在一种实现（triton）、一个 H、一种 dtype 上验证过。
输出必带 `model_limit`。

