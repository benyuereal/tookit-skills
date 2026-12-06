# pmc_kernel_driver - module notes (verbatim from scripts/pmc_kernel_driver.py module docstring)

pmc_kernel_driver —— 给 PMC 采集用的**真实 kernel 驱动**（不是 mock、不是空跑）。

## 为什么单独有这一个文件

PMC 证据要能回答两个问题，缺一不可：

1. **真的调了工具**（命令 / 返回码 / 工具自己的日志签名）—— 由 `scripts/pmc_tools.py` 保证；
2. **采的是哪个 kernel、哪份源码** —— 由本文件 + `profiled_source_sha256` 保证。

如果驱动是「临时写个 matmul」，采回来的指标和卡上 `roofline.json` 的 `measured_us`
对不上，也就证明不了「采的就是模型里那个 kernel」。所以这里**从卡里加载真实实现**：

  · `<卡>/baselines/impl.py` —— 卡自己的 Triton 实现（gemm1_swiglu / gemm2 / combine）；
  · 形状从 `<卡>/roofline_inputs.json`（或 `--m` 显式）取，默认对齐 `pub-2048`。

## 用法

    # 默认：采 op-moe-layer-l1 卡 pub-2048 形状的真实 Triton MoE 层
    python3 -I scripts/pmc_kernel_driver.py --card Plugins/ops/skills/op-moe-layer-l1

    # 指定 M / 迭代次数（PMC 采集有开销，默认只跑 8 次，够出稳态行）
    python3 -I scripts/pmc_kernel_driver.py --card <卡> --m 4096 --iters 8

    # 机器可读（给证据文件引用）
    python3 -I scripts/pmc_kernel_driver.py --card <卡> --json

## 纪律

* **GPU 必须有**：没有卡直接 `SystemExit(3)` 并说明，不假装跑过。
* **不编造指标**：只跑 kernel 并打印真实耗时，指标一律交给 `scripts/pmc.py` 解析。
* 卡里没有 `baselines/impl.py` 时**明确报错**（`SystemExit(2)`），
  不退回「随便写个 matmul」—— 那会让「采的是这个 kernel」变成假话。
