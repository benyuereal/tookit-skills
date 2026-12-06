# op-flash-mla/bench/acc_probe.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-flash-mla/bench/acc_probe.py:2

op-flash-mla 的精度适配器（供 `loop.py run` 的精度门消费）。

契约（`engine/loop.py::ADAPTER_ACC`）：
    {"qscale": {"1": {"ref_absmax": ..., "rows": [{"tag","max_abs","nonfinite"}, ...]}}}

本卡的精度判据来自 `contract.yaml`：
    vs_fp32_ref:    max_abs 2.0e-3 / cosine 0.9999
    variant_vs_variant: max_abs 3.0e-3（不要求逐位一致 —— MLA 的输出是 fp16/bf16，
                   两个实现的舍入路径天然不同）

⚠️ 这里**不是 ULP 门**。原版对 bf16 输出算 ULP 会得出 423 ULP 这种无意义的数：
bf16 只有 8 位尾数，1 ULP 的相对差就有 0.4%，拿 ULP 判 bf16 会把所有正确实现
判死。所以本文件只报 max_abs / cosine，由 contract 的绝对容差裁决。

用法：
    python3 bench/acc_probe.py hip-glm-maxn32 --json out.json --shape decode-glm53

