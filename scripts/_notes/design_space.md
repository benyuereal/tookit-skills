# design_space - module notes (verbatim from scripts/tools/design_space.py module docstring)

design_space —— 枚举 tile 配置并预测哪个好。

为什么需要它（v6 的 C3）
------------------------
`derive.py` 能算**给定配置**的地板，`matmul.py` 能算**给定 tile** 的资源与预测。
但**没有任何东西枚举这些组合**，也不能回答「BM 128→64 会让 remaining
从 0.3 降到 0.1 还是升到 0.5」。

没有这个，agent 只能「试一个、看结果、再试」，**没有先验——那不是研发，是盲试**。

本工具做三件事
--------------
1. 枚举 (BM, BN, BK, warps, stages, split_k)
2. 用 `models/matmul.py` 的 `_legality` 过滤，**每个被拒的给出具体理由**
3. 用模型预测每个合法配置的 util / 耗时，按 predicted_remaining 排序

**关键纪律**：预测来自 `matmul.py` 的经验式，不是物理定律。
输出必带 `model_limit`，且只用于**排序**，不用于宣布结论。

用法
----
    python3 -I scripts/design_space.py --card gemm-bf16 --shape prefill-8k
    python3 -I scripts/design_space.py --m 8192 --n 8192 --k 8192 --json
    python3 -I scripts/design_space.py --selftest
