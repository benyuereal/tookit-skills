# gen_gaps - module notes (verbatim from scripts/gen_gaps.py module docstring)

gen_gaps —— 生成 op-atlas/gaps.md：已知未覆盖 + 证据缺口。

为什么需要它
------------
46 张卡容易被当成「全覆盖」。实际：
  - 五个家族零实测（linear-attn / kv / sampling / quant / memory）
  - 24 张 measured 里 14 张挂不上可复跑的证据文件
「用覆盖数掩盖深度不足」是本项目一路最警惕的那类自我美化。

gaps.md 是**生成物**，不手写。两份内容：

1. **证据缺口**（业主 2026-11-23 裁决要求）：
   `missing_evidence` 不许只打一行 stderr 就过去，必须机读列出卡片名。
   连续两批仍 missing 的卡要降级 draft —— 由 E25 读本文件的历史判断。

2. **未覆盖算子 + 零实测家族**：为什么没覆盖、补的前提。

用法
----
    python3 -I scripts/gen_gaps.py            # 写 gaps.md
    python3 -I scripts/gen_gaps.py --check    # 只校验是否同步（CI 用）
