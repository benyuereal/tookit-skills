# card_doctor - module notes (verbatim from scripts/tools/card_doctor.py module docstring)

card_doctor —— 一张卡「能不能产出可信数字」的机械体检。

为什么需要它
------------
2026-12-01 一天里，三张卡（gemm-fp8 / fusion-rmsnorm-rope / flash-mla）在
**同一个位置**各摔了一次：

    gemm-fp8    ab.py 声明 measure_mode=back_to_back（不可 claim）
    rope        没有 variants.yaml ⇒ evidence_kind 恒为 self-consistent-only
    flash-mla   candidates 缺 defaults.bench_args ⇒ 引擎退回别人的参数

这些都不是算子问题，是**每张卡都必须有、但没人强制**的胶水。
它们的共同点是：**不在建卡时报错，而是在跑完几小时后以「claim FAIL」的形式出现。**

本脚本把它们收成一张清单，离线可跑（不占 GPU），任何一条 FAIL 都意味着
「这张卡现在产出的数不可复核」。

用法
----
    python3 -I scripts/card_doctor.py                 # 全仓
    python3 -I scripts/card_doctor.py --card op-xxx   # 单卡
    python3 -I scripts/card_doctor.py --json
