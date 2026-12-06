# op-moe-layer-l1/kernels/derive_hip_plan.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/kernels/derive_hip_plan.py:3

derive_hip_plan —— 从公式推导 HIP kernel 的参数计划（**不预置优化答案**）。

业主 2026-12-05：
  「我们不要预置答案，但是符合流程的是可以的，比如说我们有一套 hip 模板，
    或者根据公式推导出来一个 hip 代码，而不是我们把优化好的写好」

本脚本就是「按公式推导」的那一步：输入只有卡内**已测数据 + 硬件参数**
（roofline.json / constants.yaml / PMC 读数），输出：
  · 要达到 N CTA/CU 需要把每线程 VGPR 压到多少（寄存器预算公式）
  · 对应 tile / warps / LDS 的可行组合（资源约束）
  · 由此推出的理论时间上限与预期加速比（占用率模型，不是拍脑袋数字）
  · 一份可填的 launch 配置（agent 用它写 kernel，而不是抄现成优化实现）

用法：
    python3 -I kernels/derive_hip_plan.py --card <卡> [--json]
产出（默认写到 stdout；建议落盘到 runs/hip-plan/<ts>.json 供候选引用）：

    {"hardware": {...}, "measured": {...},
     "residency_targets": [{"cta_per_cu": 1, "vgpr_per_thread_max": ..., ...}],
     "tile_candidates": [...], "expected": {...}, "notes": [...]}

纪律：脚本只做**公式推导**，不写 kernel、不给具体 kernel 代码。

