# gpu_guard - module notes (verbatim from scripts/gpu_guard.py module docstring)

gpu_guard —— 这块卡现在能不能用来做测量。

## 为什么需要它（D12 的直接产物）

2026-11-25 实测：同一份代码，卡空闲时 `decode-s128 = 0.3416 ms (MAD 0.19%)`，
卡被别的容器占满时 `0.5904 ms (MAD 24%)`。**同一个变体，两次测量差 73%。**

如果不检查就测，会得到：
  · 假的「变快了」（被测的是别人的负载波动）
  · 假的「变慢了」（同上）
  · 最糟：把一个真实有效的改动判成无效（因为噪声盖过了效果）

CLAUDE.md 的硬约束是「每卡 used 需 < 30 GB」，本脚本把它变成机检。

## 判据（三条全过才算干净）

1. 显存占用 < 30 GB（别人的大任务会挤掉带宽）
2. 使用率 < 10%（说明没有活跃计算）
3. 连续两次采样间隔 2 秒都满足（防止正好在两次 kernel 之间采到 0）

## **本脚本判「干净」，不判「能用」**

2026-11-26 的血教训：`gpu_guard` 报 HCU[4] 空闲（0%、可分配 2GB），
但用 `cuda:4` 跑自定义 kernel 会 dump core。**「干净」和「能用」是两件事。**

环境层面是否可用（设备绑定方式、arch 匹配、构建产物可信度）
由 `scripts/env_probe.py` 负责。**跑 bench 前两个都要过。**

## 用法

    python3 -I scripts/gpu_guard.py            # 查所有卡，返回第一个干净的
    python3 -I scripts/gpu_guard.py --card 3   # 查指定卡
    python3 -I scripts/gpu_guard.py --json     # 机器可读
    python3 -I scripts/gpu_guard.py --selftest
