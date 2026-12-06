# env_probe - module notes (verbatim from scripts/env_probe.py module docstring)

env_probe —— 跑任何 kernel/bench 之前，先确认环境真的能用。

## 为什么必须有它（2026-11-25 的 5 小时）

那天 FlashMLA 调试花了 5 个多小时、给出 3 次错误结论，最后发现根因是
**`cuda:N`（N>=4）指定设备号会让自定义 kernel 崩**，而
`HIP_VISIBLE_DEVICES=N` + `cuda:0` 就正常。同一张卡、同一个 .so、同一个 kernel。

这个事实**任何一次 30 秒的裸测就能发现**。而整套工具里没有一个地方
在「跑 kernel 之前先验证环境」—— `gpu_guard` 只查卡是否可测，
不查设备**指定方式**。

## 它查什么（每条都有实证）

① **每张卡真跑一次 kernel** —— 不只是 `device_count()` 或分配显存。
   `torch.cuda.mem_get_info` 显示 140GB 空闲，不代表能跑 kernel。

② **两种设备绑定方式对照**
     HIP_VISIBLE_DEVICES=N + cuda:0    vs    cuda:N
   任一崩 → 直接报「设备绑定方式有问题」，不往下走。
   **这是 2026-11-25 那 5 小时的根因，本条会在 30 秒内抓到。**

③ **构建产物可信度**：.so 是否比源码新、产物里找不找得到预期符号。
   实测踩过：补丁在文件里，编译器却从没读过（改的是 hipify 生成物）。

④ **arch 匹配**：编译目标 vs 实际设备。

## 用法

    python3 -I scripts/env_probe.py                 # 查所有卡，给出可用清单
    python3 -I scripts/env_probe.py --card 4        # 只查一张
    python3 -I scripts/env_probe.py --selftest
    python3 -I scripts/env_probe.py --json

退出码：0 = 至少一张卡可用；1 = 没有可用卡（**不要硬跑**）。
