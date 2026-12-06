# op-roofline/tools/hw_card.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/tools/hw_card.py:3

hw_card.py —— 从**本机硬件**读出硬件事实，生成一张机器可读的「硬件卡」。

## 为什么（2026-12-05 的真冲突）

同一天里出现过三个「bf16 峰值」：`constants.yaml` 写 279（1.35 GHz 实测）、
由 fp8 560÷2 推出的 280（被标成 nominal）、业主口径「300 多」。
**没有一张卡能裁决** —— 因为常数是手抄的，且没记时钟。

本工具把这件事变成机器可核的：
  1. 读机器事实：`rocminfo`（arch/CU/wave/SIMD）、`hy-smi`（DID/VBIOS/driver/sclk）、
     `torch.cuda.get_device_properties`（产品名/显存/时钟）；
  2. 由 `probe_peak.py` 的推导链算算力三层：
     nominal（峰值时钟）/ at_current_clock（当前 DPM）/ achievable（实测标定）；
  3. 与 `constants.yaml` 的既有值**对账**，冲突并列记录（不取平均、不覆盖）；
  4. 落成 `hardware/<arch>-<did>.json`，带 provenance（命令 + 输出哈希 + 时间 + host）。

## 用法

    python3 -I hw_card.py                 # 生成/更新硬件卡并打印摘要
    python3 -I hw_card.py --print         # 只打印，不落盘
    python3 -I hw_card.py --check         # 与 constants.yaml 对账（偏差>2% 报警）

## 纪律

  * **读不到就写读不到**（`null` + 原因），不猜、不抄；
  * 每个数带 `source`（probed / derived / constants / owner）+ `caliber`；
  * 冲突进 `conflicts`，**不改任何判据** —— 判据侧自己决定用哪层。

