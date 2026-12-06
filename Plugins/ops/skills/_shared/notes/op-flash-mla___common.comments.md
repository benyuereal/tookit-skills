# op-flash-mla/_common.py 的注释段（迁出 .py，COMP-SKILLS）

### line 1

#!/usr/bin/env python3

### line 9

# 已实现变体清单（2026-11-28 补导出）。

### line 10

# 本卡原先**没有导出 VARIANTS**，靠 `get_runner` 里的 `if name == "..."` 分派；

### line 11

# 后果：任何想枚举"这张卡有哪些实现"的工具（engine/signals.available_variants）

### line 12

# 都只能靠正则猜。清单与 get_runner 的分支一一对应，新增分支时同步加这里。

### line 17

# 默认形状 = DeepSeek DSA / V4.1 Flash：q/kv 576 宽（512 latent + 64 rope tail），out 512 宽。

### line 18

# GLM5.3 flash 是 d_qk == d_v == 512（tail_dim = 0），由档位 yaml 的 d_v / tail_dim 覆盖。

### line 34

# ---------------------------------------------------------------- 共享层定位

### line 57

# ---- 公共 helper（P2/COMP-SKILLS）：17 卡共享一份，见 skills/_shared/card.py

### line 65

# ---------------------------------------------------------------- 形状

### line 71

# ---------------------------------------------------------------- 输入

### line 90

# 全池随机取 topk，池比 topk 还小时取不满 ⇒ 与 window 池没有区别，直接拒跑而非静默降级

### line 109

# 池大小 = 索引**可能**指向的范围，才是决定会不会被 L2 白送的那个量。

### line 110

# 不要用 S*topk*d*2 当它：decode-m1 的 q_start = SKV-S（窗口铺满整个 320k 池），

### line 111

# 名义读量只有 2.25 MB，但池是 360 MB —— 拿读量当工作集会得出相反的结论。

### line 121

# 门槛 64 MB：本机 L2 远小于此，池只要到这个量级就不可能整份驻留。

### line 122

# 判据是**池大小**而不是 `pool` 名字 —— window 分支在 q_start 铺满全池时（decode-m1/m32、

### line 123

# prefill 两档）与 full 等价，按名字报警会变成狼来了。

### line 130

# ---------------------------------------------------------------- 参考

### line 137

# MLA 惯例 1/sqrt(d_qk + tail_dim)，tail_dim = d_qk - d_v：576/512 -> 1/sqrt(640)，512/512 -> 1/sqrt(512)

### line 169

# ---------------------------------------------------------------- 变体

### line 191

# 按路径加载 bench/prefetch.py（bench/ 不是包，避免依赖 sys.path 上的 CARD_DIR）

### line 238

# ---------------------------------------------------------------- 执行身份（T10/P0-1）

### line 239

#

### line 240

# 「这个数是用哪份产物跑出来的」必须当场抓，不能事后猜：tilelang 缓存下有 1700+ 个

### line 241

# executable.so，且生成的代码里没有算子名，事后按名字 grep 一个也匹配不上（已实测）。

### line 325

# 不是仓库里的文件，而是对厂商源码做「下一块 gather 提前」改写后动态生成

### line 348

# hip-glm + running max 每 32 块刷新一次（跳过 31/32 次跨 lane AllReduce<MaxOp>）。

### line 349

# 实测 2026-12-05：S=32/topk=2048/128k 真池，-6.3%（215.4→201.8 µs），

### line 350

# 对 fp32 参考 max_abs=0.00087 / cos=0.9999979，与基线**完全相同**

### line 351

# ⇒ 陈旧上界只影响内部缩放，不影响输出精度。依据：ledger §七 / candidates:maxn32。

### line 381

# 手写 HIP 前向（dev/sparse_mla_hip_glm.hip，split=2，GLM5.3 吸收式 MLA）。

### line 382

# 只覆盖 GLM 档：H=64 / d_qk=512 / d_v=512 / topk=2048 / S 任意（grid 按 S 缩放）。

### line 413

# fp8 KV 直读 + B_H=64 的 prefill 稀疏 MLA（/workspace/fp8_mla/flashmla-fp8）。

### line 414

# 与 bf16 基线（flash_mla，B_H=16）的两点差别就是本候选要验的两件事：

### line 415

#   ① 每个 KV 行被 64 个 head 复用（而不是 16 个）→ 算术强度 ×4

### line 416

#   ② KV 走 e4m3（8 B/lane 的 gather），省掉 bf16 那一半字节

### line 417

# 生产侧 KV 本来就是 fp8 在 cache 里，所以 KV 量化**不计入** op_call 口径。

### line 418

# Q 的 per-row 量化：`fp8-bh64` 计入（保守口径，生产里可被 fused_rms_quant 吸收），

### line 419

# `fp8-bh64-qonly` 不计入（只衡量 kernel 本体）。两个 tag 一起测才能把账分开。

### line 429

# 注意：不能 `import flash_mla` —— base 变体（TAGS 里排在前）已经 import 过

### line 430

# 安装版 flash_mla，sys.modules 里是旧包，树里那份 .so 永远不会被加载，

### line 431

# 于是 fp8 op 表现为「AttributeError: no attribute sparse_prefill_fwd_fp8」。

### line 432

# 这里按文件路径把树里的扩展单独加载成一个独立模块名。

### line 476

# qonly：Q 量化只跑一次并缓存，计时内只剩 kernel

### line 516

# ---------------------------------------------------------------- opcheck adapter 契约

### line 517

# scripts/opcheck.py 只认这几个符号（模板 ↔ 卡的分界）：流程、报告、退出码归模板，

### line 518

# 张量构造、oracle、变体注册表归本文件。接口说明见 opcheck.py 的 docstring。

### line 566

# ---------------------------------------------------------------- 报告

### line 594

# 只取 sclk 行：「HCU[0] : sclk clock level: 1 (600Mhz)」

### line 595

# 注意不能一把抓所有 MHz —— fclk/mclk/socclk/pcie 都会混进来。

### line 601

# 纪律：取**本进程实际用的那张卡**，不取 max（挑好看的那个是禁止的）。

### line 640

# dtk 版本只认 `hipconfig --version`：DTK 里没有 /opt/dtk/version 这个文件（实测 2026-10-28），

### line 641

# 早先探它导致 dtk 永远是占位符 -> 身份闸永远 FAIL、闸门不可满足。

### line 642

# hipconfig 是本仓库 dcu-dtk-layout 里记的官方入口（读 lib/.hipInfo + bin/.hipVersion）。

