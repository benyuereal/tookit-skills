# op-flash-mla/bench/prefetch.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-flash-mla/bench/prefetch.py:2

把「下一块 gather 提前到本次 GEMM 之前」的预取改写做成可复跑脚本。

为什么需要它：`sparse_mla` 是访存受限（算术强度 ≈30 FLOP/B，交叉点 ≈143），
但 gather 已经打到流式峰值的 94~97%（`bench/bench.py --mode workset` 的 mem-only
变体），整 kernel 却只有 ~55%。根因不是带宽也不是向量化，是**每 CU 只驻 1 个 CTA**
（vgpr_count=217 × 256 线程 = 55552，两个 CTA 超 64K 寄存器堆），线程在等 gather
时没有任何其他工作可填。于是把下一块的 gather 提前发出去，用寄存器做预取缓冲。

改写内容（对每个 `T.Pipelined(valid_NI[0], ...)` 主循环各做一遍）：
  1. 循环体开头：把上一轮预取到的寄存器内容 `T.copy(..._local -> ..._shared)`；
  2. 原位：gather 的索引从 `i_i * BI` 换成 `min(i_i + 1, valid_NI[0] - 1) * BI`
     （最后一块重复取一次，无害且不会越界）；spilt0~3 与 tail 全部纳入；
  3. 循环前加 prologue：block 0 先取到寄存器。

**只预取 spilt0~2**。把 spilt3 / tail 也搬进 shared 加预取（另一个版本，pf2）会慢 1.7×：
spilt3 现在直接从寄存器喂 MMA，搬进 shared 后多出 12KB 的 local->shared 写 + shared 读，
LDS 流水立刻成为新的瓶颈（VGPR 217->231，未 spill，纯 LDS 代价）。这条否掉了，别再试。

实测（2026-10-27，gfx938，单卡独占，ctx=320k，ns=1）：整 kernel 快 5~6%，**输出逐位一致**。

用法：
    # 只导出改写后的源码（人工阅读 / 打补丁）
    python3 bench/prefetch.py --vendor /path/to/tilelang-hygon --emit prefetch_fwd.py

    # 直接跟原版 A/B（同进程交替，比值才有意义）
    python3 bench/prefetch.py --vendor /path/to/tilelang-hygon --shape decode-s128 --json prefetch.json

