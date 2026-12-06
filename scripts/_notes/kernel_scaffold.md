# kernel_scaffold - module notes (verbatim from scripts/kernel_scaffold.py module docstring)

kernel_scaffold —— 从访问模式模板生成**可编译的** kernel 骨架。

为什么需要它
------------
在此之前，我们的 agent 只有「诊断」能力：`isa_probe` 能看出厂商 kernel 用了什么，
`lang_select` 能说该用哪个语言。**但它写不出新 kernel** —— 全仓 4 个 `.hip`
都是历史上手工写的，没有任何生成工具。

所以「写出比 lightop 更好的实现」这件事从来发生过。
本文件补的就是这一环：**给定访问模式 + 语言，生成一个能编译、能跑、能测的骨架**。

生成什么（不是万能代码，是**可改的起点**）
----------------------------------------
    骨架保证：能编译 / 能过正确性 / 有一个笨但正确的实现
    骨架不保证：快。**快是 agent 要在这上面改出来的事。**

这不是「自动优化器」。它把「从零写一个 HIP kernel」的固定成本降下来，
让 agent 的注意力放在**设备细节**上（LDS 布局、向量宽度、归约方式）。

支持的模板（与 op-roofline/templates.py 对齐）
----------------------------------------------
    reduce-lastdim       rmsnorm / layernorm 类
    elementwise-binary   silu×mul / add 类
    matmul               GEMM 类（只给 naive + 提示，不试图替代 hipBLASLt）

参数化（--params）
------------------
reduce-lastdim 的 HIP 骨架接受 3 个 tile 参数，缺省即默认值：

    BLOCK_ROWS  1   1~8    每 CTA 处理几行（真改 grid 与 LDS）
    WARPS       4   1~16   warp 数；threads = WARPS*64
    THREADS     256 64~1024 线程数；**必须等于 WARPS*64**

宏会真的进编译：`BLOCK_ROWS` 改 grid 与每行 LDS 槽位，`WARPS` 改 warp 归约表，
`THREADS` 经 `__launch_bounds__(THREADS)` 进 kernel metadata（这是编译产物里
可回读的硬证据；只改 host 侧 `const int threads` 不会改 metadata）。

用法
----
    python3 -I scripts/kernel_scaffold.py --template reduce-lastdim --lang hip --out /tmp/k.hip
    python3 -I scripts/kernel_scaffold.py --template reduce-lastdim --lang triton --out /tmp/k.py
    python3 -I scripts/kernel_scaffold.py --template reduce-lastdim --lang hip --out /tmp/k.hip --build
    python3 -I scripts/kernel_scaffold.py --template reduce-lastdim --lang hip         --params BLOCK_ROWS=1,WARPS=4,THREADS=256 --out /tmp/k.hip --build --json
    python3 -I scripts/kernel_scaffold.py --list
    python3 -I scripts/kernel_scaffold.py --selftest
